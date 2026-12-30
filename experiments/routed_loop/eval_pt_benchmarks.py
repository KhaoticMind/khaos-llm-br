"""Avaliação dos modelos `routed_loop` (Fase 2A/2B) e baselines em benchmarks públicos PT-BR.

Usa 4 benchmarks públicos oficiais já padronizados na comunidade de LLMs em Português
(sem depender de treino adicional ou SFT — avaliação direta 0-shot por log-likelihood):

  1. `CALAME-PT` (`NOVA-vision-language/calame-pt`, 2.076 parágrafos):
     O "LAMBADA oficial do Português" — prever a última palavra dependente de contexto.
     Mede `EM%` (palavra inteira), `last_nll`/`last_ppl`, `BPB` (livre de tokenizador) e,
     para modelos `D2 + E2`, executa alocação adaptativa mista REAL (`Mixed` vs `Offline`,
     `Linear Ref` e `Shuffled`, além de comparar `k̄_contexto` vs `k̄_ultima_palavra`!).
  2. `ARC-Challenge-PT` (`alexandrainst/m_arc`, pt, 1.170 questões):
     Ciências múltipla escolha (4 opções) — `acc_norm` e `acc_pmi` (sem viés de tamanho).
  3. `HellaSwag-PT` (`alexandrainst/m_hellaswag`, pt, até 9.229 questões):
     Senso comum / continuação narrativa (4 opções) — `acc_norm` e `acc_pmi`.
  4. `ASSIN2-RTE` (`nilc-nlp/assin2`, test, 2.448 pares):
     Inferência textual nativa pt-BR — `acc`, `macro_f1` e `acc_pmi` (calibrado por prior).

Suporta tanto checkpoints locais `22M` (`Llama 10L`, `A`, `D`, `D2` e ablações 2B) quanto
modelos Hugging Face (`--hf-models`, ex.: `Khaos 100M`, `TeenyTinyLlama-160m`, `Tucano-160m`).
É retomável via `--out` (pula modelos já avaliados no JSON).

Uso:
    # Smoke test rápido em CPU (~5s)
    CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python \
      experiments/routed_loop/eval_pt_benchmarks.py --device cpu --smoke-test --out /tmp/s.json

    # Avaliação completa dos 22M da Fase 2A/2B em CPU (sem tocar na GPU local!)
    CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python -u \
      experiments/routed_loop/eval_pt_benchmarks.py --device cpu --threads 8 --max-hellaswag 1000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MODEL_CFG, LAB_TOKENIZER_PATH  # noqa: E402
from looped.run import LoopedLlamaForCausalLM  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402
from routed_loop.train_depth_predictor import DepthPredictorMLP  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402

MAX_SEQ_LEN = 1024


# ==============================================================================
# 1. Adaptador Unificado de Tokenização e Forward (Lab 22M & Hugging Face)
# ==============================================================================


class LabTokenizerAdapter:
    def __init__(self, path: Path) -> None:
        self.tok = Tokenizer.from_file(str(path))
        self.pad_id = 0

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids


class HFTokenizerAdapter:
    def __init__(self, hf_tok) -> None:
        self.tok = hf_tok
        pad = hf_tok.pad_token_id
        if pad is None:
            pad = hf_tok.eos_token_id if hf_tok.eos_token_id is not None else 0
        self.pad_id = int(pad)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)


@torch.no_grad()
def forward_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    num_loops: int | None,
    amp_ctx,
    is_hf: bool = False,
) -> torch.Tensor:
    with amp_ctx:
        if is_hf:
            return model(input_ids=input_ids).logits
        if isinstance(model, RoutedLoopLlamaForCausalLM):
            return model(input_ids, num_loops=num_loops)[0]
        if isinstance(model, LoopedLlamaForCausalLM):
            return model(input_ids)[0]
        return model(input_ids)[0]


@torch.no_grad()
def score_spans_batched(
    model: torch.nn.Module,
    seqs: list[list[int]],
    starts: list[int],
    pad_id: int,
    *,
    batch_size: int,
    num_loops: int | None,
    device: str,
    amp_ctx,
    is_hf: bool = False,
) -> tuple[list[float], list[bool]]:
    """Calcula `(sum_logprob, exact_match)` para cada span `[start, len(s))` em lotes ordenados."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    totals = [0.0] * len(seqs)
    ems = [False] * len(seqs)

    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        max_l = max(len(seqs[i]) for i in idxs)
        inp = torch.full((len(idxs), max_l), pad_id, dtype=torch.long)
        for r, i in enumerate(idxs):
            s = seqs[i]
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        inp = inp.to(device)

        logits = forward_logits(model, inp, num_loops=num_loops, amp_ctx=amp_ctx, is_hf=is_hf)
        lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        preds = logits[:, :-1, :].argmax(dim=-1)
        tgt = inp[:, 1:]
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        for r, i in enumerate(idxs):
            st = max(0, starts[i] - 1)
            en = len(seqs[i]) - 1
            if en <= st:
                totals[i] = 0.0
                ems[i] = False
            else:
                totals[i] = float(tok_lp[r, st:en].sum().item())
                ems[i] = bool((preds[r, st:en] == tgt[r, st:en]).all().item())
    return totals, ems


# ==============================================================================
# 2. Benchmarks Públicos Oficiais em Português
# ==============================================================================


def load_benchmarks(
    *, max_calame: int, max_arc: int, max_hellaswag: int, max_assin2: int
) -> dict[str, list]:
    calame = list(load_dataset("NOVA-vision-language/calame-pt", "all", split="train"))
    arc = list(load_dataset("alexandrainst/m_arc", "pt", split="test"))
    hellaswag = list(load_dataset("alexandrainst/m_hellaswag", "pt", split="val"))
    assin2 = list(load_dataset("nilc-nlp/assin2", split="test"))
    if max_calame > 0:
        calame = calame[:max_calame]
    if max_arc > 0:
        arc = arc[:max_arc]
    if max_hellaswag > 0:
        hellaswag = hellaswag[:max_hellaswag]
    if max_assin2 > 0:
        assin2 = assin2[:max_assin2]
    return {"calame_pt": calame, "arc_pt": arc, "hellaswag_pt": hellaswag, "assin2_rte": assin2}


@torch.no_grad()
def eval_calame_pt(
    model: torch.nn.Module,
    tok,
    rows: list[dict],
    *,
    batch_size: int,
    num_loops: int | None,
    device: str,
    amp_ctx,
    is_hf: bool = False,
) -> dict[str, float]:
    """Avalia CALAME-PT (EM da última palavra, NLL/PPL da última palavra e BPB do parágrafo)."""
    seqs, starts, last_tok_counts, total_bytes_list = [], [], [], []
    for row in rows:
        ctx = row["sentence"].rstrip()
        lw = " " + row["last_word"].strip()
        full_text = ctx + lw
        ctx_ids = tok.encode(ctx)
        full_ids = tok.encode(full_text)
        # Garante que `start` aponta para o início da última palavra mesmo se BPE fundir borda
        st = min(len(ctx_ids), len(full_ids) - 1)
        if len(full_ids) > MAX_SEQ_LEN:
            overflow = len(full_ids) - MAX_SEQ_LEN
            full_ids = full_ids[overflow:]
            st = max(1, st - overflow)
        seqs.append(full_ids)
        starts.append(st)
        last_tok_counts.append(max(1, len(full_ids) - st))
        total_bytes_list.append(max(1, len(full_text.encode("utf-8"))))

    # 1) Pass único calculando simultaneamente NLL total do texto (BPB) e span da última palavra!
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    last_nll_sum = 0.0
    last_tok_sum = 0
    last_word_nll_sum = 0.0
    em_hits = 0
    full_nll_sum = 0.0
    full_bytes_sum = 0

    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        max_l = max(len(seqs[i]) for i in idxs)
        inp = torch.full((len(idxs), max_l), tok.pad_id, dtype=torch.long)
        for r, i in enumerate(idxs):
            s = seqs[i]
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        inp = inp.to(device)

        logits = forward_logits(model, inp, num_loops=num_loops, amp_ctx=amp_ctx, is_hf=is_hf)
        lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        preds = logits[:, :-1, :].argmax(dim=-1)
        tgt = inp[:, 1:]
        tok_nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        for r, i in enumerate(idxs):
            en = len(seqs[i]) - 1
            st = max(0, starts[i] - 1)
            full_nll_sum += float(tok_nll[r, :en].sum().item())
            full_bytes_sum += total_bytes_list[i]
            w_nll = float(tok_nll[r, st:en].sum().item())
            last_nll_sum += w_nll
            last_word_nll_sum += w_nll
            last_tok_sum += max(1, en - st)
            if (preds[r, st:en] == tgt[r, st:en]).all().item():
                em_hits += 1

    n = len(rows)
    mean_word_nll = last_word_nll_sum / n
    mean_tok_nll = last_nll_sum / max(1, last_tok_sum)
    bpb = (full_nll_sum / full_bytes_sum) / math.log(2.0)
    return {
        "n": n,
        "em_pct": round(100.0 * em_hits / n, 2),
        "last_word_nll": round(mean_word_nll, 4),
        "last_word_ppl": round(math.exp(min(20.0, mean_word_nll)), 2),
        "last_tok_nll": round(mean_tok_nll, 4),
        "bpb": round(bpb, 4),
    }


@torch.no_grad()
def eval_calame_e2_mixed(
    model: RoutedLoopLlamaForCausalLM,
    head: DepthPredictorMLP,
    tok,
    rows: list[dict],
    *,
    batch_size: int,
    device: str,
    amp_ctx,
) -> dict[str, dict[str, float]]:
    """Executa E2 adaptativo em execução mista REAL nos parágrafos oficiais do CALAME-PT!"""
    assert model.universal_first_loop
    seqs, starts, total_bytes_list = [], [], []
    for row in rows:
        ctx = row["sentence"].rstrip()
        lw = " " + row["last_word"].strip()
        full_text = ctx + lw
        ctx_ids = tok.encode(ctx)
        full_ids = tok.encode(full_text)
        st = min(len(ctx_ids), len(full_ids) - 1)
        if len(full_ids) > MAX_SEQ_LEN:
            overflow = len(full_ids) - MAX_SEQ_LEN
            full_ids = full_ids[overflow:]
            st = max(1, st - overflow)
        seqs.append(full_ids)
        starts.append(st)
        total_bytes_list.append(max(1, len(full_text.encode("utf-8"))))

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    lams = (0.03, 0.02)
    acc = {
        lam: {
            "k_ctx_sum": 0.0,
            "k_ctx_n": 0,
            "k_last_sum": 0.0,
            "k_last_n": 0,
            "em_hits": 0,
            "last_nll_mix": 0.0,
            "last_nll_off": 0.0,
            "full_nll_mix": 0.0,
            "full_nll_off": 0.0,
            "full_nll_lin": 0.0,
            "full_nll_shuf": 0.0,
            "full_tok_n": 0,
            "full_bytes": 0,
        }
        for lam in lams
    }

    shuf_gen = torch.Generator(device="cpu").manual_seed(2026)

    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        max_l = max(len(seqs[i]) for i in idxs)
        inp = torch.full((len(idxs), max_l), tok.pad_id, dtype=torch.long)
        for r, i in enumerate(idxs):
            s = seqs[i]
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
        inp = inp.to(device)
        x_in, y_tgt = inp[:, :-1].contiguous(), inp[:, 1:].contiguous()
        bsz, slen = x_in.shape
        cos, sin = model.rope_cos[:slen], model.rope_sin[:slen]

        # 1ª volta universal -> h_loop1 + oráculo k=1..4
        with amp_ctx:
            x0 = model.embed_tokens(x_in)
            x = x0
            for layer in model.prelude:
                x = layer(x, cos, sin)
            x1, _ = model.loop_entry(x, x0, torch.zeros(3, device=device, dtype=torch.float32))
            kv_u = []
            for layer in model.recurrent:
                x1, kv_out = layer(x1, cos, sin, cached_kv=None)
                kv_u.append(kv_out if model.share_kv else None)
            h_loop1 = x1.float()

            losses_14 = []
            for k in (1, 2, 3, 4):
                xk = x1
                kt = torch.full((bsz, slen), k, dtype=torch.long, device=device)
                for loop_idx in range(1, k):
                    t = loop_idx + 1
                    kf = kt.float()
                    sf = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)
                    xk, _ = model.loop_entry(xk, x0, sf)
                    for b_idx, layer in enumerate(model.recurrent):
                        xk, _ = layer(xk, cos, sin, cached_kv=kv_u[b_idx])
                if model.depth_norm is not None:
                    xk = model.depth_norm(xk, kt)
                for layer in model.coda:
                    xk = layer(xk, cos, sin)
                logits_k = model.lm_head(model.norm(xk)).float()
                nll_k = F.cross_entropy(
                    logits_k.flatten(0, 1), y_tgt.flatten(), reduction="none"
                ).view(bsz, slen)
                losses_14.append(nll_k)
            losses_14_t = torch.stack(losses_14, dim=-1)  # (B, T, 4)

        delta = F.pad(head(h_loop1), (1, 0))
        for lam in lams:
            cost = lam * torch.arange(4, device=device, dtype=torch.float32)
            k_choice = 1 + (delta + cost).argmin(dim=-1)  # (B, T)

            with amp_ctx:
                logits_mix = model(x_in, k_per_token=k_choice)[0]
            nll_mix = F.cross_entropy(
                logits_mix.float().flatten(0, 1), y_tgt.flatten(), reduction="none"
            ).view(bsz, slen)
            preds_mix = logits_mix.argmax(dim=-1)

            # Shuffled: permuta k_choice dentro dos tokens válidos de cada sequência
            k_shuf = k_choice.clone()
            for r, i in enumerate(idxs):
                en = len(seqs[i]) - 1
                perm = torch.randperm(en, generator=shuf_gen).to(device)
                k_shuf[r, :en] = k_choice[r, perm]
            with amp_ctx:
                logits_shuf = model(x_in, k_per_token=k_shuf)[0]
            nll_shuf = F.cross_entropy(
                logits_shuf.float().flatten(0, 1), y_tgt.flatten(), reduction="none"
            ).view(bsz, slen)

            nll_off = losses_14_t.gather(-1, (k_choice - 1).unsqueeze(-1)).squeeze(-1)
            a = acc[lam]
            for r, i in enumerate(idxs):
                en = len(seqs[i]) - 1
                st = max(0, starts[i] - 1)
                mean_k_seq = float(k_choice[r, :en].float().mean().item())
                lin_seq = losses_14_t[r, :en, 0] + (mean_k_seq - 1.0) * (
                    losses_14_t[r, :en, 1] - losses_14_t[r, :en, 0]
                )
                a["k_ctx_sum"] += float(k_choice[r, :st].float().sum().item())
                a["k_ctx_n"] += st
                a["k_last_sum"] += float(k_choice[r, st:en].float().sum().item())
                a["k_last_n"] += max(1, en - st)
                if (preds_mix[r, st:en] == y_tgt[r, st:en]).all().item():
                    a["em_hits"] += 1
                a["last_nll_mix"] += float(nll_mix[r, st:en].sum().item())
                a["last_nll_off"] += float(nll_off[r, st:en].sum().item())
                a["full_nll_mix"] += float(nll_mix[r, :en].sum().item())
                a["full_nll_off"] += float(nll_off[r, :en].sum().item())
                a["full_nll_lin"] += float(lin_seq.sum().item())
                a["full_nll_shuf"] += float(nll_shuf[r, :en].sum().item())
                a["full_tok_n"] += en
                a["full_bytes"] += total_bytes_list[i]

    out: dict[str, dict[str, float]] = {}
    n = len(rows)
    for lam, a in acc.items():
        tok_n = max(1, a["full_tok_n"])
        b_den = max(1, a["full_bytes"]) * math.log(2.0)
        mean_k_all = (a["k_ctx_sum"] + a["k_last_sum"]) / max(1, a["k_ctx_n"] + a["k_last_n"])
        out[f"lam={lam:.2f}"] = {
            "mean_k_all": round(mean_k_all, 4),
            "mean_k_ctx": round(a["k_ctx_sum"] / max(1, a["k_ctx_n"]), 4),
            "mean_k_last_word": round(a["k_last_sum"] / max(1, a["k_last_n"]), 4),
            "em_mixed_pct": round(100.0 * a["em_hits"] / n, 2),
            "last_word_nll_mixed": round(a["last_nll_mix"] / n, 4),
            "last_word_nll_offline": round(a["last_nll_off"] / n, 4),
            "bpb_mixed": round(a["full_nll_mix"] / b_den, 4),
            "nll_mix_minus_off": round((a["full_nll_mix"] - a["full_nll_off"]) / tok_n, 5),
            "nll_mix_minus_lin": round((a["full_nll_mix"] - a["full_nll_lin"]) / tok_n, 5),
            "nll_mix_minus_shuf": round((a["full_nll_mix"] - a["full_nll_shuf"]) / tok_n, 5),
        }
    return out


def eval_multiple_choice(
    model: torch.nn.Module,
    tok,
    items: list[tuple[str, list[str], int, str]],
    *,
    batch_size: int,
    num_loops: int | None,
    device: str,
    amp_ctx,
    is_hf: bool = False,
) -> dict[str, float]:
    """Avalia múltipla escolha (`acc`, `acc_norm`, `acc_pmi`) para ARC-PT e HellaSwag-PT."""
    seqs_ctx, starts_ctx = [], []
    seqs_prior, starts_prior = [], []
    char_lens: list[int] = []
    choice_counts: list[int] = []
    labels: list[int] = []

    for ctx_text, choices, gold_idx, prior_prefix in items:
        ctx_ids = tok.encode(ctx_text)
        prior_ids = tok.encode(prior_prefix)
        choice_counts.append(len(choices))
        labels.append(gold_idx)
        for ch in choices:
            ch_clean = ch.strip()
            c_ids = tok.encode(" " + ch_clean)
            if not c_ids:
                c_ids = [tok.pad_id]
            max_c = max(1, MAX_SEQ_LEN - len(c_ids))
            u_ctx = ctx_ids[-max_c:] if len(ctx_ids) > max_c else ctx_ids
            full_c = (u_ctx + c_ids)[:MAX_SEQ_LEN]
            seqs_ctx.append(full_c)
            starts_ctx.append(max(1, len(full_c) - len(c_ids)))

            full_p = (prior_ids + c_ids)[:MAX_SEQ_LEN]
            seqs_prior.append(full_p)
            starts_prior.append(max(1, len(full_p) - len(c_ids)))
            char_lens.append(max(1, len(ch_clean)))

    raw_all, _ = score_spans_batched(
        model,
        seqs_ctx + seqs_prior,
        starts_ctx + starts_prior,
        tok.pad_id,
        batch_size=batch_size,
        num_loops=num_loops,
        device=device,
        amp_ctx=amp_ctx,
        is_hf=is_hf,
    )
    m = len(seqs_ctx)
    raw_ctx = raw_all[:m]
    raw_pri = raw_all[m:]

    hit_raw = hit_norm = hit_pmi = 0
    pos = 0
    for nc, gold in zip(choice_counts, labels, strict=True):
        rc = raw_ctx[pos : pos + nc]
        rp = raw_pri[pos : pos + nc]
        cl = char_lens[pos : pos + nc]
        pos += nc
        if max(range(nc), key=lambda j: rc[j]) == gold:
            hit_raw += 1
        if max(range(nc), key=lambda j: rc[j] / cl[j]) == gold:
            hit_norm += 1
        if max(range(nc), key=lambda j: rc[j] - rp[j]) == gold:
            hit_pmi += 1

    n = len(items)
    return {
        "n": n,
        "acc_pct": round(100.0 * hit_raw / n, 2),
        "acc_norm_pct": round(100.0 * hit_norm / n, 2),
        "acc_pmi_pct": round(100.0 * hit_pmi / n, 2),
    }


def eval_assin2_rte(
    model: torch.nn.Module,
    tok,
    rows: list[dict],
    *,
    batch_size: int,
    num_loops: int | None,
    device: str,
    amp_ctx,
    is_hf: bool = False,
) -> dict[str, float]:
    """Avalia ASSIN2-RTE (`entailment_judgment`: 0=Não, 1=Sim) com `acc`, `macro_f1` e `acc_pmi`."""
    items: list[tuple[str, list[str], int, str]] = []
    for r in rows:
        prompt = (
            f"Premissa: {r['premise'].strip()}\n"
            f"Hipótese: {r['hypothesis'].strip()}\n"
            f"A hipótese decorre da premissa? Resposta:"
        )
        items.append((prompt, ["Não", "Sim"], int(r["entailment_judgment"]), "Resposta:"))

    # Calcula scores completos para macro-F1 também
    seqs_ctx, starts_ctx, seqs_pri, starts_pri = [], [], [], []
    labels = []
    for ctx_text, choices, gold, pri in items:
        ctx_ids = tok.encode(ctx_text)
        pri_ids = tok.encode(pri)
        labels.append(gold)
        for ch in choices:
            c_ids = tok.encode(" " + ch)
            full_c = (ctx_ids + c_ids)[-MAX_SEQ_LEN:]
            seqs_ctx.append(full_c)
            starts_ctx.append(max(1, len(full_c) - len(c_ids)))
            full_p = (pri_ids + c_ids)[-MAX_SEQ_LEN:]
            seqs_pri.append(full_p)
            starts_pri.append(max(1, len(full_p) - len(c_ids)))

    scores, _ = score_spans_batched(
        model,
        seqs_ctx + seqs_pri,
        starts_ctx + starts_pri,
        tok.pad_id,
        batch_size=batch_size,
        num_loops=num_loops,
        device=device,
        amp_ctx=amp_ctx,
        is_hf=is_hf,
    )
    m = len(seqs_ctx)
    sc_ctx, sc_pri = scores[:m], scores[m:]

    def _metrics(preds: list[int]) -> tuple[float, float]:
        acc = sum(int(p == g) for p, g in zip(preds, labels, strict=True)) / len(labels)
        f1s = []
        for cls in (0, 1):
            tp = sum(int(p == cls and g == cls) for p, g in zip(preds, labels, strict=True))
            fp = sum(int(p == cls and g != cls) for p, g in zip(preds, labels, strict=True))
            fn = sum(int(p != cls and g == cls) for p, g in zip(preds, labels, strict=True))
            f1s.append((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
        return round(100.0 * acc, 2), round(100.0 * sum(f1s) / 2.0, 2)

    preds_raw = [1 if sc_ctx[2 * i + 1] > sc_ctx[2 * i] else 0 for i in range(len(labels))]
    preds_pmi = [
        1 if (sc_ctx[2 * i + 1] - sc_pri[2 * i + 1]) > (sc_ctx[2 * i] - sc_pri[2 * i]) else 0
        for i in range(len(labels))
    ]
    acc_raw, f1_raw = _metrics(preds_raw)
    acc_pmi, f1_pmi = _metrics(preds_pmi)
    return {
        "n": len(labels),
        "acc_pct": acc_raw,
        "macro_f1_pct": f1_raw,
        "acc_pmi_pct": acc_pmi,
        "macro_f1_pmi_pct": f1_pmi,
    }


def _prep_arc_items(rows: list[dict]) -> list[tuple[str, list[str], int, str]]:
    letter_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    out = []
    for r in rows:
        opts = [r[k] for k in ("option_a", "option_b", "option_c", "option_d", "option_e") if r[k]]
        ans = letter_map.get(str(r["answer"]).strip().upper())
        if ans is None or ans >= len(opts):
            continue
        out.append((f"Pergunta: {r['instruction'].strip()}\nResposta:", opts, ans, "Resposta:"))
    return out


def _prep_hellaswag_items(rows: list[dict]) -> list[tuple[str, list[str], int, str]]:
    out = []
    for r in rows:
        ctx = r["ctx"].strip()
        ends = [e.strip() for e in r["endings"]]
        gold = int(r["label"])
        out.append((ctx, ends, gold, ""))
    return out


# ==============================================================================
# 3. Registro de Modelos (Fase 2A/2B 22M + HF opcionais)
# ==============================================================================


def _load_state(path: Path, model: torch.nn.Module, device: str) -> torch.nn.Module:
    data = torch.load(path, map_location="cpu", weights_only=True)
    sd = data.get("model_state_dict", data)
    model.load_state_dict(sd)
    return model.eval().to(device)


def build_lab_specs(ckpt_root: Path) -> list[dict]:
    return [
        {
            "id": "base_muon_fp8",
            "ckpt": ckpt_root / "muon_fp8/best.pt",
            "kind": "llama",
            "ks": [None],
        },
        {
            "id": "A_looped_k2",
            "ckpt": ckpt_root / "looped_k2_muon_fp8/best.pt",
            "kind": "looped",
            "ks": [2],
        },
        {
            "id": "D_fase1",
            "ckpt": ckpt_root / "routed_loop_D_varK_x0_muon_fp8/best.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": False,
                "universal_first_loop": False,
                "use_depth_norm": False,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_fase2A",
            "ckpt": ckpt_root / "routed_loop_D2_mixed_univ1_dnorm_sharekv_muon_fp8/best.pt",
            "mlp": ckpt_root / "routed_loop_E2_depth_predictor/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2, 4],
        },
        {
            "id": "D2_no_dnorm",
            "ckpt": ckpt_root / "routed_loop_2B_no_dnorm/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_no_dnorm_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": False,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_no_mixed",
            "ckpt": ckpt_root / "routed_loop_2B_no_mixed/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_no_mixed_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_no_sharekv",
            "ckpt": ckpt_root / "routed_loop_2B_no_sharekv/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_no_sharekv_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": False,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_single512",
            "ckpt": ckpt_root / "routed_loop_2B_single512/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_single512_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 1,
                "adapter_dim": 512,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_lr6e3",
            "ckpt": ckpt_root / "routed_loop_2B_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_lr6e3_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 4,
                "adapter_dim": 128,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2, 4],
        },
        {
            "id": "dense_10L_lr6e3",
            "ckpt": ckpt_root / "dense_10L_muon_fp8_lr6e-03/best.pt",
            "kind": "llama",
            "ks": [None],
        },
        {
            "id": "dense_16L_lr6e3",
            "ckpt": ckpt_root / "dense_16L_muon_fp8_lr6e3/best.pt",
            "kind": "llama16",
            "ks": [None],
        },
        {
            "id": "dense_16L_narrow_lr6e3",
            "ckpt": ckpt_root / "dense_16L_narrow_muon_fp8_lr6e3/best.pt",
            "kind": "llama16_narrow",
            "ks": [None],
        },
        {
            "id": "looped_k2_lr6e3",
            "ckpt": ckpt_root / "looped_k2_muon_fp8_lr6e3/best.pt",
            "kind": "looped",
            "ks": [2],
        },
        {
            "id": "D2_single512_k2fixed_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_single512_k2fixed_lr6e3/best.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 1,
                "adapter_dim": 512,
                "train_loops": (2,),
                "eval_loops": 2,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2],
        },
        {
            "id": "D2_single512_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_single512_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_v2_single512_lr6e3_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 1,
                "adapter_dim": 512,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2, 4],
        },
        {
            "id": "D2_k12_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_k12_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_v2_k12_lr6e3_E/mlps.pt",
            "kind": "routed",
            "kwargs": {
                "num_adapters": 1,
                "adapter_dim": 512,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "use_depth_norm": True,
            },
            "ks": [1, 2, 4],
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmarks públicos PT-BR para Fase 2A/2B e HF.")
    ap.add_argument("--ckpt-root", type=Path, default=Path("checkpoints/experiments"))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-calame", type=int, default=0, help="0 = todos 2.076")
    ap.add_argument("--max-arc", type=int, default=0, help="0 = todos 1.170")
    ap.add_argument("--max-hellaswag", type=int, default=1000, help="0 = todos 9.229")
    ap.add_argument("--max-assin2", type=int, default=0, help="0 = todos 2.448")
    ap.add_argument("--only", nargs="*", default=None, help="Filtrar IDs específicos.")
    ap.add_argument("--hf-models", nargs="*", default=None, help="Modelos HF extras (path/repo).")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/routed_loop/pt_benchmarks_results.json"),
    )
    args = ap.parse_args()

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.smoke_test:
        args.max_calame = 16
        args.max_arc = 16
        args.max_hellaswag = 16
        args.max_assin2 = 16
        args.only = ["base_muon_fp8", "D2_fase2A"]

    use_cuda = args.device.startswith("cuda")
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
    )

    benches = load_benchmarks(
        max_calame=args.max_calame,
        max_arc=args.max_arc,
        max_hellaswag=args.max_hellaswag,
        max_assin2=args.max_assin2,
    )
    arc_items = _prep_arc_items(benches["arc_pt"])
    hs_items = _prep_hellaswag_items(benches["hellaswag_pt"])

    if args.out.exists():
        results = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        results = {
            "benchmarks": {
                "calame_pt": len(benches["calame_pt"]),
                "arc_pt": len(arc_items),
                "hellaswag_pt": len(hs_items),
                "assin2_rte": len(benches["assin2_rte"]),
            },
            "models": {},
        }

    lab_tok = LabTokenizerAdapter(LAB_TOKENIZER_PATH)
    for spec in build_lab_specs(args.ckpt_root):
        mid = spec["id"]
        if args.only and mid not in args.only:
            continue
        ckpt: Path = spec["ckpt"]
        if not ckpt.exists():
            print(f"[SKIP] {mid}: checkpoint ainda não existe ({ckpt})", flush=True)
            continue
        # Para ablações 2B em treino, exige `mlp` pronto se esperado (evita ler best.pt parcial!)
        mlp_path: Path | None = spec.get("mlp")
        if mlp_path is not None and not mlp_path.exists():
            print(f"[SKIP] {mid}: treino/E2 ainda em andamento ({mlp_path} ausente)", flush=True)
            continue
        if mid in results["models"]:
            print(f"[CACHE] {mid}: já avaliado — pulando.", flush=True)
            continue

        t0 = time.time()
        if spec["kind"] == "llama":
            model = _load_state(ckpt, LlamaForCausalLM(LAB_MODEL_CFG), args.device)
        elif spec["kind"] == "llama16":
            model = _load_state(ckpt, LlamaForCausalLM(build_dense16l_cfg(16)), args.device)
        elif spec["kind"] == "llama16_narrow":
            model = _load_state(
                ckpt,
                LlamaForCausalLM(
                    build_dense16l_cfg(16, intermediate_size=576, num_key_value_heads=1)
                ),
                args.device,
            )
        elif spec["kind"] == "looped":
            model = _load_state(ckpt, LoopedLlamaForCausalLM(LAB_MODEL_CFG), args.device)
        else:
            model = _load_state(
                ckpt, RoutedLoopLlamaForCausalLM(LAB_MODEL_CFG, **spec["kwargs"]), args.device
            )

        print(f"\n=== [{mid}] device={args.device} ===", flush=True)
        entry: dict = {"device": args.device, "by_k": {}, "calame_e2_mixed": None}
        for k in spec["ks"]:
            k_label = "fixed" if k is None else f"k={k}"
            tk = time.time()
            cal = eval_calame_pt(
                model,
                lab_tok,
                benches["calame_pt"],
                batch_size=args.batch_size,
                num_loops=k,
                device=args.device,
                amp_ctx=amp_ctx,
            )
            arc_r = eval_multiple_choice(
                model,
                lab_tok,
                arc_items,
                batch_size=args.batch_size,
                num_loops=k,
                device=args.device,
                amp_ctx=amp_ctx,
            )
            hs_r = eval_multiple_choice(
                model,
                lab_tok,
                hs_items,
                batch_size=args.batch_size,
                num_loops=k,
                device=args.device,
                amp_ctx=amp_ctx,
            )
            ass_r = eval_assin2_rte(
                model,
                lab_tok,
                benches["assin2_rte"],
                batch_size=args.batch_size,
                num_loops=k,
                device=args.device,
                amp_ctx=amp_ctx,
            )
            entry["by_k"][k_label] = {
                "calame_pt": cal,
                "arc_pt": arc_r,
                "hellaswag_pt": hs_r,
                "assin2_rte": ass_r,
                "elapsed_s": round(time.time() - tk, 1),
            }
            print(
                f"  [{k_label}] CALAME(EM={cal['em_pct']:5.2f}%, ppl={cal['last_word_ppl']:6.1f}, "
                f"bpb={cal['bpb']:.4f}) | ARC(pmi={arc_r['acc_pmi_pct']:5.2f}%, "
                f"norm={arc_r['acc_norm_pct']:5.2f}%) | HS(pmi={hs_r['acc_pmi_pct']:5.2f}%, "
                f"norm={hs_r['acc_norm_pct']:5.2f}%) | ASSIN2(pmi={ass_r['acc_pmi_pct']:5.2f}%, "
                f"f1={ass_r['macro_f1_pmi_pct']:5.2f}%) [{time.time() - tk:.1f}s]",
                flush=True,
            )

        if mlp_path is not None and isinstance(model, RoutedLoopLlamaForCausalLM):
            mlp_sd = torch.load(mlp_path, map_location="cpu", weights_only=True)
            head = DepthPredictorMLP(out_dim=3)
            head.load_state_dict(mlp_sd["plugB_gain_reg"])
            head.eval().to(args.device)
            te2 = time.time()
            e2_res = eval_calame_e2_mixed(
                model,
                head,
                lab_tok,
                benches["calame_pt"],
                batch_size=args.batch_size,
                device=args.device,
                amp_ctx=amp_ctx,
            )
            entry["calame_e2_mixed"] = e2_res
            v30 = e2_res["lam=0.03"]
            print(
                f"  [E2 CALAME λ=0.03] k̄_ctx={v30['mean_k_ctx']:.3f} vs "
                f"k̄_last={v30['mean_k_last_word']:.3f} | EM={v30['em_mixed_pct']:5.2f}% | "
                f"bpb={v30['bpb_mixed']:.4f} | mix-off={v30['nll_mix_minus_off']:+.5f} | "
                f"mix-lin={v30['nll_mix_minus_lin']:+.5f} | "
                f"mix-shuf={v30['nll_mix_minus_shuf']:+.5f} [{time.time() - te2:.1f}s]",
                flush=True,
            )

        entry["total_elapsed_s"] = round(time.time() - t0, 1)
        results["models"][mid] = entry
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Modelos Hugging Face externos/100M (opcionais)
    if args.hf_models:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        for hf_id in args.hf_models:
            key = f"hf::{hf_id}"
            if key in results["models"]:
                print(f"[CACHE] {key}: já avaliado — pulando.", flush=True)
                continue
            t0 = time.time()
            hf_tok = HFTokenizerAdapter(AutoTokenizer.from_pretrained(hf_id))
            dtype = torch.bfloat16 if use_cuda else torch.float32
            hf_model = (
                AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).eval().to(args.device)
            )
            cal = eval_calame_pt(
                hf_model,
                hf_tok,
                benches["calame_pt"],
                batch_size=args.batch_size,
                num_loops=None,
                device=args.device,
                amp_ctx=amp_ctx,
                is_hf=True,
            )
            arc_r = eval_multiple_choice(
                hf_model,
                hf_tok,
                arc_items,
                batch_size=args.batch_size,
                num_loops=None,
                device=args.device,
                amp_ctx=amp_ctx,
                is_hf=True,
            )
            hs_r = eval_multiple_choice(
                hf_model,
                hf_tok,
                hs_items,
                batch_size=args.batch_size,
                num_loops=None,
                device=args.device,
                amp_ctx=amp_ctx,
                is_hf=True,
            )
            ass_r = eval_assin2_rte(
                hf_model,
                hf_tok,
                benches["assin2_rte"],
                batch_size=args.batch_size,
                num_loops=None,
                device=args.device,
                amp_ctx=amp_ctx,
                is_hf=True,
            )
            results["models"][key] = {
                "device": args.device,
                "by_k": {
                    "fixed": {
                        "calame_pt": cal,
                        "arc_pt": arc_r,
                        "hellaswag_pt": hs_r,
                        "assin2_rte": ass_r,
                    }
                },
                "total_elapsed_s": round(time.time() - t0, 1),
            }
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"  [{key}] CALAME(EM={cal['em_pct']:5.2f}%, bpb={cal['bpb']:.4f}) | "
                f"ARC(pmi={arc_r['acc_pmi_pct']:5.2f}%) | HS(pmi={hs_r['acc_pmi_pct']:5.2f}%) | "
                f"ASSIN2(pmi={ass_r['acc_pmi_pct']:5.2f}%) [{time.time() - t0:.1f}s]",
                flush=True,
            )

    print(f"\nResultados salvos em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
