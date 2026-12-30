"""Auditoria Limpa Pós-Fase 2 (`COUNT` + `Engram`), atendendo todas as recomendações do Codex.

Executa sem retreinar nenhum modelo (~3 min em GPU):
1. **`fresh_clean_257`:** varredura exaustiva de todas as 994 posições de 32 tokens contra
   `train.bin` inteiro, reavaliando todos os baselines e modelos `COUNT` (`on`, `off`, `shuffled`)
   nas janelas estritamente limpas (além de `D2_elastic` em `k=1` vs `D2_single512` em `k=1`).
2. **Controle de Interpolação Pós-Treino (`dense_10L` congelado + mistura direta de probabilidades
   da tabela n-grama):** mede quanto do ganho vem do treino neural com `COUNT` vs. mistura direta
   `(1 - λ) P_LM(y) + λ P_COUNT(y)` nos logits sem retreinar.
3. **`CALAME-PT` corrigido (todos os 2.076 parágrafos, alinhamento igual a `eval_pt_benchmarks`):**
   EM%, last-word NLL/PPL e BPB em `FP32` para todos os modelos `COUNT` (`on` e `off`).
4. **`SciELO` rigorosamente limpo e deduplicado:**
   - Usa `EOS = 1` real do tokenizer (não `0`);
   - Deduplica artigos por título normalizado e filtra qualquer artigo de teste com coincidência
     de 32 tokens no cartucho `SciELO` OU em `train.bin`;
   - Amostra uniformemente ao longo de toda a partição de 20% (até 200 artigos distintos),
     reporta NLL **por artigo** com **bootstrap pareado por artigo (`10.000×`)**, inclui regra de
     backoff corrigida (`gv` quando `order_gv > order_sci`) e teste de ajuste de escala `log_cnt`.

Uso:
    HF_DATASETS_OFFLINE=1 .venv/bin/python -u experiments/count_memory/clean_audit.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MODEL_CFG, LAB_SEQ_LEN, LAB_TOKENIZER_PATH, LAB_TRAIN_BIN, LAB_VAL_BIN  # noqa: E402
from count_memory.model import (  # noqa: E402
    CountLlamaForCausalLM,
    CountRoutedLoopLlamaForCausalLM,
)
from count_memory.run_count_suite import (  # noqa: E402
    BACKOFF_ALPHA,
    TOP_J,
    _load_clean,
    _pack_to_device,
    _paired_ci,
    eval_windows_fp32,
)
from count_memory.table import CountTable, build_identity_map  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache/count_memory"
TABLES_DIR = CACHE_DIR / "tables"
CKPT_ROOT = ROOT / "checkpoints/experiments"
SCIELO_PARQUET = ROOT / "data/curated/scielo/scielo_cc_by.parquet"
OUT_JSON = ROOT / "experiments/count_memory/clean_audit_results.json"


# ==============================================================================
# 1. Varredura Exaustiva de 32-gramas (`994` posições por janela) contra `train.bin`
# ==============================================================================


def find_strictly_clean_windows(
    xs: np.ndarray, ys: np.ndarray, source_arr: np.memmap | np.ndarray
) -> list[int]:
    """Retorna índices de janelas sem NENHUMA coincidência de 32 tokens em `source_arr`."""
    # Reconstrói a janela completa de 1025 tokens (x + último y) e registra os 994 32-gramas
    n_win, seq_len = xs.shape
    full_w = np.concatenate([xs, ys[:, -1:]], axis=1)  # (N, 1025)

    # Indexa prefixos de 4 tokens (uint64) -> lista de (win_idx, offset) nas 994 posições [0..993]
    prefix_to_locs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for wi in range(n_win):
        row = np.ascontiguousarray(full_w[wi], dtype=np.uint16)
        for p in range(seq_len + 1 - 32 + 1):
            pref = int(np.frombuffer(row[p : p + 4].tobytes(), dtype=np.uint64)[0])
            prefix_to_locs[pref].append((wi, p))

    pref_sorted = np.array(sorted(prefix_to_locs.keys()), dtype=np.uint64)
    # Mapa rápido de bytes de 32 tokens para validação exata
    seg_to_wins: dict[bytes, set[int]] = defaultdict(set)
    for wi in range(n_win):
        row = np.ascontiguousarray(full_w[wi], dtype=np.uint16)
        for p in range(seq_len + 1 - 32 + 1):
            seg_to_wins[row[p : p + 32].tobytes()].add(wi)

    contaminated: set[int] = set()
    n_src = len(source_arr)
    chunk = 50_000_000
    for start in range(0, max(1, n_src - 32 + 1), chunk):
        end = min(n_src, start + chunk + 32)
        arr = np.asarray(source_arr[start:end], dtype=np.uint16)
        for off in range(4):
            sub = arr[off : len(arr) - ((len(arr) - off) % 4)]
            if len(sub) < 4:
                continue
            u64 = sub.view(np.uint64)
            idx = np.searchsorted(pref_sorted, u64)
            valid = (idx < len(pref_sorted)) & (
                pref_sorted[np.minimum(idx, len(pref_sorted) - 1)] == u64
            )
            for hit_i in np.flatnonzero(valid):
                pos = off + int(hit_i) * 4
                if pos + 32 <= len(arr):
                    seg = arr[pos : pos + 32].tobytes()
                    wins = seg_to_wins.get(seg)
                    if wins:
                        contaminated.update(wins)

    return [i for i in range(n_win) if i not in contaminated]


# ==============================================================================
# 2. Controle de Interpolação Normalizada sobre Modelos Congelados (3 Formulações)
# ==============================================================================

INTERP_LAMBDAS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)
INTERP_METHODS: tuple[str, ...] = ("norm_pcount", "norm_mix", "resid_to_lm")


def _lookup_with_order_backoff(
    xb_u16: np.ndarray,
    primary_table: CountTable,
    fallback_table: CountTable | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lookup padrão com regra única de backoff por ordem (fallback quando order_fb > order_pri)."""
    pri = primary_table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
    if fallback_table is None:
        return pri
    fb = fallback_table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
    bo_tok = pri[0].copy()
    bo_w = pri[1].copy()
    bo_lc = pri[2].copy()
    bo_ord = pri[3].copy()
    use_fb = (pri[3][..., 0] == 0) | (fb[3][..., 0] > pri[3][..., 0])
    if np.any(use_fb):
        bo_tok[use_fb] = fb[0][use_fb]
        bo_w[use_fb] = fb[1][use_fb]
        bo_lc[use_fb] = fb[2][use_fb]
        bo_ord[use_fb] = fb[3][use_fb]
    return bo_tok, bo_w, bo_lc, bo_ord


@torch.no_grad()
def extract_lm_target_probs_fp32(
    model: torch.nn.Module,
    xs_u16: np.ndarray,
    ys_u16: np.ndarray,
    *,
    num_loops: int | None = None,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, torch.Tensor | None]:
    """Extrai `P_LM(y_t | x_{<=t})` em FP32 uma única vez por modelo e dataset."""
    m = model.float().eval().to(device)
    chunks: list[np.ndarray] = []
    first_probs_full: torch.Tensor | None = None
    for i in range(0, len(xs_u16), batch_size):
        xb = torch.from_numpy(xs_u16[i : i + batch_size].astype(np.int64)).to(device)
        yb = torch.from_numpy(ys_u16[i : i + batch_size].astype(np.int64)).to(device)
        if isinstance(m, RoutedLoopLlamaForCausalLM):
            logits = m(xb, num_loops=num_loops)[0]
        else:
            logits = m(xb)[0]
        probs = F.softmax(logits.float(), dim=-1)
        if first_probs_full is None:
            first_probs_full = probs[:1, :32].detach().cpu()
        p_y = probs.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
        chunks.append(p_y.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0), first_probs_full


def extract_table_target_stats(
    xs_u16: np.ndarray,
    ys_u16: np.ndarray,
    primary_table: CountTable,
    *,
    fallback_table: CountTable | None = None,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Extrai `(p_raw(y_t), S_t)` da tabela (com backoff idêntico se fornecido)."""
    n_seq, seq_len = xs_u16.shape
    p_raw_all = np.zeros((n_seq, seq_len), dtype=np.float32)
    s_mass_all = np.zeros((n_seq, seq_len), dtype=np.float32)
    first_tok_w: tuple[np.ndarray, np.ndarray] | None = None

    for i in range(0, n_seq, batch_size):
        xb = xs_u16[i : i + batch_size]
        yb = ys_u16[i : i + batch_size]
        tok_ids, weights, _lc, _ord = _lookup_with_order_backoff(
            xb, primary_table, fallback_table=fallback_table
        )
        if first_tok_w is None:
            first_tok_w = (tok_ids[:1, :32].copy(), weights[:1, :32].copy())
        s_mass = weights.sum(axis=(-1, -2), dtype=np.float32)
        match = (tok_ids == yb[:, :, None, None]) & (weights > 0)
        p_raw = (weights * match).sum(axis=(-1, -2), dtype=np.float32)
        p_raw_all[i : i + len(xb)] = p_raw
        s_mass_all[i : i + len(xb)] = s_mass

    assert first_tok_w is not None
    return p_raw_all, s_mass_all, first_tok_w


def verify_interpolation_normalization(
    first_probs_full: torch.Tensor,
    first_tok_ids: np.ndarray,
    first_weights: np.ndarray,
    lam: float = 0.10,
) -> None:
    """Verifica no vocabulário completo (1, 32, V) que todas as 3 misturas somam exatamente 1,0."""
    probs_lm = first_probs_full.float()  # (1, 32, V)
    vocab_size = probs_lm.size(-1)
    tok_t = torch.from_numpy(first_tok_ids.astype(np.int64))  # (1, 32, J, m)
    w_t = torch.from_numpy(first_weights.astype(np.float32))
    flat_tok = tok_t.reshape(1, 32, -1)
    flat_w = w_t.reshape(1, 32, -1)
    p_cnt_raw = torch.zeros((1, 32, vocab_size), dtype=torch.float32)
    p_cnt_raw.scatter_add_(-1, flat_tok, flat_w)

    s_mass = p_cnt_raw.sum(dim=-1, keepdim=True)  # (1, 32, 1)
    has_mass = (s_mass > 0).float()
    eff_lam = lam * has_mass

    # 1) norm_pcount: normaliza P_COUNT antes da mistura (λ fixo exato)
    p_cnt_norm = torch.where(s_mass > 0, p_cnt_raw / s_mass.clamp(min=1e-12), p_cnt_raw)
    mix1 = (1.0 - eff_lam) * probs_lm + eff_lam * p_cnt_norm
    err1 = float((mix1.sum(dim=-1) - 1.0).abs().max().item())

    # 2) norm_mix: normaliza a mistura final por Z = (1 - λ) + λ S
    z = (1.0 - eff_lam) + eff_lam * s_mass
    mix2 = ((1.0 - eff_lam) * probs_lm + eff_lam * p_cnt_raw) / z.clamp(min=1e-12)
    err2 = float((mix2.sum(dim=-1) - 1.0).abs().max().item())

    # 3) resid_to_lm: redistribui massa faltante (1 - min(S, 1)) de volta ao LM
    scale = torch.where(s_mass > 1.0, 1.0 / s_mass.clamp(min=1e-12), torch.ones_like(s_mass))
    s_clip = (s_mass * scale).clamp(max=1.0)
    p_clip = p_cnt_raw * scale
    mix3 = (1.0 - eff_lam * s_clip) * probs_lm + eff_lam * p_clip
    err3 = float((mix3.sum(dim=-1) - 1.0).abs().max().item())

    if max(err1, err2, err3) > 1e-4:
        raise AssertionError(
            f"Erro de normalização na interpolação: norm_pcount={err1}, "
            f"norm_mix={err2}, resid_to_lm={err3}"
        )


def compute_interp_nll_per_seq(
    p_lm: np.ndarray,
    p_raw: np.ndarray,
    s_mass: np.ndarray,
    *,
    method: str,
    lam: float,
) -> np.ndarray:
    """Calcula NLL médio por janela/artigo usando distribuição estritamente normalizada."""
    p_lm_f = p_lm.astype(np.float64)
    p_raw_f = p_raw.astype(np.float64)
    s_f = s_mass.astype(np.float64)
    has_mass = (s_f > 0.0).astype(np.float64)
    eff_lam = lam * has_mass

    if method == "norm_pcount":
        p_cnt = np.where(s_f > 0.0, p_raw_f / np.maximum(s_f, 1e-12), 0.0)
        p_mix = (1.0 - eff_lam) * p_lm_f + eff_lam * p_cnt
    elif method == "norm_mix":
        z = (1.0 - eff_lam) + eff_lam * s_f
        p_mix = ((1.0 - eff_lam) * p_lm_f + eff_lam * p_raw_f) / np.maximum(z, 1e-12)
    elif method == "resid_to_lm":
        scale = np.where(s_f > 1.0, 1.0 / np.maximum(s_f, 1e-12), 1.0)
        s_clip = np.minimum(s_f * scale, 1.0)
        p_clip = p_raw_f * scale
        p_mix = (1.0 - eff_lam * s_clip) * p_lm_f + eff_lam * p_clip
    else:
        raise ValueError(f"Método desconhecido: {method}")

    nll = -np.log(np.maximum(p_mix, 1e-12))
    return nll.mean(axis=1)


def select_and_eval_interp(
    p_lm_val: np.ndarray,
    p_raw_val: np.ndarray,
    s_val: np.ndarray,
    p_lm_test: np.ndarray,
    p_raw_test: np.ndarray,
    s_test: np.ndarray,
    base_test_vec: np.ndarray,
    *,
    lambdas: tuple[float, ...] = INTERP_LAMBDAS,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Seleciona λ* em validação separada e avalia no conjunto de teste para os 3 métodos."""
    summary: dict = {}
    selected_vecs: dict[str, np.ndarray] = {}

    for method in INTERP_METHODS:
        best_lam = lambdas[0]
        best_val_mean = float("inf")
        val_curve: dict[str, float] = {}
        for lam in lambdas:
            v_val = compute_interp_nll_per_seq(
                p_lm_val, p_raw_val, s_val, method=method, lam=lam
            )
            vm = float(v_val.mean())
            val_curve[f"{lam:.2f}"] = round(vm, 6)
            if vm < best_val_mean:
                best_val_mean = vm
                best_lam = lam

        test_vec = compute_interp_nll_per_seq(
            p_lm_test, p_raw_test, s_test, method=method, lam=best_lam
        )
        selected_vecs[method] = test_vec
        summary[method] = {
            "selected_lam": best_lam,
            "val_nll": round(best_val_mean, 6),
            "test_nll": round(float(test_vec.mean()), 6),
            "delta_vs_base": _paired_ci(test_vec, base_test_vec),
            "val_curve": val_curve,
        }

    # Melhor entre os 3 métodos (escolhido pelo menor val_nll na validação separada!)
    best_method = min(INTERP_METHODS, key=lambda mk: summary[mk]["val_nll"])
    summary["best_on_val"] = {
        "method": best_method,
        "selected_lam": summary[best_method]["selected_lam"],
        "test_nll": summary[best_method]["test_nll"],
        "delta_vs_base": summary[best_method]["delta_vs_base"],
    }
    selected_vecs["best"] = selected_vecs[best_method]
    return summary, selected_vecs


# ==============================================================================
# 3. `CALAME-PT` Corrigido (todos os 2.076 itens, protocolo exato de `eval_pt_benchmarks`)
# ==============================================================================


@torch.no_grad()
def eval_calame_exact_fp32(
    model: torch.nn.Module,
    *,
    is_count: bool,
    table: CountTable | None = None,
    mode: str = "on",
    num_loops: int | None = None,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict:
    """Reproduz o protocolo exato de `eval_pt_benchmarks.py` para CALAME-PT (2.076 itens)."""
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    ds = load_dataset("NOVA-vision-language/calame-pt", split="train")
    m = model.float().eval().to(device)

    seqs: list[list[int]] = []
    starts: list[int] = []
    total_bytes = 0
    for ex in ds:
        ctx = ex["sentence"].rstrip()
        lw = ex["last_word"].strip()
        full = ctx + " " + lw
        ctx_ids = tok.encode(ctx).ids
        full_ids = tok.encode(full).ids
        if len(full_ids) > LAB_SEQ_LEN:
            overflow = len(full_ids) - LAB_SEQ_LEN
            full_ids = full_ids[overflow:]
            st = max(1, len(ctx_ids) - overflow)
        else:
            st = max(1, len(ctx_ids))
        if st >= len(full_ids):
            st = len(full_ids) - 1
        seqs.append(full_ids)
        starts.append(st)
        total_bytes += len(full.encode("utf-8"))

    order = sorted(range(len(seqs)), key=lambda idx: len(seqs[idx]))
    n_ok = 0
    sum_lw_nll = 0.0
    sum_lw_toks = 0
    sum_all_nll = 0.0

    for i in range(0, len(order), batch_size):
        b_idx = order[i : i + batch_size]
        max_l = max(len(seqs[k]) for k in b_idx)
        bsz = len(b_idx)
        arr = np.zeros((bsz, max_l), dtype=np.uint16)
        for bi, k in enumerate(b_idx):
            arr[bi, : len(seqs[k])] = seqs[k]

        xb_u16 = arr[:, :-1]
        xb = torch.from_numpy(xb_u16.astype(np.int64)).to(device)
        if is_count:
            cpack = (
                _pack_to_device(
                    table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                    device,
                    mode=mode,
                    shuffle_seed=9000 + i,
                )
                if (table is not None and mode != "off")
                else None
            )
            if isinstance(m, CountRoutedLoopLlamaForCausalLM):
                logits = m(xb, num_loops=num_loops, count_pack=cpack)[0]
            else:
                logits = m(xb, count_pack=cpack)[0]
        elif isinstance(m, RoutedLoopLlamaForCausalLM):
            logits = m(xb, num_loops=num_loops)[0]
        else:
            logits = m(xb)[0]

        logp = F.log_softmax(logits.float(), dim=-1)
        for bi, k in enumerate(b_idx):
            s_ids = seqs[k]
            st = starts[k]
            ln = len(s_ids)
            tgt = torch.tensor(s_ids[1:], device=device, dtype=torch.long)
            tok_lp = logp[bi, : ln - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            sum_all_nll += float((-tok_lp).sum().item())
            lw_lp = tok_lp[st - 1 : ln - 1]
            sum_lw_nll += float((-lw_lp).sum().item())
            sum_lw_toks += int(ln - st)
            pred = logits[bi, st - 1 : ln - 1].argmax(dim=-1)
            if bool((pred == tgt[st - 1 : ln - 1]).all().item()):
                n_ok += 1

    n = len(seqs)
    mean_lw = sum_lw_nll / n
    bpb = sum_all_nll / (total_bytes * math.log(2.0))
    return {
        "n": n,
        "em_hits": n_ok,
        "em_pct": round(100.0 * n_ok / n, 2),
        "last_word_nll": round(mean_lw, 4),
        "last_word_ppl": round(math.exp(mean_lw), 2),
        "last_tok_nll": round(sum_lw_nll / max(1, sum_lw_toks), 4),
        "bpb": round(bpb, 4),
    }


# ==============================================================================
# 4. `SciELO` Limpo (EOS=1 real, agrupado por título, dedup 32-grama, bootstrap por artigo)
# ==============================================================================


def _norm_title(text: str) -> str:
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    s = unicodedata.normalize("NFKC", first_line).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s[:120]


def prepare_clean_scielo(
    *, max_test_articles: int = 200
) -> tuple[CountTable, list[np.ndarray], list[np.ndarray], dict]:
    """Constrói cartucho SciELO (EOS=1) e retorna 200 artigos de teste + artigos de validação."""
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    eos_id = tok.token_to_id("<|end_of_text|>")
    if eos_id is None:
        eos_id = 1
    cmap = build_identity_map(tok.get_vocab_size())

    tbl = pq.read_table(SCIELO_PARQUET)
    col = "text" if "text" in tbl.column_names else tbl.column_names[0]
    texts = tbl[col].to_pylist()

    # Agrupa artigos pelo título normalizado para impedir versões/DOIs repetidos entre treino/teste!
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, t in enumerate(texts):
        if not t or len(t) < 400:
            continue
        key = _norm_title(t) or f"__doc_{idx}"
        groups[key].append(idx)

    g_keys = sorted(groups.keys())
    rng = np.random.default_rng(20261230)
    perm = rng.permutation(len(g_keys))
    split = int(0.80 * len(perm))

    cart_docs: list[int] = []
    test_docs: list[int] = []
    for pos, gi in enumerate(perm):
        doc_list = groups[g_keys[int(gi)]]
        if pos < split:
            cart_docs.extend(doc_list)
        else:
            # No teste pega no máximo 1 documento por grupo de título
            test_docs.append(doc_list[0])

    # Tokeniza cartucho com EOS = 1 correto!
    cart_cache = CACHE_DIR / "tables/scielo_clean_eos1_raw_m16.npz"
    cart_tok_cache = CACHE_DIR / "scielo_clean_cart_toks.npy"
    if cart_cache.exists() and cart_tok_cache.exists():
        cart_arr = np.load(cart_tok_cache)
        sci_table = CountTable.load(cart_cache)
    else:
        tr_ids: list[int] = []
        for di in cart_docs:
            tr_ids.extend(tok.encode(texts[di]).ids)
            tr_ids.append(int(eos_id))
        cart_arr = np.array(tr_ids, dtype=np.uint16)
        sci_table = CountTable.build(
            cart_arr,
            raw_to_canon=cmap,
            max_order=4,
            top_m=16,
            min_count=3,
            max_keys=1_500_000,
            cms_log2=24,
            num_shards=4,
        )
        sci_table.save(cart_cache)
        np.save(cart_tok_cache, cart_arr)

    # Seleciona candidatos de teste em TODA a partição de 20% (1 janela de 1025 tok/artigo)
    cand_indices = rng.permutation(len(test_docs))[: min(300, len(test_docs))]
    cand_seqs: list[np.ndarray] = []
    for ci in cand_indices:
        ids = tok.encode(texts[test_docs[int(ci)]]).ids
        if len(ids) >= LAB_SEQ_LEN + 1:
            cand_seqs.append(np.array(ids[: LAB_SEQ_LEN + 1], dtype=np.uint16))

    xs_c = np.stack([s[:-1] for s in cand_seqs])
    ys_c = np.stack([s[1:] for s in cand_seqs])

    # Filtra qualquer artigo de teste que tenha 32-grama no cartucho SciELO OU em train.bin!
    clean_vs_cart = set(find_strictly_clean_windows(xs_c, ys_c, cart_arr))
    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    clean_vs_train = set(find_strictly_clean_windows(xs_c, ys_c, train_mm))
    clean_all = sorted(clean_vs_cart & clean_vs_train)
    test_articles = [cand_seqs[i] for i in clean_all[:max_test_articles]]
    val_articles = [cand_seqs[i] for i in clean_all[max_test_articles:]]
    meta = {
        "eos_id": int(eos_id),
        "total_docs": len(texts),
        "unique_title_groups": len(g_keys),
        "cart_tokens": int(len(cart_arr)),
        "cand_test_articles": len(cand_seqs),
        "clean_vs_cart": len(clean_vs_cart),
        "clean_vs_train": len(clean_vs_train),
        "final_clean_test_articles": len(test_articles),
        "final_clean_val_articles": len(val_articles),
    }
    print(f"[SCIELO CLEAN] {meta}", flush=True)
    return sci_table, test_articles, val_articles, meta


@torch.no_grad()
def eval_scielo_clean_model(
    model: torch.nn.Module,
    xs_u16: np.ndarray,
    ys_u16: np.ndarray,
    *,
    is_count: bool,
    gv_table: CountTable,
    sci_table: CountTable,
    cart_tokens: int,
    num_loops: int | None = None,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Avalia modos limpos no SciELO (inclui backoff por ordem maior e ajuste de escala log_cnt)."""
    if not is_count:
        v = eval_windows_fp32(
            model, xs_u16, ys_u16, is_count=False, num_loops=num_loops, device=device
        )
        return {"base": v}

    m = model.float().eval().to(device)
    scale_shift = math.log(600_000_000.0 / float(max(1, cart_tokens)))
    modes = ("off", "gigaverbo", "scielo", "scielo_scaled_cnt", "scielo_order_backoff")
    vecs: dict[str, list[float]] = {k: [] for k in modes}

    for i in range(0, len(xs_u16), 8):
        xb_u16 = xs_u16[i : i + 8]
        yb_u16 = ys_u16[i : i + 8]
        xb = torch.from_numpy(xb_u16.astype(np.int64)).to(device)
        yb = torch.from_numpy(yb_u16.astype(np.int64)).to(device)

        gv_p = gv_table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
        sci_p = sci_table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
        bo_p = _lookup_with_order_backoff(xb_u16, sci_table, fallback_table=gv_table)

        # Ajuste de escala em `log_cnt` do SciELO (adiciona ln(600M / cart_tokens) onde houve hit)
        sc_lc = sci_p[2].copy()
        sc_lc[sci_p[3] > 0] += scale_shift
        sc_scaled_p = (sci_p[0], sci_p[1], sc_lc, sci_p[3])

        packs = {
            "off": None,
            "gigaverbo": _pack_to_device(gv_p, device, mode="on"),
            "scielo": _pack_to_device(sci_p, device, mode="on"),
            "scielo_scaled_cnt": _pack_to_device(sc_scaled_p, device, mode="on"),
            "scielo_order_backoff": _pack_to_device(bo_p, device, mode="on"),
        }
        for mode_k, cpack in packs.items():
            if isinstance(m, CountRoutedLoopLlamaForCausalLM):
                logits = m(xb, num_loops=num_loops, count_pack=cpack)[0]
            else:
                logits = m(xb, count_pack=cpack)[0]
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
            ).view(xb.size(0), xb.size(1))
            vecs[mode_k].extend(per_tok.mean(dim=1).cpu().tolist())

    return {k: np.asarray(v, dtype=np.float64) for k, v in vecs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Auditoria Limpa Pós-Fase 2 (COUNT).")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gv_table = CountTable.load(TABLES_DIR / "train_full600m_raw_m16.npz")

    # 1) Varredura exaustiva das 994 posições de 32 tokens em `fresh` -> `fresh_clean_257`
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    xs_fresh = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    ys_fresh = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    # Validação separada para escolher λ* na interpolação in-domain (sem tocar em fresh_clean_257!)
    val_lam_w = orig_w[:64]
    xs_val_lam = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in val_lam_w])
    ys_val_lam = np.stack(
        [val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in val_lam_w]
    )

    clean_idx_cache = CACHE_DIR / "fresh_strict_clean_indices.npy"
    if clean_idx_cache.exists():
        clean_idx = np.load(clean_idx_cache).tolist()
    else:
        train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
        clean_idx = find_strictly_clean_windows(xs_fresh, ys_fresh, train_mm)
        np.save(clean_idx_cache, np.array(clean_idx, dtype=np.int64))
    xs_257, ys_257 = xs_fresh[clean_idx], ys_fresh[clean_idx]
    print(
        f"[FRESH STRICT] {len(clean_idx)}/320 janelas estritamente limpas (0 32-gramas).",
        flush=True,
    )

    # 2) Prepara SciELO limpo (EOS=1, agrupado por título, dedup vs cartucho e train.bin)
    sci_clean_tbl, sci_articles, sci_val_articles, sci_meta = prepare_clean_scielo(
        max_test_articles=200
    )
    xs_sci = np.stack([a[:-1] for a in sci_articles])
    ys_sci = np.stack([a[1:] for a in sci_articles])
    xs_sci_val = np.stack([a[:-1] for a in sci_val_articles])
    ys_sci_val = np.stack([a[1:] for a in sci_val_articles])

    # Pré-calcula estatísticas das tabelas para a interpolação normalizada nos baselines congelados
    gv_val_raw, gv_val_s, gv_val_ftw = extract_table_target_stats(xs_val_lam, ys_val_lam, gv_table)
    gv_257_raw, gv_257_s, _ = extract_table_target_stats(xs_257, ys_257, gv_table)
    scigv_val_raw, scigv_val_s, _ = extract_table_target_stats(xs_sci_val, ys_sci_val, gv_table)
    scigv_test_raw, scigv_test_s, _ = extract_table_target_stats(xs_sci, ys_sci, gv_table)
    sci_val_raw, sci_val_s, _ = extract_table_target_stats(xs_sci_val, ys_sci_val, sci_clean_tbl)
    sci_test_raw, sci_test_s, _ = extract_table_target_stats(xs_sci, ys_sci, sci_clean_tbl)
    bo_val_raw, bo_val_s, _ = extract_table_target_stats(
        xs_sci_val, ys_sci_val, sci_clean_tbl, fallback_table=gv_table
    )
    bo_test_raw, bo_test_s, _ = extract_table_target_stats(
        xs_sci, ys_sci, sci_clean_tbl, fallback_table=gv_table
    )
    interp_mass_diag = {
        "fresh_clean_257_gv_mean_S": round(float(gv_257_s.mean()), 6),
        "scielo_clean_sci_mean_S": round(float(sci_test_s.mean()), 6),
        "scielo_clean_bo_mean_S": round(float(bo_test_s.mean()), 6),
    }
    print(f"[INTERP MASS] {interp_mass_diag}", flush=True)

    # Descobre qual modo venceu a Fase 1
    suite_json = json.loads(
        (ROOT / "experiments/count_memory/count_suite_results.json").read_text(encoding="utf-8")
    )
    win_inj = suite_json.get("phase1_winner_injection", "post_prelude")

    model_specs = [
        (
            "dense_10L",
            CKPT_ROOT / "dense_10L_muon_fp8_lr6e-03/best.pt",
            lambda: LlamaForCausalLM(LAB_MODEL_CFG),
            False,
            None,
        ),
        (
            "dense_16L",
            CKPT_ROOT / "dense_16L_muon_fp8_lr6e3/best.pt",
            lambda: LlamaForCausalLM(build_dense16l_cfg(16)),
            False,
            None,
        ),
        (
            "D2_k2fixed",
            CKPT_ROOT / "routed_loop_v2_single512_k2fixed_lr6e3/best.pt",
            lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(2,),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            False,
            2,
        ),
        (
            "D2_elastic_k2",
            CKPT_ROOT / "routed_loop_v2_single512_lr6e3/best.pt",
            lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            False,
            2,
        ),
        (
            "D2_elastic_k1",
            CKPT_ROOT / "routed_loop_v2_single512_lr6e3/best.pt",
            lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            False,
            1,
        ),
        (
            "count_10L_layer0",
            CKPT_ROOT / "count_10L_layer0_lr6e3/best.pt",
            lambda: CountLlamaForCausalLM(LAB_MODEL_CFG, injection="layer0"),
            True,
            None,
        ),
        (
            "count_10L_post_prelude",
            CKPT_ROOT / "count_10L_post_prelude_lr6e3/best.pt",
            lambda: CountLlamaForCausalLM(LAB_MODEL_CFG, injection="post_prelude"),
            True,
            None,
        ),
        (
            "count_D2_k2fixed",
            CKPT_ROOT / f"count_D2_k2fixed_{win_inj}_lr6e3/best.pt",
            lambda: CountRoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                injection=win_inj,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(2,),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                mixed_depth_train=False,
                use_depth_norm=True,
            ),
            True,
            2,
        ),
        (
            "count_D2_elastic_k2",
            CKPT_ROOT / f"count_D2_elastic_{win_inj}_lr6e3/best.pt",
            lambda: CountRoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                injection=win_inj,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(1, 2, 3, 4),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                mixed_depth_train=False,
                use_depth_norm=True,
            ),
            True,
            2,
        ),
        (
            "count_D2_elastic_k1",
            CKPT_ROOT / f"count_D2_elastic_{win_inj}_lr6e3/best.pt",
            lambda: CountRoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                injection=win_inj,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(1, 2, 3, 4),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                mixed_depth_train=False,
                use_depth_norm=True,
            ),
            True,
            1,
        ),
    ]

    fresh257_vecs: dict[str, dict[str, np.ndarray]] = {}
    scielo_vecs: dict[str, dict[str, np.ndarray]] = {}
    calame_res: dict[str, dict] = {}
    interp_res: dict[str, dict] = {}
    interp_best_257: dict[str, np.ndarray] = {}
    interp_best_sci: dict[str, dict[str, np.ndarray]] = {}
    verified_norm = False
    frozen_interp_targets = {"dense_10L", "dense_16L", "D2_k2fixed", "D2_elastic_k2"}

    for name, ckpt, builder, is_cnt, k_eval in model_specs:
        if not ckpt.exists():
            print(f"  [SKIP] {name}: ausente ({ckpt})", flush=True)
            continue
        mod = _load_clean(ckpt, builder())

        if not is_cnt:
            v257 = eval_windows_fp32(
                mod, xs_257, ys_257, is_count=False, num_loops=k_eval, device=args.device
            )
            fresh257_vecs[name] = {"base": v257}
            scielo_vecs[name] = eval_scielo_clean_model(
                mod,
                xs_sci,
                ys_sci,
                is_count=False,
                gv_table=gv_table,
                sci_table=sci_clean_tbl,
                cart_tokens=sci_meta["cart_tokens"],
                num_loops=k_eval,
                device=args.device,
            )
            calame_res[name] = {
                "base": eval_calame_exact_fp32(
                    mod, is_count=False, num_loops=k_eval, device=args.device
                )
            }
            if name in frozen_interp_targets:
                p_val_lm, first_probs = extract_lm_target_probs_fp32(
                    mod, xs_val_lam, ys_val_lam, num_loops=k_eval, device=args.device
                )
                if not verified_norm and first_probs is not None:
                    verify_interpolation_normalization(first_probs, gv_val_ftw[0], gv_val_ftw[1])
                    verified_norm = True
                p_257_lm, _ = extract_lm_target_probs_fp32(
                    mod, xs_257, ys_257, num_loops=k_eval, device=args.device
                )
                p_scival_lm, _ = extract_lm_target_probs_fp32(
                    mod, xs_sci_val, ys_sci_val, num_loops=k_eval, device=args.device
                )
                p_scitest_lm, _ = extract_lm_target_probs_fp32(
                    mod, xs_sci, ys_sci, num_loops=k_eval, device=args.device
                )

                sum_257, vecs_257 = select_and_eval_interp(
                    p_val_lm,
                    gv_val_raw,
                    gv_val_s,
                    p_257_lm,
                    gv_257_raw,
                    gv_257_s,
                    v257,
                )
                sum_scigv, vecs_scigv = select_and_eval_interp(
                    p_scival_lm,
                    scigv_val_raw,
                    scigv_val_s,
                    p_scitest_lm,
                    scigv_test_raw,
                    scigv_test_s,
                    scielo_vecs[name]["base"],
                )
                sum_sci, vecs_sci = select_and_eval_interp(
                    p_scival_lm,
                    sci_val_raw,
                    sci_val_s,
                    p_scitest_lm,
                    sci_test_raw,
                    sci_test_s,
                    scielo_vecs[name]["base"],
                )
                sum_bo, vecs_bo = select_and_eval_interp(
                    p_scival_lm,
                    bo_val_raw,
                    bo_val_s,
                    p_scitest_lm,
                    bo_test_raw,
                    bo_test_s,
                    scielo_vecs[name]["base"],
                )
                interp_res[name] = {
                    "fresh_clean_257_gv": sum_257,
                    "scielo_clean_gv": sum_scigv,
                    "scielo_clean_sci": sum_sci,
                    "scielo_clean_order_backoff": sum_bo,
                }
                interp_best_257[name] = vecs_257["best"]
                interp_best_sci[name] = {
                    "gv": vecs_scigv["best"],
                    "sci": vecs_sci["best"],
                    "bo": vecs_bo["best"],
                }
                b257 = sum_257["best_on_val"]
                bsci = sum_sci["best_on_val"]
                bbo = sum_bo["best_on_val"]
                print(
                    f"  [ITRP] {name:24s} | fresh257 best={b257['test_nll']:.5f} "
                    f"({b257['method']} λ={b257['selected_lam']:.2f}) | "
                    f"SciELO sci={bsci['test_nll']:.5f} bo={bbo['test_nll']:.5f} "
                    f"({bbo['method']} λ={bbo['selected_lam']:.2f})",
                    flush=True,
                )
            print(
                f"  [BASE] {name:24s} | fresh257={v257.mean():.5f} | "
                f"CALAME EM={calame_res[name]['base']['em_pct']:.2f}% "
                f"PPL={calame_res[name]['base']['last_word_ppl']:.2f} "
                f"BPB={calame_res[name]['base']['bpb']:.4f} | "
                f"SciELO_clean={scielo_vecs[name]['base'].mean():.5f}",
                flush=True,
            )
        else:
            v_on = eval_windows_fp32(
                mod,
                xs_257,
                ys_257,
                is_count=True,
                primary_table=gv_table,
                mode="on",
                num_loops=k_eval,
                device=args.device,
            )
            v_off = eval_windows_fp32(
                mod,
                xs_257,
                ys_257,
                is_count=True,
                primary_table=gv_table,
                mode="off",
                num_loops=k_eval,
                device=args.device,
            )
            v_shuf = eval_windows_fp32(
                mod,
                xs_257,
                ys_257,
                is_count=True,
                primary_table=gv_table,
                mode="shuffled",
                num_loops=k_eval,
                device=args.device,
            )
            fresh257_vecs[name] = {"on": v_on, "off": v_off, "shuffled": v_shuf}
            scielo_vecs[name] = eval_scielo_clean_model(
                mod,
                xs_sci,
                ys_sci,
                is_count=True,
                gv_table=gv_table,
                sci_table=sci_clean_tbl,
                cart_tokens=sci_meta["cart_tokens"],
                num_loops=k_eval,
                device=args.device,
            )
            calame_res[name] = {
                "on": eval_calame_exact_fp32(
                    mod,
                    is_count=True,
                    table=gv_table,
                    mode="on",
                    num_loops=k_eval,
                    device=args.device,
                ),
                "off": eval_calame_exact_fp32(
                    mod,
                    is_count=True,
                    table=gv_table,
                    mode="off",
                    num_loops=k_eval,
                    device=args.device,
                ),
            }
            sc = scielo_vecs[name]
            print(
                f"  [CNT ] {name:24s} | fresh257 on={v_on.mean():.5f} off={v_off.mean():.5f} "
                f"shuf={v_shuf.mean():.5f} | "
                f"CALAME on EM={calame_res[name]['on']['em_pct']:.2f}% "
                f"PPL={calame_res[name]['on']['last_word_ppl']:.2f} "
                f"(off EM={calame_res[name]['off']['em_pct']:.2f}%) | "
                f"SciELO gv={sc['gigaverbo'].mean():.5f} sci={sc['scielo'].mean():.5f} "
                f"bo={sc['scielo_order_backoff'].mean():.5f}",
                flush=True,
            )
        del mod

    # Contrastes pareados rigorosos (fresh_clean_257 e SciELO limpo por artigo!)
    paired_257: dict[str, list[float]] = {}
    paired_sci: dict[str, list[float]] = {}

    def _get257(k: str) -> np.ndarray | None:
        if k not in fresh257_vecs:
            return None
        return fresh257_vecs[k].get("on", fresh257_vecs[k].get("base"))

    for a, b in [
        ("count_10L_layer0", "dense_10L"),
        ("count_10L_post_prelude", "dense_10L"),
        ("count_10L_post_prelude", "count_10L_layer0"),
        ("count_10L_post_prelude", "dense_16L"),
        ("count_D2_k2fixed", "D2_k2fixed"),
        ("count_D2_k2fixed", "dense_16L"),
        ("count_D2_k2fixed", "count_10L_post_prelude"),
        ("count_D2_k2fixed", "count_D2_elastic_k2"),
        ("count_D2_elastic_k2", "D2_elastic_k2"),
        ("count_D2_elastic_k2", "dense_16L"),
        ("count_D2_elastic_k1", "D2_elastic_k1"),
        ("count_D2_elastic_k1", "dense_10L"),
    ]:
        va, vb = _get257(a), _get257(b)
        if va is not None and vb is not None:
            paired_257[f"{a} - {b}"] = _paired_ci(va, vb)

    # Contrastes diretos COUNT treinado vs. melhor interpolação normalizada congelada (in-domain)
    for cnt_name, base_name in [
        ("count_10L_post_prelude", "dense_10L"),
        ("count_D2_k2fixed", "D2_k2fixed"),
        ("count_D2_k2fixed", "dense_16L"),
        ("count_D2_elastic_k2", "D2_elastic_k2"),
        ("count_D2_elastic_k2", "dense_16L"),
    ]:
        va = _get257(cnt_name)
        vb = interp_best_257.get(base_name)
        if va is not None and vb is not None:
            paired_257[f"{cnt_name} - {base_name}_frozen_interp"] = _paired_ci(va, vb)

    for k in (
        "count_10L_layer0",
        "count_10L_post_prelude",
        "count_D2_k2fixed",
        "count_D2_elastic_k2",
    ):
        if k in scielo_vecs:
            sv = scielo_vecs[k]
            paired_sci[f"{k}: scielo - gigaverbo"] = _paired_ci(sv["scielo"], sv["gigaverbo"])
            paired_sci[f"{k}: backoff - gigaverbo"] = _paired_ci(
                sv["scielo_order_backoff"], sv["gigaverbo"]
            )
            paired_sci[f"{k}: backoff - scielo"] = _paired_ci(
                sv["scielo_order_backoff"], sv["scielo"]
            )
            paired_sci[f"{k}: scaled - scielo"] = _paired_ci(
                sv["scielo_scaled_cnt"], sv["scielo"]
            )
            paired_sci[f"{k}: scielo - dense_16L"] = _paired_ci(
                sv["scielo"], scielo_vecs["dense_16L"]["base"]
            )
            paired_sci[f"{k}: backoff - dense_16L"] = _paired_ci(
                sv["scielo_order_backoff"], scielo_vecs["dense_16L"]["base"]
            )

    if "count_D2_k2fixed" in scielo_vecs and "count_D2_elastic_k2" in scielo_vecs:
        paired_sci["count_D2_k2fixed - count_D2_elastic_k2 (backoff)"] = _paired_ci(
            scielo_vecs["count_D2_k2fixed"]["scielo_order_backoff"],
            scielo_vecs["count_D2_elastic_k2"]["scielo_order_backoff"],
        )

    # Contrastes diretos no SciELO: COUNT treinado (backoff) vs. congelado + interpolação (backoff)
    for cnt_name, base_name in [
        ("count_10L_post_prelude", "dense_10L"),
        ("count_D2_k2fixed", "D2_k2fixed"),
        ("count_D2_k2fixed", "dense_16L"),
        ("count_D2_elastic_k2", "D2_elastic_k2"),
        ("count_D2_elastic_k2", "dense_16L"),
    ]:
        if cnt_name in scielo_vecs and base_name in interp_best_sci:
            paired_sci[f"{cnt_name}(bo) - {base_name}_frozen_interp(bo)"] = _paired_ci(
                scielo_vecs[cnt_name]["scielo_order_backoff"],
                interp_best_sci[base_name]["bo"],
            )

    # Salva todos os vetores NLL por janela/artigo em NPZ para auditoria independente de qualquer IC
    nll_npz_path = ROOT / "experiments/count_memory/clean_audit_nll_vectors.npz"
    npz_payload: dict[str, np.ndarray] = {}
    for k, d in fresh257_vecs.items():
        for mk, mv in d.items():
            npz_payload[f"fresh257__{k}__{mk}"] = mv
    for k, d in scielo_vecs.items():
        for mk, mv in d.items():
            npz_payload[f"scielo200__{k}__{mk}"] = mv
    for k, mv in interp_best_257.items():
        npz_payload[f"fresh257__{k}__frozen_interp_best"] = mv
    for k, d in interp_best_sci.items():
        for mk, mv in d.items():
            npz_payload[f"scielo200__{k}__frozen_interp_{mk}"] = mv
    np.savez_compressed(nll_npz_path, **npz_payload)

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "fresh_clean_n_windows": len(clean_idx),
        "nll_vectors_npz": str(nll_npz_path.relative_to(ROOT)),
        "interp_mass_diagnostics": interp_mass_diag,
        "fresh_clean_257_means": {
            k: {mk: round(float(mv.mean()), 6) for mk, mv in v.items()}
            for k, v in fresh257_vecs.items()
        },
        "fresh_clean_257_paired_ci": paired_257,
        "frozen_normalized_interpolation": interp_res,
        "calame_exact_2076": calame_res,
        "scielo_clean_meta": sci_meta,
        "scielo_clean_means": {
            k: {mk: round(float(mv.mean()), 6) for mk, mv in v.items()}
            for k, v in scielo_vecs.items()
        },
        "scielo_clean_paired_ci": paired_sci,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== AUDITORIA LIMPA CONCLUÍDA em {out['elapsed_s']}s! Salvo em: {OUT_JSON} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
