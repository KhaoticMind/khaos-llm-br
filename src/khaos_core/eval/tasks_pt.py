"""Degraus 1 e 2: Benchmarks Públicos em Português (`CALAME-PT`, `BPB-SciELO`, MC PT-BR).

Usa apenas as primitivas padronizadas `score_logprobs()` e `score_texts_nll()` do `ModelBackend`,
funcionando de forma idêntica sobre Hugging Face, checkpoints locais (`Llama`/`D2`/`COUNT`) e
servidores HTTP padrão OpenAI que exponham `echo=true, logprobs=1`.

Métricas reportadas:
- `calame_pt` (`NOVA-vision-language/calame-pt`, 2.076 itens): `em_pct`, `last_word_ppl`, `bpb`;
- `bpb_scielo` (artigos limpos SciELO PT-BR): `bpb` (livre de tokenizador);
- `hellaswag_pt` (`alexandrainst/m_hellaswag`, pt): `acc_norm`, `acc_pmi`;
- `arc_pt` (`alexandrainst/m_arc`, pt, 1.170 itens): `acc_norm`, `acc_pmi`;
- `assin2_rte` (`nilc-nlp/assin2`, test, 2.448 pares): `acc`, `macro_f1`, `acc_pmi`;
- `enem` (`eduagarcia/enem_challenge`, teto PT-BR): `acc_norm`, `acc_pmi`;
- `bluex` (`portuguese-benchmark-datasets/bluex`, teto PT-BR): `acc_norm`, `acc_pmi`.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset

from khaos_core.eval.protocol import LogprobRequest, ModelBackend, TaskResult

ROOT = Path(__file__).resolve().parents[3]
SCIELO_PARQUET = ROOT / "data/curated/scielo/scielo_cc_by.parquet"


def _unsupported(task_id: str, tier: int, reason: str) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        tier=tier,
        status="unsupported",
        details={"reason": reason},
    )


def _score_mc_task(
    backend: ModelBackend,
    *,
    task_id: str,
    tier: int,
    items: list[tuple[str, list[str], int]],
    prior_prefix: str = "Resposta:",
) -> TaskResult:
    """Avalia questões de múltipla escolha reportando `acc_raw`, `acc_norm` e `acc_pmi`."""
    if not backend.supports_logprobs:
        return _unsupported(task_id, tier, "Backend não suporta `score_logprobs`.")
    t0 = time.perf_counter()

    cond_reqs: list[LogprobRequest] = []
    prior_reqs: list[LogprobRequest] = []
    item_slices: list[tuple[int, int, int]] = []  # (start_idx, n_choices, gold_idx)

    for ctx, choices, gold in items:
        st = len(cond_reqs)
        for ch in choices:
            cont = " " + ch.strip()
            cond_reqs.append(LogprobRequest(context=ctx, continuation=cont))
            prior_reqs.append(LogprobRequest(context=prior_prefix, continuation=cont))
        item_slices.append((st, len(choices), gold))

    cond_res = backend.score_logprobs(cond_reqs)
    prior_res = backend.score_logprobs(prior_reqs)

    hits_raw = 0
    hits_norm = 0
    hits_pmi = 0
    for st, n_ch, gold in item_slices:
        c_slice = cond_res[st : st + n_ch]
        p_slice = prior_res[st : st + n_ch]
        scores_raw = [r.sum_logprob for r in c_slice]
        scores_norm = [r.sum_logprob / max(1, r.byte_len) for r in c_slice]
        scores_pmi = [c.sum_logprob - p.sum_logprob for c, p in zip(c_slice, p_slice, strict=True)]
        if scores_raw.index(max(scores_raw)) == gold:
            hits_raw += 1
        if scores_norm.index(max(scores_norm)) == gold:
            hits_norm += 1
        if scores_pmi.index(max(scores_pmi)) == gold:
            hits_pmi += 1

    n = len(items)
    return TaskResult(
        task_id=task_id,
        tier=tier,
        status="ok",
        metrics={
            "n": n,
            "acc_raw_pct": round(100.0 * hits_raw / max(1, n), 2),
            "acc_norm_pct": round(100.0 * hits_norm / max(1, n), 2),
            "acc_pmi_pct": round(100.0 * hits_pmi / max(1, n), 2),
        },
        elapsed_s=round(time.perf_counter() - t0, 1),
    )


def eval_calame_pt(backend: ModelBackend, *, max_items: int | None = None) -> TaskResult:
    """Degrau 1: `CALAME-PT` (previsão da última palavra + BPB livre de tokenizador)."""
    if not backend.supports_logprobs:
        return _unsupported("calame_pt", 1, "Backend não suporta `score_logprobs`.")
    t0 = time.perf_counter()
    ds = load_dataset("NOVA-vision-language/calame-pt", split="train")
    if max_items is not None:
        ds = ds.select(range(min(max_items, len(ds))))

    reqs: list[LogprobRequest] = []
    full_texts: list[str] = []
    for ex in ds:
        ctx = ex["sentence"].rstrip()
        lw = ex["last_word"].strip()
        reqs.append(LogprobRequest(context=ctx, continuation=" " + lw))
        full_texts.append(ctx + " " + lw)

    res = backend.score_logprobs(reqs)
    n = len(res)
    em_hits = sum(1 for r in res if r.exact_match)
    mean_lw_nll = -sum(r.sum_logprob for r in res) / max(1, n)
    sum_nll_all, total_bytes = backend.score_texts_nll(full_texts)
    bpb = sum_nll_all / max(1.0, total_bytes * math.log(2.0))

    return TaskResult(
        task_id="calame_pt",
        tier=1,
        status="ok",
        metrics={
            "n": n,
            "em_hits": em_hits,
            "em_pct": round(100.0 * em_hits / max(1, n), 2),
            "last_word_nll": round(mean_lw_nll, 4),
            "last_word_ppl": round(math.exp(min(mean_lw_nll, 20.0)), 2),
            "bpb": round(bpb, 4),
        },
        elapsed_s=round(time.perf_counter() - t0, 1),
    )


def eval_bpb_scielo(backend: ModelBackend, *, max_items: int = 80) -> TaskResult:
    """Degrau 1: BPB fora de domínio em artigos científicos `SciELO PT-BR` (partição de teste)."""
    if not backend.supports_logprobs:
        return _unsupported("bpb_scielo", 1, "Backend não suporta `score_logprobs`.")
    if not SCIELO_PARQUET.exists():
        return TaskResult(
            task_id="bpb_scielo",
            tier=1,
            status="skipped",
            details={"reason": f"Arquivo ausente: {SCIELO_PARQUET}"},
        )
    t0 = time.perf_counter()
    tbl = pq.read_table(SCIELO_PARQUET)
    col = "text" if "text" in tbl.column_names else tbl.column_names[0]
    texts = [t for t in tbl[col].to_pylist() if t and len(t) >= 600]
    # Usa a cauda final de 20% do corpus (disjunta do cartucho de treino)
    tail = texts[int(0.80 * len(texts)) :]
    step = max(1, len(tail) // max_items)
    sample = [t[:3500] for t in tail[::step][:max_items]]
    sum_nll, total_bytes = backend.score_texts_nll(sample)
    bpb = sum_nll / max(1.0, total_bytes * math.log(2.0))
    return TaskResult(
        task_id="bpb_scielo",
        tier=1,
        status="ok",
        metrics={
            "n_docs": len(sample),
            "total_bytes": total_bytes,
            "bpb": round(bpb, 4),
        },
        elapsed_s=round(time.perf_counter() - t0, 1),
    )


def eval_hellaswag_pt(backend: ModelBackend, *, max_items: int | None = 500) -> TaskResult:
    """Degrau 2: `HellaSwag-PT` (senso comum narrativo, 4 alternativas)."""
    ds = load_dataset("alexandrainst/m_hellaswag", "pt", split="val")
    if max_items is not None:
        ds = ds.select(range(min(max_items, len(ds))))

    items: list[tuple[str, list[str], int]] = []
    for ex in ds:
        ctx = ex["ctx"].strip()
        endings = [e.strip() for e in ex["endings"]]
        gold = int(ex["label"])
        if len(endings) >= 2 and 0 <= gold < len(endings):
            items.append((ctx, endings, gold))
    return _score_mc_task(
        backend, task_id="hellaswag_pt", tier=2, items=items, prior_prefix="Continuação:"
    )


def eval_arc_pt(backend: ModelBackend, *, max_items: int | None = None) -> TaskResult:
    """Degrau 2: `ARC-Challenge-PT` (ciências, múltipla escolha)."""
    ds = load_dataset("alexandrainst/m_arc", "pt", split="test")
    if max_items is not None:
        ds = ds.select(range(min(max_items, len(ds))))

    letters = ["A", "B", "C", "D", "E"]
    items: list[tuple[str, list[str], int]] = []
    for ex in ds:
        opts: list[str] = []
        valid_letters: list[str] = []
        for lt in letters:
            val = ex.get(f"option_{lt.lower()}")
            if val is not None and str(val).strip():
                opts.append(str(val).strip())
                valid_letters.append(lt)
        ans = str(ex["answer"]).strip().upper()
        if ans in valid_letters and len(opts) >= 2:
            ctx = f"Pergunta: {ex['instruction'].strip()}\nResposta:"
            items.append((ctx, opts, valid_letters.index(ans)))
    return _score_mc_task(backend, task_id="arc_pt", tier=2, items=items, prior_prefix="Resposta:")


def eval_assin2_rte(backend: ModelBackend, *, max_items: int | None = None) -> TaskResult:
    """Degrau 2: `ASSIN2-RTE` (inferência textual nativa em PT-BR, binário)."""
    if not backend.supports_logprobs:
        return _unsupported("assin2_rte", 2, "Backend não suporta `score_logprobs`.")
    t0 = time.perf_counter()
    ds = load_dataset("nilc-nlp/assin2", split="test")
    if max_items is not None:
        ds = ds.select(range(min(max_items, len(ds))))

    labels_txt = ("Não", "Sim")
    cond_reqs: list[LogprobRequest] = []
    golds: list[int] = []
    for ex in ds:
        ctx = (
            f"Premissa: {ex['premise'].strip()}\n"
            f"Hipótese: {ex['hypothesis'].strip()}\n"
            "A hipótese decorre da premissa? Resposta:"
        )
        for lbl in labels_txt:
            cond_reqs.append(LogprobRequest(context=ctx, continuation=" " + lbl))
        golds.append(int(ex["entailment_judgment"]))

    prior_reqs = [
        LogprobRequest(context="A hipótese decorre da premissa? Resposta:", continuation=" " + lbl)
        for lbl in labels_txt
    ]
    cond_res = backend.score_logprobs(cond_reqs)
    prior_res = backend.score_logprobs(prior_reqs)
    p0, p1 = prior_res[0].sum_logprob, prior_res[1].sum_logprob

    preds_raw: list[int] = []
    preds_pmi: list[int] = []
    for i in range(len(golds)):
        s0 = cond_res[2 * i].sum_logprob
        s1 = cond_res[2 * i + 1].sum_logprob
        preds_raw.append(1 if s1 > s0 else 0)
        preds_pmi.append(1 if (s1 - p1) > (s0 - p0) else 0)

    def _acc_f1(preds: list[int]) -> tuple[float, float]:
        n = len(golds)
        acc = 100.0 * sum(p == g for p, g in zip(preds, golds, strict=True)) / max(1, n)
        f1s: list[float] = []
        for cls in (0, 1):
            tp = sum(p == cls and g == cls for p, g in zip(preds, golds, strict=True))
            fp = sum(p == cls and g != cls for p, g in zip(preds, golds, strict=True))
            fn = sum(p != cls and g == cls for p, g in zip(preds, golds, strict=True))
            denom = 2 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return round(acc, 2), round(100.0 * sum(f1s) / 2.0, 2)

    acc_raw, f1_raw = _acc_f1(preds_raw)
    acc_pmi, f1_pmi = _acc_f1(preds_pmi)
    return TaskResult(
        task_id="assin2_rte",
        tier=2,
        status="ok",
        metrics={
            "n": len(golds),
            "acc_raw_pct": acc_raw,
            "macro_f1_raw_pct": f1_raw,
            "acc_pmi_pct": acc_pmi,
            "macro_f1_pmi_pct": f1_pmi,
        },
        elapsed_s=round(time.perf_counter() - t0, 1),
    )


def eval_enem(backend: ModelBackend, *, max_items: int | None = 300) -> TaskResult:
    """Degrau 2 (teto): `ENEM Challenge` (5 alternativas, questões válidas não anuladas)."""
    ds = load_dataset("eduagarcia/enem_challenge", split="train")
    items: list[tuple[str, list[str], int]] = []
    letters = ["A", "B", "C", "D", "E"]
    for ex in ds:
        if ex.get("nullified"):
            continue
        choices_dict = ex.get("choices") or {}
        opts = [str(x).strip() for x in choices_dict.get("text", [])]
        ans = str(ex.get("answerKey", "")).strip().upper()
        if len(opts) == 5 and ans in letters:
            ctx = f"Questão ENEM:\n{ex['question'].strip()}\nResposta:"
            items.append((ctx, opts, letters.index(ans)))
            if max_items is not None and len(items) >= max_items:
                break
    return _score_mc_task(backend, task_id="enem", tier=2, items=items, prior_prefix="Resposta:")


def eval_bluex(backend: ModelBackend, *, max_items: int | None = 300) -> TaskResult:
    """Degrau 2 (teto): `BLUEX` (vestibulares USP/Unicamp sem imagem associada)."""
    ds = load_dataset("portuguese-benchmark-datasets/bluex", split="questions")
    items: list[tuple[str, list[str], int]] = []
    letters = ["A", "B", "C", "D", "E"]
    prefix_re = re.compile(r"^[a-eA-E]\)\s*")
    for ex in ds:
        if ex.get("has_associated_images"):
            continue
        alts = [prefix_re.sub("", str(a).strip()) for a in (ex.get("alternatives") or [])]
        ans = str(ex.get("answer", "")).strip().upper()
        if 4 <= len(alts) <= 5 and ans in letters[: len(alts)]:
            ctx = f"Questão:\n{ex['question'].strip()}\nResposta:"
            items.append((ctx, alts, letters.index(ans)))
            if max_items is not None and len(items) >= max_items:
                break
    return _score_mc_task(backend, task_id="bluex", tier=2, items=items, prior_prefix="Resposta:")
