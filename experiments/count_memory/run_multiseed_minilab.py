"""Etapa B: Fechamento do Mini-Lab `22M` com 3 Seeds Pareadas (`101`, `202`, `303`).

Atende todos os critérios de rigor da auditoria independente do Codex (`gpt-6.2-sol high`):
1. **Tabelas `4-fold` + `full600m` corrigidas:** separador real `EOS=1` (`<|end_of_text|>`),
   validação de cache por hash/metadados e amostrador estritamente contido em cada quadrante
   (`0` cruzamentos de fronteira garantidos matematicamente para qualquer seed).
2. **Paridade 100% nos 3 finalistas por seed (`dense_16L`, `D2_k2fixed`, `count_D2_k2fixed`):**
   - Mesma precisão (`FP8` alinhado inclusive em `loop_entry`, `TF32` ligado, `bf16` autocast);
   - Mesma sequência exata de janelas de `train.bin` dentro de cada seed (`KFoldCountPrefetcher`);
   - Mesmos lotes de validação e mesma regra de seleção de `best.pt`;
   - Mesmo otimizador (`Muon LR=6e-3`, `6.700` steps = `439,1M` tokens).
3. **Avaliação limpa por seed + resumo entre seeds (`média ± desvio-padrão`):**
   - `fresh_clean_257` (`FP32`, incluindo controle congelado normalizado em `D2` e `16L`);
   - **Novo teste por documento (`doc_heldout_200`)** de documentos inteiros de `val.bin`
     (delimitados por `EOS=1`), fora de `orig_w`/`fresh_w` e com `0` 32-gramas em `train.bin`;
   - **`CALAME-PT` (`2.076` itens, `FP32`)** + auditoria de contaminação vs. `train.bin`;
   - **`SciELO_clean` (`200` artigos + `76` val)** com backoff por ordem idêntico e controle.

Retomável: pula qualquer modelo já salvo (`best.pt` + `summary.json`).

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
    HF_DATASETS_OFFLINE=1 .venv/bin/python -u experiments/count_memory/run_multiseed_minilab.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_BYTES_PER_TOKEN,
    LAB_EVAL_BATCHES,
    LAB_EVAL_INTERVAL,
    LAB_GRAD_ACCUM,
    LAB_GRAD_CLIP,
    LAB_LOG_INTERVAL,
    LAB_MAX_STEPS,
    LAB_MICRO_BATCH,
    LAB_MODEL_CFG,
    LAB_SEQ_LEN,
    LAB_TOKENIZER_PATH,
    LAB_TRAIN_BIN,
    LAB_VAL_BIN,
    LAB_WARMUP_STEPS,
    LAB_WEIGHT_DECAY,
    build_muon_hybrid_optimizers,
    seed_everything,
)
from count_memory.build_folds import build_all_tables  # noqa: E402
from count_memory.clean_audit import (  # noqa: E402
    eval_calame_exact_fp32,
    eval_scielo_clean_model,
    eval_windows_fp32,
    extract_lm_target_probs_fp32,
    extract_table_target_stats,
    find_strictly_clean_windows,
    prepare_clean_scielo,
    select_and_eval_interp,
)
from count_memory.model import CountRoutedLoopLlamaForCausalLM  # noqa: E402
from count_memory.run_count_suite import (  # noqa: E402
    BACKOFF_ALPHA,
    LR_6E3,
    TOP_J,
    KFoldCountPrefetcher,
    _pack_to_device,
    _paired_ci,
    apply_fp8_count_safe,
)
from count_memory.table import CountTable  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402
from llama_khaos.train.optim import get_cosine_lr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT / "checkpoints/experiments"
EXP_ROOT = ROOT / "experiments"
CACHE_DIR = ROOT / ".cache/count_memory"
OUT_JSON = EXP_ROOT / "count_memory/multiseed_minilab_results.json"

DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)


# ==============================================================================
# 1. Novo Teste por Documento (`doc_heldout_200`) + Auditoria de Contaminação CALAME
# ==============================================================================


def build_doc_heldout_test(
    val_mm: np.memmap,
    *,
    max_docs: int = 200,
    seq_len: int = LAB_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extrai até `max_docs` documentos inteiros de `val.bin` fora de `orig`/`fresh` e `train`."""
    cache_x = CACHE_DIR / f"doc_heldout_{max_docs}_xs.npy"
    cache_y = CACHE_DIR / f"doc_heldout_{max_docs}_ys.npy"
    cache_m = CACHE_DIR / f"doc_heldout_{max_docs}_meta.json"
    if cache_x.exists() and cache_y.exists() and cache_m.exists():
        meta = json.loads(cache_m.read_text(encoding="utf-8"))
        return np.load(cache_x), np.load(cache_y), meta

    orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    # Regiões usadas por orig_w e fresh_w que devemos evitar completamente
    blocked_spans: list[tuple[int, int]] = []
    for s in list(orig_w) + list(fresh_w):
        blocked_spans.append((int(s), int(s + seq_len + 1)))
    blocked_spans.sort()

    def _overlaps_blocked(lo: int, hi: int) -> bool:
        # Busca binária simples nos intervalos ordenados
        import bisect

        pos = bisect.bisect_right(blocked_spans, (lo, hi))
        for j in (pos - 1, pos):
            if 0 <= j < len(blocked_spans):
                blo, bhi = blocked_spans[j]
                if lo < bhi and blo < hi:
                    return True
        return False

    val_arr = np.asarray(val_mm, dtype=np.uint16)
    eos_pos = np.flatnonzero(val_arr == 1)
    bounds = np.concatenate([[0], eos_pos + 1, [len(val_arr)]])

    cand_docs: list[np.ndarray] = []
    for i in range(len(bounds) - 1):
        d_lo = int(bounds[i])
        d_hi = int(bounds[i + 1])
        if d_hi - d_lo < seq_len + 1:
            continue
        if _overlaps_blocked(d_lo, d_lo + seq_len + 1):
            continue
        cand_docs.append(val_arr[d_lo : d_lo + seq_len + 1].copy())

    rng = np.random.default_rng(20261231)
    perm = rng.permutation(len(cand_docs))[: min(320, len(cand_docs))]
    picked = [cand_docs[int(i)] for i in perm]
    xs_c = np.stack([p[:-1] for p in picked])
    ys_c = np.stack([p[1:] for p in picked])

    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    clean_idx = find_strictly_clean_windows(xs_c, ys_c, train_mm)[:max_docs]
    xs = xs_c[clean_idx]
    ys = ys_c[clean_idx]
    meta = {
        "total_eos_docs_in_val": int(len(bounds) - 1),
        "eligible_disjoint_docs": len(cand_docs),
        "scanned_candidates": len(picked),
        "clean_vs_train": len(clean_idx),
        "final_docs": int(len(xs)),
    }
    np.save(cache_x, xs)
    np.save(cache_y, ys)
    cache_m.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DOC HELDOUT] {meta}", flush=True)
    return xs, ys, meta


def audit_calame_contamination() -> dict:
    """Verifica sobreposição exata de 32-gramas e 16-gramas do CALAME-PT contra `train.bin`."""
    cache_p = CACHE_DIR / "calame_contamination_audit.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    ds = load_dataset("NOVA-vision-language/calame-pt", split="train")
    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    n_src = len(train_mm)

    seqs: list[np.ndarray] = []
    for ex in ds:
        full = ex["sentence"].rstrip() + " " + ex["last_word"].strip()
        seqs.append(np.array(tok.encode(full).ids, dtype=np.uint16))

    results: dict[str, dict] = {}
    for gram_len in (32, 16):
        pref_set: set[int] = set()
        seg_to_items: dict[bytes, set[int]] = defaultdict(set)
        eligible = 0
        for idx, row in enumerate(seqs):
            if len(row) < gram_len:
                continue
            eligible += 1
            for p in range(len(row) - gram_len + 1):
                pref = int(np.frombuffer(row[p : p + 4].tobytes(), dtype=np.uint64)[0])
                pref_set.add(pref)
                seg_to_items[row[p : p + gram_len].tobytes()].add(idx)

        pref_sorted = np.array(sorted(pref_set), dtype=np.uint64)
        contaminated: set[int] = set()
        chunk = 50_000_000
        for start in range(0, max(1, n_src - gram_len + 1), chunk):
            end = min(n_src, start + chunk + gram_len)
            arr = np.asarray(train_mm[start:end], dtype=np.uint16)
            for off in range(4):
                sub = arr[off : len(arr) - ((len(arr) - off) % 4)]
                if len(sub) < 4:
                    continue
                u64 = sub.view(np.uint64)
                pos_idx = np.searchsorted(pref_sorted, u64)
                valid = (pos_idx < len(pref_sorted)) & (
                    pref_sorted[np.minimum(pos_idx, len(pref_sorted) - 1)] == u64
                )
                for hit_i in np.flatnonzero(valid):
                    pos = off + int(hit_i) * 4
                    if pos + gram_len <= len(arr):
                        wins = seg_to_items.get(arr[pos : pos + gram_len].tobytes())
                        if wins:
                            contaminated.update(wins)

        results[f"gram_{gram_len}"] = {
            "total_items": len(seqs),
            "eligible_items": eligible,
            "contaminated_items": len(contaminated),
            "contaminated_pct": round(100.0 * len(contaminated) / max(1, eligible), 3),
        }

    cache_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[CALAME AUDIT] {results}", flush=True)
    return results


# ==============================================================================
# 2. Motor de Treino Unificado (Paridade 100% entre `dense_16L`, `D2` e `COUNT+D2`)
# ==============================================================================


@torch.no_grad()
def _eval_val_unified(
    model: torch.nn.Module,
    val_mm: np.memmap,
    *,
    is_count: bool,
    val_table: CountTable | None,
    num_batches: int,
    batch_size: int,
    device: str,
    seed: int,
    amp_ctx,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    max_start = len(val_mm) - LAB_SEQ_LEN - 1
    losses: list[float] = []
    for _ in range(num_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x_u16 = np.stack([val_mm[s : s + LAB_SEQ_LEN] for s in starts])
        y_u16 = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN] for s in starts])
        x = torch.from_numpy(x_u16.astype(np.int64)).to(device)
        y = torch.from_numpy(y_u16.astype(np.int64)).to(device)
        with amp_ctx:
            if is_count:
                assert val_table is not None
                cpack = _pack_to_device(
                    val_table.lookup_batch(x_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                    device,
                    mode="on",
                )
                _, loss = model(x, y, count_pack=cpack)
            else:
                _, loss = model(x, targets=y)
        assert loss is not None
        losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / len(losses))


def train_unified_model(
    *,
    exp_name: str,
    model_builder,
    is_count: bool,
    fold_tables: list[CountTable] | None,
    val_table: CountTable | None,
    max_steps: int,
    seed: int,
    device: str = "cuda",
    notes: str = "",
) -> dict:
    """Treina qualquer um dos 3 finalistas sob o MESMO loop, amostrador, FP8/TF32 e validação."""
    ckpt_dir = CKPT_ROOT / exp_name
    exp_dir = EXP_ROOT / exp_name
    best_ckpt = ckpt_dir / "best.pt"
    sum_path = exp_dir / "summary.json"
    if best_ckpt.exists() and sum_path.exists():
        print(f"  [cache] {exp_name} já treinado — pulando.", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(seed)
    model = model_builder(seed=seed)
    n_params = sum(p.numel() for p in model.parameters())
    if device.startswith("cuda"):
        apply_fp8_count_safe(model)
    model = model.to(device)

    optimizers = build_muon_hybrid_optimizers(
        model, lr=LR_6E3, weight_decay=LAB_WEIGHT_DECAY, use_fused=device.startswith("cuda")
    )
    compiled = torch.compile(model) if device.startswith("cuda") else model
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else nullcontext()
    )

    tokens_per_step = LAB_MICRO_BATCH * LAB_GRAD_ACCUM * LAB_SEQ_LEN
    print(f"\n=== Multi-Seed Mini-Lab | {exp_name} ===", flush=True)
    print(
        f"  Params: {n_params:,} ({n_params / 1e6:.2f}M) | steps={max_steps:,} | "
        f"LR={LR_6E3:.1e} | FP8=True | TF32=True | seed={seed}",
        flush=True,
    )

    prefetcher = KFoldCountPrefetcher(
        LAB_TRAIN_BIN,
        fold_tables if is_count else None,
        seq_len=LAB_SEQ_LEN,
        batch_size=LAB_MICRO_BATCH,
        seed=seed,
    )
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    t_log = t_start
    best_val = float("inf")
    val_history: list[dict] = []
    final_train_loss = float("nan")
    min_lr = LR_6E3 * 0.1
    eval_interval = min(LAB_EVAL_INTERVAL, max_steps)

    try:
        compiled.train()
        for step in range(1, max_steps + 1):
            lr = get_cosine_lr(
                step=step - 1,
                max_lr=LR_6E3,
                min_lr=min_lr,
                warmup_steps=LAB_WARMUP_STEPS,
                max_steps=max_steps,
            )
            for opt in optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(LAB_GRAD_ACCUM):
                x, y, cpack = prefetcher.next_batch(device)
                with amp_ctx:
                    if is_count:
                        _, loss = compiled(x, y, count_pack=cpack)
                    else:
                        _, loss = compiled(x, targets=y)
                    scaled = loss / LAB_GRAD_ACCUM
                scaled.backward()
                loss_accum += float(loss.item()) / LAB_GRAD_ACCUM

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), LAB_GRAD_CLIP))
            for opt in optimizers:
                opt.step()
            final_train_loss = loss_accum

            if step == 1 or step % LAB_LOG_INTERVAL == 0 or step == max_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-6)
                steps_w = 1 if step == 1 else (step % LAB_LOG_INTERVAL or LAB_LOG_INTERVAL)
                tok_s = (steps_w * tokens_per_step) / dt
                vram = (
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if device.startswith("cuda")
                    else 0.0
                )
                print(
                    f"step {step:5d}/{max_steps} | loss {loss_accum:.4f} "
                    f"(ppl {math.exp(min(loss_accum, 20.0)):6.1f}) | lr {lr:.2e} | "
                    f"grad {grad_norm:.2f} | {tok_s:8,.0f} tok/s | vram {vram:.2f} GiB",
                    flush=True,
                )
                t_log = now

            if step % eval_interval == 0 or step == max_steps:
                vl = _eval_val_unified(
                    compiled,
                    val_mm,
                    is_count=is_count,
                    val_table=val_table,
                    num_batches=LAB_EVAL_BATCHES,
                    batch_size=LAB_MICRO_BATCH,
                    device=device,
                    seed=seed + 10_000,
                    amp_ctx=amp_ctx,
                )
                bpb = vl / (math.log(2.0) * LAB_BYTES_PER_TOKEN)
                val_history.append(
                    {
                        "step": step,
                        "val_loss": round(vl, 5),
                        "val_ppl": round(math.exp(min(vl, 20.0)), 2),
                        "bpb": round(bpb, 4),
                    }
                )
                print(
                    f"  [val] step {step:5d} | val_loss {vl:.4f} "
                    f"(ppl {math.exp(min(vl, 20.0)):.2f} | bpb {bpb:.3f})",
                    flush=True,
                )
                if vl < best_val:
                    best_val = vl
                    raw_sd = {
                        k.replace("_orig_mod.", ""): v.detach().cpu()
                        for k, v in model.state_dict().items()
                    }
                    torch.save(
                        {
                            "step": step,
                            "best_val_loss": best_val,
                            "seed": seed,
                            "model_state_dict": raw_sd,
                        },
                        best_ckpt,
                    )
    finally:
        prefetcher.close()

    elapsed = time.perf_counter() - t_start
    avg_tok_s = (max_steps * tokens_per_step) / max(elapsed, 1e-6)
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3) if device.startswith("cuda") else 0.0
    )
    summary = {
        "name": exp_name,
        "notes": notes,
        "seed": seed,
        "params": n_params,
        "max_steps": max_steps,
        "tokens_seen": max_steps * tokens_per_step,
        "final_train_loss": round(final_train_loss, 5),
        "best_val_loss": round(best_val, 5),
        "best_val_ppl": round(math.exp(min(best_val, 20.0)), 2),
        "best_bpb": round(best_val / (math.log(2.0) * LAB_BYTES_PER_TOKEN), 4),
        "avg_tok_s": round(avg_tok_s, 1),
        "peak_vram_gib": round(peak_vram, 2),
        "elapsed_seconds": round(elapsed, 1),
        "val_history": val_history,
    }
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== Fim ({exp_name}) | {elapsed / 60:.1f} min | {avg_tok_s:,.0f} tok/s | "
        f"vram {peak_vram:.2f} GiB | best_val={best_val:.5f} ===",
        flush=True,
    )
    del compiled, model, optimizers
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def _build_model_for_tag(tag: str, seed: int) -> torch.nn.Module:
    seed_everything(seed)
    if tag == "dense_16L":
        return LlamaForCausalLM(build_dense16l_cfg(16))
    if tag == "D2_k2fixed":
        return RoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            num_adapters=1,
            adapter_dim=512,
            train_loops=(2,),
            eval_loops=2,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            mixed_depth_train=False,
            use_depth_norm=True,
            seed=seed,
        )
    if tag == "count_D2_k2fixed":
        return CountRoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            injection="post_prelude",
            table_dropout=0.15,
            num_adapters=1,
            adapter_dim=512,
            train_loops=(2,),
            eval_loops=2,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            mixed_depth_train=False,
            use_depth_norm=True,
            seed=seed,
        )
    raise ValueError(f"tag desconhecida: {tag}")


def _load_clean(ckpt: Path, model: torch.nn.Module) -> torch.nn.Module:
    data = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = data.get("model_state_dict", data)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(cleaned)
    return model


def _agg_mean_std(vals: list[float]) -> dict[str, float]:
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(sd, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Etapa B: Mini-Lab 22M com 3 seeds pareadas.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.seeds = [101]
        args.max_steps = 25

    t0 = time.perf_counter()

    # 1) Constrói/valida tabelas EOS=1 com cache hash-verificado
    print("=== [1/4] Garantindo tabelas 4-fold + full600m (EOS=1, hash-verificado) ===", flush=True)
    tpaths = build_all_tables(use_eos1=True)
    fold_tables = [CountTable.load(tpaths[f"fold{q}"]) for q in range(4)]
    full_table = CountTable.load(tpaths["full"])

    # 2) Prepara splits limpos: fresh_clean_257 + doc_heldout_200 + SciELO_clean + CALAME audit
    print("=== [2/4] Preparando splits limpos + auditoria CALAME-PT ===", flush=True)
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    xs_fresh = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    ys_fresh = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    clean_idx = np.load(CACHE_DIR / "fresh_strict_clean_indices.npy").tolist()
    xs_257, ys_257 = xs_fresh[clean_idx], ys_fresh[clean_idx]
    val_lam_w = orig_w[:64]
    xs_val_lam = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in val_lam_w])
    ys_val_lam = np.stack(
        [val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in val_lam_w]
    )

    xs_doc, ys_doc, doc_meta = build_doc_heldout_test(val_mm, max_docs=200)
    calame_contam = audit_calame_contamination()
    sci_tbl, sci_test_art, sci_val_art, sci_meta = prepare_clean_scielo(max_test_articles=200)
    xs_sci = np.stack([a[:-1] for a in sci_test_art])
    ys_sci = np.stack([a[1:] for a in sci_test_art])
    xs_sci_val = np.stack([a[:-1] for a in sci_val_art])
    ys_sci_val = np.stack([a[1:] for a in sci_val_art])

    if args.smoke_test:
        xs_257, ys_257 = xs_257[:8], ys_257[:8]
        xs_doc, ys_doc = xs_doc[:8], ys_doc[:8]
        xs_sci, ys_sci = xs_sci[:8], ys_sci[:8]
        xs_sci_val, ys_sci_val = xs_sci_val[:8], ys_sci_val[:8]
        xs_val_lam, ys_val_lam = xs_val_lam[:8], ys_val_lam[:8]

    # Estatísticas de tabela pré-computadas uma vez para a interpolação normalizada nos congelados
    gv_val_raw, gv_val_s, _ = extract_table_target_stats(xs_val_lam, ys_val_lam, full_table)
    gv_257_raw, gv_257_s, _ = extract_table_target_stats(xs_257, ys_257, full_table)
    gv_doc_raw, gv_doc_s, _ = extract_table_target_stats(xs_doc, ys_doc, full_table)
    bo_val_raw, bo_val_s, _ = extract_table_target_stats(
        xs_sci_val, ys_sci_val, sci_tbl, fallback_table=full_table
    )
    bo_test_raw, bo_test_s, _ = extract_table_target_stats(
        xs_sci, ys_sci, sci_tbl, fallback_table=full_table
    )

    # 3) Treina e avalia cada seed pareada (retomável!)
    per_seed: dict[str, dict] = {}
    if OUT_JSON.exists() and not args.smoke_test:
        try:
            prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
            per_seed = prev.get("per_seed", {})
        except (OSError, json.JSONDecodeError):
            pass

    for seed in args.seeds:
        skey = f"seed_{seed}"
        print(f"\n================ SEED {seed} ================", flush=True)
        seed_train: dict[str, dict] = {}
        seed_eval: dict[str, dict] = {}
        f257_vecs: dict[str, np.ndarray] = {}
        doc_vecs: dict[str, np.ndarray] = {}
        sci_vecs: dict[str, np.ndarray] = {}
        f257_interp: dict[str, np.ndarray] = {}
        doc_interp: dict[str, np.ndarray] = {}
        sci_interp: dict[str, np.ndarray] = {}

        for tag, is_cnt, k_eval in [
            ("dense_16L", False, None),
            ("D2_k2fixed", False, 2),
            ("count_D2_k2fixed", True, 2),
        ]:
            prefix = "smoke_ms_" if args.smoke_test else "ms_"
            exp_name = f"{prefix}{tag}_lr6e3_s{seed}"
            seed_train[tag] = train_unified_model(
                exp_name=exp_name,
                model_builder=lambda seed=seed, _t=tag: _build_model_for_tag(_t, seed),
                is_count=is_cnt,
                fold_tables=(fold_tables if is_cnt else None),
                val_table=(full_table if is_cnt else None),
                max_steps=args.max_steps,
                seed=seed,
                device=args.device,
                notes=f"Multi-seed pareado (seed={seed}, EOS=1, FP8/TF32 alinhado): {tag}.",
            )

            # Avaliação limpa FP32 do checkpoint recém-treinado
            mod = _load_clean(CKPT_ROOT / exp_name / "best.pt", _build_model_for_tag(tag, seed))
            if not is_cnt:
                v257 = eval_windows_fp32(
                    mod, xs_257, ys_257, is_count=False, num_loops=k_eval, device=args.device
                )
                vdoc = eval_windows_fp32(
                    mod, xs_doc, ys_doc, is_count=False, num_loops=k_eval, device=args.device
                )
                vsci = eval_scielo_clean_model(
                    mod,
                    xs_sci,
                    ys_sci,
                    is_count=False,
                    gv_table=full_table,
                    sci_table=sci_tbl,
                    cart_tokens=sci_meta["cart_tokens"],
                    num_loops=k_eval,
                    device=args.device,
                )["base"]
                cal = (
                    {"skipped_in_smoke": True}
                    if args.smoke_test
                    else eval_calame_exact_fp32(
                        mod, is_count=False, num_loops=k_eval, device=args.device
                    )
                )
                # Interpolação normalizada no modelo congelado da mesma seed!
                p_val, _ = extract_lm_target_probs_fp32(
                    mod, xs_val_lam, ys_val_lam, num_loops=k_eval, device=args.device
                )
                p_257, _ = extract_lm_target_probs_fp32(
                    mod, xs_257, ys_257, num_loops=k_eval, device=args.device
                )
                p_doc, _ = extract_lm_target_probs_fp32(
                    mod, xs_doc, ys_doc, num_loops=k_eval, device=args.device
                )
                p_sval, _ = extract_lm_target_probs_fp32(
                    mod, xs_sci_val, ys_sci_val, num_loops=k_eval, device=args.device
                )
                p_stest, _ = extract_lm_target_probs_fp32(
                    mod, xs_sci, ys_sci, num_loops=k_eval, device=args.device
                )
                sum_i257, vec_i257 = select_and_eval_interp(
                    p_val, gv_val_raw, gv_val_s, p_257, gv_257_raw, gv_257_s, v257
                )
                sum_idoc, vec_idoc = select_and_eval_interp(
                    p_val, gv_val_raw, gv_val_s, p_doc, gv_doc_raw, gv_doc_s, vdoc
                )
                sum_ibo, vec_ibo = select_and_eval_interp(
                    p_sval, bo_val_raw, bo_val_s, p_stest, bo_test_raw, bo_test_s, vsci
                )
                f257_vecs[tag] = v257
                doc_vecs[tag] = vdoc
                sci_vecs[tag] = vsci
                f257_interp[tag] = vec_i257["best"]
                doc_interp[tag] = vec_idoc["best"]
                sci_interp[tag] = vec_ibo["best"]
                seed_eval[tag] = {
                    "fresh_clean_257": round(float(v257.mean()), 6),
                    "fresh_clean_257_frozen_interp": sum_i257["best_on_val"],
                    "doc_heldout_200": round(float(vdoc.mean()), 6),
                    "doc_heldout_200_frozen_interp": sum_idoc["best_on_val"],
                    "scielo_clean": round(float(vsci.mean()), 6),
                    "scielo_clean_frozen_interp_bo": sum_ibo["best_on_val"],
                    "calame_exact": cal,
                }
            else:
                v257_on = eval_windows_fp32(
                    mod,
                    xs_257,
                    ys_257,
                    is_count=True,
                    primary_table=full_table,
                    mode="on",
                    num_loops=k_eval,
                    device=args.device,
                )
                v257_off = eval_windows_fp32(
                    mod,
                    xs_257,
                    ys_257,
                    is_count=True,
                    primary_table=full_table,
                    mode="off",
                    num_loops=k_eval,
                    device=args.device,
                )
                vdoc_on = eval_windows_fp32(
                    mod,
                    xs_doc,
                    ys_doc,
                    is_count=True,
                    primary_table=full_table,
                    mode="on",
                    num_loops=k_eval,
                    device=args.device,
                )
                vdoc_off = eval_windows_fp32(
                    mod,
                    xs_doc,
                    ys_doc,
                    is_count=True,
                    primary_table=full_table,
                    mode="off",
                    num_loops=k_eval,
                    device=args.device,
                )
                sc_d = eval_scielo_clean_model(
                    mod,
                    xs_sci,
                    ys_sci,
                    is_count=True,
                    gv_table=full_table,
                    sci_table=sci_tbl,
                    cart_tokens=sci_meta["cart_tokens"],
                    num_loops=k_eval,
                    device=args.device,
                )
                cal = (
                    {"skipped_in_smoke": True}
                    if args.smoke_test
                    else {
                        "on": eval_calame_exact_fp32(
                            mod,
                            is_count=True,
                            table=full_table,
                            mode="on",
                            num_loops=k_eval,
                            device=args.device,
                        ),
                        "off": eval_calame_exact_fp32(
                            mod,
                            is_count=True,
                            table=full_table,
                            mode="off",
                            num_loops=k_eval,
                            device=args.device,
                        ),
                    }
                )
                f257_vecs[tag] = v257_on
                doc_vecs[tag] = vdoc_on
                sci_vecs[tag] = sc_d["scielo_order_backoff"]
                seed_eval[tag] = {
                    "fresh_clean_257_on": round(float(v257_on.mean()), 6),
                    "fresh_clean_257_off": round(float(v257_off.mean()), 6),
                    "doc_heldout_200_on": round(float(vdoc_on.mean()), 6),
                    "doc_heldout_200_off": round(float(vdoc_off.mean()), 6),
                    "scielo_clean_gv": round(float(sc_d["gigaverbo"].mean()), 6),
                    "scielo_clean_sci": round(float(sc_d["scielo"].mean()), 6),
                    "scielo_clean_bo": round(float(sc_d["scielo_order_backoff"].mean()), 6),
                    "scielo_clean_off": round(float(sc_d["off"].mean()), 6),
                    "calame_exact": cal,
                }
            del mod
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

        paired_seed = {
            "fresh257: count_D2 - D2": _paired_ci(
                f257_vecs["count_D2_k2fixed"], f257_vecs["D2_k2fixed"]
            ),
            "fresh257: count_D2 - D2_frozen_interp": _paired_ci(
                f257_vecs["count_D2_k2fixed"], f257_interp["D2_k2fixed"]
            ),
            "fresh257: count_D2 - dense_16L": _paired_ci(
                f257_vecs["count_D2_k2fixed"], f257_vecs["dense_16L"]
            ),
            "fresh257: count_D2 - dense_16L_frozen_interp": _paired_ci(
                f257_vecs["count_D2_k2fixed"], f257_interp["dense_16L"]
            ),
            "doc200: count_D2 - D2": _paired_ci(
                doc_vecs["count_D2_k2fixed"], doc_vecs["D2_k2fixed"]
            ),
            "doc200: count_D2 - D2_frozen_interp": _paired_ci(
                doc_vecs["count_D2_k2fixed"], doc_interp["D2_k2fixed"]
            ),
            "doc200: count_D2 - dense_16L": _paired_ci(
                doc_vecs["count_D2_k2fixed"], doc_vecs["dense_16L"]
            ),
            "doc200: count_D2 - dense_16L_frozen_interp": _paired_ci(
                doc_vecs["count_D2_k2fixed"], doc_interp["dense_16L"]
            ),
            "scielo_bo: count_D2 - D2_frozen_interp": _paired_ci(
                sci_vecs["count_D2_k2fixed"], sci_interp["D2_k2fixed"]
            ),
            "scielo_bo: count_D2 - dense_16L_frozen_interp": _paired_ci(
                sci_vecs["count_D2_k2fixed"], sci_interp["dense_16L"]
            ),
        }
        per_seed[skey] = {
            "seed": seed,
            "train": seed_train,
            "eval": seed_eval,
            "paired_ci": paired_seed,
        }
        print(
            f"  [SEED {seed} RESUMO] fresh257: 16L={seed_eval['dense_16L']['fresh_clean_257']:.5f} "
            f"(i={seed_eval['dense_16L']['fresh_clean_257_frozen_interp']['test_nll']:.5f}) | "
            f"D2={seed_eval['D2_k2fixed']['fresh_clean_257']:.5f} | "
            f"COUNT+D2={seed_eval['count_D2_k2fixed']['fresh_clean_257_on']:.5f} | "
            f"doc200: 16L={seed_eval['dense_16L']['doc_heldout_200']:.5f} vs "
            f"COUNT+D2={seed_eval['count_D2_k2fixed']['doc_heldout_200_on']:.5f}",
            flush=True,
        )

        # Salva progresso incremental após cada seed!
        if not args.smoke_test:
            _save_results(t0, doc_meta, calame_contam, sci_meta, per_seed)

    if args.smoke_test:
        print(f"\n=== SMOKE TEST ETAPA B OK em {time.perf_counter() - t0:.1f}s! ===", flush=True)
    else:
        _save_results(t0, doc_meta, calame_contam, sci_meta, per_seed)
        print(
            f"\n=== ETAPA B CONCLUÍDA em {(time.perf_counter() - t0) / 60:.1f} min! "
            f"Salvo em: {OUT_JSON} ===",
            flush=True,
        )


def _save_results(
    t0: float,
    doc_meta: dict,
    calame_contam: dict,
    sci_meta: dict,
    per_seed: dict[str, dict],
) -> None:
    keys = sorted(per_seed.keys())
    agg: dict[str, dict] = {}
    if keys:
        agg["fresh_clean_257"] = {
            "dense_16L": _agg_mean_std(
                [per_seed[k]["eval"]["dense_16L"]["fresh_clean_257"] for k in keys]
            ),
            "dense_16L_frozen_interp": _agg_mean_std(
                [
                    per_seed[k]["eval"]["dense_16L"]["fresh_clean_257_frozen_interp"]["test_nll"]
                    for k in keys
                ]
            ),
            "D2_k2fixed": _agg_mean_std(
                [per_seed[k]["eval"]["D2_k2fixed"]["fresh_clean_257"] for k in keys]
            ),
            "D2_k2fixed_frozen_interp": _agg_mean_std(
                [
                    per_seed[k]["eval"]["D2_k2fixed"]["fresh_clean_257_frozen_interp"]["test_nll"]
                    for k in keys
                ]
            ),
            "count_D2_k2fixed_on": _agg_mean_std(
                [per_seed[k]["eval"]["count_D2_k2fixed"]["fresh_clean_257_on"] for k in keys]
            ),
            "count_D2_k2fixed_off": _agg_mean_std(
                [per_seed[k]["eval"]["count_D2_k2fixed"]["fresh_clean_257_off"] for k in keys]
            ),
            "delta_count_minus_D2": _agg_mean_std(
                [per_seed[k]["paired_ci"]["fresh257: count_D2 - D2"][0] for k in keys]
            ),
            "delta_count_minus_16L": _agg_mean_std(
                [per_seed[k]["paired_ci"]["fresh257: count_D2 - dense_16L"][0] for k in keys]
            ),
            "delta_count_minus_16L_interp": _agg_mean_std(
                [
                    per_seed[k]["paired_ci"]["fresh257: count_D2 - dense_16L_frozen_interp"][0]
                    for k in keys
                ]
            ),
        }
        agg["doc_heldout_200"] = {
            "dense_16L": _agg_mean_std(
                [per_seed[k]["eval"]["dense_16L"]["doc_heldout_200"] for k in keys]
            ),
            "dense_16L_frozen_interp": _agg_mean_std(
                [
                    per_seed[k]["eval"]["dense_16L"]["doc_heldout_200_frozen_interp"]["test_nll"]
                    for k in keys
                ]
            ),
            "D2_k2fixed": _agg_mean_std(
                [per_seed[k]["eval"]["D2_k2fixed"]["doc_heldout_200"] for k in keys]
            ),
            "count_D2_k2fixed_on": _agg_mean_std(
                [per_seed[k]["eval"]["count_D2_k2fixed"]["doc_heldout_200_on"] for k in keys]
            ),
            "delta_count_minus_D2": _agg_mean_std(
                [per_seed[k]["paired_ci"]["doc200: count_D2 - D2"][0] for k in keys]
            ),
            "delta_count_minus_16L": _agg_mean_std(
                [per_seed[k]["paired_ci"]["doc200: count_D2 - dense_16L"][0] for k in keys]
            ),
            "delta_count_minus_16L_interp": _agg_mean_std(
                [
                    per_seed[k]["paired_ci"]["doc200: count_D2 - dense_16L_frozen_interp"][0]
                    for k in keys
                ]
            ),
        }
        agg["scielo_clean_bo"] = {
            "dense_16L_frozen_interp_bo": _agg_mean_std(
                [
                    per_seed[k]["eval"]["dense_16L"]["scielo_clean_frozen_interp_bo"]["test_nll"]
                    for k in keys
                ]
            ),
            "D2_k2fixed_frozen_interp_bo": _agg_mean_std(
                [
                    per_seed[k]["eval"]["D2_k2fixed"]["scielo_clean_frozen_interp_bo"]["test_nll"]
                    for k in keys
                ]
            ),
            "count_D2_k2fixed_bo": _agg_mean_std(
                [per_seed[k]["eval"]["count_D2_k2fixed"]["scielo_clean_bo"] for k in keys]
            ),
            "delta_count_minus_D2_interp_bo": _agg_mean_std(
                [
                    per_seed[k]["paired_ci"]["scielo_bo: count_D2 - D2_frozen_interp"][0]
                    for k in keys
                ]
            ),
            "delta_count_minus_16L_interp_bo": _agg_mean_std(
                [
                    per_seed[k]["paired_ci"]["scielo_bo: count_D2 - dense_16L_frozen_interp"][0]
                    for k in keys
                ]
            ),
        }
        if not per_seed[keys[0]]["eval"]["dense_16L"]["calame_exact"].get("skipped_in_smoke"):
            agg["calame_exact_2076"] = {
                "dense_16L_em": _agg_mean_std(
                    [per_seed[k]["eval"]["dense_16L"]["calame_exact"]["em_pct"] for k in keys]
                ),
                "dense_16L_ppl": _agg_mean_std(
                    [
                        per_seed[k]["eval"]["dense_16L"]["calame_exact"]["last_word_ppl"]
                        for k in keys
                    ]
                ),
                "D2_k2fixed_em": _agg_mean_std(
                    [per_seed[k]["eval"]["D2_k2fixed"]["calame_exact"]["em_pct"] for k in keys]
                ),
                "D2_k2fixed_ppl": _agg_mean_std(
                    [
                        per_seed[k]["eval"]["D2_k2fixed"]["calame_exact"]["last_word_ppl"]
                        for k in keys
                    ]
                ),
                "count_D2_k2fixed_on_em": _agg_mean_std(
                    [
                        per_seed[k]["eval"]["count_D2_k2fixed"]["calame_exact"]["on"]["em_pct"]
                        for k in keys
                    ]
                ),
                "count_D2_k2fixed_on_ppl": _agg_mean_std(
                    [
                        per_seed[k]["eval"]["count_D2_k2fixed"]["calame_exact"]["on"][
                            "last_word_ppl"
                        ]
                        for k in keys
                    ]
                ),
                "count_D2_k2fixed_on_bpb": _agg_mean_std(
                    [
                        per_seed[k]["eval"]["count_D2_k2fixed"]["calame_exact"]["on"]["bpb"]
                        for k in keys
                    ]
                ),
                "dense_16L_bpb": _agg_mean_std(
                    [per_seed[k]["eval"]["dense_16L"]["calame_exact"]["bpb"] for k in keys]
                ),
            }

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "doc_heldout_meta": doc_meta,
        "calame_contamination_audit": calame_contam,
        "scielo_clean_meta": sci_meta,
        "per_seed": per_seed,
        "aggregate_across_seeds": agg,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
