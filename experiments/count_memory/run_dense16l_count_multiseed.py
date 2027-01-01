"""Controle Decisivo Final em `22M`: `dense_16L + COUNT` nas 3 Seeds Pareadas (`101, 202, 303`).

Fecha a última lacuna apontada pela auditoria independente do Codex (`gpt-6.2-sol high`):
1. Treina `ms_count_dense_16L_lr6e3_s{101,202,303}` (`CountLlamaForCausalLM` 16L `post_prelude`,
   `31,77M` params, `1,6×` KV-cache) sob o **mesmo protocolo exato** da Etapa B (`EOS=1`, 4-fold
   sem cruzamento de quadrante, mesma sequência exata de lotes por seed, `FP8` + `TF32` alinhados,
   `6.700` steps = `439,1M` tok, `Muon LR=6e-3`) — note que `dense_16L + COUNT` treina em **menos
   tempo** e **menos VRAM** que `count_D2_k2fixed` (`~59 min / 4,5 GiB` vs. `65,9 min / 5,99 GiB`)!
2. Avalia cada seed em `fresh_clean_257`, `doc_heldout_200`, `CALAME-PT (2.076)` e `SciELO_clean`
   (backoff por ordem idêntico), comparando diretamente contra `ms_dense_16L`, `ms_D2_k2fixed` e
   `ms_count_D2_k2fixed` da mesma seed (com ICs bootstrap pareados por janela/artigo + `IC t`
   exploratório entre as 3 seeds e vetores NLL salvos em `.npz`).
3. Avalia também o controle faltante **`dense_16L + interpolação normalizada` no `CALAME-PT`**
   para as 3 seeds (usando o `(method, selected_lam)` já escolhido em `val_orig_64`, zero peeking!).
4. Mede a **latência real token a token** (`ctx=256` e `ctx=768`, `bs=1`, `bf16` eager) de
   `ms_count_dense_16L_lr6e3_s101` lado a lado com `ms_dense_16L_s101` e `ms_count_D2_k2fixed_s101`.

Retomável: pula checkpoints já treinados (`best.pt` + `summary.json`).

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
    HF_DATASETS_OFFLINE=1 .venv/bin/python -u \
      experiments/count_memory/run_dense16l_count_multiseed.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_MAX_STEPS,
    LAB_SEQ_LEN,
    LAB_TOKENIZER_PATH,
    LAB_VAL_BIN,
    seed_everything,
)
from count_memory.bench_inference_latency import bench_incremental  # noqa: E402
from count_memory.build_folds import build_all_tables  # noqa: E402
from count_memory.clean_audit import (  # noqa: E402
    eval_calame_exact_fp32,
    eval_scielo_clean_model,
    eval_windows_fp32,
    prepare_clean_scielo,
)
from count_memory.model import CountLlamaForCausalLM  # noqa: E402
from count_memory.run_count_suite import BACKOFF_ALPHA, TOP_J, _paired_ci  # noqa: E402
from count_memory.run_multiseed_minilab import (  # noqa: E402
    DEFAULT_SEEDS,
    _agg_mean_std,
    _build_model_for_tag,
    _load_clean,
    build_doc_heldout_test,
    train_unified_model,
)
from count_memory.table import CountTable  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT / "checkpoints/experiments"
EXP_ROOT = ROOT / "experiments"
CACHE_DIR = ROOT / ".cache/count_memory"
MS_JSON = EXP_ROOT / "count_memory/multiseed_minilab_results.json"
OUT_JSON = EXP_ROOT / "count_memory/dense16l_count_multiseed_results.json"
OUT_NPZ = EXP_ROOT / "count_memory/dense16l_count_nll_vectors.npz"

T_CRIT_95_DF2 = 4.302653  # t_{0.975, df=2} para IC t pareado exploratório em n=3 seeds


def _paired_t_ci(vals: list[float]) -> dict[str, float]:
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    if len(vals) == 3:
        half = T_CRIT_95_DF2 * sd / math.sqrt(3.0)
    else:
        half = 0.0
    return {
        "mean": round(mean, 6),
        "std": round(sd, 6),
        "t95_lo": round(mean - half, 6),
        "t95_hi": round(mean + half, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _build_count_dense16l(seed: int) -> CountLlamaForCausalLM:
    seed_everything(seed)
    return CountLlamaForCausalLM(
        build_dense16l_cfg(16),
        injection="post_prelude",
        prelude_layers=2,
        table_dropout=0.15,
    )


@torch.no_grad()
def eval_calame_frozen_interp_fp32(
    model: torch.nn.Module,
    table: CountTable,
    *,
    method: str,
    lam: float,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict:
    """Avalia `dense_16L` congelado + interpolação normalizada no CALAME-PT (2.076 itens)."""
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
        logits = m(xb)[0].float()  # (B, T, V)
        probs_lm = F.softmax(logits, dim=-1)
        vocab_size = probs_lm.size(-1)

        tok_ids, weights, _lc, _ord = table.lookup_batch(
            xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA
        )
        tok_t = torch.from_numpy(tok_ids.astype(np.int64)).to(device).reshape(bsz, max_l - 1, -1)
        w_t = (
            torch.from_numpy(weights)
            .to(device=device, dtype=torch.float32)
            .reshape(bsz, max_l - 1, -1)
        )
        p_cnt_raw = torch.zeros((bsz, max_l - 1, vocab_size), device=device, dtype=torch.float32)
        p_cnt_raw.scatter_add_(-1, tok_t, w_t)
        s_mass = p_cnt_raw.sum(dim=-1, keepdim=True)
        eff_lam = lam * (s_mass > 0).float()

        if method == "norm_pcount":
            p_cnt = torch.where(s_mass > 0, p_cnt_raw / s_mass.clamp(min=1e-12), p_cnt_raw)
            p_mix = (1.0 - eff_lam) * probs_lm + eff_lam * p_cnt
        elif method == "norm_mix":
            z = (1.0 - eff_lam) + eff_lam * s_mass
            p_mix = ((1.0 - eff_lam) * probs_lm + eff_lam * p_cnt_raw) / z.clamp(min=1e-12)
        elif method == "resid_to_lm":
            scale = torch.where(
                s_mass > 1.0, 1.0 / s_mass.clamp(min=1e-12), torch.ones_like(s_mass)
            )
            s_clip = (s_mass * scale).clamp(max=1.0)
            p_clip = p_cnt_raw * scale
            p_mix = (1.0 - eff_lam * s_clip) * probs_lm + eff_lam * p_clip
        else:
            raise ValueError(method)

        logp = torch.log(p_mix.clamp(min=1e-12))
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
            pred = p_mix[bi, st - 1 : ln - 1].argmax(dim=-1)
            if bool((pred == tgt[st - 1 : ln - 1]).all().item()):
                n_ok += 1

    n = len(seqs)
    mean_lw = sum_lw_nll / n
    bpb = sum_all_nll / (total_bytes * math.log(2.0))
    return {
        "method": method,
        "lam": lam,
        "n": n,
        "em_hits": n_ok,
        "em_pct": round(100.0 * n_ok / n, 2),
        "last_word_nll": round(mean_lw, 4),
        "last_word_ppl": round(math.exp(mean_lw), 2),
        "last_tok_nll": round(sum_lw_nll / max(1, sum_lw_toks), 4),
        "bpb": round(bpb, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Controle final dense_16L + COUNT nas 3 seeds.")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.seeds = [101]
        args.max_steps = 25

    t0 = time.perf_counter()
    tpaths = build_all_tables(use_eos1=True)
    fold_tables = [CountTable.load(tpaths[f"fold{q}"]) for q in range(4)]
    full_table = CountTable.load(tpaths["full"])

    # Carrega splits limpos idênticos à Etapa B
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    _orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    xs_fresh = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    ys_fresh = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    clean_idx = np.load(CACHE_DIR / "fresh_strict_clean_indices.npy").tolist()
    xs_257, ys_257 = xs_fresh[clean_idx], ys_fresh[clean_idx]
    xs_doc, ys_doc, _doc_meta = build_doc_heldout_test(val_mm, max_docs=200)
    sci_tbl, sci_test_art, _sci_val_art, sci_meta = prepare_clean_scielo(max_test_articles=200)
    xs_sci = np.stack([a[:-1] for a in sci_test_art])
    ys_sci = np.stack([a[1:] for a in sci_test_art])

    if args.smoke_test:
        xs_257, ys_257 = xs_257[:8], ys_257[:8]
        xs_doc, ys_doc = xs_doc[:8], ys_doc[:8]
        xs_sci, ys_sci = xs_sci[:8], ys_sci[:8]

    ms_prev = json.loads(MS_JSON.read_text(encoding="utf-8"))
    per_seed: dict[str, dict] = {}
    npz_payload: dict[str, np.ndarray] = {}

    for seed in args.seeds:
        skey = f"seed_{seed}"
        prefix = "smoke_ms_" if args.smoke_test else "ms_"
        exp_name = f"{prefix}count_dense_16L_lr6e3_s{seed}"
        print(f"\n================ SEED {seed} | {exp_name} ================", flush=True)

        tr_sum = train_unified_model(
            exp_name=exp_name,
            model_builder=lambda seed=seed: _build_count_dense16l(seed),
            is_count=True,
            fold_tables=fold_tables,
            val_table=full_table,
            max_steps=args.max_steps,
            seed=seed,
            device=args.device,
            notes=f"Controle dense_16L + COUNT post_prelude (seed={seed}, EOS=1, FP8/TF32).",
        )

        # 1) Avalia `count_dense_16L` nos 4 splits limpos
        mod_c16 = _load_clean(CKPT_ROOT / exp_name / "best.pt", _build_count_dense16l(seed))
        v257_on = eval_windows_fp32(
            mod_c16,
            xs_257,
            ys_257,
            is_count=True,
            primary_table=full_table,
            mode="on",
            device=args.device,
        )
        v257_off = eval_windows_fp32(
            mod_c16,
            xs_257,
            ys_257,
            is_count=True,
            primary_table=full_table,
            mode="off",
            device=args.device,
        )
        v257_shuf = eval_windows_fp32(
            mod_c16,
            xs_257,
            ys_257,
            is_count=True,
            primary_table=full_table,
            mode="shuffled",
            device=args.device,
        )
        vdoc_on = eval_windows_fp32(
            mod_c16,
            xs_doc,
            ys_doc,
            is_count=True,
            primary_table=full_table,
            mode="on",
            device=args.device,
        )
        vdoc_off = eval_windows_fp32(
            mod_c16,
            xs_doc,
            ys_doc,
            is_count=True,
            primary_table=full_table,
            mode="off",
            device=args.device,
        )
        sc_c16 = eval_scielo_clean_model(
            mod_c16,
            xs_sci,
            ys_sci,
            is_count=True,
            gv_table=full_table,
            sci_table=sci_tbl,
            cart_tokens=sci_meta["cart_tokens"],
            device=args.device,
        )
        cal_c16 = (
            {"skipped_in_smoke": True}
            if args.smoke_test
            else {
                "on": eval_calame_exact_fp32(
                    mod_c16, is_count=True, table=full_table, mode="on", device=args.device
                ),
                "off": eval_calame_exact_fp32(
                    mod_c16, is_count=True, table=full_table, mode="off", device=args.device
                ),
            }
        )
        del mod_c16

        # 2) Recarrega `ms_dense_16L` e `ms_count_D2_k2fixed` da seed para ICs pareados diretos
        mod_16 = _load_clean(
            CKPT_ROOT / f"ms_dense_16L_lr6e3_s{seed}/best.pt",
            _build_model_for_tag("dense_16L", seed),
        )
        v257_16 = eval_windows_fp32(mod_16, xs_257, ys_257, is_count=False, device=args.device)
        vdoc_16 = eval_windows_fp32(mod_16, xs_doc, ys_doc, is_count=False, device=args.device)

        # Controle faltante: `dense_16L + interp. normalizada` no CALAME-PT (λ* da val_orig_64!)
        interp_spec = ms_prev["per_seed"][skey]["eval"]["dense_16L"][
            "fresh_clean_257_frozen_interp"
        ]
        cal_16_interp = (
            {"skipped_in_smoke": True}
            if args.smoke_test
            else eval_calame_frozen_interp_fp32(
                mod_16,
                full_table,
                method=interp_spec["method"],
                lam=float(interp_spec["selected_lam"]),
                device=args.device,
            )
        )
        del mod_16

        mod_cd2 = _load_clean(
            CKPT_ROOT / f"ms_count_D2_k2fixed_lr6e3_s{seed}/best.pt",
            _build_model_for_tag("count_D2_k2fixed", seed),
        )
        v257_cd2 = eval_windows_fp32(
            mod_cd2,
            xs_257,
            ys_257,
            is_count=True,
            primary_table=full_table,
            mode="on",
            num_loops=2,
            device=args.device,
        )
        vdoc_cd2 = eval_windows_fp32(
            mod_cd2,
            xs_doc,
            ys_doc,
            is_count=True,
            primary_table=full_table,
            mode="on",
            num_loops=2,
            device=args.device,
        )
        sc_cd2 = eval_scielo_clean_model(
            mod_cd2,
            xs_sci,
            ys_sci,
            is_count=True,
            gv_table=full_table,
            sci_table=sci_tbl,
            cart_tokens=sci_meta["cart_tokens"],
            num_loops=2,
            device=args.device,
        )
        del mod_cd2
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        npz_payload[f"s{seed}__fresh257__count_dense_16L_on"] = v257_on
        npz_payload[f"s{seed}__fresh257__count_dense_16L_off"] = v257_off
        npz_payload[f"s{seed}__fresh257__count_D2_k2fixed_on"] = v257_cd2
        npz_payload[f"s{seed}__fresh257__dense_16L"] = v257_16
        npz_payload[f"s{seed}__doc200__count_dense_16L_on"] = vdoc_on
        npz_payload[f"s{seed}__doc200__count_D2_k2fixed_on"] = vdoc_cd2
        npz_payload[f"s{seed}__doc200__dense_16L"] = vdoc_16
        npz_payload[f"s{seed}__scielo200__count_dense_16L_bo"] = sc_c16["scielo_order_backoff"]
        npz_payload[f"s{seed}__scielo200__count_D2_k2fixed_bo"] = sc_cd2["scielo_order_backoff"]

        paired = {
            "fresh257: count_dense_16L - dense_16L": _paired_ci(v257_on, v257_16),
            "fresh257: count_dense_16L - count_D2_k2fixed": _paired_ci(v257_on, v257_cd2),
            "doc200: count_dense_16L - dense_16L": _paired_ci(vdoc_on, vdoc_16),
            "doc200: count_dense_16L - count_D2_k2fixed": _paired_ci(vdoc_on, vdoc_cd2),
            "scielo_bo: count_dense_16L - count_D2_k2fixed": _paired_ci(
                sc_c16["scielo_order_backoff"], sc_cd2["scielo_order_backoff"]
            ),
            "scielo: count_dense_16L_bo - count_dense_16L_gv": _paired_ci(
                sc_c16["scielo_order_backoff"], sc_c16["gigaverbo"]
            ),
        }
        per_seed[skey] = {
            "seed": seed,
            "train": tr_sum,
            "eval_count_dense_16L": {
                "fresh_clean_257_on": round(float(v257_on.mean()), 6),
                "fresh_clean_257_off": round(float(v257_off.mean()), 6),
                "fresh_clean_257_shuffled": round(float(v257_shuf.mean()), 6),
                "doc_heldout_200_on": round(float(vdoc_on.mean()), 6),
                "doc_heldout_200_off": round(float(vdoc_off.mean()), 6),
                "scielo_clean_gv": round(float(sc_c16["gigaverbo"].mean()), 6),
                "scielo_clean_sci": round(float(sc_c16["scielo"].mean()), 6),
                "scielo_clean_bo": round(float(sc_c16["scielo_order_backoff"].mean()), 6),
                "scielo_clean_off": round(float(sc_c16["off"].mean()), 6),
                "calame_exact": cal_c16,
            },
            "eval_dense_16L_frozen_interp_calame": cal_16_interp,
            "paired_ci": paired,
        }
        d_f = paired["fresh257: count_dense_16L - count_D2_k2fixed"][0]
        d_d = paired["doc200: count_dense_16L - count_D2_k2fixed"][0]
        print(
            f"  [SEED {seed}] fresh257: count_16L={v257_on.mean():.5f} vs "
            f"count_D2={v257_cd2.mean():.5f} (Δ={d_f:+.5f}) | "
            f"doc200: count_16L={vdoc_on.mean():.5f} vs count_D2={vdoc_cd2.mean():.5f} "
            f"(Δ={d_d:+.5f}) | "
            f"SciELO_bo: count_16L={sc_c16['scielo_order_backoff'].mean():.5f} vs "
            f"count_D2={sc_cd2['scielo_order_backoff'].mean():.5f}",
            flush=True,
        )

    # 3) Benchmark de latência real token a token em `seed 101` (mesmo protocolo da Etapa A!)
    latency_s101: dict = {}
    if not args.smoke_test and 101 in args.seeds:
        print(
            "\n=== Latência Real Token a Token (Seed 101: 16L vs COUNT+16L vs COUNT+D2) ===",
            flush=True,
        )
        seq_need = 768 + 192 + 1
        seqs_u16 = [
            np.asarray(val_mm[fresh_w[i] : fresh_w[i] + seq_need], dtype=np.uint16)
            for i in clean_idx[:34]
        ]
        dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
        mod_c16 = _load_clean(
            CKPT_ROOT / "ms_count_dense_16L_lr6e3_s101/best.pt", _build_count_dense16l(101)
        )
        mod_16 = _load_clean(
            CKPT_ROOT / "ms_dense_16L_lr6e3_s101/best.pt", _build_model_for_tag("dense_16L", 101)
        )
        mod_cd2 = _load_clean(
            CKPT_ROOT / "ms_count_D2_k2fixed_lr6e3_s101/best.pt",
            _build_model_for_tag("count_D2_k2fixed", 101),
        )
        for plen in (256, 768):
            ck = f"ctx_{plen}"
            latency_s101[ck] = {}
            for lbl, kind, mod, tbl, pk, fk in [
                ("dense_16L_s101", "llama", mod_16, None, 1, None),
                ("count_dense_16L_s101", "count_llama", mod_c16, full_table, 1, None),
                ("count_D2_k2fixed_s101_pre1", "count_d2", mod_cd2, full_table, 1, 2),
            ]:
                st, _v, _ks = bench_incremental(
                    kind,
                    mod,
                    seqs_u16,
                    prompt_len=plen,
                    eval_len=192,
                    device=args.device,
                    dtype=dtype,
                    table=tbl,
                    prefill_k=pk,
                    fixed_k=fk,
                    n_warmup=2,
                )
                latency_s101[ck][lbl] = st
                print(
                    f"  [{ck}] {lbl:28s} | mean={st['decode_ms_mean']:.3f}ms "
                    f"p95={st['decode_ms_p95']:.3f} ({st['decode_tok_s']:5.1f} t/s) | "
                    f"KV={st['kv_cache_mb']:.2f} MiB | NLL={st['nll']:.5f}",
                    flush=True,
                )
        del mod_c16, mod_16, mod_cd2

    # 4) Agregação entre seeds + ICs t pareados (df=2)
    skeys = sorted(per_seed.keys())
    agg: dict = {}
    if skeys:
        agg["train_elapsed_s"] = _agg_mean_std(
            [per_seed[k]["train"]["elapsed_seconds"] for k in skeys]
        )
        agg["train_tok_s"] = _agg_mean_std([per_seed[k]["train"]["avg_tok_s"] for k in skeys])
        agg["fresh_clean_257_on"] = _agg_mean_std(
            [per_seed[k]["eval_count_dense_16L"]["fresh_clean_257_on"] for k in skeys]
        )
        agg["fresh_clean_257_off"] = _agg_mean_std(
            [per_seed[k]["eval_count_dense_16L"]["fresh_clean_257_off"] for k in skeys]
        )
        agg["doc_heldout_200_on"] = _agg_mean_std(
            [per_seed[k]["eval_count_dense_16L"]["doc_heldout_200_on"] for k in skeys]
        )
        agg["scielo_clean_bo"] = _agg_mean_std(
            [per_seed[k]["eval_count_dense_16L"]["scielo_clean_bo"] for k in skeys]
        )
        agg["delta_fresh257_count16L_minus_16L"] = _paired_t_ci(
            [per_seed[k]["paired_ci"]["fresh257: count_dense_16L - dense_16L"][0] for k in skeys]
        )
        agg["delta_fresh257_count16L_minus_countD2"] = _paired_t_ci(
            [
                per_seed[k]["paired_ci"]["fresh257: count_dense_16L - count_D2_k2fixed"][0]
                for k in skeys
            ]
        )
        agg["delta_doc200_count16L_minus_16L"] = _paired_t_ci(
            [per_seed[k]["paired_ci"]["doc200: count_dense_16L - dense_16L"][0] for k in skeys]
        )
        agg["delta_doc200_count16L_minus_countD2"] = _paired_t_ci(
            [
                per_seed[k]["paired_ci"]["doc200: count_dense_16L - count_D2_k2fixed"][0]
                for k in skeys
            ]
        )
        agg["delta_scielo_bo_count16L_minus_countD2"] = _paired_t_ci(
            [
                per_seed[k]["paired_ci"]["scielo_bo: count_dense_16L - count_D2_k2fixed"][0]
                for k in skeys
            ]
        )
        if not args.smoke_test:
            agg["calame_count_dense_16L_on_em"] = _agg_mean_std(
                [per_seed[k]["eval_count_dense_16L"]["calame_exact"]["on"]["em_pct"] for k in skeys]
            )
            agg["calame_count_dense_16L_on_ppl"] = _agg_mean_std(
                [
                    per_seed[k]["eval_count_dense_16L"]["calame_exact"]["on"]["last_word_ppl"]
                    for k in skeys
                ]
            )
            agg["calame_count_dense_16L_on_bpb"] = _agg_mean_std(
                [per_seed[k]["eval_count_dense_16L"]["calame_exact"]["on"]["bpb"] for k in skeys]
            )
            agg["calame_dense_16L_interp_em"] = _agg_mean_std(
                [per_seed[k]["eval_dense_16L_frozen_interp_calame"]["em_pct"] for k in skeys]
            )
            agg["calame_dense_16L_interp_ppl"] = _agg_mean_std(
                [per_seed[k]["eval_dense_16L_frozen_interp_calame"]["last_word_ppl"] for k in skeys]
            )
            agg["calame_dense_16L_interp_bpb"] = _agg_mean_std(
                [per_seed[k]["eval_dense_16L_frozen_interp_calame"]["bpb"] for k in skeys]
            )

    if not args.smoke_test:
        np.savez_compressed(OUT_NPZ, **npz_payload)
        out = {
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "nll_vectors_npz": str(OUT_NPZ.relative_to(ROOT)),
            "per_seed": per_seed,
            "aggregate_across_seeds": agg,
            "latency_s101": latency_s101,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n=== CONTROLE dense_16L+COUNT CONCLUÍDO em {out['elapsed_s'] / 60:.1f} min! "
            f"Salvo em: {OUT_JSON} ===",
            flush=True,
        )
    else:
        print(
            f"\n=== SMOKE TEST dense_16L+COUNT OK em {time.perf_counter() - t0:.1f}s! ===",
            flush=True,
        )


if __name__ == "__main__":
    main()
