"""Validação rigorosa `v2` em LLM `22M` (`Llama` 10 camadas `FP8`, eval `BF16` limpo).

Protocolo `v2` pós-auditoria (grava em `llm_22m_v2_validation.json`, separado de `v1`!):
- `MuonGateOptimizer` alinhado bit-a-bit com `torch.optim._muon` (`lerp_`, `addmm`, `clamp`);
- Controle pareado na mesma classe (`muon_g0`, `β = 0`) + referência oficial (`torch_muon`);
- Suporte completo a `muon_gate_g50`, `muon_gate_g100`, `muon_norm_matched`, `muon_gate_const50`,
  `muon_gate_const100`, `muon_gate_p2_cos`, `muon_gate_p2_const100` e `echomuon`;
- Recalcula `best_lr_by_method` a partir de todos os runs de `lr_sweep` antes de entrar em
  `multi_seed`, usando seeds inéditas (`101, 102, 103`) na Etapa 2!

Uso:
    # Etapa 1 (varredura perto do platô real em 2.000 steps)
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \\
      .venv/bin/python -u experiments/muon_gate/bench_llm_sweep.py --stage lr_sweep \\
      --methods muon_g0 muon_gate_g100 echomuon --lrs 4e-3 6e-3 8e-3 1.0e-2

    # Etapa 2 (duelo definitivo em 6.700 steps × 3 seeds inéditas)
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \\
      .venv/bin/python -u experiments/muon_gate/bench_llm_sweep.py --stage multi_seed \\
      --methods muon_g0 torch_muon muon_gate_g100 echomuon --seeds 101 102 103
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_EVAL_BATCHES,
    LAB_MAX_STEPS,
    LAB_MICRO_BATCH,
    LAB_MODEL_CFG,
    LAB_SEED,
    LAB_SEQ_LEN,
    LAB_VAL_BIN,
    apply_fp8_tensorwise,
    evaluate_loss,
    run_lab_experiment,
    seed_everything,
)

from llama_khaos.model import LlamaForCausalLM  # noqa: E402
from llama_khaos.train.dataset import MemmapBatchSampler  # noqa: E402

# Mapa explícito de método -> (optimizer_type, gate_max, gate_power, gate_constant, norm_matched)
METHOD_SPECS: dict[str, tuple[str, float, int, bool, bool]] = {
    "torch_muon": ("muon", 0.0, 1, False, False),
    "muon": ("muon", 0.0, 1, False, False),
    "muon_g0": ("muon_gate", 0.0, 1, False, False),
    "muon_gate_g50": ("muon_gate", 0.50, 1, False, False),
    "muon_gate_g100": ("muon_gate", 1.00, 1, False, False),
    "muon_norm_matched": ("muon_gate", 1.00, 1, False, True),
    "muon_gate_const50": ("muon_gate", 0.50, 1, True, False),
    "muon_gate_const100": ("muon_gate", 1.00, 1, True, False),
    "muon_gate_p2_cos": ("muon_gate", 1.00, 2, False, False),
    "muon_gate_p2_const100": ("muon_gate", 1.00, 2, True, False),
    "echomuon": ("echomuon", 1.00, 1, False, False),
}


@torch.no_grad()
def _eval_ckpt_bf16(ckpt_path: Path, device: str) -> tuple[float, float]:
    """Reavalia `best.pt` em BF16 puro (sem Float8Linear) para paridade exata."""
    model = LlamaForCausalLM(LAB_MODEL_CFG).to(device)
    data = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(data["model_state_dict"])
    model.eval()
    val_sampler = MemmapBatchSampler(LAB_VAL_BIN, LAB_SEQ_LEN, seed=LAB_SEED + 1)
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    val_loss = evaluate_loss(
        model=model,
        val_sampler=val_sampler,
        batch_size=LAB_MICRO_BATCH,
        num_batches=LAB_EVAL_BATCHES,
        device=device,
        autocast_ctx=autocast_ctx,
        eval_seed=LAB_SEED + 10_000,
    )
    return round(val_loss, 5), round(math.exp(min(val_loss, 20.0)), 2)


def _run_one(
    *,
    method: str,
    lr: float,
    seed: int,
    max_steps: int,
    stage: str,
    device: str,
) -> dict:
    if method not in METHOD_SPECS:
        raise ValueError(f"Método desconhecido: {method}. Opções: {sorted(METHOD_SPECS)}")
    opt_type, gate_max, gate_power, gate_const, norm_matched = METHOD_SPECS[method]
    lr_tag = f"{lr:.1e}".replace("-0", "-").replace("+0", "")
    exp_name = f"muon_gate/llm_runs_v2/{stage}_{method}_lr{lr_tag}_s{seed}"

    seed_everything(seed)
    model = LlamaForCausalLM(LAB_MODEL_CFG)
    apply_fp8_tensorwise(model)

    summary = run_lab_experiment(
        name=exp_name,
        model=model,
        device=device,
        compile_model=True,
        optimizer_type=opt_type,
        gate_max=gate_max,
        gate_power=gate_power,
        gate_constant=gate_const,
        norm_matched=norm_matched,
        max_steps=max_steps,
        max_lr=lr,
        min_lr=lr * 0.1,
        warmup_steps=min(200, max(1, max_steps // 10)),
        eval_interval=500,
        seed=seed,
        notes=f"LLM v2 ({stage}) | {method} | lr={lr} | seed={seed} | FP8",
    )
    ckpt_path = Path("checkpoints/experiments") / exp_name / "best.pt"
    bf16_loss, bf16_ppl = _eval_ckpt_bf16(ckpt_path, device)
    return {
        "protocol_version": "v2_aligned",
        "stage": stage,
        "method": method,
        "lr": lr,
        "seed": seed,
        "max_steps": max_steps,
        "fp8_val_loss": summary["best_val_loss"],
        "bf16_val_loss": bf16_loss,
        "bf16_val_ppl": bf16_ppl,
        "avg_tok_s": summary["avg_tok_s"],
        "peak_vram_gib": summary["peak_vram_gib"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }


def _paired_t(a: list[float], b: list[float]) -> tuple[float, float, float, float]:
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    m = statistics.mean(diffs)
    s = statistics.stdev(diffs) if n > 1 else 0.0
    se = s / math.sqrt(n) if s > 0 else 0.0
    t = m / se if se > 0 else 0.0
    at = abs(t)
    df = n - 1
    if se <= 0:
        p = 1.0
    elif df == 2:
        p = 1.0 - at / math.sqrt(at * at + 2.0)
    elif df == 4:
        u = at / math.sqrt(at * at + 4.0)
        p = 1.0 - 0.5 * u * (3.0 - u * u)
    else:
        p = math.erfc(at / math.sqrt(2.0))
    return m, s, t, max(0.0, min(1.0, p))


def _refresh_best_lrs(payload: dict, methods: list[str]) -> None:
    """Sempre recalcula `best_lr_by_method` a partir de TODOS os runs de `lr_sweep`."""
    runs = payload.get("runs", [])
    best_map = payload.setdefault("best_lr_by_method", {})
    for method in methods:
        sub = [r for r in runs if r["stage"] == "lr_sweep" and r["method"] == method]
        if sub:
            best = min(sub, key=lambda r: r["bf16_val_loss"])
            best_map[method] = best["lr"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validação LLM 22M v2 (alinhada).")
    parser.add_argument(
        "--stage", type=str, default="both", choices=["lr_sweep", "multi_seed", "both"]
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["muon_g0", "muon_gate_g100", "echomuon"],
        choices=sorted(METHOD_SPECS),
    )
    parser.add_argument("--lrs", type=float, nargs="+", default=[4e-3, 6e-3, 8e-3, 1.0e-2])
    parser.add_argument("--sweep-seed", type=int, default=42)
    parser.add_argument("--sweep-steps", type=int, default=2000)
    parser.add_argument("--full-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--fixed-lr", type=float, default=0.0, help="Se > 0, fixa LR na Etapa 2.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/muon_gate/llm_22m_v2_validation.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    payload: dict = {
        "protocol_version": "v2_aligned",
        "runs": [],
        "best_lr_by_method": {},
        "multi_seed_summary": {},
    }
    if args.out.exists():
        payload = json.loads(args.out.read_text(encoding="utf-8"))

    runs: list[dict] = list(payload.get("runs", []))
    done = {(r["stage"], r["method"], r["lr"], r["seed"]) for r in runs}

    def _save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload["runs"] = runs
        _refresh_best_lrs(payload, args.methods)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Etapa 1: Varredura de LR
    if args.stage in ("lr_sweep", "both"):
        print(
            f"=== ETAPA 1 v2: LR SWEEP ({args.sweep_steps} steps, seed={args.sweep_seed}) ===",
            flush=True,
        )
        for method in args.methods:
            for lr in args.lrs:
                key = ("lr_sweep", method, lr, args.sweep_seed)
                if key in done:
                    continue
                res = _run_one(
                    method=method,
                    lr=lr,
                    seed=args.sweep_seed,
                    max_steps=args.sweep_steps,
                    stage="lr_sweep",
                    device=args.device,
                )
                runs.append(res)
                done.add(key)
                _save()
                print(
                    f"[sweep] {method:18s} lr={lr:.1e} -> bf16_val={res['bf16_val_loss']:.5f} "
                    f"(ppl {res['bf16_val_ppl']:.2f}) | {res['avg_tok_s']:,.0f} tok/s | "
                    f"vram {res['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )

        _save()
        for method in args.methods:
            if method in payload["best_lr_by_method"]:
                best_lr = payload["best_lr_by_method"][method]
                print(f"  >>> Melhor LR v2 ({method:18s}): {best_lr:.1e}", flush=True)

    # Etapa 2: Duelo multi-seed em seeds inéditas
    if args.stage in ("multi_seed", "both"):
        _refresh_best_lrs(payload, args.methods)
        print(
            f"\n=== ETAPA 2 v2: MULTI-SEED ({args.full_steps} steps, seeds={args.seeds}) ===",
            flush=True,
        )
        for method in args.methods:
            lr = (
                args.fixed_lr
                if args.fixed_lr > 0
                else payload["best_lr_by_method"].get(method, 6e-3)
            )
            for seed in args.seeds:
                key = ("multi_seed", method, lr, seed)
                if key in done:
                    continue
                res = _run_one(
                    method=method,
                    lr=lr,
                    seed=seed,
                    max_steps=args.full_steps,
                    stage="multi_seed",
                    device=args.device,
                )
                runs.append(res)
                done.add(key)
                _save()
                print(
                    f"[full ] {method:18s} lr={lr:.1e} s={seed} -> "
                    f"bf16_val={res['bf16_val_loss']:.5f} (ppl {res['bf16_val_ppl']:.2f}) | "
                    f"{res['avg_tok_s']:,.0f} tok/s | vram {res['peak_vram_gib']:.2f} GiB",
                    flush=True,
                )

        summary: dict = {}
        losses_by_method: dict[str, list[float]] = {}
        for method in args.methods:
            lr = (
                args.fixed_lr
                if args.fixed_lr > 0
                else payload["best_lr_by_method"].get(method, 6e-3)
            )
            sub = sorted(
                [
                    r
                    for r in runs
                    if r["stage"] == "multi_seed" and r["method"] == method and r["lr"] == lr
                ],
                key=lambda r: r["seed"],
            )
            if not sub:
                continue
            ls = [r["bf16_val_loss"] for r in sub]
            toks = [r["avg_tok_s"] for r in sub]
            vrams = [r["peak_vram_gib"] for r in sub]
            times = [r["elapsed_seconds"] for r in sub]
            losses_by_method[method] = ls
            summary[method] = {
                "best_lr": lr,
                "n_seeds": len(ls),
                "mean_bf16_val_loss": round(statistics.mean(ls), 5),
                "std_bf16_val_loss": round(statistics.stdev(ls), 5) if len(ls) > 1 else 0.0,
                "mean_tok_s": round(statistics.mean(toks), 1),
                "mean_elapsed_s": round(statistics.mean(times), 1),
                "peak_vram_gib": round(max(vrams), 2),
                "per_seed_bf16_val_loss": ls,
            }

        ref_key = "muon_g0" if "muon_g0" in losses_by_method else "torch_muon"
        if ref_key in losses_by_method:
            for method in args.methods:
                if method == ref_key or method not in losses_by_method:
                    continue
                if len(losses_by_method[method]) == len(losses_by_method[ref_key]) >= 2:
                    dm, ds, t_val, p_val = _paired_t(
                        losses_by_method[method], losses_by_method[ref_key]
                    )
                    summary[method][f"vs_{ref_key}"] = {
                        "delta_mean": round(dm, 5),
                        "delta_std": round(ds, 5),
                        "t_stat": round(t_val, 3),
                        "p_value_two_sided": round(p_val, 4),
                    }
        payload["multi_seed_summary"] = summary
        _save()
        print("\n=== RESUMO FINAL LLM 22M v2 ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
