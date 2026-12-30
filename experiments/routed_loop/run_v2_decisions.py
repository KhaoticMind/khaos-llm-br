"""Runner sequencial retomável dos 3 testes finais para fechar a arquitetura do `Khaos-v2`.

Todos em `Muon LR = 6e-3` + `FP8` + `bf16` na RTX 5060 Ti (`6.700` steps, `seed = 42`):
  1. `dense_16L_lr6e3`:      Controle denso `Llama 16L` (`31,47M`, iso-FLOPs de `D2 k=2`, `1,6×` KV)
  2. `D2_single512_lr6e3`:   `D2` sem Router (`1×512`) em `LR = 6e-3` (vs `4×128+Router`)
  3. `D2_k12_lr6e3`:         `D2` treinado apenas em `k ∈ {1, 2}` em `LR = 6e-3` (vs `k ∈ {1..4}`)

Cada etapa roda automaticamente: treino -> (E2 + audit.py para D2) -> benchmarks públicos PT-BR
(`CALAME-PT`, `ARC-PT`, `HellaSwag-PT`, `ASSIN2-RTE`), salvando em `v2_decisions_summary.json`.

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
      .venv/bin/python -u experiments/routed_loop/run_v2_decisions.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "experiments/routed_loop/v2_decisions_summary.json"
PT_BENCH_PATH = ROOT / "experiments/routed_loop/pt_benchmarks_results.json"

JOBS: list[dict] = [
    {
        "id": "dense_16L_lr6e3",
        "bench_id": "dense_16L_lr6e3",
        "kind": "dense16",
        "desc": "Controle denso Llama 16L (31,47M, iso-FLOPs de D2 k=2, LR=6e-3, FP8)",
        "exp_name": "dense_16L_muon_fp8_lr6e3",
        "train_cmd": [
            "experiments/routed_loop/run_dense16l.py",
            "--fp8",
            "--lr",
            "6e-3",
            "--exp-name",
            "dense_16L_muon_fp8_lr6e3",
        ],
    },
    {
        "id": "D2_single512_lr6e3",
        "bench_id": "D2_single512_lr6e3",
        "kind": "d2",
        "desc": "D2 sem Router (1×512 iso-params) em Muon LR=6e-3 + FP8",
        "exp_name": "routed_loop_v2_single512_lr6e3",
        "train_cmd": [
            "experiments/routed_loop/run.py",
            "--variant",
            "D2",
            "--num-adapters",
            "1",
            "--adapter-dim",
            "512",
            "--lr",
            "6e-3",
            "--fp8",
            "--optimizer",
            "muon",
            "--exp-name",
            "routed_loop_v2_single512_lr6e3",
        ],
        "eval_flags": ["--variant", "D2", "--num-adapters", "1", "--adapter-dim", "512"],
    },
    {
        "id": "D2_k12_lr6e3",
        "bench_id": "D2_k12_lr6e3",
        "kind": "d2",
        "desc": "D2 campeão (1×512 s/ Router) focado em k∈{1,2} em Muon LR=6e-3 + FP8",
        "exp_name": "routed_loop_v2_k12_lr6e3",
        "train_cmd": [
            "experiments/routed_loop/run.py",
            "--variant",
            "D2",
            "--num-adapters",
            "1",
            "--adapter-dim",
            "512",
            "--train-k-max",
            "2",
            "--lr",
            "6e-3",
            "--fp8",
            "--optimizer",
            "muon",
            "--exp-name",
            "routed_loop_v2_k12_lr6e3",
        ],
        "eval_flags": ["--variant", "D2", "--num-adapters", "1", "--adapter-dim", "512"],
    },
]


def _run_cmd(cmd: list[str], log_path: Path, extra_env: dict | None = None) -> None:
    import os

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Comando falhou (rc={proc.returncode}): {' '.join(cmd)} ({log_path})")


def _load_summary() -> dict:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {"phase": "khaos_v2_arch_decisions", "reference": "D2_lr6e3 (3.1347)", "results": {}}


def main() -> None:
    py = sys.executable
    summary = _load_summary()
    print(f"=== Khaos-v2 Arch Decisions | {len(JOBS)} testes agendados ===", flush=True)

    for idx, job in enumerate(JOBS, start=1):
        jid = job["id"]
        if jid in summary["results"]:
            print(f"[{idx}/{len(JOBS)}] {jid} já concluído — pulando.", flush=True)
            continue

        exp = job["exp_name"]
        ckpt = ROOT / f"checkpoints/experiments/{exp}/best.pt"
        log_path = ROOT / f"checkpoints/experiments/{exp}/v2_decision.log"
        t0 = time.time()
        print(f"\n[{idx}/{len(JOBS)}] Iniciando {jid}: {job['desc']}", flush=True)

        # 1) Treino
        if not ckpt.exists():
            _run_cmd([py, "-u", *job["train_cmd"]], log_path)
        else:
            print(f"  [cache] checkpoint já existe: {ckpt}", flush=True)

        rec: dict = {"exp_name": exp}
        train_sum = ROOT / f"experiments/{exp}/summary.json"
        if train_sum.exists():
            ts = json.loads(train_sum.read_text(encoding="utf-8"))
            rec["params"] = ts.get("params")
            rec["best_val_loss"] = ts.get("best_val_loss")
            rec["best_val_ppl"] = ts.get("best_val_ppl")
            rec["best_bpb"] = ts.get("best_bpb")
            rec["avg_tok_s"] = ts.get("avg_tok_s")
            rec["peak_vram_gib"] = ts.get("peak_vram_gib")
            if "multi_k_eval" in ts:
                rec["multi_k_val_loss"] = {
                    k: v["val_loss"] for k, v in ts["multi_k_eval"].items()
                }

        # 2) E2 + audit.py (para variantes D2)
        if job["kind"] == "d2":
            e_dir = ROOT / f"experiments/{exp}_E"
            mlp_ckpt = ROOT / f"checkpoints/experiments/{exp}_E/mlps.pt"
            audit_path = e_dir / "audit_summary.json"
            if not mlp_ckpt.exists():
                _run_cmd(
                    [
                        py,
                        "-u",
                        "experiments/routed_loop/train_depth_predictor.py",
                        *job["eval_flags"],
                        "--ckpt",
                        str(ckpt),
                        "--out-dir",
                        str(e_dir),
                        "--ckpt-out",
                        str(mlp_ckpt),
                    ],
                    log_path,
                )
            if not audit_path.exists():
                _run_cmd(
                    [
                        py,
                        "-u",
                        "experiments/routed_loop/audit.py",
                        *job["eval_flags"],
                        "--model-ckpt",
                        str(ckpt),
                        "--mlp-ckpt",
                        str(mlp_ckpt),
                        "--out",
                        str(audit_path),
                    ],
                    log_path,
                )
            au = json.loads(audit_path.read_text(encoding="utf-8"))
            f_means = au["fresh"]["means"]
            f_ci = au["fresh"]["paired_bootstrap_ci95"]
            rec["fresh_k1"] = f_means["k1"]
            rec["fresh_k2"] = f_means["k2"]
            rec["fresh_k4"] = f_means["k4"]
            rec["fresh_k8"] = f_means["k8"]
            rec["fresh_lam30_mixed"] = f_means["lam30_mixed"]
            rec["fresh_lam20_mixed"] = f_means["lam20_mixed"]
            rec["fresh_lam30_mixed_minus_offline"] = f_ci["lam30_mixed - lam30_offline"]
            rec["fresh_lam30_mixed_minus_linear"] = f_ci["lam30_mixed - lam30_linear_ref"]
            rec["fresh_lam20_mixed_minus_linear"] = f_ci["lam20_mixed - lam20_linear_ref"]

        # 3) Benchmarks públicos PT-BR em GPU (~45s)
        _run_cmd(
            [
                py,
                "-u",
                "experiments/routed_loop/eval_pt_benchmarks.py",
                "--device",
                "cuda",
                "--batch-size",
                "64",
                "--max-hellaswag",
                "1000",
                "--only",
                job["bench_id"],
                "--out",
                str(PT_BENCH_PATH),
            ],
            log_path,
            extra_env={"HF_DATASETS_OFFLINE": "1"},
        )
        if PT_BENCH_PATH.exists():
            pt = json.loads(PT_BENCH_PATH.read_text(encoding="utf-8"))
            if job["bench_id"] in pt.get("models", {}):
                rec["pt_benchmarks"] = pt["models"][job["bench_id"]]["by_k"]
                rec["calame_e2_mixed"] = pt["models"][job["bench_id"]].get("calame_e2_mixed")

        rec["elapsed_min_total"] = round((time.time() - t0) / 60.0, 1)
        summary["results"][jid] = rec
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"  [OK {jid}] {rec['elapsed_min_total']} min | best_val={rec.get('best_val_loss')} "
            f"| fresh_k2={rec.get('fresh_k2')}",
            flush=True,
        )

    print(f"\n=== Khaos-v2 Arch Decisions concluído! Salvo em: {SUMMARY_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
