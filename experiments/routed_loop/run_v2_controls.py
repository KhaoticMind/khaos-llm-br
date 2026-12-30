"""Runner sequencial dos 3 controles da auditoria + avaliação conjunta (`Khaos-v2`).

Executa na ordem ótima de informação (retomável por checkpoint em disco):
  1. `dense_16L_narrow_lr6e3`: Llama 16L estreito (`ffn=576`, `kv_heads=1` → `22,43M`, `0,8×` KV)
  2. `looped_k2_lr6e3`:        Looped simples `2 + 6×2 + 2` em `Muon LR=6e-3 + FP8` (`22,03M`)
  3. `D2_single512_k2fixed`:   D2 `1×512` treinado exclusivamente em `k=2` (`22,67M`, `1,0×` KV)
  4. `eval_pt_benchmarks.py`:  Benchmarks PT-BR (`CALAME-PT`, `ARC`, `HellaSwag`, `ASSIN2`)
  5. `bench_joint_quality_latency.py`: Régua uniforme `FP32` (`320` janelas `fresh`) + Qualidade &
     Latência na mesma passada incremental (`ctx=256` e `768`, prefill igual, controle aleatório)

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
      .venv/bin/python -u experiments/routed_loop/run_v2_controls.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
CKPT_ROOT = ROOT / "checkpoints/experiments"
EXP_ROOT = ROOT / "experiments"
OUT_SUMMARY = ROOT / "experiments/routed_loop/v2_controls_summary.json"
PT_BENCH_OUT = ROOT / "experiments/routed_loop/pt_benchmarks_results.json"
JOINT_OUT = ROOT / "experiments/routed_loop/joint_eval_results.json"


def run_step(cmd: list[str], log_path: Path, env_extra: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/torchinductor"))
    if env_extra:
        env.update(env_extra)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"Falha (rc={proc.returncode}): {' '.join(cmd)} | log={log_path}")


def main() -> None:
    jobs = [
        {
            "id": "dense_16L_narrow_lr6e3",
            "exp_name": "dense_16L_narrow_muon_fp8_lr6e3",
            "desc": "Llama 16L estreito (ffn=576, kv=1 → 22,43M, 0,8× KV, Muon LR=6e-3, FP8)",
            "cmd": [
                PY,
                "-u",
                "experiments/routed_loop/run_dense16l.py",
                "--num-layers",
                "16",
                "--intermediate-size",
                "576",
                "--num-kv-heads",
                "1",
                "--fp8",
                "--lr",
                "6e-3",
                "--exp-name",
                "dense_16L_narrow_muon_fp8_lr6e3",
            ],
        },
        {
            "id": "looped_k2_lr6e3",
            "exp_name": "looped_k2_muon_fp8_lr6e3",
            "desc": "Looped simples k=2 (2+6×2+2, RMSNorm por volta, 22,03M, Muon LR=6e-3, FP8)",
            "cmd": [
                PY,
                "-u",
                "experiments/looped/run.py",
                "--loops",
                "2",
                "--muon",
                "--fp8",
                "--lr",
                "6e-3",
                "--exp-name",
                "looped_k2_muon_fp8_lr6e3",
            ],
        },
        {
            "id": "D2_single512_k2fixed_lr6e3",
            "exp_name": "routed_loop_v2_single512_k2fixed_lr6e3",
            "desc": "D2 1×512 em k=2 fixo (share-kv + DepthNorm, 22,67M, Muon LR=6e-3, FP8)",
            "cmd": [
                PY,
                "-u",
                "experiments/routed_loop/run.py",
                "--variant",
                "D2",
                "--num-adapters",
                "1",
                "--adapter-dim",
                "512",
                "--fixed-k",
                "2",
                "--fp8",
                "--optimizer",
                "muon",
                "--lr",
                "6e-3",
                "--exp-name",
                "routed_loop_v2_single512_k2fixed_lr6e3",
            ],
        },
    ]

    summary: dict = {"phase": "khaos_v2_audit_controls", "models": {}}
    if OUT_SUMMARY.exists():
        summary = json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))

    print("=== Khaos-v2 Audit Controls | 3 treinos + PT-BR + Joint Eval ===", flush=True)
    for i, job in enumerate(jobs, start=1):
        jid = job["id"]
        exp_name = job["exp_name"]
        ckpt = CKPT_ROOT / exp_name / "best.pt"
        log_path = CKPT_ROOT / exp_name / "v2_control.log"
        t0 = time.time()

        print(f"\n[{i}/3] {jid}: {job['desc']}", flush=True)
        if ckpt.exists():
            print(f"  [cache] checkpoint já existe: {ckpt}", flush=True)
        else:
            run_step(job["cmd"], log_path)

        # Avaliação PT-BR imediata (CALAME-PT, ARC, HellaSwag, ASSIN2)
        run_step(
            [
                PY,
                "-u",
                "experiments/routed_loop/eval_pt_benchmarks.py",
                "--device",
                "cuda",
                "--batch-size",
                "64",
                "--max-hellaswag",
                "1000",
                "--only",
                jid,
                "--out",
                str(PT_BENCH_OUT),
            ],
            log_path,
            env_extra={"HF_DATASETS_OFFLINE": "1"},
        )

        tr_sum = json.loads((EXP_ROOT / exp_name / "summary.json").read_text(encoding="utf-8"))
        pt_all = json.loads(PT_BENCH_OUT.read_text(encoding="utf-8"))
        entry = {
            "exp_name": exp_name,
            "params": tr_sum.get("params"),
            "best_val_loss": tr_sum.get("best_val_loss"),
            "best_val_ppl": tr_sum.get("best_val_ppl"),
            "best_bpb": tr_sum.get("best_bpb"),
            "avg_tok_s": tr_sum.get("avg_tok_s"),
            "peak_vram_gib": tr_sum.get("peak_vram_gib"),
            "elapsed_seconds": tr_sum.get("elapsed_seconds"),
            "pt_benchmarks": pt_all["models"].get(jid, {}).get("by_k"),
            "wall_min_step": round((time.time() - t0) / 60.0, 1),
        }
        summary["models"][jid] = entry
        OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [OK {jid}] {entry['wall_min_step']} min | params={entry['params'] / 1e6:.2f}M | "
            f"val_loss={entry['best_val_loss']:.5f} | {entry['avg_tok_s']:.0f} tok/s | "
            f"vram={entry['peak_vram_gib']} GiB",
            flush=True,
        )

    # 4) Avaliação Conjunta Final: Régua Uniforme FP32 (320 janelas fresh) + Qualidade+Latência
    print("\n[4/4] Executando Régua Uniforme FP32 + Qualidade/Latência Conjunta...", flush=True)
    joint_log = CKPT_ROOT / "v2_controls/joint_eval.log"
    run_step(
        [
            PY,
            "-u",
            "experiments/routed_loop/bench_joint_quality_latency.py",
            "--device",
            "cuda",
            "--out",
            str(JOINT_OUT),
        ],
        joint_log,
    )
    summary["joint_eval_path"] = str(JOINT_OUT.relative_to(ROOT))
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Bateria v2_controls concluída! Resumo: {OUT_SUMMARY} ===", flush=True)


if __name__ == "__main__":
    main()
