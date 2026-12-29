"""Runner sequencial retomável da Fase 2B — Ablações Causais de `D2` + `Muon LR=6e-3`.

Para cada ablação:
1. Treina o modelo (`6.700` steps, `Muon + FP8`, `seed = 42`);
2. Treina o preditor de ganho marginal (`E2_*`, `400` batches);
3. Executa a auditoria mista real (`audit.py --variant D2`, `327.680` tokens × 2 splits, IC 95%);
4. Salva os resultados consolidados em `experiments/routed_loop/phase2b_summary.json` após CADA
   ablação (retomável automaticamente se interrompido).

Uso:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
    .venv/bin/python -u experiments/routed_loop/run_phase2b.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = ROOT / "experiments/routed_loop/phase2b_summary.json"

ABLATIONS: list[dict] = [
    {
        "id": "D2_no_dnorm",
        "desc": "D2 sem DepthOutputNorm (isola impacto do alinhamento na entrada da Coda)",
        "exp_name": "routed_loop_2B_no_dnorm",
        "run_flags": ["--variant", "D2", "--no-depth-norm", "--fp8", "--optimizer", "muon"],
        "eval_flags": ["--variant", "D2", "--no-depth-norm"],
    },
    {
        "id": "D2_no_mixed",
        "desc": "D2 sem treino misto (uniforme k∈{1..4} + volta 1 univ + share-kv + DepthNorm)",
        "exp_name": "routed_loop_2B_no_mixed",
        "run_flags": ["--variant", "D2", "--no-mixed-depth", "--fp8", "--optimizer", "muon"],
        "eval_flags": ["--variant", "D2"],
    },
    {
        "id": "D2_no_sharekv",
        "desc": "D2 sem --share-kv (isola impacto do First-Loop KV Sharing em execução mista)",
        "exp_name": "routed_loop_2B_no_sharekv",
        "run_flags": ["--variant", "D2", "--no-share-kv", "--fp8", "--optimizer", "muon"],
        "eval_flags": ["--variant", "D2", "--no-share-kv"],
    },
    {
        "id": "D2_single512",
        "desc": "D2 com 1 adaptador único 512 (iso-parâmetros vs 4×128 + Router)",
        "exp_name": "routed_loop_2B_single512",
        "run_flags": [
            "--variant",
            "D2",
            "--num-adapters",
            "1",
            "--adapter-dim",
            "512",
            "--fp8",
            "--optimizer",
            "muon",
        ],
        "eval_flags": ["--variant", "D2", "--num-adapters", "1", "--adapter-dim", "512"],
    },
    {
        "id": "D2_lr6e3",
        "desc": "D2 completa com novo ótimo Muon LR=6e-3 (compara contra Llama 10L 3.1589)",
        "exp_name": "routed_loop_2B_lr6e3",
        "run_flags": ["--variant", "D2", "--lr", "6e-3", "--fp8", "--optimizer", "muon"],
        "eval_flags": ["--variant", "D2"],
    },
]


def _run_cmd(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Comando falhou (rc={proc.returncode}): {' '.join(cmd)} (ver {log_path})"
        )


def _load_summary() -> dict:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {"phase": "2B_causal_ablations_D2", "reference": "D2 (0496d18)", "results": {}}


def _extract_compact(exp_name: str, e_dir: Path, audit_path: Path, elapsed_min: float) -> dict:
    train_s = json.loads((ROOT / "experiments" / exp_name / "summary.json").read_text())
    e_s = json.loads((e_dir / "summary.json").read_text())
    aud = json.loads(audit_path.read_text())
    fresh_m = aud["fresh"]["means"]
    fresh_ci = aud["fresh"]["paired_bootstrap_ci95"]
    orig_ci = aud["orig"]["paired_bootstrap_ci95"]
    return {
        "exp_name": exp_name,
        "elapsed_min_total": round(elapsed_min, 1),
        "n_params": train_s.get("n_params"),
        "avg_tok_s": train_s.get("avg_tok_s"),
        "peak_vram_gib": train_s.get("peak_vram_gib"),
        "fresh_k1": fresh_m["k1"],
        "fresh_k2": fresh_m["k2"],
        "fresh_k3": fresh_m["k3"],
        "fresh_k4": fresh_m["k4"],
        "fresh_k6": fresh_m["k6"],
        "fresh_k8": fresh_m["k8"],
        "corr_plugB_dL2": e_s.get("plugB_gain_reg", {}).get("corr_delta_k2"),
        "router_max_prob": fresh_m.get("router_max_prob"),
        "router_entropy": fresh_m.get("router_entropy"),
        "fresh_lam30_mean_k": fresh_m["lam30_mean_k"],
        "fresh_lam30_mixed_minus_offline": fresh_ci["lam30_mixed - lam30_offline"],
        "fresh_lam30_mixed_minus_linear": fresh_ci["lam30_mixed - lam30_linear_ref"],
        "fresh_lam30_mixed_minus_shuffled": fresh_ci["lam30_mixed - lam30_shuffled"],
        "fresh_lam20_mean_k": fresh_m["lam20_mean_k"],
        "fresh_lam20_mixed_minus_linear": fresh_ci["lam20_mixed - lam20_linear_ref"],
        "fresh_lam20_mixed_minus_shuffled": fresh_ci["lam20_mixed - lam20_shuffled"],
        "orig_lam30_mixed_minus_offline": orig_ci["lam30_mixed - lam30_offline"],
        "orig_lam30_mixed_minus_linear": orig_ci["lam30_mixed - lam30_linear_ref"],
        "fresh_uniform_k2_minus_k2": fresh_ci.get("uniform_k2 - k2"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner da Fase 2B (ablações causais de D2).")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Subconjunto de IDs para executar (padrão: todos os 5).",
    )
    parser.add_argument("--max-steps", type=int, default=6700)
    args = parser.parse_args()

    py = sys.executable
    summary = _load_summary()
    targets = [a for a in ABLATIONS if args.only is None or a["id"] in args.only]

    print(f"=== Fase 2B | {len(targets)} ablações agendadas ===")
    for idx, cfg in enumerate(targets, 1):
        aid = cfg["id"]
        exp_name = cfg["exp_name"]
        if aid in summary["results"]:
            print(f"[{idx}/{len(targets)}] {aid} já concluída — pulando.")
            continue

        print(f"\n[{idx}/{len(targets)}] Iniciando {aid}: {cfg['desc']}", flush=True)
        t0 = time.perf_counter()
        log_path = ROOT / "checkpoints/experiments" / exp_name / "phase2b.log"
        ckpt_path = ROOT / "checkpoints/experiments" / exp_name / "best.pt"
        e_dir = ROOT / "experiments" / f"{exp_name}_E"
        mlp_ckpt = ROOT / "checkpoints/experiments" / f"{exp_name}_E" / "mlps.pt"
        audit_path = e_dir / "audit_summary.json"

        # 1. Treino do modelo base (pula se best.pt + summary.json já existirem)
        if not (ckpt_path.exists() and (ROOT / "experiments" / exp_name / "summary.json").exists()):
            cmd_train = [
                py,
                "-u",
                "experiments/routed_loop/run.py",
                *cfg["run_flags"],
                "--exp-name",
                exp_name,
                "--max-steps",
                str(args.max_steps),
            ]
            _run_cmd(cmd_train, log_path)
        else:
            print(f"  [reuso] checkpoint {ckpt_path} já existe.", flush=True)

        # 2. Treino do preditor E2_*
        cmd_e = [
            py,
            "-u",
            "experiments/routed_loop/train_depth_predictor.py",
            *cfg["eval_flags"],
            "--ckpt",
            str(ckpt_path),
            "--out-dir",
            str(e_dir),
            "--ckpt-out",
            str(mlp_ckpt),
        ]
        _run_cmd(cmd_e, log_path)

        # 3. Auditoria mista real + bootstrap IC 95%
        cmd_aud = [
            py,
            "-u",
            "experiments/routed_loop/audit.py",
            *cfg["eval_flags"],
            "--model-ckpt",
            str(ckpt_path),
            "--mlp-ckpt",
            str(mlp_ckpt),
            "--out",
            str(audit_path),
        ]
        _run_cmd(cmd_aud, log_path)

        dt_min = (time.perf_counter() - t0) / 60.0
        entry = _extract_compact(exp_name, e_dir, audit_path, dt_min)
        summary["results"][aid] = entry
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        mo = entry["fresh_lam30_mixed_minus_offline"][0]
        ml = entry["fresh_lam30_mixed_minus_linear"][0]
        ms = entry["fresh_lam30_mixed_minus_shuffled"][0]
        print(
            f"  [OK {aid}] {dt_min:.1f} min | fresh k1={entry['fresh_k1']:.4f} "
            f"k2={entry['fresh_k2']:.4f} | mix-off={mo:+.5f} "
            f"| mix-lin={ml:+.5f} | mix-shuf={ms:+.5f}",
            flush=True,
        )

    print("\n=== Fase 2B concluída! Resumo salvo em:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
