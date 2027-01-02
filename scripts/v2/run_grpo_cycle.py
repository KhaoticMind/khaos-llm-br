#!/usr/bin/env python3
"""Orquestrador completo do ciclo GRPO Offline em Rodadas (Fase A → Muse-Glimmer → Fase C).

Gerencia automaticamente o ciclo de vida da GPU para que **`Khaos-v2`** e o juiz
**`Muse-Glimmer-1.5-30B`** nunca disputem VRAM simultaneamente:

Para cada rodada `r = 1 .. num_rounds`:
1. **Fase A (`grpo_rollout.py` — só `Khaos-v2` na GPU):** gera `G` respostas + `old_logprobs`
   em `round_{r}/rollouts.jsonl` e libera 100% da VRAM ao encerrar o subprocesso.
2. **Fase B (sobe `~/start-muse-glimmer.sh` → aguarda `/v1/models` → `grpo_score.py` →
   encerra `Muse-Glimmer` no `finally`):** combina Sandbox determinístico (`python_spec`,
   `json`, `rag_neg`, `constraints`) + Juiz `G-em-1` (`Muse-Glimmer-1.5-30B` para `rag_pos`,
   `python_multiturn`, `general`) em `round_{r}/scored.jsonl`.
3. **Fase C (`grpo_train.py` — só `Khaos-v2` na GPU):** atualiza a política com
   `ratio + clip + KL k3` (sempre ancorando `--ref-checkpoint` no SFT inicial!) e grava
   `round_{r}/best.pt` para alimentar a rodada seguinte.

Exemplo piloto rápido (2 rodadas × 12 prompts × G=4 = 48 respostas/rodada):
  .venv/bin/python -u scripts/v2/run_grpo_cycle.py \\
    --sft-checkpoint outputs/sft/pilot_60m_v2_synthB/best.pt \\
    --from-synth data/sft/v2/synth_v2.jsonl \\
    --rounds 2 --max-prompts 12 --group-size 4 \\
    --output-dir outputs/grpo/pilot_60m_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def _is_server_up(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=2.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _start_muse_server(
    start_script: Path,
    *,
    port: int,
    max_context: int,
    reasoning_effort: str,
    n_cpu_ffn: int,
    log_path: Path,
) -> subprocess.Popen:
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["MAX_CONTEXT"] = str(max_context)
    env["REASONING_EFFORT"] = reasoning_effort
    env["N_CPU_FFN"] = str(n_cpu_ffn)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(start_script), "--400k-gpu-kv", "--no-vision"],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc


def _stop_process_group(proc: subprocess.Popen, base_url: str) -> None:
    """Encerra o grupo de processos do juiz de forma limpa e aguarda liberação da porta/VRAM."""
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
    # Aguarda até 5s pela liberação completa da porta/VRAM
    for _ in range(10):
        if not _is_server_up(base_url):
            break
        time.sleep(0.5)
    time.sleep(1.5)


def _wait_server_ready(proc: subprocess.Popen, base_url: str, timeout_s: float = 120.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Servidor Muse encerrou prematuramente (rc={proc.returncode}).")
        if _is_server_up(base_url):
            return
        time.sleep(1.0)
    raise TimeoutError(f"Servidor Muse não respondeu em {base_url} após {timeout_s:.0f}s.")


def _run_step(cmd: list[str], label: str) -> None:
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Falha em [{label}] (exit={proc.returncode}) após {dt:.1f}s.")
    print(f"<<< [{label}] concluído em {dt:.1f}s", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Orquestrador completo do ciclo GRPO Offline v2.")
    ap.add_argument("--sft-checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, default=None, help="Arquivo prompts.jsonl inédito.")
    ap.add_argument(
        "--from-synth",
        type=Path,
        default=None,
        help="Alternativa: extrai prompts de um .jsonl sintético.",
    )
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs/grpo/pilot_60m_cycle")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-prompts", type=int, default=12)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=180)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-count", action="store_true")
    ap.add_argument("--no-judge", action="store_true", help="Roda apenas pontuação determinística.")
    ap.add_argument(
        "--muse-script",
        type=Path,
        default=Path.home() / "start-muse-glimmer.sh",
    )
    ap.add_argument("--muse-port", type=int, default=8080)
    ap.add_argument("--muse-ctx", type=int, default=8192)
    ap.add_argument("--muse-reasoning", type=str, default="low")
    ap.add_argument("--muse-cpu-ffn", type=int, default=2)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.prompts is None and args.from_synth is None:
        raise ValueError("Informe `--prompts` ou `--from-synth`.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref_ckpt = args.sft_checkpoint
    cur_policy = args.sft_checkpoint
    judge_url = f"http://127.0.0.1:{args.muse_port}/v1"

    cycle_report: list[dict[str, object]] = []
    t_all = time.perf_counter()

    for r in range(1, args.rounds + 1):
        r_dir = args.output_dir / f"round_{r}"
        r_dir.mkdir(parents=True, exist_ok=True)
        rollouts_path = r_dir / "rollouts.jsonl"
        scored_path = r_dir / "scored.jsonl"
        round_seed = args.seed + r * 1000

        print(f"\n================ RODADA GRPO {r}/{args.rounds} ================", flush=True)

        # FASE A: Rollout apenas com Khaos-v2 na GPU
        cmd_a = [
            PY,
            "-u",
            str(ROOT / "scripts/v2/grpo_rollout.py"),
            "--checkpoint",
            str(cur_policy),
        ]
        if args.prompts is not None:
            cmd_a.extend(["--prompts", str(args.prompts)])
        else:
            cmd_a.extend(["--from-synth", str(args.from_synth)])
        cmd_a.extend(
            [
                "--max-prompts",
                str(args.max_prompts),
                "--group-size",
                str(args.group_size),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--temperature",
                str(args.temperature),
                "--seed",
                str(round_seed),
                "--device",
                args.device,
                "--output",
                str(rollouts_path),
            ]
        )
        if args.no_count:
            cmd_a.append("--no-count")
        _run_step(cmd_a, f"Rodada {r} / Fase A (Rollout Khaos-v2)")

        # FASE B: Sobe Muse-Glimmer -> pontua -> encerra Muse-Glimmer no finally
        muse_proc: subprocess.Popen | None = None
        try:
            cmd_b = [
                PY,
                "-u",
                str(ROOT / "scripts/v2/grpo_score.py"),
                "--rollouts",
                str(rollouts_path),
                "--output",
                str(scored_path),
            ]
            if not args.no_judge:
                if _is_server_up(judge_url):
                    print(f"  [Muse] Servidor já ativo em {judge_url}; reutilizando.", flush=True)
                else:
                    print(
                        f"  [Muse] Subindo {args.muse_script} (ctx={args.muse_ctx}, "
                        f"reasoning={args.muse_reasoning}, ncffn={args.muse_cpu_ffn})...",
                        flush=True,
                    )
                    muse_proc = _start_muse_server(
                        args.muse_script,
                        port=args.muse_port,
                        max_context=args.muse_ctx,
                        reasoning_effort=args.muse_reasoning,
                        n_cpu_ffn=args.muse_cpu_ffn,
                        log_path=r_dir / "muse_server.log",
                    )
                    _wait_server_ready(muse_proc, judge_url, timeout_s=120.0)
                    print(f"  [Muse] Pronto em {judge_url}!", flush=True)
                cmd_b.extend(["--judge-url", judge_url, "--judge-model", "muse-glimmer-1.5"])
            _run_step(cmd_b, f"Rodada {r} / Fase B (Sandbox + Muse-Glimmer)")
        finally:
            if muse_proc is not None:
                print("  [Muse] Encerrando servidor para liberar 100% da GPU...", flush=True)
                _stop_process_group(muse_proc, judge_url)
                print("  [Muse] Encerrado e VRAM liberada.", flush=True)

        # FASE C: Atualização GRPO apenas com Khaos-v2 na GPU
        cmd_c = [
            PY,
            "-u",
            str(ROOT / "scripts/v2/grpo_train.py"),
            "--policy-checkpoint",
            str(cur_policy),
            "--ref-checkpoint",
            str(ref_ckpt),
            "--scored",
            str(scored_path),
            "--output-dir",
            str(r_dir),
            "--epochs",
            str(args.epochs),
            "--micro-batch-size",
            str(args.micro_batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--lr",
            str(args.lr),
            "--kl-beta",
            str(args.kl_beta),
            "--clip-eps",
            str(args.clip_eps),
            "--seed",
            str(round_seed),
            "--device",
            args.device,
        ]
        if args.no_count:
            cmd_c.append("--no-count")
        _run_step(cmd_c, f"Rodada {r} / Fase C (Treino GRPO Khaos-v2)")

        next_policy = r_dir / "best.pt"
        if next_policy.exists():
            cur_policy = next_policy
        summary_c = json.loads((r_dir / "summary.json").read_text(encoding="utf-8"))
        cycle_report.append(
            {
                "round": r,
                "policy_out": str(cur_policy),
                "train_summary": summary_c,
            }
        )

    final_report = {
        "sft_checkpoint": str(ref_ckpt),
        "final_policy": str(cur_policy),
        "rounds": cycle_report,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    report_path = args.output_dir / "cycle_report.json"
    report_path.write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n=== Ciclo GRPO concluído em {final_report['total_elapsed_s']}s ===", flush=True)
    print(f"Política final: {cur_policy} | relatório: {report_path}", flush=True)


if __name__ == "__main__":
    main()
