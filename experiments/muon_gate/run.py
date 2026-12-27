"""Experimento Autoral (`muon_gate`): Noise-Gated Muon com Cosine Gate Schedule.

Wrapper enxuto que usa `MuonGateOptimizer` integrado em `experiments/common.py`.
Para a explicação completa, veja `experiments/muon_gate/README.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_MAX_STEPS,
    LAB_MODEL_CFG,
    apply_fp8_tensorwise,
    run_lab_experiment,
)

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento autoral Muon-Gate no Mini-Lab 22M.")
    parser.add_argument(
        "--gate-max",
        type=float,
        default=1.0,
        help="Intensidade máxima do Noise Gate no fim do cosine decay (0.0..1.0, padrão: 1.0).",
    )
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = LlamaForCausalLM(LAB_MODEL_CFG)
    exp_name = "muon_gate_fp8" if args.fp8 else "muon_gate"
    if args.fp8:
        apply_fp8_tensorwise(model)

    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type="muon_gate",
        gate_max=args.gate_max,
        max_steps=args.max_steps,
        notes=(
            f"Muon-Gate autoral (Cosine Gate 0 -> {args.gate_max:.2f} após warmup) "
            f"| {'FP8 tensorwise' if args.fp8 else 'bf16'}."
        ),
    )


if __name__ == "__main__":
    main()
