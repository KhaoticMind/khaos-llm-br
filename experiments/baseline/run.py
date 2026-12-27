"""Experimento 0 (Baseline): Llama padrão de 10 camadas (`22,03M` parâmetros).

Serve como a régua oficial do Mini-Lab `22M`: todos os experimentos seguintes
(`looped_k2`, `x0_skip`, `residual_2nd`, `depth_rnn`, `train_fp8`, etc.) serão
comparados diretamente contra a `best_val_loss`, `BPB` e `tok/s` medidas aqui.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite rodar direto via `.venv/bin/python experiments/baseline/run.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MAX_STEPS, LAB_MODEL_CFG, run_lab_experiment  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento 0 (Baseline): Llama padrão 22M.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = LlamaForCausalLM(LAB_MODEL_CFG)
    run_lab_experiment(
        name="baseline",
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        max_steps=args.max_steps,
        notes="Llama padrão 10 camadas (22,03M), régua oficial do Mini-Lab.",
    )


if __name__ == "__main__":
    main()
