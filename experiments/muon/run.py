"""Experimento Muon (`baseline + Muon` e `baseline + Muon + FP8`).

Usa `torch.optim.Muon` nativo do PyTorch 2.16 (`adjust_lr_fn="match_rms_adamw"`,
fórmula Moonshot/Kimi) nas 70 matrizes 2D internas dos blocos Transformer, mantendo
`AdamW` apenas em `embed_tokens`/`lm_head` e nos vetores 1D `RMSNorm`.

Uso:
    # Degrau 4: baseline + Muon (bf16)
    .venv/bin/python -u experiments/muon/run.py

    # Degrau 5: baseline + Muon + FP8 (tensorwise)
    .venv/bin/python -u experiments/muon/run.py --fp8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MAX_STEPS, LAB_MODEL_CFG, run_lab_experiment  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento Muon (+ opcional FP8) no Lab 22M.")
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = LlamaForCausalLM(LAB_MODEL_CFG)
    exp_name = "muon"
    extra = "bf16"
    if args.fp8:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
        convert_to_float8_training(
            model, module_filter_fn=lambda _m, fqn: fqn != "lm_head", config=fp8_cfg
        )
        exp_name = "muon_fp8"
        extra = "FP8 tensorwise"

    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type="muon",
        max_steps=args.max_steps,
        notes=f"Llama 22M com Muon (match_rms_adamw) nas matrizes 2D + AdamW emb/norm ({extra}).",
    )


if __name__ == "__main__":
    main()
