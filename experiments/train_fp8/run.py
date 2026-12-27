"""Experimento 5 (`train_fp8`): Treino em FP8 nativo via `torchao` na Blackwell (`sm_120`).

Converte todas as 70 projeções lineares dos 10 blocos Transformer (`q/k/v/o` + `gate/up/down`)
para `Float8Linear`, mantendo `embed_tokens` e `lm_head` (weight-tied) em `bf16` para máxima
estabilidade numérica.

Compara diretamente contra `experiments/baseline/run.py`:
- Mesmos `22.028.160` parâmetros, mesma `seed = 42`, mesmos `6.700` steps (`439,1M` tokens).
- Mede se o FP8 já traz ganho de throughput (`tok/s`) em matrizes pequenas (`384 × 1024`)
  e se preserva a mesma `val_loss` / `BPB` do `bf16`!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torchao.float8 import Float8LinearConfig, convert_to_float8_training

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MAX_STEPS, LAB_MODEL_CFG, run_lab_experiment  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento FP8 (torchao) no Mini-Lab 22M.")
    parser.add_argument(
        "--recipe",
        type=str,
        default="tensorwise",
        choices=["tensorwise", "rowwise", "rowwise_with_gw_hp"],
        help="Receita de escala FP8 do torchao (padrão: tensorwise).",
    )
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = LlamaForCausalLM(LAB_MODEL_CFG)
    fp8_cfg = Float8LinearConfig.from_recipe_name(args.recipe)

    def _filter_fn(_mod, fqn: str) -> bool:
        # Preserva lm_head (weight-tied com model.embed_tokens) em bf16
        return fqn != "lm_head"

    convert_to_float8_training(model, module_filter_fn=_filter_fn, config=fp8_cfg)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    exp_name = "train_fp8" if args.recipe == "tensorwise" else f"train_fp8_{args.recipe}"
    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        max_steps=args.max_steps,
        notes=f"FP8 ({args.recipe}) via torchao nas 70 Linears dos blocos; lm_head em bf16.",
    )


if __name__ == "__main__":
    main()
