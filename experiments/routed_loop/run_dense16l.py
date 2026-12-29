"""Controle Denso `Llama 16L` (iso-profundidade / iso-FLOPs de `D2` em `k = 2`).

Enquanto o `Llama 10L` (`22,03M` params) é o controle **iso-parâmetros** de `D2` (`22,67M`),
o **`Llama 16L` denso (`~31,48M` params, `+42%` parâmetros, `1,6×` KV-cache)** possui
exatamente o mesmo número de camadas efetivas e FLOPs por token que `D2` em `k = 2`
(`2 prelude + 6×2 recurrent + 2 coda = 16`).

Permite quantificar exatamente qual fração do ganho de subir `10L → 16L` o `D2` captura
sem adicionar camadas físicas extras nem expandir o KV-cache (e com `E2` gastando apenas
`k̄ ≈ 1,27` na média!).

Uso:
    # 1) Mesmo LR da Fase 2A (`LR = 1e-3`, compara contra `D2` `3,2831` e `Llama 10L` `3,3090`)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
      .venv/bin/python -u experiments/routed_loop/run_dense16l.py --fp8

    # 2) Novo ótimo Muon (`LR = 6e-3`, compara contra `[5/5] D2_lr6e3` e `Llama 10L` `3,1589`)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
      .venv/bin/python -u experiments/routed_loop/run_dense16l.py --fp8 --lr 6e-3
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_MAX_LR,
    LAB_MAX_STEPS,
    LAB_MODEL_CFG,
    LAB_SEED,
    run_lab_experiment,
    seed_everything,
)

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def build_dense16l_cfg():
    """Retorna a configuração exata do Mini-Lab com 16 camadas densas (iso-profundidade k=2)."""
    return replace(LAB_MODEL_CFG, num_hidden_layers=16)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controle denso Llama 16L (iso-profundidade/FLOPs de D2 k=2)."
    )
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument(
        "--lr", type=float, default=LAB_MAX_LR, help="LR máximo (ex.: 1e-3 ou 6e-3)."
    )
    parser.add_argument("--seed", type=int, default=LAB_SEED)
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--exp-name", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    cfg = build_dense16l_cfg()
    model = LlamaForCausalLM(cfg)
    n_params = sum(p.numel() for p in model.parameters())

    extra = "bf16"
    if args.fp8:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
        convert_to_float8_training(
            model, module_filter_fn=lambda _m, fqn: fqn != "lm_head", config=fp8_cfg
        )
        extra = "FP8 tensorwise"

    lr_tag = "" if abs(args.lr - LAB_MAX_LR) < 1e-12 else f"_lr{args.lr:.0e}".replace("+", "")
    seed_tag = "" if args.seed == LAB_SEED else f"_s{args.seed}"
    fp8_tag = "_fp8" if args.fp8 else ""
    exp_name = args.exp_name or f"dense_16L_muon{fp8_tag}{lr_tag}{seed_tag}"

    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type="muon",
        max_steps=args.max_steps,
        max_lr=args.lr,
        min_lr=args.lr * 0.1,
        seed=args.seed,
        notes=(
            f"Controle denso Llama 16L ({n_params / 1e6:.2f}M params, iso-profundidade/FLOPs de "
            f"D2 k=2, 1.6x KV-cache) com Muon LR={args.lr:.1e} ({extra})."
        ),
    )


if __name__ == "__main__":
    main()
