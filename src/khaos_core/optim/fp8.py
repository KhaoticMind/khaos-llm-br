"""Conversão segura de camadas lineares para treinamento `FP8` (`torchao`) na `Khaos-v2`.

Mantém os pesos mestres e os estados do otimizador em `fp32`, executando apenas as
multiplicações de matrizes pesadas dos blocos Transformer (`q/k/v/o` e `gate/up/down`)
em `Float8Linear` (`E4M3` no forward, `E5M2` no backward) com escala dinâmica `tensorwise`.

Camadas sensíveis ficam protegidas em alta precisão (`bf16`/`fp32`) por padrão:
- `lm_head`: preserva *weight tying* com `embed_tokens` e estabilidade do `softmax`;
- `count_fusion`: protege `val_proj` (inicializada com `std=0.005`) e o *gate* contextual;
- qualquer `nn.Linear` cujas dimensões não sejam múltiplas de `16` (exigência de alinhamento
  dos Tensor Cores FP8).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch.nn as nn

VALID_FP8_RECIPES: tuple[str, ...] = ("tensorwise", "rowwise", "rowwise_with_gw_hp")

DEFAULT_FP8_BLOCKLIST: tuple[str, ...] = (
    "lm_head",
    "count_fusion",
    "step_proj",
    "router",
    "depth_norm",
)


@dataclass(frozen=True)
class FP8ConversionReport:
    """Resumo auditável de quais camadas foram convertidas para `Float8Linear`."""

    recipe: str
    converted_names: tuple[str, ...]
    skipped_names: tuple[str, ...]

    @property
    def num_converted(self) -> int:
        return len(self.converted_names)

    @property
    def num_skipped(self) -> int:
        return len(self.skipped_names)


def is_fp8_eligible(
    module: nn.Module,
    fqn: str,
    *,
    blocklist: tuple[str, ...] = DEFAULT_FP8_BLOCKLIST,
    alignment: int = 16,
) -> bool:
    """Decide se `module` (`fqn`) deve ser convertido para `Float8Linear`."""
    if not isinstance(module, nn.Linear):
        return False
    if any(blocked in fqn for blocked in blocklist):
        return False
    return (module.in_features % alignment == 0) and (module.out_features % alignment == 0)


def apply_fp8_training(
    model: nn.Module,
    *,
    recipe: str = "tensorwise",
    blocklist: tuple[str, ...] = DEFAULT_FP8_BLOCKLIST,
    alignment: int = 16,
) -> FP8ConversionReport:
    """Converte in-place as `nn.Linear` elegíveis do modelo para `Float8Linear` (`torchao`).

    Retorna um `FP8ConversionReport` listando exatamente quais camadas entraram em `FP8`
    e quais permaneceram em `bf16`/`fp32`.
    """
    if recipe not in VALID_FP8_RECIPES:
        raise ValueError(f"Receita FP8 inválida: {recipe!r}. Opções: {VALID_FP8_RECIPES}")

    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    converted: list[str] = []
    skipped: list[str] = []
    for fqn, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if is_fp8_eligible(mod, fqn, blocklist=blocklist, alignment=alignment):
            converted.append(fqn)
        else:
            skipped.append(fqn)

    fp8_cfg = Float8LinearConfig.from_recipe_name(recipe)
    convert_to_float8_training(
        model,
        module_filter_fn=lambda m, fqn: is_fp8_eligible(
            m, fqn, blocklist=blocklist, alignment=alignment
        ),
        config=fp8_cfg,
    )
    return FP8ConversionReport(
        recipe=recipe,
        converted_names=tuple(converted),
        skipped_names=tuple(skipped),
    )
