"""Otimizador híbrido `Muon + AdamW` (estilo Moonshot/Kimi) para a `Khaos-v2`.

Particiona os parâmetros treináveis do modelo em 3 grupos sem duplicar pesos compartilhados
(*weight tying*):
1. **`muon_params`:** todas as matrizes 2D internas (`q/k/v/o`, `gate/up/down`, projeções 2D
   internas) → otimizadas com `torch.optim.Muon` (`momentum=0.95`, `nesterov=True`,
   `adjust_lr_fn="match_rms_adamw"`).
2. **`adam_decay`:** tabelas de embedding e cabeça de saída (`embed_tokens`, `lm_head`) →
   otimizadas com `AdamW` com `weight_decay`.
3. **`adam_no_decay`:** vetores 1D e escalares (`RMSNorm`, `conf_weight`, `conf_bias`, biases) →
   otimizados com `AdamW` com `weight_decay=0.0`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

EMBEDDING_OR_HEAD_PATTERNS: tuple[str, ...] = ("embed_tokens", "lm_head")


@dataclass(frozen=True)
class OptimizerPartitionSummary:
    """Contagem auditável de tensores e parâmetros enviados para `Muon` vs. `AdamW`."""

    muon_tensors: int
    muon_params: int
    adam_decay_tensors: int
    adam_decay_params: int
    adam_no_decay_tensors: int
    adam_no_decay_params: int

    @property
    def total_params(self) -> int:
        return self.muon_params + self.adam_decay_params + self.adam_no_decay_params


def split_muon_adam_params(
    model: nn.Module,
    *,
    adam_only_patterns: tuple[str, ...] = EMBEDDING_OR_HEAD_PATTERNS,
) -> tuple[
    list[nn.Parameter],
    list[nn.Parameter],
    list[nn.Parameter],
    OptimizerPartitionSummary,
]:
    """Separa parâmetros treináveis em `(muon_params, adam_decay, adam_no_decay, summary)`."""
    seen: set[int] = set()
    muon_params: list[nn.Parameter] = []
    adam_decay: list[nn.Parameter] = []
    adam_no_decay: list[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = any(pat in name for pat in adam_only_patterns)
        if p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    summary = OptimizerPartitionSummary(
        muon_tensors=len(muon_params),
        muon_params=sum(p.numel() for p in muon_params),
        adam_decay_tensors=len(adam_decay),
        adam_decay_params=sum(p.numel() for p in adam_decay),
        adam_no_decay_tensors=len(adam_no_decay),
        adam_no_decay_params=sum(p.numel() for p in adam_no_decay),
    )
    return muon_params, adam_decay, adam_no_decay, summary


def build_muon_hybrid_optimizers(
    model: nn.Module,
    *,
    lr: float = 6e-3,
    adam_lr: float | None = None,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
    adam_betas: tuple[float, float] = (0.9, 0.95),
    use_fused: bool | None = None,
) -> tuple[list[torch.optim.Optimizer], OptimizerPartitionSummary]:
    """Constrói o par `[Muon, AdamW]` com fórmula `match_rms_adamw` do PyTorch nativo."""
    muon_params, adam_decay, adam_no_decay, summary = split_muon_adam_params(model)
    if use_fused is None:
        any_cuda = any(p.is_cuda for p in (*adam_decay, *adam_no_decay))
        use_fused = any_cuda

    optimizers: list[torch.optim.Optimizer] = []
    if muon_params:
        optimizers.append(
            torch.optim.Muon(
                muon_params,
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                adjust_lr_fn="match_rms_adamw",
            )
        )

    adam_groups: list[dict] = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    if adam_no_decay:
        adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0})

    if adam_groups:
        optimizers.append(
            torch.optim.AdamW(
                adam_groups,
                lr=(adam_lr if adam_lr is not None else lr),
                betas=adam_betas,
                fused=use_fused,
            )
        )

    return optimizers, summary


def set_optimizers_lr(
    optimizers: list[torch.optim.Optimizer],
    lr: float,
    *,
    adam_scale: float = 1.0,
) -> None:
    """Atualiza o `lr` de todos os `param_groups` (aplicando `adam_scale` opcional ao `AdamW`)."""
    for opt in optimizers:
        eff_lr = lr * adam_scale if isinstance(opt, torch.optim.AdamW) else lr
        for group in opt.param_groups:
            group["lr"] = eff_lr
