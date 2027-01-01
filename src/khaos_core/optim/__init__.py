"""Otimizadores, receitas de precisão (`FP8`/`bf16`) e schedulers compartilhados (`v2`, `v3`+)."""

from khaos_core.optim.fp8 import (
    DEFAULT_FP8_BLOCKLIST,
    VALID_FP8_RECIPES,
    FP8ConversionReport,
    apply_fp8_training,
    is_fp8_eligible,
)
from khaos_core.optim.muon import (
    EMBEDDING_OR_HEAD_PATTERNS,
    OptimizerPartitionSummary,
    build_muon_hybrid_optimizers,
    set_optimizers_lr,
    split_muon_adam_params,
)
from llama_khaos.train.optim import build_adamw_optimizer, get_cosine_lr

__all__ = [
    "DEFAULT_FP8_BLOCKLIST",
    "EMBEDDING_OR_HEAD_PATTERNS",
    "FP8ConversionReport",
    "OptimizerPartitionSummary",
    "VALID_FP8_RECIPES",
    "apply_fp8_training",
    "build_adamw_optimizer",
    "build_muon_hybrid_optimizers",
    "get_cosine_lr",
    "is_fp8_eligible",
    "set_optimizers_lr",
    "split_muon_adam_params",
]
