"""Otimizadores, receitas de precisão (`FP8`/`bf16`) e schedulers compartilhados (`v2`, `v3`+)."""

from llama_khaos.train.optim import build_adamw_optimizer, get_cosine_lr

__all__ = ["build_adamw_optimizer", "get_cosine_lr"]
