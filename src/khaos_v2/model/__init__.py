"""Arquitetura oficial da geração `Khaos-v2` (`KhaosV2Config` + `KhaosV2ForCausalLM`)."""

from khaos_v2.model.config import DEFAULT_MODELS_JSON, KhaosV2Config
from khaos_v2.model.model import KhaosV2ForCausalLM

__all__ = [
    "DEFAULT_MODELS_JSON",
    "KhaosV2Config",
    "KhaosV2ForCausalLM",
]
