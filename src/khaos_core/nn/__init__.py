"""Primitivas neurais reutilizáveis entre versões (`v2`, `v3`, ...).

Re-exporta blocos atômicos já validados de `llama_khaos.model` (sem duplicar código)
e adiciona as primitivas da `v2`: `CountFusionModule`, `StaticKVCache`,
`CausalSelfAttention` (com `QK-Norm`) e `TransformerBlock`.
"""

from khaos_core.nn.attention import CausalSelfAttention
from khaos_core.nn.block import TransformerBlock
from khaos_core.nn.count_memory import (
    CountFusionModule,
    gather_count_embedding,
    mix_cartridge_packs,
    normalized_log_rate,
)
from khaos_core.nn.kv_cache import StaticKVCache
from llama_khaos.model.attention import LlamaAttention, repeat_kv
from llama_khaos.model.block import LlamaBlock
from llama_khaos.model.mlp import LlamaMLP
from llama_khaos.model.rmsnorm import RMSNorm
from llama_khaos.model.rope import apply_rope, precompute_rope_cache

__all__ = [
    "CausalSelfAttention",
    "CountFusionModule",
    "LlamaAttention",
    "LlamaBlock",
    "LlamaMLP",
    "RMSNorm",
    "StaticKVCache",
    "TransformerBlock",
    "apply_rope",
    "gather_count_embedding",
    "mix_cartridge_packs",
    "normalized_log_rate",
    "precompute_rope_cache",
    "repeat_kv",
]
