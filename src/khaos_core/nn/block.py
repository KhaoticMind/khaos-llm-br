"""Bloco Transformer *Pre-Norm* reutilizável com `KV-Cache` e `QK-Norm` (`v2`, `v3`+).

Conecta `RMSNorm` + `CausalSelfAttention` + `LlamaMLP` (SwiGLU reutilizado direto do `v1`):
    1. x = x + self_attn(input_layernorm(x), cos, sin, kv_cache=..., layer_idx=..., start_pos=...)
    2. x = x + mlp(post_attention_layernorm(x))
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from khaos_core.nn.attention import CausalSelfAttention
from khaos_core.nn.kv_cache import StaticKVCache
from llama_khaos.model.mlp import LlamaMLP
from llama_khaos.model.rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    """Um bloco Transformer completo (Atenção Causal GQA + QK-Norm + KV-Cache + MLP SwiGLU)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        rms_norm_eps: float = 1e-5,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = CausalSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            rms_norm_eps=rms_norm_eps,
            use_qk_norm=use_qk_norm,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        mlp_cfg = SimpleNamespace(hidden_size=hidden_size, intermediate_size=intermediate_size)
        self.mlp = LlamaMLP(mlp_cfg)  # type: ignore[arg-type]

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        kv_cache: StaticKVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Processa `[B, T_q, d] -> [B, T_q, d]` com passagem opcional de `StaticKVCache`."""
        x = x + self.self_attn(
            self.input_layernorm(x),
            cos,
            sin,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            start_pos=start_pos,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x
