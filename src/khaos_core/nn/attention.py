"""Atenção Causal com GQA, RoPE, `QK-Norm` e `StaticKVCache` (`src/khaos_core/nn/attention.py`).

Evolução direta do `LlamaAttention` do `v1` para o runtime próprio da `Khaos-v2`:
1. **`QK-Norm` (`use_qk_norm=True`):** aplica `RMSNorm(head_dim)` por cabeça em `Q` e `K`
   *antes* do `RoPE` (padrão Qwen3/4 e Gemma 3), evitando explosão de logits de atenção sob
   `LR` alto do `Muon` + `FP8` e em extensões de contexto.
2. **`StaticKVCache` opcional:** suporta treino sem cache (`kv_cache=None`), *prefill* completo
   (`start_pos=0`), *decode* 1-token (`q_len=1`, sem alocação de máscara) e *chunked prefill*
   (`q_len > 1, start_pos > 0`) com paridade exata contra o *forward* completo.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from khaos_core.nn.kv_cache import StaticKVCache
from llama_khaos.model.attention import repeat_kv
from llama_khaos.model.rmsnorm import RMSNorm
from llama_khaos.model.rope import apply_rope


class CausalSelfAttention(nn.Module):
    """Atenção Causal GQA + RoPE + `QK-Norm` opcional + `StaticKVCache`."""

    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        rms_norm_eps: float = 1e-5,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError("hidden_size deve ser divisível por num_attention_heads.")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("num_attention_heads deve ser divisível por num_key_value_heads.")

        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.num_kv_groups = num_attention_heads // num_key_value_heads
        self.use_qk_norm = use_qk_norm

        q_out_dim = self.num_heads * self.head_dim
        kv_out_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(hidden_size, q_out_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_out_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_out_dim, bias=False)
        self.o_proj = nn.Linear(q_out_dim, hidden_size, bias=False)

        if use_qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim, eps=rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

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
        """Executa Atenção Causal (`[B, T_q, d] -> [B, T_q, d]`) com ou sem `StaticKVCache`."""
        batch, q_len, _ = x.shape

        q = self.q_proj(x).view(batch, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm antes do RoPE: normaliza norma por cabeça preservando a rotação ortogonal
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v, start_pos)

        k_len = k.size(2)
        k_exp = repeat_kv(k, self.num_kv_groups)
        v_exp = repeat_kv(v, self.num_kv_groups)

        # 3 caminhos exatos para SDPA (zero máscara no treino e no decode 1-token!):
        if kv_cache is None or (start_pos == 0 and q_len == k_len):
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        elif q_len == 1:
            # Query única na última posição (`start_pos = k_len - 1`) enxerga todo o cache passado
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            # Chunked prefill (`q_len > 1`, `start_pos > 0`): query i vê chaves <= start_pos+i
            q_pos = torch.arange(start_pos, start_pos + q_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, k_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # [q_len, k_len] bool
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=causal_mask, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(batch, q_len, self.hidden_size)
        return self.o_proj(attn_out)
