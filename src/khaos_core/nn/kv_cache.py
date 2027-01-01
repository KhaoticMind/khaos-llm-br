"""KV-Cache estático pré-alocado por camada para inferência rápida e rollouts em lote (`v2+`).

Diferente do `Khaos-v1` (onde o `llama.cpp` cuidava do cache), a `Khaos-v2` executa inferência
no próprio runtime PyTorch (para integrar o lookup `COUNT` em tempo real). Sem `KV-cache`,
gerar `T` tokens teria custo `O(T²)` por recomputar todo o prefixo a cada passo.

O `StaticKVCache` pré-aloca uma única vez `[B, num_kv_heads, max_seq_len, head_dim]` por camada:
- zero realocação de memória na GPU durante o *decode* token-a-token;
- compatível com `torch.compile`, `bf16`/`fp32` e geração em lote (ex.: `G = 8` no GRPO).
"""

from __future__ import annotations

import torch


class StaticKVCache:
    """Buffer estático de chaves (`K`) e valores (`V`) indexado por camada."""

    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self._k: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self._v: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self._seq_len: int = 0

    @property
    def seq_len(self) -> int:
        """Quantidade de posições já preenchidas no cache."""
        return self._seq_len

    @property
    def memory_mib(self) -> float:
        """Memória total alocada pelo cache (K + V em todas as camadas) em MiB."""
        elem_bytes = self._k[0].element_size()
        total_elems = (
            2
            * self.num_layers
            * self.batch_size
            * self.num_kv_heads
            * self.max_seq_len
            * self.head_dim
        )
        return (total_elems * elem_bytes) / (1024 * 1024)

    def reset(self) -> None:
        """Zera o ponteiro de comprimento sem realocar os tensores em VRAM."""
        self._seq_len = 0

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grava `k, v` (`[B, n_kv, T_new, head_dim]`) em `start_pos` e retorna vistas `[:end]`."""
        if start_pos != self._seq_len:
            raise ValueError(
                f"StaticKVCache exige escrita contígua: start_pos={start_pos} != "
                f"cache.seq_len={self._seq_len}."
            )
        if k.shape != v.shape or k.size(0) != self.batch_size or k.size(1) != self.num_kv_heads:
            raise ValueError(
                f"Shape de K/V incompatível com o cache: K={tuple(k.shape)}, V={tuple(v.shape)}, "
                f"esperado B={self.batch_size}, n_kv={self.num_kv_heads}."
            )
        t_new = k.size(2)
        end_pos = start_pos + t_new
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"KV-cache excedeu max_seq_len={self.max_seq_len} (start={start_pos}, new={t_new})."
            )
        k_buf = self._k[layer_idx]
        v_buf = self._v[layer_idx]
        k_buf[:, :, start_pos:end_pos, :] = k.to(dtype=k_buf.dtype)
        v_buf[:, :, start_pos:end_pos, :] = v.to(dtype=v_buf.dtype)
        return k_buf[:, :, :end_pos, :], v_buf[:, :, :end_pos, :]

    def advance(self, n_tokens: int) -> None:
        """Avança o ponteiro `seq_len` após todas as camadas processarem `n_tokens`."""
        nxt = self._seq_len + n_tokens
        if nxt > self.max_seq_len:
            raise ValueError(f"advance({n_tokens}) excedeu max_seq_len={self.max_seq_len}.")
        self._seq_len = nxt
