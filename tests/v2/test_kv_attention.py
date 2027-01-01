"""Testes unitários de `StaticKVCache`, `CausalSelfAttention` (`QK-Norm`) e `TransformerBlock`."""

from __future__ import annotations

import pytest
import torch

from khaos_core.nn import (
    CausalSelfAttention,
    StaticKVCache,
    TransformerBlock,
    precompute_rope_cache,
)


@pytest.mark.parametrize("use_qk_norm", [True, False])
def test_attention_kv_cache_exact_parity_prefill_decode_and_chunked(use_qk_norm: bool) -> None:
    torch.manual_seed(42)
    bsz, seq_len, d, n_q, n_kv = 2, 12, 64, 4, 2
    head_dim = d // n_q
    cos, sin = precompute_rope_cache(head_dim=head_dim, max_seq_len=32)

    attn = CausalSelfAttention(
        hidden_size=d,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        use_qk_norm=use_qk_norm,
    ).eval()
    x = torch.randn(bsz, seq_len, d)

    # 1) Referência: forward completo sem cache
    with torch.no_grad():
        ref = attn(x, cos[:seq_len], sin[:seq_len])

        # 2) Prefill (6 tokens) + decode token-a-token (6 tokens)
        cache = StaticKVCache(
            num_layers=1,
            batch_size=bsz,
            num_kv_heads=n_kv,
            max_seq_len=32,
            head_dim=head_dim,
            dtype=torch.float32,
        )
        out_pre = attn(x[:, :6], cos[:6], sin[:6], kv_cache=cache, layer_idx=0, start_pos=0)
        cache.advance(6)
        outs = [out_pre]
        for t in range(6, seq_len):
            o_t = attn(
                x[:, t : t + 1],
                cos[t : t + 1],
                sin[t : t + 1],
                kv_cache=cache,
                layer_idx=0,
                start_pos=t,
            )
            cache.advance(1)
            outs.append(o_t)
        inc_out = torch.cat(outs, dim=1)
        torch.testing.assert_close(inc_out, ref, atol=1e-5, rtol=1e-5)

        # 3) Chunked prefill (4 + 4 + 4 tokens) após reset()
        cache.reset()
        assert cache.seq_len == 0
        chunks = []
        for st in (0, 4, 8):
            o_c = attn(
                x[:, st : st + 4],
                cos[st : st + 4],
                sin[st : st + 4],
                kv_cache=cache,
                layer_idx=0,
                start_pos=st,
            )
            cache.advance(4)
            chunks.append(o_c)
        chunk_out = torch.cat(chunks, dim=1)
        torch.testing.assert_close(chunk_out, ref, atol=1e-5, rtol=1e-5)


def test_transformer_block_causality_and_qk_norm_param_count() -> None:
    torch.manual_seed(7)
    d, d_ff, n_q, n_kv = 64, 128, 4, 2
    head_dim = d // n_q
    cos, sin = precompute_rope_cache(head_dim=head_dim, max_seq_len=16)

    blk_qk = TransformerBlock(
        hidden_size=d,
        intermediate_size=d_ff,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        use_qk_norm=True,
    ).eval()
    blk_no = TransformerBlock(
        hidden_size=d,
        intermediate_size=d_ff,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        use_qk_norm=False,
    ).eval()

    # QK-Norm adiciona exatamente 2 * head_dim parâmetros (q_norm + k_norm)
    p_qk = sum(p.numel() for p in blk_qk.parameters())
    p_no = sum(p.numel() for p in blk_no.parameters())
    assert p_qk - p_no == 2 * head_dim

    # Prova de causalidade: alterar token futuro t=5 NÃO pode alterar saídas 0..4
    x1 = torch.randn(1, 8, d)
    x2 = x1.clone()
    x2[:, 5:, :] += 5.0
    with torch.no_grad():
        y1 = blk_qk(x1, cos[:8], sin[:8])
        y2 = blk_qk(x2, cos[:8], sin[:8])
    torch.testing.assert_close(y1[:, :5, :], y2[:, :5, :], atol=1e-6, rtol=1e-6)
    assert (y1[:, 5:, :] - y2[:, 5:, :]).abs().max() > 1e-3


def test_static_kv_cache_overflow_and_memory_accounting() -> None:
    cache = StaticKVCache(
        num_layers=2,
        batch_size=4,
        num_kv_heads=2,
        max_seq_len=8,
        head_dim=16,
        dtype=torch.float32,
    )
    assert cache.memory_mib > 0.0
    k = torch.randn(4, 2, 5, 16)
    v = torch.randn(4, 2, 5, 16)
    cache.update(0, k, v, start_pos=0)
    with pytest.raises(ValueError, match="escrita contígua"):
        cache.update(0, k, v, start_pos=5)
    cache.advance(5)
    with pytest.raises(ValueError, match="excedeu max_seq_len"):
        cache.update(0, k, v, start_pos=5)
