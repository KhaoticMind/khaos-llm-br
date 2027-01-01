"""Testes unitários de `configs/v2/models.json`, `KhaosV2Config` e `KhaosV2ForCausalLM`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from khaos_core.memory import CountTable, build_identity_map, pack_to_device
from khaos_core.optim import apply_fp8_training, build_muon_hybrid_optimizers
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM


@pytest.mark.parametrize(
    ("profile", "expected_params"),
    [
        ("pilot_60m", 60_837_890),
        ("khaos_v2_150m", 152_210_946),
        ("khaos_v2_350m", 351_337_986),
    ],
)
def test_official_profiles_exact_parameter_counts(profile: str, expected_params: int) -> None:
    cfg = KhaosV2Config.from_profile(profile)
    with torch.device("meta"):
        model = KhaosV2ForCausalLM(cfg)
    assert model.num_parameters() == expected_params
    breakdown = model.parameter_breakdown()
    assert breakdown["total"] == expected_params
    assert model.lm_head.weight is model.embed_tokens.weight


def test_khaos_v2_kv_cache_plus_real_count_table_exact_parity() -> None:
    torch.manual_seed(42)
    cfg = KhaosV2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
        count_injection="post_prelude",
        count_prelude_layers=2,
        count_table_dropout=0.0,
    )
    model = KhaosV2ForCausalLM(cfg).eval()

    # Constrói uma tabela C++ real para validar COUNT + KV-cache juntos!
    pattern = np.array([10, 20, 30, 40, 50, 1], dtype=np.uint16)
    table = CountTable.build(
        np.tile(pattern, 100),
        raw_to_canon=build_identity_map(256),
        max_order=4,
        top_m=8,
        min_count=3,
        cms_log2=16,
        num_shards=2,
    )

    seq_u16 = np.array([[10, 20, 30, 40, 50, 1, 10, 20, 30, 40]], dtype=np.uint16)
    x = torch.from_numpy(seq_u16.astype(np.int64))

    with torch.no_grad():
        # 1) Referência: forward completo com lookup_batch
        full_pack = pack_to_device(table.lookup_batch(seq_u16, top_j=2), "cpu")
        ref_logits, _ = model(x, count_pack=full_pack)

        # 2) Incremental: prefill (5 tokens) + decode 1-token (5 tokens) com lookup_last!
        cache = model.create_kv_cache(batch_size=1, max_seq_len=32, dtype=torch.float32)
        pre_pack = pack_to_device(table.lookup_batch(seq_u16[:, :5], top_j=2), "cpu")
        out_pre, _ = model(x[:, :5], count_pack=pre_pack, kv_cache=cache, start_pos=0)
        cache.advance(5)

        outs = [out_pre]
        for t in range(5, seq_u16.shape[1]):
            last_pack = pack_to_device(table.lookup_last(seq_u16[0, : t + 1], top_j=2), "cpu")
            o_t, _ = model(x[:, t : t + 1], count_pack=last_pack, kv_cache=cache, start_pos=t)
            cache.advance(1)
            outs.append(o_t)

        inc_logits = torch.cat(outs, dim=1)
        torch.testing.assert_close(inc_logits, ref_logits, atol=1e-4, rtol=1e-4)


def test_khaos_v2_causality_sft_mask_fp8_and_muon_integration() -> None:
    torch.manual_seed(0)
    cfg = KhaosV2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
        count_injection="post_prelude",
        count_prelude_layers=2,
        count_table_dropout=0.0,
    )
    model = KhaosV2ForCausalLM(cfg)

    # 1) Causalidade (sem COUNT): mudar token futuro não altera logits anteriores
    x1 = torch.randint(0, 128, (1, 10))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % 128
    model.eval()
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    torch.testing.assert_close(l1[:, :6, :], l2[:, :6, :], atol=1e-5, rtol=1e-5)

    # 2) Loss com ignore_index=-100 (contrato SFT)
    model.train()
    labels = x1.clone()
    labels[:, :5] = -100
    _, loss = model(x1, labels=labels)
    assert loss is not None and torch.isfinite(loss)

    # 3) Integração com FP8 seguro: converte 4*7 = 28 Linears dos blocos e protege lm_head/count
    rep = apply_fp8_training(model, recipe="tensorwise")
    assert rep.num_converted == 4 * 7
    assert "lm_head" in rep.skipped_names
    assert "count_fusion.val_proj" in rep.skipped_names
    assert model.lm_head.weight is model.embed_tokens.weight

    # 4) Integração com Muon + AdamW: passo de otimização sem erro
    optimizers, part = build_muon_hybrid_optimizers(model, lr=4e-3, adam_lr=1.5e-3, use_fused=False)
    assert part.total_params == model.num_parameters()
    # 28 matrizes dos blocos + 2 do count_fusion = 30 matrizes no Muon!
    assert part.muon_tensors == 30
    assert part.adam_decay_tensors == 1  # embed_tokens / lm_head tied!
    loss.backward()
    for opt in optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)
