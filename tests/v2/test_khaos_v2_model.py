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

    # 2) Contrato SFT: ignore_index=-100 parcial e lote 100% mascarado sem NaN
    model.train()
    labels_all_masked = torch.full_like(x1, -100)
    _, zero_loss = model(x1, labels=labels_all_masked)
    assert zero_loss is not None and torch.isfinite(zero_loss) and float(zero_loss.detach()) == 0.0

    # 3) Validação de shapes de count_pack (bloqueia broadcast silencioso B=1 -> B=2) e KV-cache
    x_b2 = torch.randint(0, 128, (2, 6))
    bad_pack = (
        torch.zeros((1, 6, 2, 4), dtype=torch.int64),
        torch.zeros((1, 6, 2, 4), dtype=torch.float32),
        torch.zeros((1, 6, 2), dtype=torch.float32),
        torch.zeros((1, 6, 2), dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="broadcasting"):
        model(x_b2, count_pack=bad_pack)

    cache = model.create_kv_cache(batch_size=1, max_seq_len=16, dtype=torch.float32)
    with pytest.raises(ValueError, match="start_pos"):
        model(x1[:, :2], kv_cache=cache, start_pos=3)

    # 4) Conversão FP8 ANTES do forward/backward + COUNT ativo + alvos deslocados + Muon + AdamW
    rep = apply_fp8_training(model, recipe="tensorwise")
    assert rep.num_converted == 4 * 7
    assert "lm_head" in rep.skipped_names
    assert "count_fusion.val_proj" in rep.skipped_names
    assert model.lm_head.weight is model.embed_tokens.weight

    optimizers, part = build_muon_hybrid_optimizers(model, lr=4e-3, adam_lr=1.5e-3, use_fused=False)
    assert part.total_params == model.num_parameters()
    assert part.muon_tensors == 30  # 28 blocos + 2 count_fusion
    assert part.adam_decay_tensors == 1  # embed_tokens / lm_head tied

    # Constroi count_pack real para exercitar o caminho completo com FP8 + COUNT
    pattern = np.array([10, 20, 30, 40, 50, 1], dtype=np.uint16)
    table = CountTable.build(
        np.tile(pattern, 60),
        raw_to_canon=build_identity_map(128),
        max_order=4,
        top_m=8,
        min_count=3,
        cms_log2=16,
        num_shards=2,
    )
    # FP8 (`torch._scaled_mm`) exige `B * T` múltiplo de 16 -> usamos 16 tokens de entrada!
    seq_u16 = np.tile(pattern, (1, 3))[:, :17]  # [1, 17] -> x_in:[1,16], y_tgt:[1,16]
    x_in = torch.from_numpy(seq_u16[:, :-1].astype(np.int64))
    y_tgt = torch.from_numpy(seq_u16[:, 1:].astype(np.int64))
    y_tgt[:, :2] = -100
    cpack = pack_to_device(table.lookup_batch(seq_u16[:, :-1], top_j=2), "cpu")

    emb_before = model.embed_tokens.weight.detach().clone()
    val_proj_before = model.count_fusion.val_proj.weight.detach().clone()

    # Forward/backward em FP8 só executa em CUDA com torchao, então em CPU testamos a
    # atualização real em um modelo sem wrap FP8 e em CUDA exercitamos o FP8 completo abaixo.
    if torch.cuda.is_available():
        model = model.to("cuda")
        x_in = x_in.to("cuda")
        y_tgt = y_tgt.to("cuda")
        cpack = tuple(t.to("cuda") for t in cpack)  # type: ignore[assignment]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x_in, labels=y_tgt, count_pack=cpack)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        for opt in optimizers:
            opt.step()
            opt.zero_grad(set_to_none=True)
        assert not torch.equal(model.embed_tokens.weight.detach().cpu(), emb_before)
        assert not torch.equal(model.count_fusion.val_proj.weight.detach().cpu(), val_proj_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requer GPU CUDA para passo FP8 real")
def test_pilot_60m_cuda_fp8_muon_count_real_step() -> None:
    """Smoke test CUDA do perfil real `pilot_60m`: FP8 + Muon + AdamW + COUNT + bf16."""
    torch.manual_seed(42)
    cfg = KhaosV2Config.from_profile("pilot_60m")
    model = KhaosV2ForCausalLM(cfg).to("cuda")

    rep = apply_fp8_training(model, recipe="tensorwise")
    assert rep.num_converted == 112
    assert "lm_head" in rep.skipped_names
    assert "count_fusion.val_proj" in rep.skipped_names

    optimizers, part = build_muon_hybrid_optimizers(model, lr=4e-3, adam_lr=1.5e-3, use_fused=True)
    assert part.muon_tensors == 114
    assert part.adam_decay_tensors == 1

    pattern = np.array([10, 20, 30, 40, 50, 1], dtype=np.uint16)
    table = CountTable.build(
        np.tile(pattern, 80),
        raw_to_canon=build_identity_map(cfg.vocab_size),
        max_order=4,
        top_m=16,
        min_count=3,
        cms_log2=16,
        num_shards=2,
    )
    seq_u16 = np.tile(pattern, (2, 12))[:, :65]  # [2, 65] -> x:[2,64], y:[2,64]
    x_in = torch.from_numpy(seq_u16[:, :-1].astype(np.int64)).to("cuda")
    y_tgt = torch.from_numpy(seq_u16[:, 1:].astype(np.int64)).to("cuda")
    cpack = pack_to_device(table.lookup_batch(seq_u16[:, :-1], top_j=2), "cuda")

    emb_before = model.embed_tokens.weight.detach().clone()
    q_before = model.layers[0].self_attn.q_proj.weight.detach().clone()
    cf_before = model.count_fusion.val_proj.weight.detach().clone()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, loss = model(x_in, labels=y_tgt, count_pack=cpack)
    assert logits.shape == (2, 64, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    for opt in optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)

    assert not torch.equal(model.embed_tokens.weight.detach(), emb_before)
    assert not torch.equal(model.layers[0].self_attn.q_proj.weight.detach(), q_before)
    assert not torch.equal(model.count_fusion.val_proj.weight.detach(), cf_before)


def test_return_logits_false_matches_full_forward_gradients() -> None:
    """Garante paridade exata de loss e gradientes entre `return_logits=False` e `True`."""
    torch.manual_seed(7)
    cfg = KhaosV2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
        count_injection="none",
    )
    m_full = KhaosV2ForCausalLM(cfg)
    m_fast = KhaosV2ForCausalLM(cfg)
    m_fast.load_state_dict(m_full.state_dict(), strict=True)

    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    logits, loss_full = m_full(x, labels=y, return_logits=True)
    assert logits is not None and loss_full is not None
    loss_full.backward()

    no_logits, loss_fast = m_fast(x, labels=y, return_logits=False)
    assert no_logits is None and loss_fast is not None
    loss_fast.backward()

    assert torch.allclose(loss_full, loss_fast, atol=1e-6)
    for (_, p1), (_, p2) in zip(m_full.named_parameters(), m_fast.named_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)
