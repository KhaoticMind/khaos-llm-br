"""Testes unitários de normalização de confiança e mistura multi-cartucho (`khaos_core.nn`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from khaos_core.nn import (
    CountFusionModule,
    mix_cartridge_packs,
    normalized_log_rate,
)


def _dummy_pack(
    tok_id: int,
    weight: float,
    log_cnt: float,
    order: int,
    *,
    bsz: int = 1,
    seq: int = 2,
    top_j: int = 2,
    top_m: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.zeros((bsz, seq, top_j, top_m), dtype=np.uint16)
    w = np.zeros((bsz, seq, top_j, top_m), dtype=np.float32)
    lc = np.zeros((bsz, seq, top_j), dtype=np.float32)
    ord_ = np.zeros((bsz, seq, top_j), dtype=np.uint8)
    if order > 0:
        ids[..., 0, 0] = tok_id
        w[..., 0, 0] = weight
        lc[..., 0] = log_cnt
        ord_[..., 0] = order
    return ids, w, lc, ord_


def test_normalized_log_rate_invariants() -> None:
    arr = np.array([0.0, np.log1p(10.0), np.log1p(100.0)], dtype=np.float32)

    # Identidade quando corpus_tokens == ref_tokens
    ident = normalized_log_rate(arr, corpus_tokens=600_000_000.0, ref_tokens=600_000_000.0)
    np.testing.assert_allclose(ident, arr, rtol=1e-6, atol=1e-6)

    # Zero (sem hit) permanece exatamente zero
    scaled = normalized_log_rate(arr, corpus_tokens=6_000_000.0, ref_tokens=600_000_000.0)
    assert scaled[0] == 0.0
    # 10 ocorrências em 6M tokens == 1000 ocorrências em 600M tokens
    assert scaled[1] == pytest.approx(np.log1p(1000.0), rel=1e-5)


def test_mix_cartridge_packs_dynamic_favors_longer_order_and_handles_missing() -> None:
    # Cartucho geral: ordem 1, count=100 em 600M
    gv = _dummy_pack(tok_id=10, weight=1.0, log_cnt=float(np.log1p(100.0)), order=1)
    # Cartucho Python: ordem 4, count=10 em 6M (= 1000 em 600M!)
    py = _dummy_pack(tok_id=20, weight=1.0, log_cnt=float(np.log1p(10.0)), order=4)

    ids, w, conf, ord_ = mix_cartridge_packs(
        [gv, py],
        [600_000_000.0, 6_000_000.0],
        policy="dynamic",
        ref_tokens=600_000_000.0,
        order_bonus=1.5,
        temperature=1.0,
    )
    assert ids.shape == (1, 2, 4, 4)
    assert w.shape == (1, 2, 4, 4)
    assert ord_[0, 0, 0] == 4
    # Peso do cartucho Python (índices J=2..3) deve dominar amplamente (> 0.98)
    w_gv = float(w[0, 0, :2].sum())
    w_py = float(w[0, 0, 2:].sum())
    assert w_py > 0.98
    assert w_gv + w_py == pytest.approx(1.0, abs=1e-5)
    assert conf[0, 0, 0] > np.log1p(500.0)

    # Quando um cartucho não tem hit (order=0), o outro recebe peso 1.0 integral
    miss = _dummy_pack(tok_id=0, weight=0.0, log_cnt=0.0, order=0)
    _, w_fb, _, ord_fb = mix_cartridge_packs(
        [gv, miss],
        [600_000_000.0, 6_000_000.0],
        policy="dynamic",
        ref_tokens=600_000_000.0,
    )
    assert float(w_fb[0, 0, :2].sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(w_fb[0, 0, 2:].sum()) == pytest.approx(0.0, abs=1e-6)
    assert ord_fb[0, 0, 0] == 1


def test_mix_cartridge_packs_supports_three_cartridges_fixed_and_backoff() -> None:
    c0 = _dummy_pack(tok_id=1, weight=1.0, log_cnt=4.0, order=2)
    c1 = _dummy_pack(tok_id=2, weight=1.0, log_cnt=4.0, order=2)
    c2 = _dummy_pack(tok_id=3, weight=1.0, log_cnt=4.0, order=3)

    _, w_fix, _, _ = mix_cartridge_packs(
        [c0, c1, c2], policy="fixed", fixed_weights=[0.2, 0.3, 0.5]
    )
    assert float(w_fix[0, 0, :2].sum()) == pytest.approx(0.2, abs=1e-5)
    assert float(w_fix[0, 0, 2:4].sum()) == pytest.approx(0.3, abs=1e-5)
    assert float(w_fix[0, 0, 4:6].sum()) == pytest.approx(0.5, abs=1e-5)

    _, w_bo, _, ord_bo = mix_cartridge_packs([c0, c1, c2], policy="backoff")
    assert ord_bo[0, 0, 0] == 3
    assert float(w_bo[0, 0, 4:6].sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(w_bo[0, 0, :4].sum()) == pytest.approx(0.0, abs=1e-6)


def test_count_fusion_module_stop_grad_and_zero_hit() -> None:
    torch.manual_seed(0)
    mod = CountFusionModule(hidden_size=32, injection="post_prelude", table_dropout=0.0)
    h = torch.randn(2, 4, 32, requires_grad=True)
    lm_w = torch.randn(64, 32, requires_grad=True)

    # Sem hit -> saída idêntica a h
    miss = _dummy_pack(tok_id=0, weight=0.0, log_cnt=0.0, order=0, bsz=2, seq=4)
    pack_miss = tuple(torch.from_numpy(a) for a in miss)
    out_miss = mod(h, lm_w, pack_miss)
    torch.testing.assert_close(out_miss, h)

    # Com hit -> gradiente flui para h e para mod, mas NÃO para lm_w (stop-grad!)
    hit = _dummy_pack(tok_id=7, weight=1.0, log_cnt=5.0, order=3, bsz=2, seq=4)
    pack_hit = tuple(torch.from_numpy(a) for a in hit)
    out_hit = mod(h, lm_w, pack_hit)
    out_hit.sum().backward()
    assert h.grad is not None and h.grad.abs().sum() > 0
    assert lm_w.grad is None
