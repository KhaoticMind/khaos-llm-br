"""Testes unitários do motor C++17 `COUNT` e `KFoldCountPrefetcher` (`khaos_core.memory`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from khaos_core.memory import (
    CountTable,
    KFoldCountPrefetcher,
    build_identity_map,
    mix_cartridge_packs,
    pack_to_device,
)


def _make_synthetic_corpus(n_repeats: int = 200) -> np.ndarray:
    # Padrão determinístico fácil de verificar: [10, 20, 30, 40, 1] repetido
    pattern = np.array([10, 20, 30, 40, 50, 1], dtype=np.uint16)
    return np.tile(pattern, n_repeats)


def test_count_table_build_save_load_and_lookup_last_parity(tmp_path: Path) -> None:
    corpus = _make_synthetic_corpus(n_repeats=150)
    cmap = build_identity_map(32_768)

    table = CountTable.build(
        corpus,
        raw_to_canon=cmap,
        max_order=4,
        top_m=8,
        min_count=3,
        max_keys=10_000,
        cms_log2=16,
        num_shards=2,
    )
    assert table.num_keys > 0
    assert table.corpus_tokens == len(corpus)
    assert table.total_ram_mib >= table.payload_mib > 0.0

    # Persistência em .npz preserva corpus_tokens, max_order, top_m e num_keys
    npz_path = tmp_path / "mini_count.npz"
    table.save(npz_path)
    loaded = CountTable.load(npz_path)
    assert loaded.num_keys == table.num_keys
    assert loaded.corpus_tokens == table.corpus_tokens
    assert loaded.max_order == 4
    assert loaded.top_m == 8

    # Paridade bit-a-bit entre lookup_batch e lookup_last (com normalização ativa!)
    seq = np.array([[10, 20, 30, 40]], dtype=np.uint16)
    b_ids, b_w, b_lc, b_ord = loaded.lookup_batch(seq, top_j=2, normalize_conf=True)
    l_ids, l_w, l_lc, l_ord = loaded.lookup_last(seq[0], top_j=2, normalize_conf=True)

    np.testing.assert_array_equal(b_ids[:, -1:], l_ids)
    np.testing.assert_allclose(b_w[:, -1:], l_w, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b_lc[:, -1:], l_lc, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(b_ord[:, -1:], l_ord)

    # Após [10, 20, 30, 40], o próximo token previsto com maior peso deve ser 50 (ordem 4)
    assert int(l_ord[0, 0, 0]) == 4
    assert int(l_ids[0, 0, 0, 0]) == 50


def test_count_table_out_of_fold_exclusion_prevents_leakage() -> None:
    # Metade A usa tokens [100..104]; Metade B usa tokens exclusivos [200..204]
    part_a = np.tile(np.array([100, 101, 102, 103, 104, 1], dtype=np.uint16), 80)
    part_b = np.tile(np.array([200, 201, 202, 203, 204, 1], dtype=np.uint16), 80)
    full = np.concatenate([part_a, part_b])
    cmap = build_identity_map(1024)

    # Excluindo exatamente a faixa de part_b, nenhum n-grama de part_b pode existir na tabela
    table = CountTable.build(
        full,
        raw_to_canon=cmap,
        max_order=4,
        top_m=8,
        min_count=3,
        max_keys=10_000,
        excl_start=len(part_a),
        excl_end=len(full),
        cms_log2=16,
        num_shards=2,
    )
    assert table.corpus_tokens == len(part_a)

    _, _, _, ord_a = table.lookup_last(np.array([100, 101, 102, 103], dtype=np.uint16))
    _, _, _, ord_b = table.lookup_last(np.array([200, 201, 202, 203], dtype=np.uint16))
    assert int(ord_a[0, 0, 0]) == 4
    assert int(ord_b[0, 0, 0]) == 0


def test_kfold_prefetcher_and_pack_to_device_modes() -> None:
    corpus = _make_synthetic_corpus(n_repeats=200)
    cmap = build_identity_map(1024)
    half = len(corpus) // 2
    folds = [
        CountTable.build(
            corpus,
            raw_to_canon=cmap,
            max_order=4,
            top_m=8,
            min_count=3,
            excl_start=0,
            excl_end=half,
            cms_log2=16,
            num_shards=2,
        ),
        CountTable.build(
            corpus,
            raw_to_canon=cmap,
            max_order=4,
            top_m=8,
            min_count=3,
            excl_start=half,
            excl_end=len(corpus),
            cms_log2=16,
            num_shards=2,
        ),
    ]

    with KFoldCountPrefetcher(
        corpus,
        folds,
        batch_size=2,
        seq_len=16,
        seed=7,
        pin_memory=False,
    ) as pf:
        x, y, cpack = pf.next_batch("cpu")
        assert x.shape == (2, 16)
        assert y.shape == (2, 16)
        assert cpack[0].shape == (2, 16, 2, 8)
        assert cpack[2].shape == (2, 16, 2)

    raw_pack = folds[0].lookup_batch(
        np.array([[10, 20, 30, 40], [20, 30, 40, 50]], dtype=np.uint16)
    )
    assert pack_to_device(raw_pack, "cpu", mode="off") is None
    on_pack = pack_to_device(raw_pack, "cpu", mode="on")
    shuf_pack = pack_to_device(raw_pack, "cpu", mode="shuffled")
    assert on_pack is not None and shuf_pack is not None
    assert on_pack[0].shape == shuf_pack[0].shape
    # Shuffled em B=2 troca as sequências entre si (100% causal, sem vazar futuro!)
    assert np.array_equal(shuf_pack[0][0].numpy(), on_pack[0][1].numpy())
    assert np.array_equal(shuf_pack[0][1].numpy(), on_pack[0][0].numpy())
    with pytest.raises(ValueError, match="mode inválido"):
        pack_to_device(raw_pack, "cpu", mode="invalid")

    # Inversão acidental de fold_0 / fold_1 deve ser rejeitada imediatamente!
    with pytest.raises(ValueError, match="incompatível com o quadrante"):
        KFoldCountPrefetcher(
            corpus, [folds[1], folds[0]], batch_size=2, seq_len=16, pin_memory=False
        )

    # Tabela pertencente a outro train.bin deve ser rejeitada pelo fingerprint!
    other_corpus = np.flip(corpus).copy()
    with pytest.raises(ValueError, match="pertence a outro train.bin"):
        KFoldCountPrefetcher(other_corpus, folds, batch_size=2, seq_len=16, pin_memory=False)


def test_ctypes_validation_worker_error_and_mix_no_double_norm(tmp_path: Path) -> None:
    corpus = _make_synthetic_corpus(n_repeats=100)
    cmap = build_identity_map(256)
    with pytest.raises(ValueError, match="max_order"):
        CountTable.build(corpus, raw_to_canon=cmap, max_order=9, cms_log2=16, num_shards=2)

    tbl = CountTable.build(
        corpus, raw_to_canon=cmap, max_order=4, top_m=8, cms_log2=16, num_shards=2
    )
    npz = tmp_path / "prov.npz"
    tbl.save(npz)
    loaded = CountTable.load(npz)
    assert loaded.source_fingerprint == tbl.source_fingerprint
    assert loaded.source_tokens == len(corpus)

    with pytest.raises(ValueError, match="top_j"):
        loaded.lookup_batch(np.array([[10, 20]], dtype=np.uint16), top_j=9)
    with pytest.raises(ValueError, match="mesmo shape"):
        loaded.diagnose(
            np.array([[10, 20]], dtype=np.uint16), np.array([[20, 30, 40]], dtype=np.uint16)
        )
    with pytest.raises(ValueError, match="Buffer 'tok_ids' inválido"):
        loaded.lookup_last(
            np.array([10, 20], dtype=np.uint16),
            top_j=2,
            buffers=(
                np.empty((1, 1, 2, 4), dtype=np.uint16),  # top_m errado!
                np.empty((1, 1, 2, 8), dtype=np.float32),
                np.empty((1, 1, 2), dtype=np.float32),
                np.empty((1, 1, 2), dtype=np.uint8),
            ),
        )

    # `already_normalized=True` impede normalização dupla quando pack já veio normalizado
    norm_pack = loaded.lookup_batch(
        np.array([[10, 20, 30, 40]], dtype=np.uint16), normalize_conf=True
    )
    mixed = mix_cartridge_packs(
        [norm_pack], corpus_tokens=[loaded.corpus_tokens], already_normalized=True
    )
    np.testing.assert_allclose(mixed[2], norm_pack[2], rtol=1e-6, atol=1e-6)

    # Worker falhando deve propagar RuntimeError sem deadlock em `next_batch()`
    class _BrokenTable:
        source_fingerprint = ""
        excl_start = 0
        excl_end = 0

        def lookup_batch(self, *_args, **_kwargs):
            raise RuntimeError("falha simulada no worker")

    pf = KFoldCountPrefetcher(
        corpus,
        [_BrokenTable()],  # type: ignore[list-item]
        batch_size=2,
        seq_len=8,
        pin_memory=False,
        verify_provenance=False,
    )
    try:
        with pytest.raises(RuntimeError, match="Erro na thread"):
            pf.next_batch("cpu")
    finally:
        pf.close()
