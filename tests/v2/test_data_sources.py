"""Testes unitários do manifesto e download em streaming das fontes da `Khaos-v2`."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from khaos_core.data import (
    load_v2_manifest,
    normalize_raw_text,
    stream_texts_to_parquet_shards,
)

ROOT = Path(__file__).resolve().parents[2]


def test_v2_manifest_valid_and_balanced() -> None:
    manifest = load_v2_manifest(ROOT / "configs/v2/datasets_manifest.json")
    w = manifest["mixture_weights"]
    assert w["pt_br"] == 0.55
    assert w["python"] == 0.30
    assert w["en_tech"] == 0.15
    assert "google-research-datasets/mbpp" in manifest["eval_excluded_benchmarks"]
    assert "NOVA-vision-language/calame-pt" in manifest["eval_excluded_benchmarks"]
    for name, src in manifest["sources"].items():
        assert src.get("license"), f"Licença ausente em {name}"
        assert src.get("text_column"), f"text_column ausente em {name}"


def test_normalize_raw_text_preserves_python_indentation() -> None:
    code = "    def soma(a: int, b: int) -> int:\r\n        return a + b   \r\n"
    cleaned = normalize_raw_text(code, min_chars=10, preserve_leading_indent=True)
    assert cleaned is not None
    assert cleaned.startswith("    def soma")
    assert "\r" not in cleaned
    assert not cleaned.endswith(" ")

    # Textos curtos demais ou vazios são descartados
    assert normalize_raw_text("   \n\n  ", min_chars=5) is None
    assert normalize_raw_text("curto", min_chars=20) is None


def test_stream_texts_to_parquet_shards_and_cache_reuse(tmp_path: Path) -> None:
    docs = [f"    def fn_{i}(x):\n        return x + {i}\n" * 4 for i in range(40)]
    out_dir = tmp_path / "py_shards"

    stats1 = stream_texts_to_parquet_shards(
        docs,
        out_dir,
        target_bytes=2000,
        shard_raw_bytes=900,
        min_chars=20,
        preserve_leading_indent=True,
        source_meta={"hf_dataset": "mock/py"},
    )
    assert stats1["reused_cache"] is False
    assert stats1["raw_bytes"] >= 2000
    assert len(stats1["shards"]) >= 2

    # Verifica leitura real do Parquet zstd e preservação de indentação
    first_tbl = pq.read_table(out_dir / stats1["shards"][0])
    assert first_tbl.column_names == ["text"]
    assert first_tbl["text"][0].as_py().startswith("    def fn_0")

    # Segunda chamada com mesmo target_bytes deve reaproveitar cache sem regravar
    stats2 = stream_texts_to_parquet_shards(
        iter(()),
        out_dir,
        target_bytes=2000,
    )
    assert stats2["reused_cache"] is True
    assert stats2["docs"] == stats1["docs"]
