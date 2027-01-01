"""Testes unitários do tokenizador oficial `Regex-BPE 32.768` (`src/khaos_core/tokenizer/`)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from khaos_core.tokenizer import (
    V2_SPECIAL_TOKENS,
    audit_v2_tokenizer,
    build_v2_bpe_tokenizer,
    train_v2_tokenizer,
)


def test_pretokenizer_regex_handles_digits_indentation_diacritics_and_json() -> None:
    tok = build_v2_bpe_tokenizer()
    pre = tok.pre_tokenizer.pre_tokenize_str

    # 1) Dígitos isolados 1 a 1 (`\p{N}`)
    num_chunks = [c for c, _ in pre("ano 2026")]
    assert num_chunks[-4:] == ["2", "0", "2", "6"]

    # 2) Indentação Python preservada em bloco único (4 e 8 espaços)
    py_chunks = [c for c, _ in pre("    def soma(a):\n        return a")]
    assert py_chunks[0] == "ĠĠĠĠ"
    assert "ĠĠĠĠĠĠĠĠ" in py_chunks

    # 3) Palavra acentuada PT-BR intacta (incluindo acento combinante NFD)
    pt_chunks = [c for c, _ in pre("coração e inteligência")]
    assert any("intelig" in c for c in pt_chunks)

    # 4) Aspas JSON não grudam na palavra da chave
    json_chunks = [c for c, _ in pre('{"projeto": 2026}')]
    assert "projeto" in json_chunks
    assert json_chunks[-5:-1] == ["2", "0", "2", "6"]


def test_train_and_audit_v2_tokenizer_roundtrip(tmp_path: Path) -> None:
    pt_pq = tmp_path / "pt.parquet"
    py_pq = tmp_path / "py.parquet"
    pq.write_table(
        pa.table(
            {
                "text": [
                    "A inteligência artificial em português do Brasil avança em 2026 com "
                    "modelos compactos e abertos treinados localmente."
                ]
                * 30
            }
        ),
        pt_pq,
    )
    pq.write_table(
        pa.table(
            {
                "text": [
                    "    def calcular_media(valores: list[float]) -> float:\n"
                    "        return sum(valores) / max(1, len(valores))\n"
                ]
                * 30
            }
        ),
        py_pq,
    )

    manifest = {
        "schema_version": "1.0",
        "mixture_weights": {"pt_br": 0.6, "python": 0.4},
        "presets": {"tokenizer": {"target_bytes": {"pt": 50_000, "py": 50_000}}},
        "sources": {
            "pt": {
                "group": "pt_br",
                "origin": "local",
                "local_paths": [str(pt_pq.name)],
                "text_column": "text",
                "min_chars": 20,
            },
            "py": {
                "group": "python",
                "origin": "local",
                "local_paths": [str(py_pq.name)],
                "text_column": "text",
                "min_chars": 20,
            },
        },
        "eval_excluded_benchmarks": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "tok_out"
    tok, meta = train_v2_tokenizer(manifest_path, tmp_path, out_dir, vocab_size=512)

    assert (out_dir / "tokenizer.json").exists()
    assert (out_dir / "metadata.json").exists()
    assert meta["vocab_size"] <= 512
    assert meta["tokenizer_sha256"]

    # Todos os 12 tokens especiais registrados como tokens únicos
    for sp in V2_SPECIAL_TOKENS:
        tid = tok.token_to_id(sp)
        assert tid is not None, f"Token especial ausente: {sp}"

    # Round-trip UTF-8 100% exato (PT-BR acentuado + Python indentado + JSON + números)
    samples = [
        "Olá, São Paulo! Em 2026: R$ 1.500,00.",
        "    def f(x: int) -> int:\n        return x * 2\n",
        '{"chave": "valor", "numero": 2026}',
    ]
    for s in samples:
        assert tok.decode(tok.encode(s).ids, skip_special_tokens=False) == s

    audit = audit_v2_tokenizer(tok, {"sample": samples})
    assert audit["round_trip_pct"] == 100.0
    assert audit["probes"]["indent4_tokens"] == 1
    assert len(audit["probes"]["digits_2026_tokens"]) == 4
