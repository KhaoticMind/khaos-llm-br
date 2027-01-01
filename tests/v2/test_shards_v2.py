"""Testes unitários da Etapa 10: dedup, descontaminação 13-gramas e shards v2 (`memmap`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import trainers

from khaos_core.data.dedup import (
    BenchmarkDecontaminator,
    ExactDocDeduplicator,
    extract_word_tokens,
    strip_python_comments_and_licenses,
)
from khaos_core.data.shards_v2 import build_v2_shards
from khaos_core.memory.table import CountTable, build_identity_map
from khaos_core.tokenizer.bpe_v2 import V2_SPECIAL_TOKENS, build_v2_bpe_tokenizer


def test_exact_doc_deduplicator_normalizes_whitespace() -> None:
    dedup = ExactDocDeduplicator()
    assert dedup.is_duplicate("Olá   mundo\n\tdo   Brasil!") is False
    assert dedup.is_duplicate("  Olá mundo do Brasil! ") is True
    assert dedup.is_duplicate("Olá mundo de Portugal!") is False
    # Com `preserve_indent=True`, blocos Python com indentação distinta não colidem
    py_a = "if x:\n    a()\n    b()\n"
    py_b = "if x:\n    a()\nb()\n"
    assert dedup.is_duplicate(py_a, preserve_indent=True) is False
    assert dedup.is_duplicate(py_b, preserve_indent=True) is False
    # Documento protegido (ex.: validação) é bloqueado em `matches_protected`
    dedup.register_protected(py_a, preserve_indent=True)
    assert dedup.matches_protected(py_a, preserve_indent=True) is True
    assert dedup.matches_protected(py_b, preserve_indent=True) is False
    st = dedup.stats()
    assert st["total_seen"] == 5
    assert st["duplicates_dropped"] == 1
    assert st["protected_exact_hits"] == 1


def test_strip_python_comments_and_licenses_preserves_code() -> None:
    src = (
        "# Copyright (c) 2026 Acme\n"
        '"""\nLicensed under the Apache License, Version 2.0.\n'
        'You may not use this file except in compliance with the License.\n"""\n\n'
        "def soma(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    cleaned = strip_python_comments_and_licenses(src)
    assert "Apache License" not in cleaned
    assert "Copyright" not in cleaned
    assert "def soma(a: int, b: int) -> int:" in cleaned
    assert "return a + b" in cleaned


def test_benchmark_decontaminator_pigeonhole_exact_13gram_at_every_offset() -> None:
    """Prova empírica do Princípio da Casa dos Pombos: detecta 13-grama em qualquer deslocamento."""
    decontam = BenchmarkDecontaminator(shingle_words=13, min_short_words=6)
    bench = (
        "escreva uma funcao em python que receba uma lista de inteiros "
        "ordenados e retorne a mediana exata"
    )
    decontam.add_texts("mbpp", [bench])

    # Testa TODOS os 14 deslocamentos de prefixo (0..13) para garantir zero falsos negativos
    for offset in range(14):
        prefix = " ".join(f"pref{i}" for i in range(offset))
        doc = f"{prefix} {bench} texto extra no final para alongar o documento"
        assert decontam.is_contaminated(doc) is True, f"Falhou no deslocamento {offset}"

    # Texto limpo com apenas 12 palavras em comum (abaixo de 13) NÃO deve disparar
    twelve = " ".join(extract_word_tokens(bench)[:12])
    clean_doc = f"inicio totalmente diferente {twelve} final distinto sem coincidencia de treze"
    assert decontam.is_contaminated(clean_doc) is False


def test_benchmark_decontaminator_short_docs_and_accents() -> None:
    decontam = BenchmarkDecontaminator(shingle_words=13, min_short_words=6)
    decontam.add_texts("calame_pt", ["O gato subiu no telhado antigo rapidamente."])

    # Texto curto idêntico (7 palavras) é bloqueado
    assert decontam.is_contaminated("o gato subiu no telhado antigo rapidamente!") is True
    # Preserva acentos em PT-BR (coco != cocô)
    decontam.add_texts("pt_accent", ["eu bebi água de coco gelada ontem"])
    assert decontam.is_contaminated("eu bebi água de cocô gelada ontem") is False
    assert decontam.is_contaminated("eu bebi água de coco gelada ontem") is True


def _write_parquet(path: Path, texts: list[str], col: str = "text") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({col: pa.array(texts, type=pa.large_string())})
    pq.write_table(tbl, path, compression="zstd")


def test_build_v2_shards_end_to_end_balance_and_zero_train_val_leakage(tmp_path: Path) -> None:
    """Pipeline sintético completo: shards 55/30/15, balanceamento K=4, zero leak train/val."""
    # 1) Cria mini-corpus nos 3 domínios (incluindo duplicata intencional de val no treino!)
    val_canary_pt = (
        "Relatorio exclusivo de validacao em portugues brasileiro sobre energia solar "
        "fotovoltaica instalada em escolas publicas rurais do nordeste brasileiro em 2026 "
        "com medicao continua de irradiancia eficiencia energetica armazenamento em baterias "
        "e reducao comprovada de custos operacionais municipais."
    )
    pt_train = [
        f"Documento brasileiro numero {i} sobre ciencia tecnologia educacao e historia "
        f"do Brasil com detalhes unicos do experimento {i * 17 + 3} em lingua portuguesa."
        for i in range(180)
    ]
    # Injeta propositalmente o texto de validação dentro do treino (deve ser bloqueado!)
    pt_train.insert(10, f"Prefacio editorial. {val_canary_pt} Conclusao adicional.")
    # Injeta duplicata exata no treino (deve ser removida!)
    pt_train.append(pt_train[0])

    scielo_docs = [
        f"Artigo cientifico SciELO numero {i} avaliando metodos estatisticos modernos "
        f"em epidemiologia clinica e saude coletiva no sistema unico de saude {i * 13}."
        for i in range(60)
    ]
    # Coloca o canário logo no início da cauda de 20% do SciELO (que vira val_pt_scielo)
    scielo_docs[49] = val_canary_pt

    py_train = [
        f"def compute_metric_{i}(values: list[int]) -> float:\n"
        f"    total = sum(v * {i + 1} for v in values)\n"
        f"    return total / max(1, len(values))\n"
        for i in range(160)
    ]
    py_val = [
        f"def eval_helper_{i}(items: list[str]) -> dict[str, int]:\n"
        f"    return {{item: idx + {i} for idx, item in enumerate(items)}}\n"
        for i in range(40)
    ]

    en_train = [
        f"Technical engineering note number {i} explaining distributed hash tables, "
        f"memory bandwidth, cache locality, and deterministic quantization in modern GPUs {i}."
        for i in range(120)
    ]
    en_val = [
        f"Validation engineering monograph {i} covering transformer attention kernels "
        f"and mixed precision numerical stability across deep residual layers {i}."
        for i in range(30)
    ]

    _write_parquet(tmp_path / "pt_gv.parquet", pt_train)
    _write_parquet(tmp_path / "pt_scielo.parquet", scielo_docs)
    _write_parquet(tmp_path / "raw_py/shard-0000.parquet", py_train)
    _write_parquet(tmp_path / "raw_py/shard-0001.parquet", py_val)
    _write_parquet(tmp_path / "raw_en/shard-0000.parquet", en_train)
    _write_parquet(tmp_path / "raw_en/shard-0001.parquet", en_val)

    # 2) Treina mini tokenizador Regex-BPE v2 (vocab=512)
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok = build_v2_bpe_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=2,
        special_tokens=V2_SPECIAL_TOKENS,
        initial_alphabet=[],
    )
    tok.train_from_iterator(pt_train[:40] + py_train[:40] + en_train[:40], trainer=trainer)
    tok.save(str(tok_dir / "tokenizer.json"))

    # 3) Manifesto temporário compatível com `load_v2_manifest`
    manifest = {
        "schema_version": "1.0",
        "mixture_weights": {"pt_br": 0.55, "python": 0.30, "en_tech": 0.15},
        "presets": {"tokenizer": {"target_bytes": {}}, "pretrain": {"target_bytes": {}}},
        "sources": {
            "pt_gigaverbo": {
                "group": "pt_br",
                "origin": "local",
                "local_paths": ["pt_gv.parquet"],
                "text_column": "text",
                "max_fraction": 1.0,
                "min_chars": 40,
            },
            "pt_scielo": {
                "group": "pt_br",
                "origin": "local",
                "local_paths": ["pt_scielo.parquet"],
                "text_column": "text",
                "max_fraction": 0.8,
                "min_chars": 40,
            },
            "python_codeparrot": {
                "group": "python",
                "origin": "huggingface_stream",
                "out_dir": "raw_py",
                "text_column": "content",
                "min_chars": 40,
            },
            "en_fineweb_edu": {
                "group": "en_tech",
                "origin": "huggingface_stream",
                "out_dir": "raw_en",
                "text_column": "text",
                "min_chars": 40,
            },
        },
        "eval_excluded_benchmarks": [],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 4) Executa o gerador de shards da v2
    out_dir = tmp_path / "shards"
    meta = build_v2_shards(
        manifest_path=manifest_path,
        tokenizer_path=tok_dir / "tokenizer.json",
        output_dir=out_dir,
        root=tmp_path,
        target_train_tokens=6000,
        val_tokens_per_domain=600,
        combined_val_tokens=1000,
        use_benchmark_dedup=False,
        batch_docs=8,
        progress_every_tokens=0,
    )

    tr = meta["train"]
    assert tr["tokens"] == 6000
    # Mix real próximo de 55 / 30 / 15
    assert tr["share_pct_by_group"]["pt_br"] == pytest.approx(55.0, abs=8.0)
    assert tr["share_pct_by_group"]["python"] == pytest.approx(30.0, abs=8.0)
    assert tr["share_pct_by_group"]["en_tech"] == pytest.approx(15.0, abs=8.0)
    # O canário de validação (>= 32 palavras) injetado no treino foi bloqueado!
    assert tr["dropped_val_32gram_by_group"]["pt_br"] >= 1
    # Todos os 4 quartis têm representação dos 3 grupos e somam exatamente 1500 cada!
    for fold in tr["quartile_balance_audit"]:
        assert fold["tokens"] == 1500
        for g in ("pt_br", "python", "en_tech"):
            assert fold["share_pct"][g] > 0.0

    # 5) Integração real com CountTable K-fold sobre o train.bin gerado
    train_mm = np.memmap(out_dir / "train.bin", dtype=np.uint16, mode="r")
    assert train_mm.size == 6000
    assert int(train_mm.max()) < 512

    tbl = CountTable.build(
        train_mm,
        raw_to_canon=build_identity_map(512),
        max_order=4,
        top_m=8,
        min_count=2,
        max_keys=10_000,
        excl_start=0,
        excl_end=1500,
        cms_log2=16,
        num_shards=4,
    )
    assert tbl.corpus_tokens == 4500
    assert tbl.num_keys > 0
