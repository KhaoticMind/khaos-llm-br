"""Deduplicação exata intra-corpus e descontaminação rigorosa de benchmarks (`Khaos-v2`).

Resolve duas lacunas críticas identificadas na auditoria do Mini-Lab da `v1`:
1. **Deduplicação exata (`ExactDocDeduplicator`):** remove documentos idênticos com
   assinatura `BLAKE2b-64` (preservando indentação e quebras de linha em código Python,
   normalizando espaços múltiplos em prosa) e suporta registro de hashes protegidos da
   validação para impedir cópias exatas entre `val*.bin` e `train.bin`.
2. **Descontaminação por `n`-gramas (`BenchmarkDecontaminator`):** bloqueia documentos
   de treino que compartilhem uma sequência de `13` palavras normalizadas com os 7
   benchmarks públicos listados em `configs/v2/datasets_manifest.json`, ou `32` palavras
   normalizadas com os splits de validação `val_*.bin`.

Aceleração matemática sem falsos negativos (Princípio da Casa dos Pombos):
- Para detectar 100% dos `L`-gramas (`L = 13` ou `32`), qualquer janela contígua de `L`
  palavras contém obrigatoriamente ao menos um bloco alinhado de `A = (L + 1) // 2`
  palavras em posições múltiplas de `A`.
- Indexamos todos os `A`-gramas (âncoras) e `L`-gramas dos textos protegidos; na consulta
  do corpus de treino saltamos de `A` em `A` palavras e só verificamos os `L`-gramas
  vizinhos quando uma âncora coincide (exatidão 100%, sem falsos negativos).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Iterable

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_LEADING_DOCSTRING_RE = re.compile(
    r'^\s*(?:[rRuUfFbB]{0,2})(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')\s*'
)

# Expressões inequívocas de texto legal de licenças OSS usadas para remoção simétrica
# no filtro `val_overlap_32gram` de código Python (NUNCA usadas em `bench_decontam`!).
_LICENSE_MARKERS: tuple[str, ...] = (
    "apache license",
    "licensed under the",
    "you may not use this file except in compliance",
    "permission is hereby granted, free of charge",
    "redistribution and use in source and binary forms",
    "this program is free software",
    "without warranty of any kind",
    "the software is provided",
    "gnu general public license",
    "gnu lesser general public",
    "mit license",
    "bsd license",
    "all rights reserved",
    "copyright (c)",
    "spdx-license-identifier",
)

DEFAULT_SHINGLE_WORDS = 13
DEFAULT_MIN_SHORT_WORDS = 6


def _hash64(payload: bytes) -> int:
    """Hash criptográfico compacto de 64 bits (BLAKE2b) determinístico entre execuções."""
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def normalize_for_exact_hash(text: str, *, preserve_indent: bool = False) -> bytes:
    """Normaliza texto para deduplicação exata (`preserve_indent=True` protege blocos Python)."""
    if preserve_indent:
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [ln.rstrip() for ln in norm.splitlines()]
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines).encode("utf-8")
    return _WS_RE.sub(" ", text).strip().encode("utf-8")


def extract_word_tokens(text: str) -> list[str]:
    """Extrai tokens alfanuméricos Unicode em minúsculas (preserva acentos em PT-BR)."""
    return _WORD_RE.findall(text.lower())


def strip_python_comments_and_licenses(text: str) -> str:
    """Remove comentários `#`, docstring inicial de módulo e blocos de licença OSS em Python.

    Deve ser aplicada **simetricamente** tanto na indexação de `val_python` quanto na
    consulta `val_decontam` de documentos Python do treino, mantendo 100% do código
    executável (`def`, `class`, lógica) sujeito à detecção de 32-gramas.
    """
    no_hash = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    no_top_doc = _LEADING_DOCSTRING_RE.sub("", no_hash, count=1)

    kept_blocks: list[str] = []
    for block in re.split(r"\n\s*\n", no_top_doc):
        low = block.lower()
        if any(m in low for m in _LICENSE_MARKERS):
            continue
        kept_blocks.append(block)
    return "\n\n".join(kept_blocks)


class ExactDocDeduplicator:
    """Filtro O(1) de documentos duplicados exatos usando hashes BLAKE2b de 64 bits."""

    def __init__(self) -> None:
        self._seen: set[int] = set()
        self._protected: set[int] = set()
        self.total_seen: int = 0
        self.duplicates_dropped: int = 0
        self.protected_hits: int = 0

    def register_protected(self, text: str, *, preserve_indent: bool = False) -> None:
        """Registra um documento protegido (ex.: de `val*.bin`) sem alterar `total_seen`."""
        h = _hash64(normalize_for_exact_hash(text, preserve_indent=preserve_indent))
        self._protected.add(h)

    def matches_protected(self, text: str, *, preserve_indent: bool = False) -> bool:
        """Retorna `True` se `text` for cópia exata de um documento protegido."""
        if not self._protected:
            return False
        h = _hash64(normalize_for_exact_hash(text, preserve_indent=preserve_indent))
        if h in self._protected:
            self.protected_hits += 1
            return True
        return False

    def is_duplicate(self, text: str, *, preserve_indent: bool = False) -> bool:
        """Registra o documento e retorna `True` se uma cópia idêntica já foi vista."""
        self.total_seen += 1
        h = _hash64(normalize_for_exact_hash(text, preserve_indent=preserve_indent))
        if h in self._seen:
            self.duplicates_dropped += 1
            return True
        self._seen.add(h)
        return False

    def __len__(self) -> int:
        return len(self._seen)

    def stats(self) -> dict[str, int | float]:
        rate = 100.0 * self.duplicates_dropped / max(1, self.total_seen)
        return {
            "total_seen": self.total_seen,
            "unique_seen_before_downstream_filters": len(self._seen),
            "duplicates_dropped": self.duplicates_dropped,
            "duplicate_rate_pct": round(rate, 4),
            "protected_docs_registered": len(self._protected),
            "protected_exact_hits": self.protected_hits,
        }


class BenchmarkDecontaminator:
    """Detector exato de contaminação por `n`-gramas de palavras (`n = 13` por padrão).

    Combina:
    - índice de âncoras de `A = (n + 1) // 2` palavras (`7` quando `n = 13`, `16` quando
      `n = 32`) para salto alinhado garantido pelo Princípio da Casa dos Pombos;
    - verificação exata no conjunto de `n`-gramas;
    - índice separado de sequências completas para itens curtos (`min_short_words <= len < n`),
      cobrindo sentenças curtas do `CALAME-PT` e funções pequenas do `MBPP`.
    """

    def __init__(
        self,
        *,
        shingle_words: int = DEFAULT_SHINGLE_WORDS,
        min_short_words: int = DEFAULT_MIN_SHORT_WORDS,
    ) -> None:
        if shingle_words < 3:
            raise ValueError(f"shingle_words deve ser >= 3, obtido {shingle_words}")
        if min_short_words < 2 or min_short_words >= shingle_words:
            raise ValueError(
                f"min_short_words deve estar em [2, {shingle_words - 1}], obtido {min_short_words}"
            )
        self.shingle_words = shingle_words
        self.anchor_words = (shingle_words + 1) // 2
        self.min_short_words = min_short_words

        self._anchors: set[tuple[str, ...]] = set()
        self._shingles: set[tuple[str, ...]] = set()
        self._short_docs: set[tuple[str, ...]] = set()
        self._short_lengths: set[int] = set()

        self.source_docs: dict[str, int] = {}
        self.docs_checked: int = 0
        self.docs_flagged: int = 0

    def add_text(self, text: str) -> int:
        """Indexa um texto protegido; retorna o número de shingles/assinaturas inseridos."""
        words = extract_word_tokens(text)
        nw = len(words)
        if nw < self.min_short_words:
            return 0
        if nw < self.shingle_words:
            sig = tuple(words)
            self._short_docs.add(sig)
            self._short_lengths.add(nw)
            return 1

        wt = tuple(words)
        n = self.shingle_words
        a = self.anchor_words
        added = 0
        for i in range(nw - n + 1):
            self._shingles.add(wt[i : i + n])
            added += 1
        for i in range(nw - a + 1):
            self._anchors.add(wt[i : i + a])
        return added

    def add_texts(
        self,
        source_name: str,
        texts: Iterable[str],
        *,
        max_doc_freq: int | None = None,
    ) -> int:
        """Indexa todos os textos de uma fonte protegida (benchmark ou split de validação).

        Se `max_doc_freq` for definido (ex.: `1` ou `2` para `val_splits`), ignora shingles
        que aparecem em mais de `max_doc_freq` documentos distintos da fonte — eliminando
        boilerplates institucionais repetidos dentro da validação.
        """
        if max_doc_freq is None:
            count = 0
            for txt in texts:
                if isinstance(txt, str) and txt.strip():
                    self.add_text(txt)
                    count += 1
            self.source_docs[source_name] = self.source_docs.get(source_name, 0) + count
            return count

        n = self.shingle_words
        a = self.anchor_words
        doc_freq: Counter[tuple[str, ...]] = Counter()
        parsed_docs: list[tuple[str, ...]] = []
        for txt in texts:
            if not isinstance(txt, str) or not txt.strip():
                continue
            words = extract_word_tokens(txt)
            nw = len(words)
            if nw < self.min_short_words:
                continue
            wt = tuple(words)
            parsed_docs.append(wt)
            if nw >= n:
                unique_shingles = {wt[i : i + n] for i in range(nw - n + 1)}
                doc_freq.update(unique_shingles)

        for wt in parsed_docs:
            nw = len(wt)
            if nw < n:
                self._short_docs.add(wt)
                self._short_lengths.add(nw)
                continue
            for i in range(nw - n + 1):
                sh = wt[i : i + n]
                if doc_freq[sh] <= max_doc_freq:
                    self._shingles.add(sh)
                    for k in range(i, i + n - a + 1):
                        self._anchors.add(wt[k : k + a])

        count = len(parsed_docs)
        self.source_docs[source_name] = self.source_docs.get(source_name, 0) + count
        return count

    @property
    def is_empty(self) -> bool:
        return not self._shingles and not self._short_docs

    def is_contaminated(self, text: str) -> bool:
        """Retorna `True` se `text` compartilha qualquer `n`-grama ou assinatura curta protegida."""
        if self.is_empty:
            self.docs_checked += 1
            return False
        return self.is_contaminated_words(tuple(extract_word_tokens(text)))

    def is_contaminated_words(self, wt: tuple[str, ...]) -> bool:
        """Variante que reutiliza palavras já extraídas (evita rodar regex 2× por documento)."""
        self.docs_checked += 1
        if self.is_empty:
            return False

        nw = len(wt)
        if nw < self.min_short_words:
            return False

        # 1) Textos curtos: checa assinatura completa exata
        if nw < self.shingle_words:
            if nw in self._short_lengths and wt in self._short_docs:
                self.docs_flagged += 1
                return True
            return False

        # 2) Textos >= n palavras: salto alinhado por âncora A (zero falsos negativos!)
        if self._anchors:
            n = self.shingle_words
            a = self.anchor_words
            anchors = self._anchors
            shingles = self._shingles
            limit_a = nw - a + 1
            limit_n = nw - n + 1
            max_back = n - a
            for pos in range(0, limit_a, a):
                if wt[pos : pos + a] in anchors:
                    lo = max(0, pos - max_back)
                    hi = min(limit_n, pos + 1)
                    for j in range(lo, hi):
                        if wt[j : j + n] in shingles:
                            self.docs_flagged += 1
                            return True

        return False

    def stats(self) -> dict:
        rate = 100.0 * self.docs_flagged / max(1, self.docs_checked)
        return {
            "shingle_words": self.shingle_words,
            "anchor_words": self.anchor_words,
            "min_short_words": self.min_short_words,
            "indexed_sources": dict(self.source_docs),
            "num_shingles": len(self._shingles),
            "num_anchors": len(self._anchors),
            "num_short_docs": len(self._short_docs),
            "docs_checked": self.docs_checked,
            "docs_flagged": self.docs_flagged,
            "flagged_rate_pct": round(rate, 4),
        }


# Esquema de extração dos 7 benchmarks oficiais listados em `configs/v2/datasets_manifest.json`
_BENCHMARK_SPECS: dict[str, tuple[str | None, tuple[str, ...]]] = {
    "NOVA-vision-language/calame-pt": ("all", ("sentence", "last_word")),
    "google-research-datasets/mbpp": ("sanitized", ("prompt", "code")),
    "eduagarcia/enem_challenge": (None, ("question",)),
    "portuguese-benchmark-datasets/bluex": (None, ("question",)),
    "nilc-nlp/assin2": (None, ("premise", "hypothesis")),
    "alexandrainst/m_hellaswag": ("pt", ("ctx", "endings")),
    "alexandrainst/m_arc": ("pt", ("instruction",)),
}


def _extract_benchmark_strings(ds_id: str, row: dict, columns: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    if ds_id == "NOVA-vision-language/calame-pt":
        sent = str(row.get("sentence", "")).strip()
        lw = str(row.get("last_word", "")).strip()
        if sent:
            out.append(sent)
            if lw:
                out.append(f"{sent} {lw}")
        return out
    if ds_id == "alexandrainst/m_hellaswag":
        ctx = str(row.get("ctx", "")).strip()
        if ctx:
            out.append(ctx)
        endings = row.get("endings") or []
        if isinstance(endings, list):
            for end in endings:
                s = str(end).strip()
                if s:
                    out.append(f"{ctx} {s}".strip())
        return out
    for col in columns:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            out.append(val)
    return out


def load_excluded_benchmark_texts(
    benchmark_ids: Iterable[str],
    *,
    offline_only: bool = True,
    strict: bool = False,
) -> dict[str, list[str]]:
    """Carrega textos dos benchmarks públicos do cache local Hugging Face para descontaminação."""
    prev_ds_offline = os.environ.get("HF_DATASETS_OFFLINE")
    prev_hub_offline = os.environ.get("HF_HUB_OFFLINE")
    if offline_only:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    import datasets as _datasets
    from datasets import load_dataset

    prev_cfg_ds = getattr(_datasets.config, "HF_DATASETS_OFFLINE", False)
    prev_cfg_hub = getattr(_datasets.config, "HF_HUB_OFFLINE", False)
    if offline_only:
        _datasets.config.HF_DATASETS_OFFLINE = True
        _datasets.config.HF_HUB_OFFLINE = True

    loaded: dict[str, list[str]] = {}
    try:
        for ds_id in benchmark_ids:
            cfg, cols = _BENCHMARK_SPECS.get(ds_id, (None, ("text", "question", "prompt", "code")))
            try:
                ds_dict = load_dataset(ds_id, cfg) if cfg else load_dataset(ds_id)
            except Exception as exc:
                if strict:
                    raise RuntimeError(
                        f"Falha ao carregar benchmark {ds_id!r} para descontaminação"
                    ) from exc
                loaded[ds_id] = []
                continue

            texts: list[str] = []
            for split_ds in ds_dict.values():
                for row in split_ds:
                    texts.extend(_extract_benchmark_strings(ds_id, row, cols))
            loaded[ds_id] = texts
    finally:
        if offline_only:
            _datasets.config.HF_DATASETS_OFFLINE = prev_cfg_ds
            _datasets.config.HF_HUB_OFFLINE = prev_cfg_hub
            if prev_ds_offline is None:
                os.environ.pop("HF_DATASETS_OFFLINE", None)
            else:
                os.environ["HF_DATASETS_OFFLINE"] = prev_ds_offline
            if prev_hub_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hub_offline

    return loaded
