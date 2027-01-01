"""Construtor de shards binários `uint16` (`memmap`) estratificados da `Khaos-v2`.

Diferenças arquiteturais frente ao `prepare_shards.py` da `v1`:
1. **Validação primeiro, blindada contra vazamento:** gera `val_pt_general.bin`,
   `val_pt_scielo.bin`, `val_python.bin`, `val_en_tech.bin` e o combinado `val.bin`
   a partir de arquivos/caudas estritamente disjuntos do treino, e em seguida indexa
   seus `13`-gramas no `BenchmarkDecontaminator` (além dos 7 benchmarks públicos) antes
   de processar `train.bin`.
2. **Interleaving proporcional contínuo (`55% PT-BR / 30% Python / 15% EN`):** em vez
   de concatenar fonte por fonte (o que faria um fold inteiro do `COUNT` conter só
   Python e outros só PT-BR), escolhe a cada micro-lote o grupo com maior déficit
   relativo de tokens (`target_weight[g] - share_atual[g]`).
3. **Uniformidade garantida em cada quartil (`K = 4`):** qualquer fatia contígua de
   `train.bin` — tanto os 4 folds do `KFoldCountPrefetcher` quanto um prefixo menor —
   preserva fielmente a proporção `55 / 30 / 15`, auditada e salva em `metadata.json`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from khaos_core.data.dedup import (
    BenchmarkDecontaminator,
    ExactDocDeduplicator,
    extract_word_tokens,
    load_excluded_benchmark_texts,
    strip_python_comments_and_licenses,
)
from khaos_core.data.v2_sources import load_v2_manifest, normalize_raw_text

# Arquivos explicitamente reservados no manifesto para validação PT-BR (fora do treino!)
DEFAULT_PT_VAL_FILES: dict[str, list[str]] = {
    "pt_gigaverbo": ["data/raw/gigaverbo-v2/edu_high/train-00004-of-00056.parquet"],
    "pt_wiki": ["data/raw/wikipedia-pt/train-00005-of-00006.parquet"],
}


@dataclass(frozen=True)
class ParquetSlice:
    """Fatia disjunta de um arquivo `.parquet` (`row_start` inclusivo até `row_end` exclusivo)."""

    path: Path
    text_column: str
    row_start: int
    row_end: int
    preserve_indent: bool = False
    min_chars: int = 80
    max_chars: int = 200_000


@dataclass
class SourceStreamSpec:
    """Especificação de leitura de uma fonte (conjunto de fatias `.parquet`)."""

    name: str
    group: str
    slices: list[ParquetSlice] = field(default_factory=list)

    @property
    def total_rows(self) -> int:
        return sum(max(0, s.row_end - s.row_start) for s in self.slices)


def _parquet_num_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def _iter_parquet_slice(sl: ParquetSlice, *, read_batch: int = 1024) -> Iterator[str]:
    """Lê textos em streaming apenas dentro de `[sl.row_start, sl.row_end)`."""
    if sl.row_end <= sl.row_start:
        return
    pf = pq.ParquetFile(sl.path)
    seen = 0
    for batch in pf.iter_batches(batch_size=read_batch, columns=[sl.text_column]):
        col = batch.column(0)
        n = len(col)
        lo = max(0, sl.row_start - seen)
        hi = min(n, sl.row_end - seen)
        seen += n
        if lo >= hi:
            if seen >= sl.row_end:
                break
            continue
        for idx in range(lo, hi):
            raw = col[idx].as_py()
            clean = normalize_raw_text(
                raw,
                min_chars=sl.min_chars,
                max_chars=sl.max_chars,
                preserve_leading_indent=sl.preserve_indent,
            )
            if clean is not None:
                yield clean
        if seen >= sl.row_end:
            break


def iter_source_texts(spec: SourceStreamSpec) -> Iterator[str]:
    """Itera sobre todos os documentos limpos de um `SourceStreamSpec`."""
    for sl in spec.slices:
        yield from _iter_parquet_slice(sl)


def resolve_v2_splits(
    manifest: dict,
    root: Path,
) -> tuple[dict[str, list[SourceStreamSpec]], dict[str, list[SourceStreamSpec]]]:
    """Resolve fatias disjuntas de **treino** (por grupo) e **validação** (por domínio).

    Invariante garantida: nenhuma linha de nenhum arquivo `.parquet` pertence
    simultaneamente ao conjunto de treino e ao conjunto de validação.
    """
    train_groups: dict[str, list[SourceStreamSpec]] = {
        g: [] for g in manifest["mixture_weights"]
    }
    val_domains: dict[str, list[SourceStreamSpec]] = {
        "pt_general": [],
        "pt_scielo": [],
        "python": [],
        "en_tech": [],
    }

    for name, src in manifest["sources"].items():
        group = src["group"]
        col = src.get("text_column", "text")
        preserve_indent = group == "python"
        min_chars = int(src.get("min_chars", 80))
        max_chars = int(src.get("max_chars", 200_000))

        if src.get("origin") == "local":
            max_frac = float(src.get("max_fraction", 1.0))
            train_slices: list[ParquetSlice] = []
            tail_val_slices: list[ParquetSlice] = []
            for rel in src["local_paths"]:
                p = root / rel
                if not p.exists():
                    raise FileNotFoundError(f"Arquivo local ausente para {name}: {p}")
                nrows = _parquet_num_rows(p)
                cut = int(nrows * max_frac) if max_frac < 1.0 else nrows
                train_slices.append(
                    ParquetSlice(p, col, 0, cut, preserve_indent, min_chars, max_chars)
                )
                if cut < nrows:
                    tail_val_slices.append(
                        ParquetSlice(p, col, cut, nrows, preserve_indent, min_chars, max_chars)
                    )
            train_groups[group].append(SourceStreamSpec(name, group, train_slices))
            if tail_val_slices and name == "pt_scielo":
                val_domains["pt_scielo"].append(SourceStreamSpec(name, group, tail_val_slices))

            # Arquivos dedicados de validação PT-BR reservados no manifesto
            for val_rel in DEFAULT_PT_VAL_FILES.get(name, []):
                vp = root / val_rel
                if vp.exists():
                    vn = _parquet_num_rows(vp)
                    val_domains["pt_general"].append(
                        SourceStreamSpec(
                            f"{name}_val",
                            group,
                            [ParquetSlice(vp, col, 0, vn, preserve_indent, min_chars, max_chars)],
                        )
                    )
        else:
            out_dir = root / src["out_dir"]
            shard_paths = sorted(out_dir.glob("shard-*.parquet"))
            if not shard_paths:
                raise FileNotFoundError(
                    f"Nenhum shard .parquet encontrado em {out_dir}. "
                    f"Rode `scripts/v2/download_data.py --preset pretrain` antes."
                )
            # No Parquet salvo por `v2_sources.py`, a coluna gravada é sempre `"text"`.
            stored_col = "text"
            if len(shard_paths) >= 2:
                tr_paths = shard_paths[:-1]
                va_paths = [shard_paths[-1]]
                tr_slices = [
                    ParquetSlice(
                        p,
                        stored_col,
                        0,
                        _parquet_num_rows(p),
                        preserve_indent,
                        min_chars,
                        max_chars,
                    )
                    for p in tr_paths
                ]
                va_slices = [
                    ParquetSlice(
                        p,
                        stored_col,
                        0,
                        _parquet_num_rows(p),
                        preserve_indent,
                        min_chars,
                        max_chars,
                    )
                    for p in va_paths
                ]
            else:
                # Fallback seguro para corpora minúsculos (ex.: testes unitários com 1 shard)
                p = shard_paths[0]
                nrows = _parquet_num_rows(p)
                cut = max(1, int(nrows * 0.9))
                tr_slices = [
                    ParquetSlice(p, stored_col, 0, cut, preserve_indent, min_chars, max_chars)
                ]
                va_slices = [
                    ParquetSlice(p, stored_col, cut, nrows, preserve_indent, min_chars, max_chars)
                ]
            train_groups[group].append(SourceStreamSpec(name, group, tr_slices))
            val_key = "python" if group == "python" else "en_tech"
            val_domains[val_key].append(SourceStreamSpec(f"{name}_val", group, va_slices))

    return train_groups, val_domains


class _GroupInterleaver:
    """Intercala sub-fontes dentro de um mesmo grupo proporcionalmente às linhas disponíveis."""

    def __init__(self, specs: list[SourceStreamSpec]) -> None:
        self._specs = [s for s in specs if s.total_rows > 0]
        total = sum(s.total_rows for s in self._specs)
        self._weights = [s.total_rows / max(1, total) for s in self._specs]
        self._iters = [iter_source_texts(s) for s in self._specs]
        self._alive = [True for _ in self._specs]
        self._emitted = [0 for _ in self._specs]
        self._total_emitted = 0

    def next_batch(self, max_docs: int = 128, max_chars: int = 256_000) -> list[str]:
        """Retorna até `max_docs` (limitado por `max_chars`) intercalando as sub-fontes vivas."""
        docs: list[str] = []
        chars = 0
        while len(docs) < max_docs and chars < max_chars and any(self._alive):
            # Escolhe a sub-fonte viva com maior déficit relativo de documentos
            best_i = -1
            best_def = -1e9
            denom = max(1, self._total_emitted)
            for i, alive in enumerate(self._alive):
                if not alive:
                    continue
                deficit = self._weights[i] - (self._emitted[i] / denom)
                if deficit > best_def:
                    best_def = deficit
                    best_i = i
            if best_i < 0:
                break
            try:
                doc = next(self._iters[best_i])
                docs.append(doc)
                chars += len(doc)
                self._emitted[best_i] += 1
                self._total_emitted += 1
            except StopIteration:
                self._alive[best_i] = False
        return docs

    @property
    def exhausted(self) -> bool:
        return not any(self._alive)


def _encode_docs_u16(tokenizer: Tokenizer, docs: list[str], eos_id: int) -> np.ndarray:
    """Tokeniza um lote de documentos com Rust multi-thread anexando `eos_id` a cada um."""
    if not docs:
        return np.empty(0, dtype=np.uint16)
    encs = tokenizer.encode_batch(docs, add_special_tokens=False)
    total = sum(len(e.ids) + 1 for e in encs)
    buf = np.empty(total, dtype=np.uint16)
    pos = 0
    for e in encs:
        ids = e.ids
        n = len(ids)
        if n > 0:
            buf[pos : pos + n] = ids
            pos += n
        buf[pos] = eos_id
        pos += 1
    return buf


def _build_val_domain_shard(
    *,
    domain: str,
    specs: list[SourceStreamSpec],
    tokenizer: Tokenizer,
    eos_id: int,
    out_path: Path,
    target_tokens: int,
    dedup: ExactDocDeduplicator,
    bench_decontam: BenchmarkDecontaminator,
    batch_docs: int = 256,
) -> tuple[dict, list[str]]:
    """Gera um shard de validação de domínio único e retorna `(stats, textos_usados)`."""
    t0 = time.perf_counter()
    interleaver = _GroupInterleaver(specs)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preserve_indent = domain == "python"
    kept_texts: list[str] = []
    tokens_written = 0
    docs_written = 0
    docs_dedup = 0
    docs_bench = 0

    with out_path.open("wb") as fout:
        while tokens_written < target_tokens and not interleaver.exhausted:
            raw_batch = interleaver.next_batch(max_docs=batch_docs)
            if not raw_batch:
                break
            clean_batch: list[str] = []
            for txt in raw_batch:
                if dedup.is_duplicate(txt, preserve_indent=preserve_indent):
                    docs_dedup += 1
                    continue
                if bench_decontam.is_contaminated(txt):
                    docs_bench += 1
                    continue
                clean_batch.append(txt)
            if not clean_batch:
                continue

            # Grava e contabiliza exatamente os documentos que couberam em `target_tokens`
            encs = tokenizer.encode_batch(clean_batch, add_special_tokens=False)
            chunks: list[np.ndarray] = []
            for txt, enc in zip(clean_batch, encs, strict=True):
                remaining = target_tokens - tokens_written
                if remaining <= 0:
                    break
                doc_ids = np.empty(len(enc.ids) + 1, dtype=np.uint16)
                if enc.ids:
                    doc_ids[:-1] = enc.ids
                doc_ids[-1] = eos_id
                if doc_ids.size > remaining:
                    doc_ids = doc_ids[:remaining]
                chunks.append(doc_ids)
                tokens_written += int(doc_ids.size)
                docs_written += 1
                kept_texts.append(txt)
            if chunks:
                fout.write(np.concatenate(chunks).tobytes())

    stats = {
        "domain": domain,
        "path": str(out_path.name),
        "tokens": tokens_written,
        "docs": docs_written,
        "dropped_exact_dup": docs_dedup,
        "dropped_benchmark": docs_bench,
        "size_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return stats, kept_texts


def _build_combined_val_bin(
    *,
    domain_paths: dict[str, Path],
    out_path: Path,
    mixture_weights: dict[str, float],
    target_tokens: int,
    chunk_tokens: int = 8192,
) -> dict:
    """Compõe `val.bin` proporcional (`55% PT-BR / 30% Python / 15% EN`) dos splits de validação."""
    # PT-BR validação: 85% pt_general + 15% pt_scielo (se ambos disponíveis)
    pt_w = float(mixture_weights["pt_br"])
    weights = {
        "pt_general": pt_w * 0.85,
        "pt_scielo": pt_w * 0.15,
        "python": float(mixture_weights["python"]),
        "en_tech": float(mixture_weights["en_tech"]),
    }
    arrays = {
        k: np.memmap(p, dtype=np.uint16, mode="r")
        for k, p in domain_paths.items()
        if p.exists() and p.stat().st_size > 0
    }
    # Normaliza pesos apenas entre domínios presentes
    active_w = {k: weights[k] for k in arrays}
    w_sum = sum(active_w.values())
    active_w = {k: v / max(1e-9, w_sum) for k, v in active_w.items()}

    offsets = {k: 0 for k in arrays}
    written = {k: 0 for k in arrays}
    total_written = 0

    with out_path.open("wb") as fout:
        while total_written < target_tokens:
            # Escolhe domínio disponível com maior déficit
            best_k = None
            best_def = -1e9
            denom = max(1, total_written)
            for k, arr in arrays.items():
                if offsets[k] >= arr.size:
                    continue
                deficit = active_w[k] - (written[k] / denom)
                if deficit > best_def:
                    best_def = deficit
                    best_k = k
            if best_k is None:
                break
            arr = arrays[best_k]
            take = min(chunk_tokens, arr.size - offsets[best_k], target_tokens - total_written)
            sl = np.ascontiguousarray(arr[offsets[best_k] : offsets[best_k] + take])
            fout.write(sl.tobytes())
            offsets[best_k] += take
            written[best_k] += take
            total_written += take

    shares = {k: round(100.0 * v / max(1, total_written), 2) for k, v in written.items()}
    return {
        "path": str(out_path.name),
        "tokens": total_written,
        "tokens_by_domain": written,
        "share_pct_by_domain": shares,
        "size_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


def build_v2_shards(
    *,
    manifest_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    root: Path,
    target_train_tokens: int,
    val_tokens_per_domain: int = 2_000_000,
    combined_val_tokens: int = 4_000_000,
    use_benchmark_dedup: bool = True,
    strict_benchmarks: bool = False,
    stop_on_exhausted_group: bool = True,
    batch_docs: int = 256,
    num_folds_audit: int = 4,
    progress_every_tokens: int = 250_000_000,
) -> dict:
    """Pipeline de geração dos shards `uint16` deduplicados e intercalados da `Khaos-v2`."""
    t_all = time.perf_counter()
    manifest = load_v2_manifest(manifest_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65535:
        raise ValueError(f"vocab_size={vocab_size} excede o limite de uint16 (65535).")

    eos_id = tokenizer.token_to_id("<|end_of_text|>")
    if eos_id is None:
        eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError(
            "Token especial de fim de documento ('<|end_of_text|>' ou '<|eos|>') "
            "não encontrado no tokenizador."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_groups, val_domains = resolve_v2_splits(manifest, root)
    mixture_weights = {k: float(v) for k, v in manifest["mixture_weights"].items()}

    # 1) Índice rigoroso (13-gramas) para os 7 benchmarks públicos (offline do cache HF)
    bench_decontam = BenchmarkDecontaminator(shingle_words=13, min_short_words=6)
    bench_summary: dict[str, int] = {}
    if use_benchmark_dedup:
        bench_texts = load_excluded_benchmark_texts(
            manifest["eval_excluded_benchmarks"],
            offline_only=True,
            strict=strict_benchmarks,
        )
        for bid, texts in bench_texts.items():
            bench_summary[bid] = bench_decontam.add_texts(bid, texts)

    # 2) Gera os 4 splits de validação PRIMEIRO (descontaminados contra benchmarks)
    val_dedup = ExactDocDeduplicator()
    val_stats: dict[str, dict] = {}
    val_paths: dict[str, Path] = {}
    val_texts_by_domain: dict[str, list[str]] = {}

    for domain, specs in val_domains.items():
        if not specs:
            continue
        vp = output_dir / f"val_{domain}.bin"
        st, kept = _build_val_domain_shard(
            domain=domain,
            specs=specs,
            tokenizer=tokenizer,
            eos_id=eos_id,
            out_path=vp,
            target_tokens=val_tokens_per_domain,
            dedup=val_dedup,
            bench_decontam=bench_decontam,
            batch_docs=batch_docs,
        )
        val_stats[domain] = st
        val_paths[domain] = vp
        val_texts_by_domain[domain] = kept

    # 3) Gera `val.bin` combinado (`55/30/15`)
    combined_val_stats = _build_combined_val_bin(
        domain_paths=val_paths,
        out_path=output_dir / "val.bin",
        mixture_weights=mixture_weights,
        target_tokens=combined_val_tokens,
    )

    # 4) Protege contra vazamento `train <-> val` em 2 camadas complementares:
    #    (a) ExactDocDeduplicator compartilhado (bloqueia 100% das cópias exatas de val no treino)
    #    (b) `val_decontam` (32-gramas, `max_doc_freq=1`), com remoção SIMÉTRICA de comentários
    #        e blocos de licença OSS em Python (tanto na indexação quanto na consulta).
    train_dedup = ExactDocDeduplicator()
    val_decontam = BenchmarkDecontaminator(shingle_words=32, min_short_words=16)
    val_indexed = 0
    for domain, kept in val_texts_by_domain.items():
        is_py = domain == "python"
        for txt in kept:
            train_dedup.register_protected(txt, preserve_indent=is_py)
        if is_py:
            cleaned_py = [strip_python_comments_and_licenses(t) for t in kept]
            val_indexed += val_decontam.add_texts("val_python", cleaned_py, max_doc_freq=1)
        else:
            val_indexed += val_decontam.add_texts(f"val_{domain}", kept, max_doc_freq=1)
    del val_texts_by_domain

    # 5) Gera `train.bin` com interleaving proporcional contínuo (`55% PT-BR / 30% Python / 15% EN`)
    t_train = time.perf_counter()
    train_path = output_dir / "train.bin"
    interleavers = {g: _GroupInterleaver(specs) for g, specs in train_groups.items()}
    groups = list(mixture_weights.keys())

    toks_by_group = {g: 0 for g in groups}
    docs_by_group = {g: 0 for g in groups}
    dup_by_group = {g: 0 for g in groups}
    val_exact_drop_by_group = {g: 0 for g in groups}
    bench_drop_by_group = {g: 0 for g in groups}
    val_drop_by_group = {g: 0 for g in groups}
    # Registra `(n_tok, group)` por micro-lote para auditar os 4 quartis exatos do `train.bin` final
    written_spans: list[tuple[int, str]] = []
    total_tokens = 0
    stop_reason = "reached_target_tokens"
    next_log = progress_every_tokens

    train_batch_chars = min(2_000_000, max(64_000, target_train_tokens // 10))
    train_batch_docs = max(batch_docs, 1024 if target_train_tokens >= 100_000_000 else batch_docs)

    with train_path.open("wb") as fout:
        while total_tokens < target_train_tokens:
            # Escolhe grupo com maior déficit relativo de tokens
            best_g: str | None = None
            best_def = -1e9
            denom = max(1, total_tokens)
            for g in groups:
                if interleavers[g].exhausted:
                    if stop_on_exhausted_group:
                        stop_reason = f"group_exhausted:{g}"
                        best_g = None
                        break
                    continue
                deficit = mixture_weights[g] - (toks_by_group[g] / denom)
                if deficit > best_def:
                    best_def = deficit
                    best_g = g
            if best_g is None:
                if stop_reason == "reached_target_tokens":
                    stop_reason = "all_groups_exhausted"
                break

            raw_batch = interleavers[best_g].next_batch(
                max_docs=train_batch_docs, max_chars=train_batch_chars
            )
            if not raw_batch:
                continue

            is_py_group = best_g == "python"
            clean_batch: list[str] = []
            for txt in raw_batch:
                if train_dedup.matches_protected(txt, preserve_indent=is_py_group):
                    val_exact_drop_by_group[best_g] += 1
                    continue
                if train_dedup.is_duplicate(txt, preserve_indent=is_py_group):
                    dup_by_group[best_g] += 1
                    continue
                wt_full = tuple(extract_word_tokens(txt))
                if bench_decontam.is_contaminated_words(wt_full):
                    bench_drop_by_group[best_g] += 1
                    continue
                if is_py_group:
                    wt_val = tuple(extract_word_tokens(strip_python_comments_and_licenses(txt)))
                else:
                    wt_val = wt_full
                if val_decontam.is_contaminated_words(wt_val):
                    val_drop_by_group[best_g] += 1
                    continue
                clean_batch.append(txt)
            if not clean_batch:
                continue

            arr = _encode_docs_u16(tokenizer, clean_batch, eos_id)
            remaining = target_train_tokens - total_tokens
            if arr.size > remaining:
                arr = arr[:remaining]

            fout.write(arr.tobytes())
            n_tok = int(arr.size)
            written_spans.append((n_tok, best_g))
            toks_by_group[best_g] += n_tok
            docs_by_group[best_g] += len(clean_batch)
            total_tokens += n_tok

            if progress_every_tokens > 0 and total_tokens >= next_log:
                el = time.perf_counter() - t_train
                shares = " | ".join(
                    f"{g}={100.0 * toks_by_group[g] / max(1, total_tokens):.1f}%" for g in groups
                )
                print(
                    f"  [train.bin] {total_tokens / 1e6:8.1f}M tok "
                    f"({total_tokens / max(1e-6, el) / 1e6:.2f}M tok/s) | {shares}",
                    flush=True,
                )
                next_log += progress_every_tokens

    train_elapsed = time.perf_counter() - t_train
    train_shares = {
        g: round(100.0 * toks_by_group[g] / max(1, total_tokens), 2) for g in groups
    }

    # Calcula distribuição EXATA por quartil real (repartindo spans nas fronteiras dos folds)
    fold_toks = [{g: 0 for g in groups} for _ in range(num_folds_audit)]
    fold_size = max(1, total_tokens // num_folds_audit)
    fold_bounds = [
        (q * fold_size, total_tokens if q == num_folds_audit - 1 else (q + 1) * fold_size)
        for q in range(num_folds_audit)
    ]
    cursor = 0
    for n_tok, g in written_spans:
        span_lo = cursor
        span_hi = cursor + n_tok
        for q, (q_lo, q_hi) in enumerate(fold_bounds):
            ov = min(span_hi, q_hi) - max(span_lo, q_lo)
            if ov > 0:
                fold_toks[q][g] += ov
        cursor = span_hi

    fold_audit = []
    for f_idx, f_map in enumerate(fold_toks):
        ftot = sum(f_map.values())
        fold_audit.append(
            {
                "fold": f_idx,
                "start_token": fold_bounds[f_idx][0],
                "end_token": fold_bounds[f_idx][1],
                "tokens": ftot,
                "share_pct": {g: round(100.0 * f_map[g] / max(1, ftot), 2) for g in groups},
            }
        )

    metadata = {
        "schema_version": "2.0",
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "dtype": "uint16",
        "mixture_weights_target": mixture_weights,
        "decontamination": {
            "enabled": use_benchmark_dedup,
            "benchmarks_indexed_docs": bench_summary,
            "val_splits_indexed_docs": val_indexed,
            "benchmarks_13gram": bench_decontam.stats(),
            "val_overlap_32gram": val_decontam.stats(),
        },
        "train": {
            "path": "train.bin",
            "tokens": total_tokens,
            "tokens_billions": round(total_tokens / 1e9, 4),
            "size_mib": round(train_path.stat().st_size / (1024 * 1024), 2),
            "stop_reason": stop_reason,
            "elapsed_s": round(train_elapsed, 2),
            "tokens_by_group": toks_by_group,
            "share_pct_by_group": train_shares,
            "docs_by_group": docs_by_group,
            "dropped_exact_val_dup_by_group": val_exact_drop_by_group,
            "dropped_exact_dup_by_group": dup_by_group,
            "dropped_benchmark_13gram_by_group": bench_drop_by_group,
            "dropped_val_32gram_by_group": val_drop_by_group,
            "exact_dedup": train_dedup.stats(),
            "quartile_balance_audit": fold_audit,
        },
        "val_combined": combined_val_stats,
        "val_domains": val_stats,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    meta_path = output_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata
