"""Pipelines de dados: re-exports da v1 + fontes abertas, dedup e shards da `Khaos-v2`."""

from khaos_core.data.dedup import (
    BenchmarkDecontaminator,
    ExactDocDeduplicator,
    load_excluded_benchmark_texts,
    strip_python_comments_and_licenses,
)
from khaos_core.data.shards_v2 import (
    ParquetSlice,
    SourceStreamSpec,
    build_v2_shards,
    resolve_v2_splits,
)
from khaos_core.data.v2_sources import (
    download_hf_source,
    load_v2_manifest,
    normalize_raw_text,
    stream_texts_to_parquet_shards,
    verify_local_sources,
)
from llama_khaos.train.dataset import MemmapBatchSampler

__all__ = [
    "BenchmarkDecontaminator",
    "ExactDocDeduplicator",
    "MemmapBatchSampler",
    "ParquetSlice",
    "SourceStreamSpec",
    "build_v2_shards",
    "download_hf_source",
    "load_excluded_benchmark_texts",
    "load_v2_manifest",
    "normalize_raw_text",
    "resolve_v2_splits",
    "stream_texts_to_parquet_shards",
    "strip_python_comments_and_licenses",
    "verify_local_sources",
]
