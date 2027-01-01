"""Curadoria, download em streaming, shards `memmap` e sintético verificado (`v2`, `v3`+)."""

from khaos_core.data.v2_sources import (
    download_hf_source,
    load_v2_manifest,
    normalize_raw_text,
    stream_texts_to_parquet_shards,
    verify_local_sources,
)
from llama_khaos.train.dataset import MemmapBatchSampler

__all__ = [
    "MemmapBatchSampler",
    "download_hf_source",
    "load_v2_manifest",
    "normalize_raw_text",
    "stream_texts_to_parquet_shards",
    "verify_local_sources",
]
