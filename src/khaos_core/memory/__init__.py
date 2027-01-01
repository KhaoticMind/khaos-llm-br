"""Motor C++17 de Tabela Hash `COUNT` residente em RAM e *Prefetcher* `K-fold` (`v2`, `v3`+)."""

from khaos_core.memory.prefetcher import CountPackTorch, KFoldCountPrefetcher, pack_to_device
from khaos_core.memory.table import (
    CountTable,
    build_canonical_map,
    build_identity_map,
    compute_array_fingerprint,
)
from khaos_core.nn.count_memory import CountPackNp, mix_cartridge_packs, normalized_log_rate

__all__ = [
    "CountPackNp",
    "CountPackTorch",
    "CountTable",
    "KFoldCountPrefetcher",
    "build_canonical_map",
    "build_identity_map",
    "compute_array_fingerprint",
    "mix_cartridge_packs",
    "normalized_log_rate",
    "pack_to_device",
]
