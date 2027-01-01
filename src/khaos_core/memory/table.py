"""Tabela Hash Offline Multi-n `COUNT` residente em RAM (`src/khaos_core/memory/table.py`).

Promovido do Mini-Lab (`experiments/count_memory/table.py`) com suporte nativo da `Khaos-v2` a:
- persistência de `corpus_tokens` dentro do `.npz` (retrocompatível com tabelas legadas);
- normalização automática de confiança (`normalized_log_rate`) em `lookup_batch` e `lookup_last`,
  eliminando *count shift* entre cartuchos de portes distintos (`5M` vs. `600M` vs. `10B` tok);
- compilação preguiçosa e automática de `_count_engine.cpp` (C++17 + OpenMP) em
  `.cache/khaos_core/libcount_engine.so`.
"""

from __future__ import annotations

import ctypes
import hashlib
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from khaos_core.nn.count_memory import CountPackNp, normalized_log_rate

MAX_CPP_ORDER = 8
MAX_CPP_TOP_J = 8

ROOT = Path(__file__).resolve().parents[3]
CPP_SRC = Path(__file__).resolve().parent / "_count_engine.cpp"
LIB_PATH = ROOT / ".cache/khaos_core/libcount_engine.so"

_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    """Compila (se necessário) e carrega a biblioteca compartilhada C++17 + OpenMP."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    need_build = (not LIB_PATH.exists()) or (CPP_SRC.stat().st_mtime > LIB_PATH.stat().st_mtime)
    if need_build:
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fopenmp",
            str(CPP_SRC),
            "-o",
            str(LIB_PATH),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(LIB_PATH))
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    i64_p = ctypes.POINTER(ctypes.c_int64)
    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.count_build_table.argtypes = [
        u16_p,
        ctypes.c_int64,
        u16_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.count_build_table.restype = ctypes.c_void_p

    lib.count_load_table.argtypes = [
        u64_p,
        u32_p,
        u16_p,
        u8_p,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.count_load_table.restype = ctypes.c_void_p

    lib.count_num_keys.argtypes = [ctypes.c_void_p]
    lib.count_num_keys.restype = ctypes.c_int64

    lib.count_export_table.argtypes = [ctypes.c_void_p, u64_p, u32_p, u16_p, u8_p]
    lib.count_export_table.restype = None

    lib.count_free_table.argtypes = [ctypes.c_void_p]
    lib.count_free_table.restype = None

    lib.count_lookup_batch.argtypes = [
        ctypes.c_void_p,
        u16_p,
        ctypes.c_int64,
        ctypes.c_int64,
        u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        u16_p,
        f32_p,
        f32_p,
        u8_p,
    ]
    lib.count_lookup_batch.restype = None

    lib.count_lookup_last.argtypes = [
        ctypes.c_void_p,
        u16_p,
        ctypes.c_int64,
        u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        u16_p,
        f32_p,
        f32_p,
        u8_p,
    ]
    lib.count_lookup_last.restype = None

    lib.count_diag_batch.argtypes = [
        ctypes.c_void_p,
        u16_p,
        u16_p,
        ctypes.c_int64,
        ctypes.c_int64,
        u16_p,
        ctypes.c_int,
        i64_p,
        i64_p,
        i64_p,
        f64_p,
        i64_p,
        i64_p,
        i64_p,
    ]
    lib.count_diag_batch.restype = None

    _LIB_CACHE = lib
    return lib


def compute_array_fingerprint(arr: np.ndarray) -> str:
    """Fingerprint SHA-256 rápido e determinístico de um shard `uint16` (`< 2 ms` em 3B tok).

    Combina tamanho total + amostra do início, meio e fim do array para detectar
    imediatamente reuso indevido de tabelas `COUNT` geradas sobre outro `train.bin`.
    """
    flat = np.asarray(arr, dtype=np.uint16).reshape(-1)
    n = int(flat.size)
    h = hashlib.sha256()
    h.update(f"u16:{n}:".encode())
    sample = min(n, 262_144)
    if sample > 0:
        h.update(np.ascontiguousarray(flat[:sample]).tobytes())
        mid = max(0, (n - sample) // 2)
        h.update(np.ascontiguousarray(flat[mid : mid + sample]).tobytes())
        h.update(np.ascontiguousarray(flat[n - sample :]).tobytes())
    return h.hexdigest()[:32]


def _check_ids_in_range(arr: np.ndarray, limit: int, label: str) -> None:
    """Valida que todos os IDs estão em `[0, limit)` sem alocar cópia para shards gigantes."""
    flat = arr.reshape(-1)
    if flat.size == 0:
        return
    chunk = 32_000_000
    for off in range(0, flat.size, chunk):
        cmax = int(flat[off : off + chunk].max())
        if cmax >= limit:
            raise ValueError(
                f"{label} contém token ID {cmax} >= tamanho do mapa ({limit})."
            )


def build_identity_map(vocab_size: int) -> np.ndarray:
    """Mapa identidade `raw_id -> raw_id` (chaves brutas `raw` — padrão vencedor no Mini-Lab)."""
    return np.arange(vocab_size, dtype=np.uint16)


def build_canonical_map(
    tokenizer_path: Path, *, strip_accents: bool = False
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Constrói mapa estático `raw_id -> canonical_id` estilo Engram (opcional)."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tok.get_vocab_size()
    canon_to_id: dict[str, int] = {}
    mapping = np.zeros(vocab_size, dtype=np.uint16)

    for tid in range(vocab_size):
        piece = tok.decode([tid], skip_special_tokens=False)
        norm = unicodedata.normalize("NFKC", piece)
        if strip_accents:
            norm = "".join(
                ch for ch in unicodedata.normalize("NFD", norm) if unicodedata.category(ch) != "Mn"
            )
        norm = norm.lower()
        if norm.strip():
            norm = " ".join(norm.split())
        if norm not in canon_to_id:
            canon_to_id[norm] = len(canon_to_id)
        mapping[tid] = canon_to_id[norm]

    n_canon = len(canon_to_id)
    info = {
        "vocab_size": vocab_size,
        "canonical_vocab_size": n_canon,
        "compression_pct": round(100.0 * (1.0 - n_canon / vocab_size), 2),
        "strip_accents": strip_accents,
    }
    return mapping, info


class CountTable:
    """Tabela Hash Multi-n `COUNT` residente em RAM com lookup O(1) em C++17."""

    def __init__(
        self,
        handle: int,
        *,
        max_order: int,
        top_m: int,
        raw_to_canon: np.ndarray,
        corpus_tokens: int = 0,
        excl_start: int = 0,
        excl_end: int = 0,
        source_tokens: int = 0,
        source_fingerprint: str = "",
    ) -> None:
        self._lib = _get_lib()
        self._handle = handle
        self.max_order = max_order
        self.top_m = top_m
        self.raw_to_canon = np.ascontiguousarray(raw_to_canon, dtype=np.uint16)
        self.corpus_tokens = int(corpus_tokens)
        self.excl_start = int(excl_start)
        self.excl_end = int(excl_end)
        self.source_tokens = int(source_tokens)
        self.source_fingerprint = str(source_fingerprint)
        self.num_keys = int(self._lib.count_num_keys(self._handle))

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.count_free_table(self._handle)
            self._handle = None

    @property
    def payload_mib(self) -> float:
        """Tamanho em MiB dos vetores persistentes (keys + counts + tok_ids + probs)."""
        nbytes = self.num_keys * (8 + 4 + 2 * self.top_m + self.top_m)
        return nbytes / (1024 * 1024)

    @property
    def total_ram_mib(self) -> float:
        """Tamanho total em RAM em MiB (vetores + índice hash open-addressing)."""
        cap = 16
        while cap < self.num_keys * 2:
            cap <<= 1
        ht_bytes = cap * (8 + 4)
        payload_bytes = self.num_keys * (8 + 4 + 2 * self.top_m + self.top_m)
        return (payload_bytes + ht_bytes) / (1024 * 1024)

    @classmethod
    def build(
        cls,
        tokens: np.ndarray,
        *,
        raw_to_canon: np.ndarray,
        max_order: int = 4,
        top_m: int = 16,
        min_count: int = 5,
        max_keys: int = 2_000_000,
        excl_start: int = 0,
        excl_end: int = 0,
        cms_log2: int = 26,
        num_shards: int = 8,
    ) -> CountTable:
        """Constrói a tabela em 2 passadas (CMS + contagem exata sharded) com exclusão K-fold."""
        if not (1 <= max_order <= MAX_CPP_ORDER):
            raise ValueError(f"max_order deve estar em [1, {MAX_CPP_ORDER}], obtido {max_order}.")
        if top_m < 1:
            raise ValueError(f"top_m deve ser >= 1, obtido {top_m}.")
        lib = _get_lib()
        arr = np.ascontiguousarray(tokens, dtype=np.uint16)
        cmap = np.ascontiguousarray(raw_to_canon, dtype=np.uint16)
        _check_ids_in_range(arr, int(cmap.size), "tokens")
        fp = compute_array_fingerprint(arr)
        handle = lib.count_build_table(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(arr.size),
            cmap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(excl_start),
            int(excl_end),
            int(max_order),
            int(top_m),
            int(min_count),
            int(max_keys),
            int(cms_log2),
            int(num_shards),
        )
        excl_len = max(0, min(int(excl_end), int(arr.size)) - max(0, int(excl_start)))
        eff_corpus_tokens = max(1, int(arr.size) - excl_len)
        return cls(
            handle,
            max_order=max_order,
            top_m=top_m,
            raw_to_canon=cmap,
            corpus_tokens=eff_corpus_tokens,
            excl_start=int(excl_start),
            excl_end=int(excl_end),
            source_tokens=int(arr.size),
            source_fingerprint=fp,
        )

    def export_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        keys = np.empty(self.num_keys, dtype=np.uint64)
        counts = np.empty(self.num_keys, dtype=np.uint32)
        tok_ids = np.empty((self.num_keys, self.top_m), dtype=np.uint16)
        probs = np.empty((self.num_keys, self.top_m), dtype=np.uint8)
        self._lib.count_export_table(
            self._handle,
            keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return keys, counts, tok_ids, probs

    def save(self, path: Path) -> None:
        """Persiste a tabela em `.npz` com `corpus_tokens` e metadados de proveniência."""
        path.parent.mkdir(parents=True, exist_ok=True)
        keys, counts, tok_ids, probs = self.export_arrays()
        np.savez(
            path,
            keys=keys,
            counts=counts,
            tok_ids=tok_ids,
            probs=probs,
            raw_to_canon=self.raw_to_canon,
            meta=np.array(
                [
                    self.max_order,
                    self.top_m,
                    self.corpus_tokens,
                    self.excl_start,
                    self.excl_end,
                    self.source_tokens,
                ],
                dtype=np.int64,
            ),
            source_fingerprint=np.array(self.source_fingerprint, dtype="U64"),
        )

    @classmethod
    def load(cls, path: Path, *, corpus_tokens_override: int | None = None) -> CountTable:
        """Carrega `.npz` (retrocompatível com arquivos legados sem proveniência/corpus_tokens)."""
        lib = _get_lib()
        d = np.load(path)
        keys = np.ascontiguousarray(d["keys"], dtype=np.uint64)
        counts = np.ascontiguousarray(d["counts"], dtype=np.uint32)
        tok_ids = np.ascontiguousarray(d["tok_ids"], dtype=np.uint16)
        probs = np.ascontiguousarray(d["probs"], dtype=np.uint8)
        cmap = np.ascontiguousarray(d["raw_to_canon"], dtype=np.uint16)
        meta = d["meta"]
        max_order, top_m = int(meta[0]), int(meta[1])
        if not (1 <= max_order <= MAX_CPP_ORDER):
            raise ValueError(f"max_order inválido no arquivo {path}: {max_order}")
        stored_tokens = int(meta[2]) if meta.size >= 3 else 0
        excl_start = int(meta[3]) if meta.size >= 4 else 0
        excl_end = int(meta[4]) if meta.size >= 5 else 0
        source_tokens = int(meta[5]) if meta.size >= 6 else 0
        source_fp = str(d["source_fingerprint"].item()) if "source_fingerprint" in d.files else ""
        eff_tokens = (
            int(corpus_tokens_override) if corpus_tokens_override is not None else stored_tokens
        )
        handle = lib.count_load_table(
            keys.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(keys.size),
            int(top_m),
        )
        return cls(
            handle,
            max_order=max_order,
            top_m=top_m,
            raw_to_canon=cmap,
            corpus_tokens=eff_tokens,
            excl_start=excl_start,
            excl_end=excl_end,
            source_tokens=source_tokens,
            source_fingerprint=source_fp,
        )

    def lookup_batch(
        self,
        raw_batch: np.ndarray,
        *,
        top_j: int = 2,
        backoff_alpha: float = 0.4,
        normalize_conf: bool = True,
        ref_tokens: float = 1_000_000_000.0,
    ) -> CountPackNp:
        """Consulta um lote `(B, T)` em paralelo (OpenMP) retornando `(ids, w, conf, orders)`."""
        if not (1 <= top_j <= MAX_CPP_TOP_J):
            raise ValueError(f"top_j deve estar em [1, {MAX_CPP_TOP_J}], obtido {top_j}.")
        arr = np.ascontiguousarray(raw_batch, dtype=np.uint16)
        if arr.ndim != 2:
            raise ValueError(f"raw_batch deve ser 2D [B, T], obtido shape={arr.shape}.")
        if arr.size > 0 and int(arr.max()) >= int(self.raw_to_canon.size):
            raise ValueError(
                f"raw_batch contém ID {int(arr.max())} >= vocab {int(self.raw_to_canon.size)}."
            )
        bsz, seq_len = arr.shape
        out_tok_ids = np.empty((bsz, seq_len, top_j, self.top_m), dtype=np.uint16)
        out_weights = np.empty((bsz, seq_len, top_j, self.top_m), dtype=np.float32)
        out_log_cnt = np.empty((bsz, seq_len, top_j), dtype=np.float32)
        out_orders = np.empty((bsz, seq_len, top_j), dtype=np.uint8)
        self._lib.count_lookup_batch(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(bsz),
            int(seq_len),
            self.raw_to_canon.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(self.max_order),
            int(top_j),
            float(backoff_alpha),
            out_tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_log_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_orders.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if normalize_conf and self.corpus_tokens > 0:
            out_log_cnt = normalized_log_rate(
                out_log_cnt, float(self.corpus_tokens), ref_tokens=ref_tokens
            )
        return out_tok_ids, out_weights, out_log_cnt, out_orders

    def lookup_last(
        self,
        ctx_u16: np.ndarray,
        *,
        top_j: int = 2,
        backoff_alpha: float = 0.4,
        normalize_conf: bool = True,
        ref_tokens: float = 1_000_000_000.0,
        buffers: CountPackNp | None = None,
    ) -> CountPackNp:
        """Consulta 1 única posição (último token de `ctx_u16`, sem OpenMP) para geração."""
        if not (1 <= top_j <= MAX_CPP_TOP_J):
            raise ValueError(f"top_j deve estar em [1, {MAX_CPP_TOP_J}], obtido {top_j}.")
        arr = np.ascontiguousarray(ctx_u16, dtype=np.uint16).reshape(-1)
        if arr.size > 0 and int(arr.max()) >= int(self.raw_to_canon.size):
            raise ValueError(
                f"ctx_u16 contém ID {int(arr.max())} >= vocab {int(self.raw_to_canon.size)}."
            )
        if buffers is None:
            out_tok_ids = np.empty((1, 1, top_j, self.top_m), dtype=np.uint16)
            out_weights = np.empty((1, 1, top_j, self.top_m), dtype=np.float32)
            out_log_cnt = np.empty((1, 1, top_j), dtype=np.float32)
            out_orders = np.empty((1, 1, top_j), dtype=np.uint8)
        else:
            out_tok_ids, out_weights, out_log_cnt, out_orders = buffers
            exp_jm = (1, 1, top_j, self.top_m)
            exp_j = (1, 1, top_j)
            checks = [
                ("tok_ids", out_tok_ids, exp_jm, np.uint16),
                ("weights", out_weights, exp_jm, np.float32),
                ("log_cnt", out_log_cnt, exp_j, np.float32),
                ("orders", out_orders, exp_j, np.uint8),
            ]
            for name, buf, exp_shape, exp_dtype in checks:
                if buf.shape != exp_shape or buf.dtype != exp_dtype or not buf.flags.c_contiguous:
                    raise ValueError(
                        f"Buffer '{name}' inválido: esperado shape={exp_shape}, "
                        f"dtype={exp_dtype}, C-contíguo; obtido shape={buf.shape}, "
                        f"dtype={buf.dtype}, C={buf.flags.c_contiguous}."
                    )
        self._lib.count_lookup_last(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(arr.size),
            self.raw_to_canon.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(self.max_order),
            int(top_j),
            float(backoff_alpha),
            out_tok_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_log_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_orders.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if normalize_conf and self.corpus_tokens > 0:
            scale = np.float32(ref_tokens / max(1.0, float(self.corpus_tokens)))
            np.expm1(out_log_cnt, out=out_log_cnt)
            np.maximum(out_log_cnt, np.float32(0.0), out=out_log_cnt)
            out_log_cnt *= scale
            np.log1p(out_log_cnt, out=out_log_cnt)
        return out_tok_ids, out_weights, out_log_cnt, out_orders

    def diagnose(self, xs: np.ndarray, ys: np.ndarray) -> dict:
        """Mede cobertura por ordem (`n=1..max_order`), `hit@1`, `hit@m` e prob média no alvo."""
        ax = np.ascontiguousarray(xs, dtype=np.uint16)
        ay = np.ascontiguousarray(ys, dtype=np.uint16)
        if ax.ndim != 2 or ay.shape != ax.shape:
            raise ValueError(
                f"xs e ys devem ser 2D com o mesmo shape; obtido xs={ax.shape}, ys={ay.shape}."
            )
        if ax.size > 0 and int(ax.max()) >= int(self.raw_to_canon.size):
            raise ValueError(
                f"xs contém ID {int(ax.max())} >= vocab {int(self.raw_to_canon.size)}."
            )
        bsz, seq_len = ax.shape
        total = int(bsz * seq_len)

        hits = np.zeros(self.max_order, dtype=np.int64)
        hit1 = np.zeros(self.max_order, dtype=np.int64)
        hitm = np.zeros(self.max_order, dtype=np.int64)
        tprob = np.zeros(self.max_order, dtype=np.float64)
        lhist = np.zeros(self.max_order + 1, dtype=np.int64)
        lhit1 = np.zeros(1, dtype=np.int64)
        lhitm = np.zeros(1, dtype=np.int64)

        self._lib.count_diag_batch(
            self._handle,
            ax.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ay.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(bsz),
            int(seq_len),
            self.raw_to_canon.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(self.max_order),
            hits.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            hit1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            hitm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            lhist.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            lhit1.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            lhitm.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )

        by_order = {}
        for o in range(1, self.max_order + 1):
            h_cnt = int(hits[o - 1])
            by_order[f"n={o}"] = {
                "hit_rate_pct": round(100.0 * h_cnt / total, 2),
                "hit1_given_hit_pct": round(100.0 * int(hit1[o - 1]) / max(1, h_cnt), 2),
                "hitm_given_hit_pct": round(100.0 * int(hitm[o - 1]) / max(1, h_cnt), 2),
                "mean_target_prob_given_hit": round(float(tprob[o - 1]) / max(1, h_cnt), 4),
            }
        longest_hist = {
            f"n={o}": round(100.0 * int(lhist[o]) / total, 2) for o in range(self.max_order + 1)
        }
        return {
            "total_tokens": total,
            "num_keys": self.num_keys,
            "corpus_tokens": self.corpus_tokens,
            "payload_mib": round(self.payload_mib, 2),
            "total_ram_mib": round(self.total_ram_mib, 2),
            "longest_order_hist_pct": longest_hist,
            "longest_hit1_pct": round(100.0 * int(lhit1[0]) / total, 2),
            "longest_hitm_pct": round(100.0 * int(lhitm[0]) / total, 2),
            "by_order": by_order,
        }
