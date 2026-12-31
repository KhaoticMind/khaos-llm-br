"""Constrói e salva em disco os 4 folds disjuntos + tabela full + cartucho SciELO (`COUNT`).

Receita congelada pela Fase 0:
- Chaves brutas (`raw`, preservando capitalização e acentos PT-BR: `coco != cocô`);
- `n ∈ {1..4}`, `top_m = 16`, `min_count = 10`, `max_keys = 2M` (`114 MiB`, ~0,5 ms/batch);
- 4 folds disjuntos sobre `train.bin` (`2,21B` tok divididos em 4 quadrantes `Q0..Q3`):
  cada `fold_q` usa `3 × 200M = 600M` tokens estritamente fora do quadrante `q` (**0% vazamento**);
- `full_600m`: `4 × 150M = 600M` tokens (mesma escala exata de contagens dos folds de treino!);
- `scielo_cart`: construído nos `66,42M` tok disjuntos de `SciELO` (`min_count=3`, `raw`, `m=16`).

Retomável: pula arquivos `.npz` já salvos em `.cache/count_memory/tables/`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_TOKENIZER_PATH, LAB_TRAIN_BIN  # noqa: E402
from count_memory.table import CountTable, build_identity_map  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache/count_memory"
TABLES_DIR = CACHE_DIR / "tables"

NUM_FOLDS = 4
PER_QUAD_FOLD_TOKS = 200_000_000  # 3 * 200M = 600M tok por fold
PER_QUAD_FULL_TOKS = 150_000_000  # 4 * 150M = 600M tok (mesma escala de contagens!)


def _file_fingerprint(path: Path, sample_bytes: int = 1_048_576) -> dict:
    """Fingerprint rápido (tamanho + SHA-256 do 1º e último MiB) para validar caches."""
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(sample_bytes))
        if st.st_size > sample_bytes:
            f.seek(max(0, st.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return {"size": st.st_size, "sha256_head_tail": h.hexdigest()[:16]}


def _cache_valid(npz_path: Path, expected_meta: dict) -> bool:
    meta_path = npz_path.with_suffix(".meta.json")
    if not npz_path.exists() or not meta_path.exists():
        return False
    try:
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return saved == expected_meta


def _write_meta(npz_path: Path, meta: dict) -> None:
    npz_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )


def build_all_tables(*, use_eos1: bool = False) -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    cmap = build_identity_map(tok.get_vocab_size())
    eos_id = tok.token_to_id("<|end_of_text|>") if use_eos1 else 0
    if eos_id is None:
        eos_id = 1 if use_eos1 else 0
    suffix = "eos1_raw_m16" if use_eos1 else "raw_m16"

    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    n_tr = len(train_mm)
    q_len = n_tr // NUM_FOLDS
    base_meta = {
        "train_bin": _file_fingerprint(LAB_TRAIN_BIN),
        "tokenizer": _file_fingerprint(LAB_TOKENIZER_PATH),
        "eos_id": int(eos_id),
        "max_order": 4,
        "top_m": 16,
        "min_count": 10,
        "max_keys": 2_000_000,
        "num_folds": NUM_FOLDS,
    }

    paths: dict[str, Path] = {}

    # 1) 4 folds disjuntos para treino sem vazamento (0% sobreposição com o quadrante excluído)
    for q in range(NUM_FOLDS):
        out = TABLES_DIR / f"train_fold{q}_{suffix}.npz"
        paths[f"fold{q}"] = out
        fold_meta = {**base_meta, "kind": f"fold{q}", "per_quad_toks": PER_QUAD_FOLD_TOKS}
        if (use_eos1 and _cache_valid(out, fold_meta)) or ((not use_eos1) and out.exists()):
            print(f"  [cache] {out.name}", flush=True)
            continue
        t0 = time.perf_counter()
        chunks = [
            np.asarray(
                train_mm[o * q_len : o * q_len + PER_QUAD_FOLD_TOKS],
                dtype=np.uint16,
            )
            for o in range(NUM_FOLDS)
            if o != q
        ]
        # Separadores EOS entre quadrantes evitam n-gramas artificiais na emenda
        sep = np.full(8, int(eos_id), dtype=np.uint16)
        buf = np.concatenate([chunks[0], sep, chunks[1], sep, chunks[2]])
        tbl = CountTable.build(
            buf,
            raw_to_canon=cmap,
            max_order=4,
            top_m=16,
            min_count=10,
            max_keys=2_000_000,
            cms_log2=26,
            num_shards=8,
        )
        tbl.save(out)
        _write_meta(out, fold_meta)
        print(
            f"  [OK] {out.name} | {tbl.num_keys:,} keys | {tbl.total_ram_mib:.1f} MiB RAM | "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 2) Tabela full_600m para validação/teste (mesma escala de 600M tokens dos folds!)
    out_full = TABLES_DIR / f"train_full600m_{suffix}.npz"
    paths["full"] = out_full
    full_meta = {**base_meta, "kind": "full600m", "per_quad_toks": PER_QUAD_FULL_TOKS}
    if (use_eos1 and _cache_valid(out_full, full_meta)) or ((not use_eos1) and out_full.exists()):
        print(f"  [cache] {out_full.name}", flush=True)
    else:
        t0 = time.perf_counter()
        sep = np.full(8, int(eos_id), dtype=np.uint16)
        parts: list[np.ndarray] = []
        for o in range(NUM_FOLDS):
            if o > 0:
                parts.append(sep)
            parts.append(
                np.asarray(train_mm[o * q_len : o * q_len + PER_QUAD_FULL_TOKS], dtype=np.uint16)
            )
        buf = np.concatenate(parts)
        tbl = CountTable.build(
            buf,
            raw_to_canon=cmap,
            max_order=4,
            top_m=16,
            min_count=10,
            max_keys=2_000_000,
            cms_log2=26,
            num_shards=8,
        )
        tbl.save(out_full)
        _write_meta(out_full, full_meta)
        print(
            f"  [OK] {out_full.name} | {tbl.num_keys:,} keys | {tbl.total_ram_mib:.1f} MiB RAM | "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 3) Cartucho SciELO (raw, m=16, min_count=3) — 80% treino disjunto do SciELO
    out_sci = TABLES_DIR / "scielo_cart_raw_m16.npz"
    paths["scielo"] = out_sci
    if out_sci.exists():
        print(f"  [cache] {out_sci.name}", flush=True)
    elif (CACHE_DIR / "scielo_cartridge_train.npy").exists():
        t0 = time.perf_counter()
        sci_toks = np.load(CACHE_DIR / "scielo_cartridge_train.npy")
        tbl_sci = CountTable.build(
            sci_toks,
            raw_to_canon=cmap,
            max_order=4,
            top_m=16,
            min_count=3,
            max_keys=1_500_000,
            cms_log2=24,
            num_shards=4,
        )
        tbl_sci.save(out_sci)
        print(
            f"  [OK] {out_sci.name} | {tbl_sci.num_keys:,} keys | {tbl_sci.payload_mib:.1f} MiB | "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    return paths


if __name__ == "__main__":
    t_all = time.perf_counter()
    print("=== Construindo tabelas 4-fold + full600m + SciELO (raw, m=16) ===", flush=True)
    build_all_tables()
    dt_min = (time.perf_counter() - t_all) / 60.0
    print(f"=== Todas as tabelas prontas em {dt_min:.1f} min ===", flush=True)
