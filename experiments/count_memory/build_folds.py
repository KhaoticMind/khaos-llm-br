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


def build_all_tables() -> dict[str, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    cmap = build_identity_map(tok.get_vocab_size())

    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    n_tr = len(train_mm)
    q_len = n_tr // NUM_FOLDS

    paths: dict[str, Path] = {}

    # 1) 4 folds disjuntos para treino sem vazamento (0% sobreposição com o quadrante excluído)
    for q in range(NUM_FOLDS):
        out = TABLES_DIR / f"train_fold{q}_raw_m16.npz"
        paths[f"fold{q}"] = out
        if out.exists():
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
        # Separadores EOS (id=0) entre quadrantes evitam n-gramas artificiais na emenda
        sep = np.zeros(8, dtype=np.uint16)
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
        print(
            f"  [OK] {out.name} | {tbl.num_keys:,} keys | {tbl.payload_mib:.1f} MiB | "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 2) Tabela full_600m para validação/teste (mesma escala de 600M tokens dos folds!)
    out_full = TABLES_DIR / "train_full600m_raw_m16.npz"
    paths["full"] = out_full
    if out_full.exists():
        print(f"  [cache] {out_full.name}", flush=True)
    else:
        t0 = time.perf_counter()
        sep = np.zeros(8, dtype=np.uint16)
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
        print(
            f"  [OK] {out_full.name} | {tbl.num_keys:,} keys | {tbl.payload_mib:.1f} MiB | "
            f"{time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 3) Cartucho SciELO (raw, m=16, min_count=3) — 80% treino disjunto do SciELO
    out_sci = TABLES_DIR / "scielo_cart_raw_m16.npz"
    paths["scielo"] = out_sci
    if out_sci.exists():
        print(f"  [cache] {out_sci.name}", flush=True)
    else:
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
