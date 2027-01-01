#!/usr/bin/env python3
"""CLI da Etapa 10: constrói tabelas hash `COUNT` 4-fold + `full.npz` da `Khaos-v2`.

Lê `data/shards/v2/train.bin` via `np.memmap` (zero cópia para RAM) e gera:
- `fold_0.npz` .. `fold_{K-1}.npz`: tabelas *out-of-fold* estritas (cada uma exclui
  exatamente `[q_start, q_end)` do `train.bin`), usadas pelo `KFoldCountPrefetcher` no
  pré-treino do `pilot_60m` e do `khaos_v2_150m` com **zero vazamento in-fold**;
- `full.npz`: tabela completa sobre 100% do `train.bin`, usada como cartucho principal
  na avaliação e inferência (nunca usada no treino);
- `report.json`: diagnóstico `CountTable.diagnose()` da `full.npz` sobre todos os splits
  de validação (`val.bin`, `val_pt_general.bin`, `val_pt_scielo.bin`, `val_python.bin`,
  `val_en_tech.bin`), registrando `hit@1`, `hit@16`, cobertura por ordem `n=1..4` e RAM.

Exemplos:
  # 1) Construção oficial (K=4 folds + full, 2M chaves, top_m=16, max_order=4)
  .venv/bin/python -u scripts/v2/build_count_tables.py

  # 2) Construção em diretório de smoke test
  .venv/bin/python -u scripts/v2/build_count_tables.py \
    --shards-dir /tmp/shards_v2_smoke --output-dir /tmp/count_v2_smoke \
    --min-count 3 --max-keys 200000
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.memory.table import (  # noqa: E402
    CountTable,
    build_identity_map,
    compute_array_fingerprint,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Constrói tabelas COUNT K-fold (treino) e full.npz (inferência) da Khaos-v2."
    )
    ap.add_argument(
        "--shards-dir",
        type=Path,
        default=ROOT / "data/shards/v2",
        help="Diretório contendo train.bin e val*.bin.",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
        help="Tokenizador oficial da v2 (usado para obter vocab_size exato).",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/count_tables/v2",
        help="Diretório de saída para fold_*.npz, full.npz e report.json.",
    )
    ap.add_argument("--num-folds", type=int, default=4, help="Número de folds K (padrão: 4).")
    ap.add_argument("--max-order", type=int, default=4, help="Ordem máxima n-grama (padrão: 4).")
    ap.add_argument("--top-m", type=int, default=16, help="Top-m candidatos/chave (padrão: 16).")
    ap.add_argument(
        "--max-keys",
        type=int,
        default=2_000_000,
        help="Orçamento máximo de chaves por tabela (padrão: 2M -> ~115 MiB payload).",
    )
    ap.add_argument(
        "--min-count",
        type=int,
        default=0,
        help="Contagem mínima de ocorrência (0 = ajuste automático pelo tamanho do corpus).",
    )
    ap.add_argument(
        "--cms-log2",
        type=int,
        default=0,
        help="Log2 do CMS (0 = automático: 28 para >=1B tok, 26 caso contrário).",
    )
    ap.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help="Shards da passada exata (0 = automático: 32 para >=1B tok, 8 caso contrário).",
    )
    ap.add_argument(
        "--diag-windows",
        type=int,
        default=256,
        help="Número de janelas de 1024 tokens avaliadas por split de validação no diagnóstico.",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Pula arquivos `.npz` já existentes em --output-dir (útil para retomar).",
    )
    return ap.parse_args()


def _auto_build_params(
    n_tokens: int,
    *,
    min_count: int,
    cms_log2: int,
    num_shards: int,
) -> tuple[int, int, int]:
    """Escolhe defaults seguros de RAM e poda para o porte real de `train.bin`."""
    eff_min = min_count if min_count > 0 else (10 if n_tokens >= 1_500_000_000 else 5)
    eff_cms = cms_log2 if cms_log2 > 0 else (28 if n_tokens >= 1_000_000_000 else 26)
    eff_shards = num_shards if num_shards > 0 else (32 if n_tokens >= 1_000_000_000 else 8)
    return eff_min, eff_cms, eff_shards


def _diagnose_on_val_bin(
    table: CountTable,
    val_path: Path,
    *,
    seq_len: int = 1024,
    max_windows: int = 256,
) -> dict:
    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    max_possible = (arr.size - 1) // seq_len
    if max_possible <= 0:
        return {"skipped": True, "reason": f"split muito curto ({arr.size} tokens)"}
    n_win = min(max_windows, max_possible)
    # Distribui janelas uniformemente ao longo de todo o split de validação (evita viés do início)
    starts = np.linspace(0, arr.size - seq_len - 1, num=n_win, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    chunks = arr[starts[:, None] + offsets]
    xs = np.ascontiguousarray(chunks[:, :-1], dtype=np.uint16)
    ys = np.ascontiguousarray(chunks[:, 1:], dtype=np.uint16)
    return table.diagnose(xs, ys)


def _verify_reused_table(
    tbl: CountTable,
    path: Path,
    *,
    expected_fp: str,
    expected_excl: tuple[int, int],
    expected_order: int,
    expected_top_m: int,
) -> None:
    """Impede reuso silencioso via `--skip-existing` de tabela pertencente a outro shard/fold."""
    if tbl.max_order != expected_order or tbl.top_m != expected_top_m:
        raise RuntimeError(
            f"Tabela existente {path.name} incompatível: "
            f"(order={tbl.max_order}, top_m={tbl.top_m}) != ({expected_order}, {expected_top_m})."
        )
    if tbl.source_fingerprint != expected_fp:
        raise RuntimeError(
            f"Tabela existente {path.name} pertence a outro train.bin "
            f"(fp={tbl.source_fingerprint!r} != {expected_fp!r}). "
            "Remova-a ou rode sem --skip-existing."
        )
    if (tbl.excl_start, tbl.excl_end) != expected_excl:
        raise RuntimeError(
            f"Tabela existente {path.name} tem faixa de exclusão "
            f"[{tbl.excl_start}, {tbl.excl_end}) != {expected_excl}."
        )


def main() -> None:
    args = parse_args()
    train_path = args.shards_dir / "train.bin"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} não encontrado. Rode `scripts/v2/prepare_shards.py` primeiro."
        )

    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    raw_to_canon = build_identity_map(vocab_size)

    train_mm = np.memmap(train_path, dtype=np.uint16, mode="r")
    n_tokens = int(train_mm.size)
    train_fp = compute_array_fingerprint(train_mm)
    fold_size = n_tokens // args.num_folds
    min_count, cms_log2, num_shards = _auto_build_params(
        n_tokens,
        min_count=args.min_count,
        cms_log2=args.cms_log2,
        num_shards=args.num_shards,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("=== Khaos-v2 | Etapa 10: Construção de Tabelas COUNT 4-fold + Full ===", flush=True)
    print(
        f"  train.bin  : {n_tokens:,} tok ({n_tokens / 1e9:.3f}B) | vocab={vocab_size} | "
        f"fp={train_fp[:12]}",
        flush=True,
    )
    print(
        f"  parâmetros : K={args.num_folds} | max_order={args.max_order} | top_m={args.top_m} | "
        f"max_keys={args.max_keys:,} | min_count={min_count} | cms_log2={cms_log2} | "
        f"num_shards={num_shards}",
        flush=True,
    )

    t_all = time.perf_counter()
    tables_meta: dict[str, dict] = {}

    # 1) Folds out-of-fold (fold_0..fold_{K-1})
    for q in range(args.num_folds):
        q_start = q * fold_size
        q_end = n_tokens if q == args.num_folds - 1 else (q + 1) * fold_size
        out_path = args.output_dir / f"fold_{q}.npz"
        if args.skip_existing and out_path.exists():
            tbl = CountTable.load(out_path)
            _verify_reused_table(
                tbl,
                out_path,
                expected_fp=train_fp,
                expected_excl=(q_start, q_end),
                expected_order=args.max_order,
                expected_top_m=args.top_m,
            )
            tables_meta[f"fold_{q}"] = {
                "path": out_path.name,
                "reused": True,
                "excl_start": q_start,
                "excl_end": q_end,
                "source_fingerprint": tbl.source_fingerprint,
                "corpus_tokens": tbl.corpus_tokens,
                "num_keys": tbl.num_keys,
                "payload_mib": round(tbl.payload_mib, 2),
                "total_ram_mib": round(tbl.total_ram_mib, 2),
            }
            print(
                f"  [reuso] fold_{q}.npz | keys={tbl.num_keys:,} | "
                f"corpus={tbl.corpus_tokens:,} | RAM={tbl.total_ram_mib:.1f} MiB",
                flush=True,
            )
            del tbl
            gc.collect()
            continue

        t0 = time.perf_counter()
        tbl = CountTable.build(
            train_mm,
            raw_to_canon=raw_to_canon,
            max_order=args.max_order,
            top_m=args.top_m,
            min_count=min_count,
            max_keys=args.max_keys,
            excl_start=q_start,
            excl_end=q_end,
            cms_log2=cms_log2,
            num_shards=num_shards,
        )
        tbl.save(out_path)
        el = round(time.perf_counter() - t0, 1)
        tables_meta[f"fold_{q}"] = {
            "path": out_path.name,
            "reused": False,
            "excl_start": q_start,
            "excl_end": q_end,
            "corpus_tokens": tbl.corpus_tokens,
            "num_keys": tbl.num_keys,
            "payload_mib": round(tbl.payload_mib, 2),
            "total_ram_mib": round(tbl.total_ram_mib, 2),
            "disk_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
            "elapsed_s": el,
        }
        print(
            f"  [ok] fold_{q}.npz | excl=[{q_start:,}, {q_end:,}) | "
            f"keys={tbl.num_keys:,} | RAM={tbl.total_ram_mib:.1f} MiB | {el}s",
            flush=True,
        )
        del tbl
        gc.collect()

    # 2) Tabela full.npz (100% do train.bin — uso exclusivo em avaliação/inferência)
    full_path = args.output_dir / "full.npz"
    if args.skip_existing and full_path.exists():
        full_tbl = CountTable.load(full_path)
        _verify_reused_table(
            full_tbl,
            full_path,
            expected_fp=train_fp,
            expected_excl=(0, 0),
            expected_order=args.max_order,
            expected_top_m=args.top_m,
        )
        tables_meta["full"] = {
            "path": full_path.name,
            "reused": True,
            "source_fingerprint": full_tbl.source_fingerprint,
            "corpus_tokens": full_tbl.corpus_tokens,
            "num_keys": full_tbl.num_keys,
            "payload_mib": round(full_tbl.payload_mib, 2),
            "total_ram_mib": round(full_tbl.total_ram_mib, 2),
        }
        print(
            f"  [reuso] full.npz | keys={full_tbl.num_keys:,} | "
            f"RAM={full_tbl.total_ram_mib:.1f} MiB",
            flush=True,
        )
    else:
        t0 = time.perf_counter()
        full_tbl = CountTable.build(
            train_mm,
            raw_to_canon=raw_to_canon,
            max_order=args.max_order,
            top_m=args.top_m,
            min_count=min_count,
            max_keys=args.max_keys,
            excl_start=0,
            excl_end=0,
            cms_log2=cms_log2,
            num_shards=num_shards,
        )
        full_tbl.save(full_path)
        el = round(time.perf_counter() - t0, 1)
        tables_meta["full"] = {
            "path": full_path.name,
            "reused": False,
            "corpus_tokens": full_tbl.corpus_tokens,
            "num_keys": full_tbl.num_keys,
            "payload_mib": round(full_tbl.payload_mib, 2),
            "total_ram_mib": round(full_tbl.total_ram_mib, 2),
            "disk_mib": round(full_path.stat().st_size / (1024 * 1024), 2),
            "elapsed_s": el,
        }
        print(
            f"  [ok] full.npz | keys={full_tbl.num_keys:,} | "
            f"RAM={full_tbl.total_ram_mib:.1f} MiB | {el}s",
            flush=True,
        )

    # 3) Diagnóstico da tabela full.npz em cada split de validação
    print("\n=== Diagnóstico de Cobertura COUNT (`full.npz` em validação) ===", flush=True)
    diagnostics: dict[str, dict] = {}
    val_candidates = [
        "val.bin",
        "val_pt_general.bin",
        "val_pt_scielo.bin",
        "val_python.bin",
        "val_en_tech.bin",
    ]
    for fname in val_candidates:
        vp = args.shards_dir / fname
        if not vp.exists():
            continue
        diag = _diagnose_on_val_bin(full_tbl, vp, max_windows=args.diag_windows)
        diagnostics[fname] = diag
        if not diag.get("skipped"):
            print(
                f"  - {fname:18s} | hit@1={diag['longest_hit1_pct']:5.2f}% | "
                f"hit@16={diag['longest_hitm_pct']:5.2f}% | "
                f"n=4={diag['longest_order_hist_pct'].get('n=4', 0.0):5.2f}% | "
                f"n=0(miss)={diag['longest_order_hist_pct'].get('n=0', 0.0):5.2f}%",
                flush=True,
            )

    report = {
        "schema_version": "2.0",
        "shards_dir": str(args.shards_dir),
        "tokenizer_path": str(args.tokenizer),
        "vocab_size": vocab_size,
        "train_tokens": n_tokens,
        "train_fingerprint": train_fp,
        "config": {
            "num_folds": args.num_folds,
            "max_order": args.max_order,
            "top_m": args.top_m,
            "max_keys": args.max_keys,
            "min_count": min_count,
            "cms_log2": cms_log2,
            "num_shards": num_shards,
            "key_mode": "raw_identity",
        },
        "tables": tables_meta,
        "validation_diagnostics_full": diagnostics,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nRelatório salvo em: {report_path}", flush=True)


if __name__ == "__main__":
    main()
