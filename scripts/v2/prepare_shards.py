#!/usr/bin/env python3
"""CLI da Etapa 10: gera shards binários `uint16` (`memmap`) deduplicados da `Khaos-v2`.

Lê `configs/v2/datasets_manifest.json`, carrega o tokenizador oficial `Regex-BPE 32.768`
(`outputs/tokenizers/khaos_v2_32k/tokenizer.json`), constrói primeiro os splits de
validação descontaminados (`val_pt_general.bin`, `val_pt_scielo.bin`, `val_python.bin`,
`val_en_tech.bin` e `val.bin`), aplica descontaminação em dois níveis (`13`-gramas
estritos contra os 7 benchmarks públicos + deduplicação exata e `32`-gramas contra os
splits de validação) e gera `train.bin` com interleaving proporcional contínuo
(`55% PT-BR / 30% Python / 15% EN`) para balancear todos os 4 folds do `COUNT`.

Exemplos:
  # 1) Smoke test rápido (2 milhões de tokens de treino)
  .venv/bin/python -u scripts/v2/prepare_shards.py \
    --target-tokens 2000000 --val-tokens-per-domain 200000 \
    --combined-val-tokens 400000 --output-dir /tmp/shards_v2_smoke

  # 2) Geração oficial para piloto 60M + Khaos-v2.0-150M (até 3,5B tokens)
  .venv/bin/python -u scripts/v2/prepare_shards.py --target-tokens 3500000000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.data.shards_v2 import build_v2_shards  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Gera shards memmap uint16 deduplicados e intercalados da Khaos-v2."
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs/v2/datasets_manifest.json",
        help="Manifesto de fontes abertas da v2.",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
        help="Tokenizador oficial Regex-BPE 32.768 da v2.",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data/shards/v2",
        help="Diretório de saída para train.bin, val*.bin e metadata.json.",
    )
    ap.add_argument(
        "--target-tokens",
        type=int,
        default=3_500_000_000,
        help="Orçamento máximo de tokens em train.bin (padrão: 3.5B).",
    )
    ap.add_argument(
        "--val-tokens-per-domain",
        type=int,
        default=2_000_000,
        help="Tokens alvo por split de validação de domínio (padrão: 2M).",
    )
    ap.add_argument(
        "--combined-val-tokens",
        type=int,
        default=4_000_000,
        help="Tokens alvo do val.bin combinado 55/30/15 (padrão: 4M).",
    )
    ap.add_argument(
        "--batch-docs",
        type=int,
        default=256,
        help="Documentos por micro-lote de tokenização/interleaving.",
    )
    ap.add_argument(
        "--no-benchmark-dedup",
        action="store_true",
        help="Desliga a indexação dos 7 benchmarks públicos (uso apenas em testes sintéticos).",
    )
    ap.add_argument(
        "--strict-benchmarks",
        action="store_true",
        help="Falha imediatamente se qualquer benchmark do manifesto não estiver em cache.",
    )
    ap.add_argument(
        "--allow-unbalanced-tail",
        action="store_true",
        help="Continua consumindo outros grupos se um grupo esgotar antes de --target-tokens.",
    )
    ap.add_argument(
        "--progress-every-tokens",
        type=int,
        default=200_000_000,
        help="Intervalo de impressão de progresso em train.bin.",
    )
    return ap.parse_args()


def _verify_memmap(path: Path, tokenizer: Tokenizer, vocab_size: int, label: str) -> None:
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    if arr.size == 0:
        raise RuntimeError(f"Shard vazio gerado: {path}")
    # Varre 100% do shard em blocos de 32M tokens (RAM constante, ~0.4s em 3B tok)
    chunk = 32_000_000
    full_max = 0
    for off in range(0, arr.size, chunk):
        cmax = int(arr[off : off + chunk].max())
        if cmax > full_max:
            full_max = cmax
    if full_max >= vocab_size:
        raise RuntimeError(f"ID fora do vocabulário em {label}: max={full_max} >= {vocab_size}")
    preview = tokenizer.decode(arr[:40].tolist(), skip_special_tokens=False).replace("\n", "\\n")
    print(f"  [ok] {label:18s} | {arr.size:13,d} tok | max_id={full_max:5d} | {preview[:80]!r}")


def main() -> None:
    args = parse_args()
    print("=== Khaos-v2 | Etapa 10: Shards memmap uint16 + Descontaminação ===", flush=True)
    print(f"  manifesto  : {args.manifest}", flush=True)
    print(f"  tokenizador: {args.tokenizer}", flush=True)
    print(f"  saída      : {args.output_dir}", flush=True)
    print(
        f"  alvo treino: {args.target_tokens:,} tok ({args.target_tokens / 1e9:.2f}B) | "
        f"val/dom={args.val_tokens_per_domain:,} | val_comb={args.combined_val_tokens:,}",
        flush=True,
    )

    meta = build_v2_shards(
        manifest_path=args.manifest,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        root=ROOT,
        target_train_tokens=args.target_tokens,
        val_tokens_per_domain=args.val_tokens_per_domain,
        combined_val_tokens=args.combined_val_tokens,
        use_benchmark_dedup=not args.no_benchmark_dedup,
        strict_benchmarks=args.strict_benchmarks,
        stop_on_exhausted_group=not args.allow_unbalanced_tail,
        batch_docs=args.batch_docs,
        progress_every_tokens=args.progress_every_tokens,
    )

    tr = meta["train"]
    db = meta["decontamination"]["benchmarks_13gram"]
    dv = meta["decontamination"]["val_overlap_32gram"]
    print("\n=== Resumo da Geração ===", flush=True)
    print(
        f"  train.bin : {tr['tokens']:,} tok ({tr['tokens_billions']:.3f}B) | "
        f"{tr['size_mib']:.1f} MiB | {tr['elapsed_s']:.1f}s | parada={tr['stop_reason']}",
        flush=True,
    )
    print(f"  mix real  : {tr['share_pct_by_group']}", flush=True)
    print(
        f"  dedup exata: {tr['exact_dedup']['duplicates_dropped']:,} docs removidos "
        f"({tr['exact_dedup']['duplicate_rate_pct']:.3f}%)",
        flush=True,
    )
    print(
        f"  bench 13g : {db['docs_flagged']:,} docs bloqueados ({db['flagged_rate_pct']:.4f}%) "
        f"contra {db['num_shingles']:,} shingles | {tr['dropped_benchmark_13gram_by_group']}",
        flush=True,
    )
    print(
        f"  val 32g   : {dv['docs_flagged']:,} docs bloqueados ({dv['flagged_rate_pct']:.4f}%) "
        f"contra {dv['num_shingles']:,} shingles | {tr['dropped_val_32gram_by_group']}",
        flush=True,
    )
    print("  balanceamento por quartil (K=4 folds COUNT):", flush=True)
    for row in tr["quartile_balance_audit"]:
        print(f"    fold_{row['fold']}: {row['tokens']:12,d} tok | {row['share_pct']}", flush=True)

    tok = Tokenizer.from_file(str(args.tokenizer))
    vsize = tok.get_vocab_size()
    print("\n=== Smoke Test memmap ===", flush=True)
    _verify_memmap(args.output_dir / "train.bin", tok, vsize, "train.bin")
    _verify_memmap(args.output_dir / "val.bin", tok, vsize, "val.bin")
    for dom in meta["val_domains"]:
        _verify_memmap(args.output_dir / f"val_{dom}.bin", tok, vsize, f"val_{dom}.bin")
    print(f"\nMetadados completos salvos em: {args.output_dir / 'metadata.json'}", flush=True)


if __name__ == "__main__":
    main()
