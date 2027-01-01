#!/usr/bin/env python3
"""Baixa em streaming os dados crus abertos da `Khaos-v2` (Python + EN técnico).

Lê `configs/v2/datasets_manifest.json`, valida as fontes PT-BR já presentes em disco e
baixa apenas o orçamento pedido (`--preset tokenizer` ou `--preset pretrain`) em shards
`.parquet` comprimidos com `zstd` sob `data/raw/v2/`.

Exemplos:
  # 1) Conferir plano e fontes locais sem baixar nada
  .venv/bin/python scripts/v2/download_data.py --preset tokenizer --dry-run

  # 2) Baixar o orçamento do tokenizador (~160 MB brutos novos -> ~45 MB em Parquet zstd)
  .venv/bin/python -u scripts/v2/download_data.py --preset tokenizer

  # 3) Expandir depois para o volume de pré-treino (piloto 60M + 150M)
  .venv/bin/python -u scripts/v2/download_data.py --preset pretrain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.data.v2_sources import (  # noqa: E402
    download_hf_source,
    load_v2_manifest,
    verify_local_sources,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Download controlado das fontes abertas da Khaos-v2.")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs/v2/datasets_manifest.json",
    )
    ap.add_argument(
        "--preset",
        choices=("tokenizer", "pretrain"),
        default="tokenizer",
        help="Orçamento de bytes a baixar (definido no manifesto).",
    )
    ap.add_argument(
        "--only",
        choices=("all", "python", "en_tech"),
        default="all",
        help="Filtra qual grupo remoto baixar.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Apenas valida manifesto, fontes locais e exibe o orçamento sem baixar.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_v2_manifest(args.manifest)
    preset = manifest["presets"][args.preset]
    targets = preset["target_bytes"]

    print(f"=== Khaos-v2 Data Download | preset={args.preset} ===", flush=True)
    local_rep = verify_local_sources(manifest, ROOT)
    print("\n[1/2] Fontes PT-BR locais já em disco:", flush=True)
    for name, info in local_rep.items():
        status = "OK" if not info["files_missing"] else f"FALTANDO: {info['files_missing']}"
        print(
            f"  - {name:16s} | {info['files_expected']} arquivo(s) | "
            f"{info['disk_mb']:7.1f} MB | {status}",
            flush=True,
        )

    print("\n[2/2] Fontes remotas (Hugging Face streaming -> Parquet zstd):", flush=True)
    results: dict[str, dict] = {}
    for name, src in manifest["sources"].items():
        if src.get("origin") != "huggingface_stream":
            continue
        if args.only != "all" and src.get("group") != args.only:
            continue
        if name not in targets:
            continue
        t_bytes = int(targets[name])
        t_mb = t_bytes / (1024 * 1024)
        print(
            f"  -> {name:18s} | {src['hf_dataset']} | "
            f"alvo={t_mb:.1f} MB brutos -> {src['out_dir']}",
            flush=True,
        )
        if args.dry_run:
            continue
        stats = download_hf_source(src, root=ROOT, target_bytes=t_bytes)
        results[name] = stats
        tag = "cache" if stats.get("reused_cache") else f"{stats['elapsed_s']}s"
        print(
            f"     OK ({tag}): {stats['docs']:,} docs | {stats['raw_mb']} MB brutos | "
            f"{stats['disk_mb']} MB em disco ({len(stats['shards'])} shard(s))",
            flush=True,
        )

    if not args.dry_run:
        print("\nResumo JSON:", flush=True)
        print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
