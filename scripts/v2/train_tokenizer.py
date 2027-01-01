#!/usr/bin/env python3
"""Treina e audita o tokenizador oficial `Regex-BPE 32.768` da `Khaos-v2`.

Lê o manifesto `configs/v2/datasets_manifest.json` (após rodar `scripts/v2/download_data.py`),
treina o BPE em streaming sobre os ~350 MB estratificados (`55% PT-BR / 30% Python / 15% EN`)
e salva `tokenizer.json`, `metadata.json` e `audit_report.json` em `outputs/tokenizers/`.

Uso:
  .venv/bin/python -u scripts/v2/train_tokenizer.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.tokenizer.bpe_v2 import (  # noqa: E402
    V2_VOCAB_SIZE,
    audit_v2_tokenizer,
    train_v2_tokenizer,
)

DEFAULT_AUDIT_SPLITS = (
    "pt_general",
    "pt_scielo",
    "python_mbpp",
    "python_projects",
    "json_numbers",
    "en_tech",
)


def _load_eval_dir(eval_dir: Path) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    for name in DEFAULT_AUDIT_SPLITS:
        p = eval_dir / f"{name}.jsonl"
        if p.exists():
            with p.open(encoding="utf-8") as f:
                splits[name] = [json.loads(line)["text"] for line in f]
    return splits


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Treina e audita o tokenizador oficial Khaos-v2 32k.")
    ap.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs/v2/datasets_manifest.json",
    )
    ap.add_argument("--preset", default="tokenizer")
    ap.add_argument("--vocab-size", type=int, default=V2_VOCAB_SIZE)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k",
    )
    ap.add_argument(
        "--audit-dir",
        type=Path,
        default=ROOT / ".cache/tokenizer_v2/eval",
        help="Diretório com splits held-out `.jsonl` para auditoria pós-treino.",
    )
    ap.add_argument(
        "--compare-v1",
        type=Path,
        default=ROOT / "outputs/tokenizers/gigaverbo_00/tokenizer.json",
        help="Opcional: caminho do tokenizador v1 (16k) para comparação lado a lado.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    print(
        f"=== Treinando Tokenizador Oficial Khaos-v2 | vocab={args.vocab_size:,} ===",
        flush=True,
    )
    tok, meta = train_v2_tokenizer(
        args.manifest,
        ROOT,
        args.out,
        preset=args.preset,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    print(
        f"Salvo em {args.out / 'tokenizer.json'} ({meta['train_seconds']}s | "
        f"{meta['corpus_total_mb']} MB | proporções={meta['group_shares_pct']})",
        flush=True,
    )

    eval_splits = _load_eval_dir(args.audit_dir)
    if not eval_splits:
        print(f"[aviso] Nenhum arquivo de auditoria em {args.audit_dir}; pulando auditoria.")
        return

    report_v2 = audit_v2_tokenizer(tok, eval_splits)
    full_audit: dict = {"khaos_v2_32k": report_v2}

    if args.compare_v1.exists():
        tok_v1 = Tokenizer.from_file(str(args.compare_v1))
        full_audit["khaos_v1_16k"] = audit_v2_tokenizer(tok_v1, eval_splits)

    audit_path = args.out / "audit_report.json"
    audit_path.write_text(
        json.dumps(full_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n=== Auditoria Held-Out (bytes/token ↑ | tokens/linha ↓) ===", flush=True)
    for label, rep in full_audit.items():
        sp = rep["splits"]
        pr = rep["probes"]
        print(
            f"  {label:14s} | PT={sp['pt_general']['bytes_per_token']:.3f} | "
            f"SciELO={sp['pt_scielo']['bytes_per_token']:.3f} | "
            f"MBPP={sp['python_mbpp']['bytes_per_token']:.3f} | "
            f"PyProj={sp['python_projects']['bytes_per_token']:.3f} "
            f"({sp['python_projects']['tokens_per_line']:.2f} tok/lin) | "
            f"JSON={sp['json_numbers']['bytes_per_token']:.3f} | "
            f"EN={sp['en_tech']['bytes_per_token']:.3f} | "
            f"Ind4/8={pr['indent4_tokens']}/{pr['indent8_tokens']} | "
            f"2026={len(pr['digits_2026_tokens'])}d | "
            f"RT={rep['round_trip_pct']:.1f}%",
            flush=True,
        )
    print(f"\nRelatório salvo em: {audit_path}", flush=True)


if __name__ == "__main__":
    main()
