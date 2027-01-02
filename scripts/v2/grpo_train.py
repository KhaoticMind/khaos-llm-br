#!/usr/bin/env python3
"""GRPO Offline — Fase C CLI: atualiza os pesos da `Khaos-v2` a partir de `scored.jsonl`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_v2.train.grpo_trainer import (  # noqa: E402
    GRPOV2Config,
    grpo_train_v2,
    load_scored_grpo_samples,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GRPO Fase C: atualização de política offline.")
    ap.add_argument("--policy-checkpoint", type=Path, required=True)
    ap.add_argument(
        "--ref-checkpoint",
        type=Path,
        default=None,
        help="Checkpoint SFT congelado para KL (padrão: igual ao policy-checkpoint).",
    )
    ap.add_argument("--scored", type=Path, required=True, help="Arquivo scored.jsonl da Fase B.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--max-clip-frac", type=float, default=0.25)
    ap.add_argument("--max-kl", type=float, default=0.25)
    ap.add_argument(
        "--count-table",
        type=Path,
        default=ROOT / "outputs/count_tables/v2/full.npz",
    )
    ap.add_argument("--no-count", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ref_ckpt = args.ref_checkpoint or args.policy_checkpoint
    meta = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
    max_seq_len = int(meta["model_config"]["max_position_embeddings"])
    del meta

    samples = load_scored_grpo_samples(args.scored, max_seq_len=max_seq_len)
    print(f"Amostras GRPO válidas carregadas: {len(samples)}", flush=True)

    cfg = GRPOV2Config(
        policy_checkpoint=args.policy_checkpoint,
        ref_checkpoint=ref_ckpt,
        output_dir=args.output_dir,
        count_table_path=None if args.no_count else args.count_table,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        clip_eps=args.clip_eps,
        kl_beta=args.kl_beta,
        max_clip_frac=args.max_clip_frac,
        max_kl=args.max_kl,
        use_bf16=not args.no_bf16,
        use_count=not args.no_count,
        seed=args.seed,
        device=args.device,
    )
    summary = grpo_train_v2(samples, cfg)
    print(f"=== GRPO Fase C concluída ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
