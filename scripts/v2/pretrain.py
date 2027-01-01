#!/usr/bin/env python3
"""CLI da Etapa 11: executa o pré-treinamento da `Khaos-v2` (`pilot_60m`, `150m`, `350m`).

Exemplos:
  # 1) Smoke test rápido em GPU (200 steps ≈ 13,1M tokens, ~2-3 min)
  .venv/bin/python -u scripts/v2/pretrain.py --profile pilot_60m \
    --max-steps 200 --eval-interval 100 --eval-domain-interval 200 \
    --sample-interval 200 --save-interval 200 \
    --output-dir outputs/pretrain/pilot_60m_smoke

  # 2) Pré-treino oficial do piloto 60M (1,5B tokens ≈ 22.888 steps, ~3-4h)
  .venv/bin/python -u scripts/v2/pretrain.py --profile pilot_60m

  # 3) Retomar de um checkpoint salvo
  .venv/bin/python -u scripts/v2/pretrain.py --profile pilot_60m \
    --resume outputs/pretrain/pilot_60m/latest.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Mantém caches de Triton/Inductor dentro do workspace (evita erro se ~/.triton for read-only)
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/inductor"))

from khaos_v2.model import KhaosV2Config  # noqa: E402
from khaos_v2.train import PretrainV2Config, pretrain_v2  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pré-treinamento oficial da Khaos-v2.")
    ap.add_argument(
        "--profile",
        choices=("pilot_60m", "khaos_v2_150m", "khaos_v2_350m"),
        default="pilot_60m",
        help="Perfil arquitetural em configs/v2/models.json.",
    )
    ap.add_argument("--shards-dir", type=Path, default=ROOT / "data/shards/v2")
    ap.add_argument("--count-dir", type=Path, default=ROOT / "outputs/count_tables/v2")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
    )
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--muon-lr", type=float, default=None)
    ap.add_argument("--adam-lr", type=float, default=None)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--eval-domain-interval", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--sample-interval", type=int, default=1000)
    ap.add_argument("--save-interval", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-fp8", action="store_true", help="Desativa FP8 (roda em bf16 puro).")
    ap.add_argument("--no-compile", action="store_true", help="Desativa torch.compile.")
    ap.add_argument("--no-count", action="store_true", help="Desativa COUNT (ablação).")
    ap.add_argument("--resume", type=Path, default=None, help="Checkpoint para retomada.")
    ap.add_argument("--stop-at-step", type=int, default=None, help="Para neste passo (teste).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = KhaosV2Config.from_profile(args.profile)

    overrides: dict = {
        "shards_dir": args.shards_dir,
        "count_dir": args.count_dir,
        "tokenizer_path": args.tokenizer,
        "log_interval": args.log_interval,
        "eval_interval": args.eval_interval,
        "eval_domain_interval": args.eval_domain_interval,
        "eval_batches": args.eval_batches,
        "sample_interval": args.sample_interval,
        "save_interval": args.save_interval,
        "seed": args.seed,
        "device": args.device,
        "use_fp8": not args.no_fp8,
        "use_compile": not args.no_compile,
    }
    if args.no_count:
        overrides["use_count"] = False
    for k in ("output_dir", "seq_len", "max_steps", "warmup_steps", "muon_lr", "adam_lr"):
        val = getattr(args, k)
        if val is not None:
            overrides[k] = val

    train_cfg = PretrainV2Config.from_profile(
        args.profile,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        target_tokens=args.target_tokens,
        **overrides,
    )

    summary = pretrain_v2(
        model_cfg,
        train_cfg,
        resume_from=args.resume,
        stop_at_step=args.stop_at_step,
    )
    print("\n=== Resumo Final ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
