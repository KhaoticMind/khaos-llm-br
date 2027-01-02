"""CLI oficial de SFT da `Khaos-v2` (multi-turno, `<|think|>` híbrido e `COUNT=ON`).

Exemplos:
  # 1) Smoke test rápido em GPU (2.000 conversas × 1 época, < 1 min)
  .venv/bin/python -u scripts/v2/sft.py \\
    --base-checkpoint outputs/pretrain/pilot_60m/best.pt \\
    --inputs data/raw/gigaverbo-v2-sft/rewriting/train-00000-of-00001.parquet \\
    --max-examples 2000 --epochs 1 --eval-interval 50 \\
    --output-dir outputs/sft/pilot_60m_smoke

  # 2) SFT GigaVerbo balanceado (60k conversas × 2 épocas, ~15–20 min na RTX 5060 Ti)
  .venv/bin/python -u scripts/v2/sft.py \\
    --base-checkpoint outputs/pretrain/pilot_60m/best.pt \\
    --output-dir outputs/sft/pilot_60m_gv
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache/torchinductor"))

import argparse  # noqa: E402

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from khaos_core.data.dedup import (  # noqa: E402
    _BENCHMARK_SPECS,
    BenchmarkDecontaminator,
    load_excluded_benchmark_texts,
)
from khaos_core.sft import load_sft_examples, split_train_val  # noqa: E402
from khaos_v2.train.sft_trainer import SFTV2Config, sft_train_v2  # noqa: E402

DEFAULT_GV_PARQUETS = [
    ROOT / "data/raw/gigaverbo-v2-sft/general/train-00000-of-00003.parquet",
    ROOT / "data/raw/gigaverbo-v2-sft/general/train-00001-of-00003.parquet",
    ROOT / "data/raw/gigaverbo-v2-sft/general/train-00002-of-00003.parquet",
    ROOT / "data/raw/gigaverbo-v2-sft/summarization/train-00000-of-00001.parquet",
    ROOT / "data/raw/gigaverbo-v2-sft/rewriting/train-00000-of-00001.parquet",
]
DEFAULT_GV_MAX_PER_FILE = [14000, 14000, 14000, 12000, 6000]  # 60.000 balanceados (70/20/10)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SFT oficial da Khaos-v2 (multi-turno + COUNT).")
    p.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "outputs/pretrain/pilot_60m/best.pt",
        help="Checkpoint base pré-treinado (`best.pt`).",
    )
    p.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        default=None,
        help="Arquivos `.parquet` e/ou `.jsonl` SFT (padrão: 5 parquets do gigaverbo-v2-sft).",
    )
    p.add_argument(
        "--max-per-file",
        type=int,
        nargs="+",
        default=None,
        help="Limite de exemplos por arquivo de entrada.",
    )
    p.add_argument(
        "--repeat-per-file",
        type=int,
        nargs="+",
        default=None,
        help="Fator de oversampling por arquivo (aplicado APENAS ao split de treino).",
    )
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--min-score", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--max-lr", type=float, default=5e-5)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--no-count", action="store_true", help="Desliga o cartucho COUNT no SFT.")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-decontaminate", action="store_true")
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
    )
    p.add_argument(
        "--count-table",
        type=Path,
        default=ROOT / "outputs/count_tables/v2/full.npz",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/sft/pilot_60m_gv",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    inputs = args.inputs if args.inputs is not None else DEFAULT_GV_PARQUETS
    max_per_file = args.max_per_file
    if args.inputs is None and max_per_file is None and args.max_examples is None:
        max_per_file = DEFAULT_GV_MAX_PER_FILE

    ckpt_meta = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    max_seq_len = int(ckpt_meta["model_config"]["max_position_embeddings"])
    del ckpt_meta

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    decontam = None
    if not args.no_decontaminate:
        print("Construindo índice anti-contaminação 13-gram (benchmarks públicos)...", flush=True)
        decontam = BenchmarkDecontaminator()
        bench_texts = load_excluded_benchmark_texts(
            list(_BENCHMARK_SPECS.keys()), offline_only=True
        )
        for src_name, txts in bench_texts.items():
            decontam.add_texts(src_name, txts)
        n_sh = decontam.stats()["num_shingles"]
        print(f"  Índice pronto: {n_sh:,} 13-gramas protegidos.", flush=True)

    print(f"Carregando exemplos SFT (max_seq_len={max_seq_len})...", flush=True)
    if args.repeat_per_file is not None:
        if len(args.repeat_per_file) != len(inputs):
            raise ValueError("--repeat-per-file deve ter o mesmo tamanho de --inputs.")
        train_ex = []
        val_ex = []
        agg_stats: dict[str, object] = {"per_file": {}}
        for idx_f, fpath in enumerate(inputs):
            lim = [max_per_file[idx_f]] if max_per_file is not None else None
            ex_f, st_f = load_sft_examples(
                [fpath],
                tokenizer,
                max_seq_len=max_seq_len,
                min_instruct_score=args.min_score,
                max_per_file=lim,
                decontaminator=decontam,
            )
            tr_f, va_f = split_train_val(ex_f, val_ratio=args.val_ratio, seed=args.seed + idx_f)
            rep = max(1, int(args.repeat_per_file[idx_f]))
            train_ex.extend(tr_f * rep)
            val_ex.extend(va_f)
            assert isinstance(agg_stats["per_file"], dict)
            agg_stats["per_file"][str(fpath)] = {
                **st_f.to_dict(),
                "train_unique": len(tr_f),
                "repeat": rep,
                "val_unique": len(va_f),
            }
        stats_dict = agg_stats
        print(
            f"  Split estratificado sem vazamento: train={len(train_ex):,} | val={len(val_ex):,}",
            flush=True,
        )
    else:
        examples, stats = load_sft_examples(
            inputs,
            tokenizer,
            max_seq_len=max_seq_len,
            min_instruct_score=args.min_score,
            max_examples=args.max_examples,
            max_per_file=max_per_file,
            decontaminator=decontam,
        )
        stats_dict = stats.to_dict()
        print(f"  Stats SFT: {stats_dict}", flush=True)
        train_ex, val_ex = split_train_val(examples, val_ratio=args.val_ratio, seed=args.seed)

    cfg = SFTV2Config(
        base_checkpoint=args.base_checkpoint,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        count_table_path=None if args.no_count else args.count_table,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_lr=args.max_lr,
        use_bf16=not args.no_bf16,
        use_count=not args.no_count,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        seed=args.seed,
        device=args.device,
    )
    summary = sft_train_v2(train_ex, val_ex, cfg, tokenizer=tokenizer, data_stats=stats_dict)
    print(
        f"=== SFT concluído em {summary['elapsed_s']}s | "
        f"best_val_loss={summary['best_val_loss']} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
