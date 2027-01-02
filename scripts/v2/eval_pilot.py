#!/usr/bin/env python3
"""CLI da Etapa 11: avalia a evolução do `pilot_60m` (ou `150m`) na suíte de 4 degraus.

Roda em **CPU por padrão (`--threads 4`, 100% offline)** para avaliar `best.pt` /
`latest.pt` / `step_XXXXXX.pt` **enquanto o pré-treino segue na GPU** sem disputar VRAM
nem travar o prefetcher `COUNT`.

Cada execução lê o `step` real dentro do checkpoint, salva o snapshot em
`outputs/eval/<perfil>/step_XXXXXX_<mode>.json` e imprime uma tabela comparativa
acumulando todos os snapshots já avaliados junto às referências (`Khaos-v1 Base 100M`
e `count_dense_16L 31M`).

Exemplos:
  # 1) Avaliação rápida evolutiva (4 degraus, teto 200 itens/tarefa, ~2-3 min em CPU)
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/v2/eval_pilot.py

  # 2) Avaliação completa sem teto de itens (ao final do treino)
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/v2/eval_pilot.py --preset full

  # 3) Apenas imprimir a tabela de evolução acumulada até agora
  .venv/bin/python scripts/v2/eval_pilot.py --compare-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Garante uso 100% offline do cache local dos benchmarks (sem tentativas de DNS)
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.eval import (  # noqa: E402
    ALL_TASKS,
    KhaosV2Backend,
    format_comparison_markdown,
    run_suite,
)

PRESETS: dict[str, tuple[tuple[str, ...], int | None]] = {
    "fast": (
        (
            "calame_pt",
            "bpb_scielo",
            "bpb_python",
            "arc_pt",
            "mbpp_pass1",
            "format_constraints_pt",
        ),
        200,
    ),
    "tier1": (("calame_pt", "bpb_scielo", "bpb_python"), 200),
    "full": (ALL_TASKS, None),
}

DEFAULT_REFERENCES: tuple[str, ...] = (
    "outputs/eval/benchmarks/khaos_v1_base_100m.json",
    "outputs/eval/benchmarks/count_dense_16L_31m_s101.json",
    "outputs/eval/pilot_60m/step_022500_on_full.json",
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Avalia e acompanha a evolução de checkpoints da Khaos-v2 nos 4 degraus."
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs/pretrain/pilot_60m/best.pt",
        help="Checkpoint a avaliar (best.pt, latest.pt ou step_XXXXXX.pt).",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
    )
    ap.add_argument(
        "--count-table",
        type=Path,
        default=ROOT / "outputs/count_tables/v2/full.npz",
    )
    ap.add_argument("--count-mode", choices=("on", "off", "shuffled"), default="on")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="fast")
    ap.add_argument("--max-items", type=int, default=None, help="Sobrescreve teto do preset.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/eval/pilot_60m")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chat-format", "--chat", dest="chat_format", action="store_true")
    ap.add_argument(
        "--label",
        type=str,
        default=None,
        help="Rótulo opcional do modelo/arquivo (ex.: pilot60m_sft_gv).",
    )
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument(
        "--compare-only",
        action="store_true",
        help="Não roda avaliação; apenas imprime a tabela comparativa dos relatórios já salvos.",
    )
    return ap.parse_args()


def _print_evolution_table(out_dir: Path) -> None:
    paths: list[Path] = []
    seen: set[Path] = set()
    for rel in DEFAULT_REFERENCES:
        p = (ROOT / rel).resolve()
        if p.exists() and p not in seen:
            paths.append(p)
            seen.add(p)
    if out_dir.exists():
        for p in sorted(out_dir.glob("*.json")):
            rp = p.resolve()
            if rp not in seen:
                paths.append(rp)
                seen.add(rp)
    if not paths:
        print("Nenhum relatório encontrado para comparar.")
        return
    print("\n=== Evolução Comparativa (Suíte Universal — 4 Degraus) ===\n", flush=True)
    print(format_comparison_markdown(paths), flush=True)


def main() -> None:
    args = parse_args()
    if args.compare_only:
        _print_evolution_table(args.out_dir)
        return

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    tasks, default_max = PRESETS[args.preset]
    max_items = args.max_items if args.max_items is not None else default_max

    backend = KhaosV2Backend(
        args.checkpoint,
        tokenizer_path=args.tokenizer,
        count_table_path=args.count_table,
        count_mode=args.count_mode,
        device=args.device,
        batch_size=args.batch_size,
    )
    step = backend.ckpt_step
    toks_m = backend.ckpt_tokens_seen / 1e6
    chat_sfx = "_chat" if args.chat_format else ""
    if args.label:
        tag = f"{args.label}_{args.count_mode}_{args.preset}{chat_sfx}"
        backend.model_id = f"{args.label}_{args.count_mode}{chat_sfx}"
    else:
        tag = f"step_{step:06d}_{args.count_mode}_{args.preset}{chat_sfx}"
        backend.model_id = f"pilot60m_s{step}_{int(round(toks_m))}M_{args.count_mode}{chat_sfx}"
    out_path = args.out_dir / f"{tag}.json"

    print(
        f"=== Khaos-v2 Eval | ckpt={args.checkpoint.name} | step={step} ({toks_m:.1f}M tok) | "
        f"preset={args.preset} (max_items={max_items}) | chat={args.chat_format} | "
        f"device={args.device} ===",
        flush=True,
    )
    run_suite(
        backend,
        tasks=tasks,
        out_path=out_path,
        max_items=max_items,
        use_chat_format=args.chat_format,
        resume=not args.no_resume,
    )
    _print_evolution_table(args.out_dir)


if __name__ == "__main__":
    main()
