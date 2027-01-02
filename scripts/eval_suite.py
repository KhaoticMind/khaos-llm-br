#!/usr/bin/env python3
"""CLI universal da Suíte de Avaliação (`scripts/eval_suite.py`).

Avalia **qualquer** modelo (Khaos-v1, checkpoints locais do Mini-Lab/Khaos-v2, modelos
Hugging Face externos ou servidores HTTP padrão OpenAI como `llama-server`/`vLLM`/`Ollama`)
sob um único protocolo de 2 primitivas (`score_logprobs` + `generate`) e salva relatórios
JSON padronizados em `outputs/eval/benchmarks/`.

Exemplos de uso:
  # 1) Khaos-v1 Base (100M, Hugging Face local) em CPU
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/eval_suite.py \\
    --backend hf --model-path outputs/hf/llama-khaos-0.1-br-base \\
    --device cpu --threads 6 --out outputs/eval/benchmarks/khaos_v1_base_100m.json

  # 2) Khaos-v1 SFT (100M, formato de chat SFT) em CPU
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/eval_suite.py \\
    --backend hf --model-path outputs/hf/llama-khaos-0.1-br-sft \\
    --chat-format --chat-style khaos_v1 --device cpu --threads 6 \\
    --out outputs/eval/benchmarks/khaos_v1_sft_100m.json

  # 3) Checkpoint local do Mini-Lab (COUNT + D2 22M)
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -u scripts/eval_suite.py \\
    --backend lab --arch count_D2_k2fixed \\
    --ckpt checkpoints/experiments/ms_count_D2_k2fixed_lr6e3_s101/best.pt \\
    --count-table .cache/count_memory/tables/train_full600m_eos1_raw_m16.npz \\
    --device cpu --threads 6 --out outputs/eval/benchmarks/count_D2_k2fixed_22m_s101.json

  # 4) Qualquer servidor OpenAI-compatível (`llama-server`, `vLLM`, `Ollama`)
  .venv/bin/python -u scripts/eval_suite.py \\
    --backend openai --base-url http://127.0.0.1:8080/v1 --model-name khaos-v1-q8 \\
    --out outputs/eval/benchmarks/khaos_v1_llamacpp.json

  # 5) Gerar tabela Markdown comparativa entre múltiplos relatórios JSON
  .venv/bin/python scripts/eval_suite.py --compare outputs/eval/benchmarks/*.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.eval.backends import (  # noqa: E402
    HFBackend,
    KhaosV2Backend,
    LabCheckpointBackend,
    OpenAIBackend,
)
from khaos_core.eval.protocol import ModelBackend  # noqa: E402
from khaos_core.eval.runner import (  # noqa: E402
    ALL_TASKS,
    format_comparison_markdown,
    run_suite,
)

TASK_PRESETS: dict[str, tuple[str, ...]] = {
    "all": ALL_TASKS,
    "tier1": ("calame_pt", "bpb_scielo", "bpb_python"),
    "tier2": ("hellaswag_pt", "arc_pt", "assin2_rte", "enem", "bluex"),
    "tier3": ("bpb_python", "mbpp_pass1"),
    "tier4": ("format_constraints_pt",),
    "fast": (
        "calame_pt",
        "bpb_scielo",
        "bpb_python",
        "arc_pt",
        "mbpp_pass1",
        "format_constraints_pt",
    ),
    "gen": ("mbpp_pass1", "format_constraints_pt"),
}


def _parse_tasks(raw: str) -> tuple[str, ...]:
    items: list[str] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if p in TASK_PRESETS:
            for t in TASK_PRESETS[p]:
                if t not in items:
                    items.append(t)
        elif p in ALL_TASKS:
            if p not in items:
                items.append(p)
        else:
            raise SystemExit(
                f"Tarefa ou preset desconhecido: {p!r}. "
                f"Presets: {list(TASK_PRESETS)} | Tarefas: {list(ALL_TASKS)}"
            )
    if not items:
        raise SystemExit("Nenhuma tarefa selecionada.")
    return tuple(items)


def _build_backend(args: argparse.Namespace) -> ModelBackend:
    if args.backend == "hf":
        if not args.model_path:
            raise SystemExit("--model-path é obrigatório para --backend hf.")
        return HFBackend(
            args.model_path,
            model_id=args.model_id,
            device=args.device,
            dtype=args.dtype,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            chat_style=args.chat_style,
        )
    if args.backend == "lab":
        if not args.ckpt or not args.arch:
            raise SystemExit("--ckpt e --arch são obrigatórios para --backend lab.")
        return LabCheckpointBackend(
            args.ckpt,
            arch=args.arch,
            model_id=args.model_id,
            tokenizer_path=args.tokenizer_path,
            count_table_path=args.count_table,
            count_mode=args.count_mode,
            num_loops=args.num_loops,
            device=args.device,
            batch_size=args.batch_size,
        )
    if args.backend == "v2":
        if not args.ckpt:
            raise SystemExit("--ckpt é obrigatório para --backend v2.")
        return KhaosV2Backend(
            args.ckpt,
            model_id=args.model_id,
            tokenizer_path=args.tokenizer_path,
            count_table_path=args.count_table,
            count_mode=args.count_mode,
            device=args.device,
            batch_size=args.batch_size,
        )
    if args.backend == "openai":
        if not args.base_url or not args.model_name:
            raise SystemExit("--base-url e --model-name são obrigatórios para --backend openai.")
        return OpenAIBackend(
            args.base_url,
            args.model_name,
            model_id=args.model_id,
            api_key=args.api_key,
            timeout_s=args.timeout_s,
            max_seq_len=args.max_seq_len or 2048,
            probe_logprobs=not args.no_probe_logprobs,
        )
    raise SystemExit(f"Backend desconhecido: {args.backend!r}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Suíte universal de benchmarks (4 degraus) para qualquer modelo Khaos/externo."
    )
    ap.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        default=None,
        help="Gera tabela Markdown comparando um ou mais relatórios JSON e encerra.",
    )
    ap.add_argument("--backend", choices=("hf", "lab", "v2", "openai"), default="hf")
    ap.add_argument("--model-id", default=None, help="Nome amigável do modelo no relatório JSON.")

    # HF
    ap.add_argument("--model-path", default=None, help="Diretório local ou ID no Hugging Face Hub.")
    ap.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    ap.add_argument(
        "--chat-style",
        choices=("auto", "khaos_v1", "none"),
        default="auto",
        help="Template de chat para geração no backend HF.",
    )

    # Lab
    ap.add_argument("--ckpt", default=None, help="Checkpoint `.pt` local (Mini-Lab / v2).")
    ap.add_argument(
        "--arch",
        choices=(
            "dense_10L",
            "dense_16L",
            "D2_k2fixed",
            "count_10L",
            "count_dense_16L",
            "count_D2_k2fixed",
        ),
        default=None,
    )
    ap.add_argument(
        "--tokenizer-path",
        default="outputs/tokenizers/gigaverbo_00/tokenizer.json",
    )
    ap.add_argument(
        "--count-table", default=None, help="Tabela `.npz` do COUNT (quando aplicável)."
    )
    ap.add_argument("--count-mode", choices=("on", "off", "shuffle"), default="on")
    ap.add_argument("--num-loops", type=int, default=2)

    # OpenAI
    ap.add_argument("--base-url", default=None, help="Ex.: http://127.0.0.1:8080/v1")
    ap.add_argument("--model-name", default=None, help="Nome do modelo no servidor OpenAI.")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--no-probe-logprobs", action="store_true")

    # Execução e tarefas
    ap.add_argument("--tasks", default="all", help="Lista separada por vírgula de tarefas/presets.")
    ap.add_argument("--max-items", type=int, default=None, help="Teto global de itens por tarefa.")
    ap.add_argument(
        "--chat-format", action="store_true", help="Ativa formato de chat em Degraus 3-4."
    )
    ap.add_argument("--device", default="cpu", help="cpu ou cuda")
    ap.add_argument("--threads", type=int, default=6, help="Threads de CPU do PyTorch.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="Caminho do relatório JSON de saída.")
    ap.add_argument("--no-resume", action="store_true", help="Reexecuta mesmo tarefas já salvas.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if args.compare:
        print(format_comparison_markdown(args.compare))
        return

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    tasks = _parse_tasks(args.tasks)
    backend = _build_backend(args)
    out_path = args.out
    if out_path is None:
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in backend.model_id)
        out_path = ROOT / "outputs" / "eval" / "benchmarks" / f"{safe}.json"

    run_suite(
        backend,
        tasks=tasks,
        out_path=out_path,
        max_items=args.max_items,
        use_chat_format=args.chat_format,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
