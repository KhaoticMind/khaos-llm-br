"""Orquestrador da Suíte Unificada de Avaliação (`runner.py`).

Executa qualquer subconjunto dos 4 degraus sobre qualquer `ModelBackend`, salva relatório JSON
padronizado (`schema_version = "1.0"`, retomável por tarefa) e gera tabela Markdown comparativa
entre múltiplos modelos.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from khaos_core.eval.protocol import ModelBackend, TaskResult
from khaos_core.eval.tasks_code import eval_bpb_python, eval_mbpp
from khaos_core.eval.tasks_format import eval_format_constraints_pt
from khaos_core.eval.tasks_pt import (
    eval_arc_pt,
    eval_assin2_rte,
    eval_bluex,
    eval_bpb_scielo,
    eval_calame_pt,
    eval_enem,
    eval_hellaswag_pt,
)

SCHEMA_VERSION = "1.0"

ALL_TASKS: tuple[str, ...] = (
    "calame_pt",
    "bpb_scielo",
    "bpb_python",
    "hellaswag_pt",
    "arc_pt",
    "assin2_rte",
    "enem",
    "bluex",
    "mbpp_pass1",
    "format_constraints_pt",
)


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return "unknown"


def run_task(
    backend: ModelBackend,
    task_id: str,
    *,
    max_items: int | None = None,
    use_chat_format: bool = False,
) -> TaskResult:
    if task_id == "calame_pt":
        return eval_calame_pt(backend, max_items=max_items)
    if task_id == "bpb_scielo":
        return eval_bpb_scielo(backend, max_items=(max_items or 80))
    if task_id == "bpb_python":
        return eval_bpb_python(backend, max_items=(max_items or 200))
    if task_id == "hellaswag_pt":
        return eval_hellaswag_pt(backend, max_items=(max_items or 500))
    if task_id == "arc_pt":
        return eval_arc_pt(backend, max_items=max_items)
    if task_id == "assin2_rte":
        return eval_assin2_rte(backend, max_items=max_items)
    if task_id == "enem":
        return eval_enem(backend, max_items=(max_items or 300))
    if task_id == "bluex":
        return eval_bluex(backend, max_items=(max_items or 300))
    if task_id == "mbpp_pass1":
        return eval_mbpp(backend, max_items=(max_items or 50), use_chat_format=use_chat_format)
    if task_id == "format_constraints_pt":
        return eval_format_constraints_pt(
            backend, max_items=max_items, use_chat_format=use_chat_format
        )
    raise ValueError(f"Tarefa desconhecida: {task_id!r}. Disponíveis: {ALL_TASKS}")


def run_suite(
    backend: ModelBackend,
    *,
    tasks: tuple[str, ...] = ALL_TASKS,
    out_path: Path | None = None,
    max_items: int | None = None,
    use_chat_format: bool = False,
    resume: bool = True,
) -> dict:
    """Executa a suíte padronizada salvando incrementalmente em JSON após cada tarefa."""
    t_all = time.perf_counter()
    existing_tasks: dict[str, dict] = {}
    if resume and out_path is not None and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            existing_tasks = prev.get("tasks", {})
        except (OSError, json.JSONDecodeError):
            existing_tasks = {}

    task_map: dict[str, dict] = dict(existing_tasks)
    print(
        f"=== Khaos Eval Suite v{SCHEMA_VERSION} | {backend.model_id} ({backend.backend_name}) ===",
        flush=True,
    )

    for tid in tasks:
        if resume and tid in task_map and task_map[tid].get("status") == "ok":
            print(f"  [cache] {tid:22s} | {task_map[tid]['metrics']}", flush=True)
            continue
        res = run_task(backend, tid, max_items=max_items, use_chat_format=use_chat_format)
        task_map[tid] = {
            "tier": res.tier,
            "status": res.status,
            "metrics": res.metrics,
            "details": res.details,
            "elapsed_s": res.elapsed_s,
        }
        print(
            f"  [T{res.tier}] {tid:22s} | {res.status:11s} | {res.metrics} ({res.elapsed_s:.1f}s)",
            flush=True,
        )
        if out_path is not None:
            _write_report(out_path, backend, task_map, time.perf_counter() - t_all, use_chat_format)

    report = _build_report(backend, task_map, time.perf_counter() - t_all, use_chat_format)
    if out_path is not None:
        _write_report(out_path, backend, task_map, time.perf_counter() - t_all, use_chat_format)
        print(f"=== Relatório salvo em: {out_path} ({report['elapsed_s']:.1f}s) ===", flush=True)
    return report


def _build_report(
    backend: ModelBackend,
    task_map: dict[str, dict],
    elapsed_s: float,
    use_chat_format: bool,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit_short(),
        "use_chat_format": use_chat_format,
        "elapsed_s": round(elapsed_s, 1),
        "model": backend.metadata(),
        "tasks": task_map,
    }


def _write_report(
    out_path: Path,
    backend: ModelBackend,
    task_map: dict[str, dict],
    elapsed_s: float,
    use_chat_format: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = _build_report(backend, task_map, elapsed_s, use_chat_format)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def format_comparison_markdown(report_paths: list[Path]) -> str:
    """Gera tabela Markdown padronizada comparando múltiplos relatórios JSON da suíte."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths]
    cols = [
        ("CALAME EM%", "calame_pt", "em_pct"),
        ("CALAME PPL↓", "calame_pt", "last_word_ppl"),
        ("CALAME BPB↓", "calame_pt", "bpb"),
        ("SciELO BPB↓", "bpb_scielo", "bpb"),
        ("Python BPB↓", "bpb_python", "bpb"),
        ("HellaSwag PMI%", "hellaswag_pt", "acc_pmi_pct"),
        ("ARC-PT PMI%", "arc_pt", "acc_pmi_pct"),
        ("ASSIN2 PMI%", "assin2_rte", "acc_pmi_pct"),
        ("ENEM PMI%", "enem", "acc_pmi_pct"),
        ("BLUEX PMI%", "bluex", "acc_pmi_pct"),
        ("MBPP pass@1%", "mbpp_pass1", "pass_at_1_pct"),
        ("Format PT%", "format_constraints_pt", "overall_pass_pct"),
        ("JSON Exato%", "format_constraints_pt", "json_exact_pct"),
    ]
    header = "| Modelo | Backend | " + " | ".join(c[0] for c in cols) + " |"
    sep = "| :--- | :---: | " + " | ".join("---:" for _ in cols) + " |"
    lines = [header, sep]

    for rep in reports:
        mid = str(rep["model"].get("model_id", "?"))
        bk = str(rep["model"].get("backend", "?"))
        tasks = rep.get("tasks", {})
        vals: list[str] = []
        for _lbl, tid, mkey in cols:
            t = tasks.get(tid)
            if not t or t.get("status") != "ok" or mkey not in t.get("metrics", {}):
                vals.append("—")
            else:
                v = t["metrics"][mkey]
                vals.append(f"{v:.4f}" if ("BPB" in _lbl and isinstance(v, float)) else str(v))
        lines.append(f"| `{mid}` | `{bk}` | " + " | ".join(vals) + " |")
    return "\n".join(lines)
