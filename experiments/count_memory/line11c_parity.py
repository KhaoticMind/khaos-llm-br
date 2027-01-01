"""Compara CPU e CUDA em FP32 com os mesmos lotes da Linha 11c."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from line11c_eval import (
    LAB_TOKENIZER_PATH,
    MODES,
    WORK,
    enem_rows,
    load_model,
    load_tables,
    losses,
    question_scores,
    write_json,
)
from tokenizers import Tokenizer


def run(model, tables, windows, questions, tokenizer):
    # Aquecimento fora da medição.
    batch = windows[:2]
    list(losses(model, tables["python"], batch[:, :-1], batch[:, 1:]))
    question_scores(model, tables["enem"], tokenizer, questions[0])
    start = time.perf_counter()
    python = []
    for i in range(0, len(windows), 2):
        batch = windows[i : i + 2]
        python.append(dict(losses(model, tables["python"], batch[:, :-1], batch[:, 1:])))
    middle = time.perf_counter()
    enem = [question_scores(model, tables["enem"], tokenizer, row) for row in questions]
    end = time.perf_counter()
    timings = {"python": middle - start, "enem": end - middle}
    print(timings, flush=True)
    return (
        {name: np.concatenate([v[name] for v in python]) for name in MODES},
        {name: np.array([v[name]["gold_nll"] for v in enem]) for name in MODES},
        {name: [v[name]["prediction"] for v in enem] for name in MODES},
        timings,
    )


@torch.inference_mode()
def main():
    rng = np.random.default_rng(20261231)
    with np.load(WORK / "python_test.npz") as data:
        rows = data["rows"]
        windows = rows[rng.choice(len(rows), 16, replace=False)]
    items = enem_rows()
    questions = [items[i] for i in rng.choice(len(items), 40, replace=False)]
    tables = {stage: load_tables(stage) for stage in ("python", "enem")}
    tokenizer = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    results = {}
    for device in ("cuda", "cpu"):
        model, _ = load_model(101, device)
        results[device] = run(model, tables, windows, questions, tokenizer)
    cpu, gpu = results["cpu"], results["cuda"]
    report = {
        "seed": 101,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "float32",
        "tf32": False,
        "python_windows": len(windows),
        "enem_questions": len(questions),
        "seconds": {name: v[3] for name, v in results.items()},
        "prediction_changes": {
            k: sum(a != b for a, b in zip(cpu[2][k], gpu[2][k], strict=True)) for k in MODES
        },
    }
    for index, stage in enumerate(("python", "enem")):
        report[stage] = {
            "mean_nll_delta_cuda_minus_cpu": {
                k: float((gpu[index][k] - cpu[index][k]).mean()) for k in MODES
            },
            "max_abs_nll_delta": max(
                float(np.abs(gpu[index][k] - cpu[index][k]).max()) for k in MODES
            ),
            "mix_minus_specialized_delta": float(
                (gpu[index]["mix50"] - gpu[index]["specialized"]).mean()
                - (cpu[index]["mix50"] - cpu[index]["specialized"]).mean()
            ),
            "speedup": cpu[3][stage] / gpu[3][stage],
        }
    print(report, flush=True)
    write_json(Path(__file__).with_name("line11c_parity.json"), report)


if __name__ == "__main__":
    main()
