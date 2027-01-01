"""Linha 11c em FP32. Avalia os cartuchos congelados e registra os resultados por seed."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_TOKENIZER_PATH  # noqa: E402
from count_memory.bench_cart_mix import mix, splits  # noqa: E402
from count_memory.line11c_data import WORK, enem_rows, write_json  # noqa: E402
from count_memory.run_count_suite import BACKOFF_ALPHA, TOP_J, _pack_to_device, _paired_ci  # noqa: E402
from count_memory.run_multiseed_minilab import (  # noqa: E402
    CACHE_DIR,
    CKPT_ROOT,
    DEFAULT_SEEDS,
    _build_model_for_tag,
    _load_clean,
)
from count_memory.table import CountTable  # noqa: E402

OUT = Path(__file__).parent
MODES = ("general", "specialized", "mix50")


def losses(model, tables, xs, ys):
    """Perda por alvo. Padding é sempre à direita e excluído nas métricas."""
    packs = [table.lookup_batch(xs, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA) for table in tables]
    device = str(next(model.parameters()).device)
    x = torch.from_numpy(xs.astype(np.int64)).to(device)
    y = torch.from_numpy(ys.astype(np.int64)).to(device)
    for name, pack in zip(MODES, (*packs, mix(*packs, 0.5)), strict=True):
        logits = model(x, num_loops=2, count_pack=_pack_to_device(pack, device))[0]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        del logits
        yield name, loss.view_as(y).cpu().numpy()


def documents(model, tables, rows, mask=None, files=None, projects=None):
    scores = {name: [] for name in MODES}
    counts = {name: [] for name in ("order_general", "order_specialized", "target_hit")}
    for i in range(0, len(rows), 2):
        batch = rows[i : i + 2]
        xs, ys = batch[:, :-1], batch[:, 1:]
        for name, loss in losses(model, tables, xs, ys):
            scores[name].extend(loss)
        if mask is None:
            hits = []
            for name, table in zip(MODES[:2], tables, strict=True):
                ids, weights, _, orders = table.lookup_batch(
                    xs, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA
                )
                counts["order_" + name].extend(orders[..., 0].flatten())
                hits.append(((ids == ys[..., None, None]) & (weights > 0)).any(axis=(2, 3)))
            counts["target_hit"].extend((hits[0].astype(int) + 2 * hits[1]).flatten())
        if (i + 2) % 40 == 0:
            print(i + 2, "/", len(rows), flush=True)
    vectors = {k: np.stack(v) for k, v in scores.items()}
    means = {k: v.mean(axis=1) for k, v in vectors.items()}
    result = {"windows": len(rows), "nll": {k: float(v.mean()) for k, v in means.items()}}
    if mask is None:
        result["mix_minus_specialized_ci95"] = _paired_ci(means["mix50"], means["specialized"])
        result["lookup"] = {
            k: np.bincount(v, minlength=5 if k.startswith("order") else 4).tolist()
            for k, v in counts.items()
        }
    else:
        # Agrupamento por arquivo evita tratar janelas do mesmo arquivo como independentes.
        unique = np.unique(files)
        per_file = {k: [float(v[files == f].mean()) for f in unique] for k, v in means.items()}
        result["files"] = len(unique)
        result["mix_minus_specialized_file_ci95"] = _paired_ci(
            per_file["mix50"], per_file["specialized"]
        )
        result["by_project"] = {
            str(p): {k: float(v[projects == p].mean()) for k, v in means.items()}
            for p in np.unique(projects)
        }
        # No BPE ByteLevel cada símbolo do vocabulário representa um byte.
        tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
        widths = np.array([len(tok.id_to_token(i)) for i in range(tok.get_vocab_size())])
        byte_counts = widths[rows[:, 1:]]
        result["bpb"] = {
            k: float(v.sum() / (byte_counts.sum() * np.log(2))) for k, v in vectors.items()
        }
        for name, section in (("code", ~mask), ("comments_docstrings", mask)):
            result[name] = {
                "tokens": int(section.sum()),
                "nll": {k: float(v[section].mean()) for k, v in vectors.items()},
                "bpb": {
                    k: float(v[section].sum() / (byte_counts[section].sum() * np.log(2)))
                    for k, v in vectors.items()
                },
            }
    return result


def question_scores(model, tables, tok, row):
    """PMI da alternativa com o enunciado menos a log-probabilidade com o prefixo curto."""

    def encode(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids

    prompt = encode(f"Questão: {row['question'].strip()}\nResposta:")
    prior = encode("Resposta:")
    choices = [encode(" " + text.strip()) for text in row["choices"]["text"]]
    assert len(choices) == 5 and all(choices)
    scores = {}
    for label, context in (("with_question", prompt), ("prior", prior)):
        sequences, starts = [], []
        for choice in choices:
            prefix = context[-max(1, 1024 - len(choice)) :]
            sequences.append((prefix + choice)[:1024])
            starts.append(len(prefix) - 1)
        batch = np.zeros((5, max(map(len, sequences))), dtype=np.uint16)
        mask = np.zeros_like(batch[:, 1:], dtype=bool)
        for i, seq in enumerate(sequences):
            batch[i, : len(seq)] = seq
            mask[i, starts[i] : len(seq) - 1] = True
        scores[label] = {
            name: -(loss * mask).sum(axis=1)
            for name, loss in losses(model, tables, batch[:, :-1], batch[:, 1:])
        }
    gold = "ABCDE".index(row["answerKey"])
    return {
        name: {
            "prediction": int(np.argmax(scores["with_question"][name] - scores["prior"][name])),
            "correct": int(
                np.argmax(scores["with_question"][name] - scores["prior"][name]) == gold
            ),
            "gold_nll": float(-scores["with_question"][name][gold] / len(choices[gold])),
        }
        for name in MODES
    }


def enem(model, tables, limit, seed):
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    items = enem_rows()[:limit]
    device = next(model.parameters()).device.type
    checkpoint = WORK / f"enem_s{seed}_{device}_partial.json"
    results = json.loads(checkpoint.read_text()) if not limit and checkpoint.exists() else []
    for i in range(len(results), len(items)):
        results.append(question_scores(model, tables, tok, items[i]))
        if (i + 1) % 25 == 0:
            print("ENEM", i + 1, "/", len(items), flush=True)
            if not limit:
                tmp = checkpoint.with_suffix(".tmp")
                write_json(tmp, results)
                tmp.replace(checkpoint)
    hits = {name: np.array([r[name]["correct"] for r in results]) for name in MODES}
    return {
        "questions": len(results),
        "acc_pmi_pct": {k: 100 * float(v.mean()) for k, v in hits.items()},
        "gold_nll": {k: float(np.mean([r[k]["gold_nll"] for r in results])) for k in MODES},
        "mix_minus_specialized_pp_ci95": _paired_ci(100 * hits["mix50"], 100 * hits["specialized"]),
    }


def load_model(seed: int, device: str):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tag = "count_D2_k2fixed"
    ckpt = CKPT_ROOT / f"ms_{tag}_lr6e3_s{seed}/best.pt"
    model = _load_clean(ckpt, _build_model_for_tag(tag, seed)).float().eval().to(device)
    return model, ckpt


def load_tables(stage: str):
    general = CACHE_DIR / "tables/train_full600m_eos1_raw_m16.npz"
    if stage == "matched":
        general = WORK / "gv_matched.npz"
        specialized = CACHE_DIR / "tables/scielo_clean_eos1_raw_m16.npz"
    else:
        specialized = WORK / ("python.npz" if stage == "python" else "educational.npz")
    return CountTable.load(general), CountTable.load(specialized)


def evaluate(args: argparse.Namespace) -> dict:
    model, ckpt = load_model(args.seed, args.device)
    tables = load_tables(args.stage)
    results = {
        "checkpoint": ckpt.parent.name,
        "device": args.device,
        "dtype": "float32",
        "tf32": False,
    }
    if args.stage == "matched":
        for name, rows in splits().items():
            print(name, flush=True)
            results[name] = documents(model, tables, rows[: args.limit])
    elif args.stage == "python":
        with np.load(WORK / "python_test.npz") as data:
            results["python"] = documents(model, tables, **{k: data[k][: args.limit] for k in data})
    else:
        results["enem"] = enem(model, tables, args.limit, args.seed)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["matched", "python", "enem"])
    parser.add_argument("--seed", type=int, choices=DEFAULT_SEEDS, default=101)
    parser.add_argument("--limit", type=int, choices=range(1, 1432), metavar="N")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.limit is not None:
        print(evaluate(args), flush=True)
        return
    # Filas simultâneas podem apontar para o mesmo resultado. Publicar só após concluir.
    output = OUT / f"line11c_{args.stage}_s{args.seed}.json"
    with (WORK / f"{output.stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            previous = json.loads(output.read_text())
            if args.stage in previous and previous["device"] == "cuda":
                print(f"Resultado CUDA já concluído em {output}", flush=True)
                return
        results = evaluate(args)
        print(results, flush=True)
        tmp = output.with_suffix(".tmp")
        write_json(tmp, results)
        tmp.replace(output)


if __name__ == "__main__":
    main()
