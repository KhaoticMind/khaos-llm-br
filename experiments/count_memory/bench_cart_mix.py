"""Compara a mistura de cartuchos no COUNT congelado, em CPU e FP32."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_VAL_BIN  # noqa: E402
from count_memory.clean_audit import prepare_clean_scielo  # noqa: E402
from count_memory.run_count_suite import BACKOFF_ALPHA, TOP_J, _pack_to_device, _paired_ci  # noqa: E402
from count_memory.run_multiseed_minilab import (  # noqa: E402
    CACHE_DIR,
    CKPT_ROOT,
    _build_model_for_tag,
    _load_clean,
    build_doc_heldout_test,
)
from count_memory.table import CountTable  # noqa: E402

Pack = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def mix(gv: Pack, sci: Pack, fraction: float) -> Pack:
    """Mistura os vetores antes da normalização. O gate usa a média dos log-counts máximos."""
    if fraction == 0:
        return gv
    if fraction == 1:
        return sci
    # Em caso de ausência, preservar integralmente o cartucho disponível.
    weight = np.full_like(gv[2][..., :1], fraction)
    weight[gv[3][..., :1] == 0] = 1
    weight[sci[3][..., :1] == 0] = 0
    ids = np.concatenate((gv[0], sci[0]), axis=2)
    weights = np.concatenate((gv[1] * (1 - weight[..., None]), sci[1] * weight[..., None]), axis=2)
    confidence = (1 - weight) * gv[2].max(axis=-1, keepdims=True) + weight * sci[2].max(
        axis=-1, keepdims=True
    )
    # CountFusionModule usa apenas o máximo de log_cnt e a presença de um hit.
    return ids, weights, confidence, np.maximum(gv[3][..., :1], sci[3][..., :1])


def splits() -> dict[str, np.ndarray]:
    cache = CACHE_DIR / "merge_sci_test.npy"
    if not cache.exists():
        _, articles, _, _ = prepare_clean_scielo()
        np.save(cache, np.stack(articles))
    val = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    xs, ys, _ = build_doc_heldout_test(val)
    return {
        "doc_heldout_200": np.concatenate((xs, ys[:, -1:]), axis=1),
        "SciELO_clean": np.load(cache),
    }


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    rows: np.ndarray,
    tables: tuple[CountTable, CountTable],
    fractions: list[int],
) -> dict:
    scores: dict[str, list[float]] = {f"mix{p}": [] for p in fractions}
    if 50 in fractions:
        scores.update(gigaverbo=[], scielo=[], backoff=[])
    for start in range(0, len(rows), 2):
        batch = rows[start : start + 2]
        xs = batch[:, :-1]
        x = torch.from_numpy(xs.astype(np.int64))
        y = torch.from_numpy(batch[:, 1:].astype(np.int64))
        gv, sci = (
            table.lookup_batch(xs, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA) for table in tables
        )
        packs = {f"mix{p}": mix(gv, sci, p / 100) for p in fractions}
        if 50 in fractions:
            # Mesmo critério da auditoria limpa. Em empate, a prioridade é do SciELO.
            use_gv = gv[3][..., 0] > sci[3][..., 0]
            backoff = tuple(a.copy() for a in sci)
            for dest, source in zip(backoff, gv, strict=True):
                dest[use_gv] = source[use_gv]
            packs.update(gigaverbo=gv, scielo=sci, backoff=backoff)
        for name, pack in packs.items():
            logits = model(x, num_loops=2, count_pack=_pack_to_device(pack, "cpu"))[0]
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            scores[name].extend(loss.view_as(y).mean(dim=1).tolist())
            del logits
        if (start + 2) % 20 == 0:
            print(f"{start + 2}/{len(rows)}", flush=True)
    result = {
        "documents": len(rows),
        "nll": {k: round(float(np.mean(v)), 6) for k, v in scores.items()},
    }
    if 50 in fractions:
        result["mix50_minus_control_mean_lo_hi"] = {
            k: _paired_ci(scores["mix50"], v) for k, v in scores.items() if k != "mix50"
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument(
        "--scielo",
        type=int,
        nargs="+",
        choices=range(1, 100),
        default=[10, 25, 50, 75, 90],
        metavar="PCT",
        help="Percentuais de SciELO. Incluir 50 para avaliar também os controles.",
    )
    parser.add_argument("--limit", type=int, choices=range(1, 201), default=200, metavar="N")
    args = parser.parse_args()
    torch.set_num_threads(4)
    tag = "count_D2_k2fixed"
    ckpt = CKPT_ROOT / f"ms_{tag}_lr6e3_s{args.seed}/best.pt"
    model = _load_clean(ckpt, _build_model_for_tag(tag, args.seed)).float().eval()
    tables = (
        CountTable.load(CACHE_DIR / "tables/train_full600m_eos1_raw_m16.npz"),
        CountTable.load(CACHE_DIR / "tables/scielo_clean_eos1_raw_m16.npz"),
    )
    results = {"checkpoint": ckpt.parent.name, "device": "cpu", "dtype": "float32"}
    for name, rows in splits().items():
        if rows.shape != (200, 1025):
            raise ValueError(f"Formato inesperado em {name}: {rows.shape}")
        print(name, flush=True)
        results[name] = evaluate(model, rows[: args.limit], tables, args.scielo)
        print(results[name], flush=True)
    if args.limit == 200:
        suffix = "_" + "_".join(map(str, args.scielo))
        output = Path(__file__).with_name(f"cart_mix_s{args.seed}{suffix}.json")
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
