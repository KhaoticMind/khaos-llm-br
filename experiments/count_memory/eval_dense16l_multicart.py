"""Validação multi-cartucho em `count_dense_16L` (3 seeds, GPU FP32 sem TF32).

Testa diretamente no núcleo vencedor da `Khaos-v2` (`ms_count_dense_16L_lr6e3_s{101,202,303}`):
1. `doc_heldout_200` (PT-BR geral) + `SciELO_clean` (`200` artigos científicos);
2. `Python` (`244` janelas limpas / `103` arquivos, dividido em `all`, `code` e `comments`).

Compara 5 políticas de inferência no mesmo checkpoint congelado:
- `general`: cartucho GigaVerbo (`600M` tok) isolado;
- `specialized_raw`: cartucho de domínio (`SciELO 66,5M` ou `Python 5,39M`) com `conf` bruto;
- `specialized_norm`: cartucho de domínio com `conf` normalizado para a escala `600M` do treino;
- `mix50_raw`: mistura fixa `50/50` (idêntica à Linha `#11c`);
- `dynamic_norm`: ponderação dinâmica por token (`order_bonus=1.5`, `conf` normalizado p/ `600M`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from count_memory.bench_cart_mix import splits  # noqa: E402
from count_memory.line11c_data import WORK  # noqa: E402
from count_memory.model import CountLlamaForCausalLM  # noqa: E402
from count_memory.run_count_suite import BACKOFF_ALPHA, TOP_J, _pack_to_device, _paired_ci  # noqa: E402
from count_memory.run_multiseed_minilab import CACHE_DIR, CKPT_ROOT, DEFAULT_SEEDS  # noqa: E402
from count_memory.table import CountTable  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402

from khaos_core.nn.count_memory import mix_cartridge_packs  # noqa: E402

GV_TOKENS = 600_000_000.0
SCIELO_TOKENS = 66_556_105.0
PYTHON_TOKENS = 5_387_481.0

MODES = (
    "general",
    "specialized_raw",
    "specialized_norm",
    "mix50_raw",
    "mix50_norm",
    "dynamic_norm",
)


def _load_dense16l_count(seed: int, device: str) -> CountLlamaForCausalLM:
    ckpt = CKPT_ROOT / f"ms_count_dense_16L_lr6e3_s{seed}/best.pt"
    model = CountLlamaForCausalLM(build_dense16l_cfg(16), injection="post_prelude")
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = raw.get("model_state_dict", raw)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(cleaned)
    return model.float().eval().to(device)


@torch.inference_mode()
def _eval_split(
    model: CountLlamaForCausalLM,
    rows: np.ndarray,
    gv_table: CountTable,
    spec_table: CountTable,
    spec_tokens: float,
    *,
    device: str,
    batch_size: int = 8,
    mask: np.ndarray | None = None,
    files: np.ndarray | None = None,
) -> dict:
    losses: dict[str, list[np.ndarray]] = {m: [] for m in MODES}

    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        xs = batch[:, :-1]
        ys = batch[:, 1:]
        gv_p = gv_table.lookup_batch(xs, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
        sp_p = spec_table.lookup_batch(xs, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)

        packs = {
            "general": gv_p,
            "specialized_raw": sp_p,
            "specialized_norm": mix_cartridge_packs(
                [sp_p], [spec_tokens], ref_tokens=GV_TOKENS, normalize_confidence=True
            ),
            "mix50_raw": mix_cartridge_packs(
                [gv_p, sp_p],
                policy="fixed",
                fixed_weights=[0.5, 0.5],
                normalize_confidence=False,
            ),
            "mix50_norm": mix_cartridge_packs(
                [gv_p, sp_p],
                [GV_TOKENS, spec_tokens],
                policy="fixed",
                fixed_weights=[0.5, 0.5],
                ref_tokens=GV_TOKENS,
                normalize_confidence=True,
            ),
            "dynamic_norm": mix_cartridge_packs(
                [gv_p, sp_p],
                [GV_TOKENS, spec_tokens],
                policy="dynamic",
                ref_tokens=GV_TOKENS,
                order_bonus=1.5,
                temperature=1.0,
                normalize_confidence=True,
            ),
        }

        x_t = torch.from_numpy(xs.astype(np.int64)).to(device)
        y_t = torch.from_numpy(ys.astype(np.int64)).to(device)
        for mode, pack in packs.items():
            logits = model(x_t, count_pack=_pack_to_device(pack, device))[0]
            per_tok = F.cross_entropy(logits.flatten(0, 1), y_t.flatten(), reduction="none")
            losses[mode].append(per_tok.view_as(y_t).cpu().numpy())

    vecs = {m: np.concatenate(losses[m], axis=0) for m in MODES}  # [N, T]
    doc_means = {m: vecs[m].mean(axis=1) for m in MODES}

    out: dict = {
        "windows": int(len(rows)),
        "nll": {m: round(float(doc_means[m].mean()), 6) for m in MODES},
    }

    if mask is None:
        out["ci95_dynamic_minus_spec_raw"] = _paired_ci(
            doc_means["dynamic_norm"], doc_means["specialized_raw"]
        )
        out["ci95_dynamic_minus_mix50"] = _paired_ci(
            doc_means["dynamic_norm"], doc_means["mix50_raw"]
        )
        out["ci95_dynamic_minus_general"] = _paired_ci(
            doc_means["dynamic_norm"], doc_means["general"]
        )
        out["ci95_mix50_minus_spec_raw"] = _paired_ci(
            doc_means["mix50_raw"], doc_means["specialized_raw"]
        )
    else:
        assert files is not None
        uniq = np.unique(files)
        per_file = {m: [float(doc_means[m][files == f].mean()) for f in uniq] for m in MODES}
        out["files"] = int(len(uniq))
        out["file_ci95_dynamic_minus_spec_raw"] = _paired_ci(
            per_file["dynamic_norm"], per_file["specialized_raw"]
        )
        out["file_ci95_dynamic_minus_mix50"] = _paired_ci(
            per_file["dynamic_norm"], per_file["mix50_raw"]
        )
        out["file_ci95_mix50_minus_spec_raw"] = _paired_ci(
            per_file["mix50_raw"], per_file["specialized_raw"]
        )
        for sec_name, sec_mask in (("code", ~mask), ("comments_docstrings", mask)):
            out[sec_name] = {
                "tokens": int(sec_mask.sum()),
                "nll": {m: round(float(vecs[m][sec_mask].mean()), 6) for m in MODES},
            }
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    gv_table = CountTable.load(CACHE_DIR / "tables/train_full600m_eos1_raw_m16.npz")
    sci_table = CountTable.load(CACHE_DIR / "tables/scielo_clean_eos1_raw_m16.npz")
    py_table = CountTable.load(WORK / "python.npz")

    pt_splits = splits()
    with np.load(WORK / "python_test.npz") as py_npz:
        py_rows = py_npz["rows"]
        py_mask = py_npz["mask"]
        py_files = py_npz["files"]

    per_seed: dict[str, dict] = {}
    for seed in DEFAULT_SEEDS:
        print(f"=== count_dense_16L | seed={seed} ({device}, FP32, TF32=False) ===", flush=True)
        model = _load_dense16l_count(seed, device)
        res_doc = _eval_split(
            model, pt_splits["doc_heldout_200"], gv_table, sci_table, SCIELO_TOKENS, device=device
        )
        res_sci = _eval_split(
            model, pt_splits["SciELO_clean"], gv_table, sci_table, SCIELO_TOKENS, device=device
        )
        res_py = _eval_split(
            model,
            py_rows,
            gv_table,
            py_table,
            PYTHON_TOKENS,
            device=device,
            mask=py_mask,
            files=py_files,
        )
        per_seed[f"seed_{seed}"] = {
            "doc_heldout_200": res_doc,
            "SciELO_clean": res_sci,
            "python": res_py,
        }
        print(f"  doc_heldout_200: {res_doc['nll']}", flush=True)
        print(f"  SciELO_clean   : {res_sci['nll']}", flush=True)
        print(f"  Python (all)   : {res_py['nll']}", flush=True)
        print(f"  Python (code)  : {res_py['code']['nll']}", flush=True)
        print(f"  Python (docs)  : {res_py['comments_docstrings']['nll']}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    def _agg(path_fn) -> dict[str, float]:
        out_m = {}
        for m in MODES:
            vals = [path_fn(per_seed[f"seed_{s}"])[m] for s in DEFAULT_SEEDS]
            out_m[m] = round(float(np.mean(vals)), 6)
        return out_m

    summary = {
        "device": device,
        "dtype": "float32",
        "tf32": False,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "per_seed": per_seed,
        "mean_3_seeds": {
            "doc_heldout_200": _agg(lambda d: d["doc_heldout_200"]["nll"]),
            "SciELO_clean": _agg(lambda d: d["SciELO_clean"]["nll"]),
            "python_all": _agg(lambda d: d["python"]["nll"]),
            "python_code": _agg(lambda d: d["python"]["code"]["nll"]),
            "python_comments_docstrings": _agg(lambda d: d["python"]["comments_docstrings"]["nll"]),
        },
    }
    out_path = Path(__file__).with_name("dense16l_multicart_results.json")
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== Concluído em {summary['elapsed_s']}s! Salvo em: {out_path} ===", flush=True)
    print(json.dumps(summary["mean_3_seeds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
