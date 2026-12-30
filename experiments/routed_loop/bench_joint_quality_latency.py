"""Avaliação Conjunta Rigorosa: Régua FP32 (`fresh`) + Qualidade & Latência na Mesma Passada.

Resolve simultaneamente as duas lacunas centrais da auditoria independente:
1. **Régua Uniforme `FP32` em `320` janelas `fresh` (`327.680` tokens), bootstrap `10.000×`:**
   Avalia TODOS os modelos finalistas e controles na MESMA precisão (`FP32` puro), MESMAS
   janelas e MESMA função de loss — eliminando qualquer mistura entre `FP8`, `BF16` e `FP32`.
2. **Qualidade (`NLL`) + Latência (`ms/tok`) na MESMA execução (`bs=1`, `bf16`, KV-Cache):**
   Usa continuações reais fixas em português de `val.bin` (split `fresh`) em **dois contextos**
   (`prompt_len = 256` e `prompt_len = 768`, `eval_len = 192` tokens cada), garantindo:
   - **Prefill idêntico** (`prefill_k = 1`) entre todas as políticas de um mesmo modelo `D2`
     (e também reporta `k=2` com `prefill_k = 2` como referência pura);
   - **Política aleatória pareada** (`Random`) usando exatamente a mesma distribuição de `k`
     do `E2` naquela mesma carga de trabalho;
   - **Bootstrap pareado por janela** para `E2 − Random` e `E2 − Linear Ref` diretamente na execução
     incremental real — medindo a fração de qualidade preservada E o speedup na mesma passada!

Uso:
    .venv/bin/python -u experiments/routed_loop/bench_joint_quality_latency.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MODEL_CFG, LAB_SEQ_LEN, LAB_VAL_BIN  # noqa: E402
from looped.run import LoopedLlamaForCausalLM  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.bench_latency import (  # noqa: E402
    StaticKVCache,
    _attn_step,
    _block_step,
    _sync,
    d2_step,
    llama_step,
)
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402
from routed_loop.train_depth_predictor import DepthPredictorMLP  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def _load_ckpt(path: Path, model: torch.nn.Module, device: str) -> torch.nn.Module:
    data = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(data.get("model_state_dict", data))
    return model.eval().to(device)


def _paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 2026
) -> list[float]:
    """Retorna `[mean(a-b), ci95_low, ci95_high]` via bootstrap pareado sobre janelas."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(diff.mean()), 6), round(float(lo), 6), round(float(hi), 6)]


# ==============================================================================
# 1. Forward Incremental para `LoopedLlamaForCausalLM` (desenrolado: 16 slots KV)
# ==============================================================================


@torch.no_grad()
def looped_step(
    model: LoopedLlamaForCausalLM,
    input_ids: torch.Tensor,
    cache: StaticKVCache,
    pos: int,
) -> torch.Tensor:
    """Executa `LoopedLlamaForCausalLM` incrementalmente (KV próprio por volta = 2+6k+2 slots)."""
    t = input_ids.size(1)
    cos = model.rope_cos[pos : pos + t]
    sin = model.rope_sin[pos : pos + t]
    x = model.embed_tokens(input_ids)
    slot = 0
    for layer in model.prelude:
        x = _block_step(layer, x, cos, sin, cache.k[slot], cache.v[slot], pos, write_kv=True)
        slot += 1
    for loop_idx in range(model.num_loops):
        for layer in model.recurrent:
            h_attn = _attn_step(
                layer.self_attn,
                layer.input_layernorms[loop_idx](x),
                cos,
                sin,
                cache.k[slot],
                cache.v[slot],
                pos,
                write_kv=True,
            )
            x = x + h_attn
            x = x + layer.mlp(layer.post_attention_layernorms[loop_idx](x))
            slot += 1
    for layer in model.coda:
        x = _block_step(layer, x, cos, sin, cache.k[slot], cache.v[slot], pos, write_kv=True)
        slot += 1
    return model.lm_head(model.norm(x))


@torch.no_grad()
def verify_looped_parity(model: LoopedLlamaForCausalLM, device: str) -> float:
    """Verifica paridade numérica em fp32 de `looped_step` vs forward completo."""
    m = model.float().eval().to(device)
    cfg = m.config
    ids = torch.randint(1, cfg.vocab_size, (1, 20), device=device)
    full_logits = m(ids)[0]
    cache = StaticKVCache(
        m.logical_layers, 1, cfg.num_key_value_heads, 24, cfg.head_dim, device, torch.float32
    )
    out_pre = looped_step(m, ids[:, :12], cache, pos=0)
    outs = [out_pre]
    for p in range(12, 20):
        outs.append(looped_step(m, ids[:, p : p + 1], cache, pos=p))
    inc_logits = torch.cat(outs, dim=1)
    return float((full_logits - inc_logits).abs().max().item())


# ==============================================================================
# 2. Régua Uniforme FP32 nas 320 Janelas `fresh` (mesmas do `audit.py`)
# ==============================================================================


def load_fresh_windows(
    n_windows: int = 320, seq_len: int = LAB_SEQ_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Carrega exatamente as mesmas 320 janelas `fresh` de `val.bin` usadas em `audit.py`."""
    mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    _orig_w, fresh_w = _sample_non_overlapping_windows(len(mm))
    starts = fresh_w[:n_windows]
    xs = np.stack([mm[s : s + seq_len].astype(np.int64) for s in starts])
    ys = np.stack([mm[s + 1 : s + 1 + seq_len].astype(np.int64) for s in starts])
    return xs, ys


@torch.no_grad()
def eval_fresh_fp32(
    model: torch.nn.Module,
    kind: str,
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    num_loops: int | None,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Retorna vetor `(N_windows,)` de NLL médio em FP32 puro por janela."""
    m = model.float().eval().to(device)
    win_losses: list[float] = []
    n = len(xs)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(xs[i : i + batch_size]).to(device)
        yb = torch.from_numpy(ys[i : i + batch_size]).to(device)
        if kind == "routed":
            logits = m(xb, num_loops=num_loops)[0]
        else:
            logits = m(xb)[0]
        per_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
        ).view(xb.size(0), xb.size(1))
        win_losses.extend(per_tok.mean(dim=1).cpu().tolist())
    return np.asarray(win_losses, dtype=np.float64)


# ==============================================================================
# 3. Benchmark Conjunto Qualidade (NLL) + Latência (ms/tok) na Mesma Passada
# ==============================================================================


@torch.no_grad()
def bench_joint_incremental(
    kind: str,
    model: torch.nn.Module,
    windows: list[torch.Tensor],
    *,
    prompt_len: int,
    eval_len: int,
    device: str,
    dtype: torch.dtype,
    prefill_k: int = 1,
    fixed_k: int | None = None,
    e2_head: DepthPredictorMLP | None = None,
    lam: float = 0.0,
    forced_k_seq: list[list[int]] | None = None,
    n_warmup: int = 2,
) -> tuple[dict, np.ndarray, list[list[int]]]:
    """Mede NLL real e ms/tok real NA MESMA execução incremental (teacher forcing)."""
    model = model.to(device=device, dtype=dtype).eval()
    if e2_head is not None:
        e2_head = e2_head.to(device=device, dtype=torch.float32).eval()

    cfg = model.config
    n_kv_layers = model.logical_layers if kind == "looped" else cfg.num_hidden_layers
    max_len = prompt_len + eval_len + 4
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.startswith("cuda")
        else nullcontext()
    )
    cache = StaticKVCache(
        n_kv_layers, 1, cfg.num_key_value_heads, max_len, cfg.head_dim, device, dtype
    )
    step_zero = torch.zeros(3, device=device, dtype=torch.float32)
    cost_vec = lam * torch.arange(4, device=device, dtype=torch.float32)

    prefill_ms_list: list[float] = []
    decode_ms_per_tok: list[float] = []
    win_nlls: list[float] = []
    win_top1s: list[float] = []
    ks_per_win: list[list[int]] = []

    for w_idx, seq in enumerate(windows):
        prompt = seq[:, :prompt_len]  # (1, P)
        # Prefill processa [0..P-1] e já prevê o primeiro alvo seq[:, P]
        _sync(device)
        t_pre0 = time.perf_counter()
        with amp_ctx:
            if kind == "llama":
                logits = llama_step(model, prompt, cache, pos=0)
            elif kind == "looped":
                logits = looped_step(model, prompt, cache, pos=0)
            else:
                logits, _ = d2_step(
                    model, prompt, cache, pos=0, fixed_k=prefill_k, step_zero=step_zero
                )
        _sync(device)
        t_pre1 = time.perf_counter()

        # Agora avalia passo a passo os `eval_len` tokens da continuação real (pos = P .. P+E-1)
        # Nota: logits do prefill prevê seq[:, P], mas o decode incremental mede pos = P .. P+E-1
        # prevendo seq[:, P+1 .. P+E] — assim TODOS os `eval_len` alvos passam pela política!
        run_ks: list[int] = []
        fk_list = forced_k_seq[w_idx] if forced_k_seq is not None else None
        step_logits_list: list[torch.Tensor] = []

        _sync(device)
        t_dec0 = time.perf_counter()
        with amp_ctx:
            for step in range(eval_len):
                pos = prompt_len + step
                tok_in = seq[:, pos : pos + 1]
                if kind == "llama":
                    step_logits = llama_step(model, tok_in, cache, pos=pos)
                    run_ks.append(1)
                elif kind == "looped":
                    step_logits = looped_step(model, tok_in, cache, pos=pos)
                    run_ks.append(model.num_loops)
                else:
                    step_fk = fk_list[step] if fk_list is not None else fixed_k
                    step_logits, kv = d2_step(
                        model,
                        tok_in,
                        cache,
                        pos=pos,
                        fixed_k=step_fk,
                        e2_head=(None if fk_list is not None else e2_head),
                        lam=lam,
                        cost_vec=cost_vec,
                        step_zero=step_zero,
                    )
                    run_ks.append(kv)
                step_logits_list.append(step_logits[:, 0, :])
        _sync(device)
        t_dec1 = time.perf_counter()

        # Calcula NLL e top-1 fora do cronômetro de latência (em fp32)
        all_step_logits = torch.cat(step_logits_list, dim=0).float()  # (E, V)
        targets = seq[0, prompt_len + 1 : prompt_len + 1 + eval_len]  # (E,)
        nll = float(F.cross_entropy(all_step_logits, targets).item())
        top1 = float((all_step_logits.argmax(dim=-1) == targets).float().mean().item())

        ks_per_win.append(run_ks)
        if w_idx >= n_warmup:
            prefill_ms_list.append((t_pre1 - t_pre0) * 1000.0)
            decode_ms_per_tok.append(((t_dec1 - t_dec0) * 1000.0) / eval_len)
            win_nlls.append(nll)
            win_top1s.append(top1)

    measured_ks = [k for row in ks_per_win[n_warmup:] for k in row]
    mean_ms = statistics.mean(decode_ms_per_tok)
    mean_nll = statistics.mean(win_nlls)
    k_hist = {
        f"k={k}": round(100.0 * measured_ks.count(k) / len(measured_ks), 2) for k in (1, 2, 3, 4)
    }
    stats = {
        "prefill_ms": round(statistics.mean(prefill_ms_list), 2),
        "decode_ms_per_tok_mean": round(mean_ms, 3),
        "decode_ms_per_tok_median": round(statistics.median(decode_ms_per_tok), 3),
        "decode_tok_s": round(1000.0 / mean_ms, 1),
        "nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 3),
        "top1_pct": round(100.0 * statistics.mean(win_top1s), 2),
        "mean_k": round(sum(measured_ks) / len(measured_ks), 4),
        "k_hist_pct": k_hist,
        "kv_cache_mb": round(cache.nbytes() / (1024 * 1024), 3),
    }
    return stats, np.asarray(win_nlls, dtype=np.float64), ks_per_win


def _shuffle_k_schedule(ks_per_win: list[list[int]], seed: int) -> list[list[int]]:
    """Embaralha o cronograma de `k` preservando a distribuição exata por janela."""
    rng = np.random.default_rng(seed)
    out: list[list[int]] = []
    for row in ks_per_win:
        arr = np.asarray(row, dtype=np.int64).copy()
        rng.shuffle(arr)
        out.append(arr.tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Régua uniforme FP32 + Qualidade/Latência conjunta.")
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--fresh-windows", type=int, default=320)
    ap.add_argument("--fresh-batch-size", type=int, default=8)
    ap.add_argument("--joint-windows", type=int, default=34, help="2 warmups + 32 janelas medidas.")
    ap.add_argument("--eval-len", type=int, default=192)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/routed_loop/joint_eval_results.json")
    )
    args = ap.parse_args()

    if args.smoke_test:
        args.fresh_windows = 8
        args.joint_windows = 3
        args.eval_len = 24

    ckpt_root = Path("checkpoints/experiments")
    candidates: list[dict] = [
        {
            "id": "dense_10L_lr6e3",
            "ckpt": ckpt_root / "dense_10L_muon_fp8_lr6e-03/best.pt",
            "kind": "llama",
            "builder": lambda: LlamaForCausalLM(LAB_MODEL_CFG),
            "fresh_ks": [None],
        },
        {
            "id": "dense_16L_narrow_lr6e3",
            "ckpt": ckpt_root / "dense_16L_narrow_muon_fp8_lr6e3/best.pt",
            "kind": "llama",
            "builder": lambda: LlamaForCausalLM(
                build_dense16l_cfg(16, intermediate_size=576, num_key_value_heads=1)
            ),
            "fresh_ks": [None],
        },
        {
            "id": "dense_16L_lr6e3",
            "ckpt": ckpt_root / "dense_16L_muon_fp8_lr6e3/best.pt",
            "kind": "llama",
            "builder": lambda: LlamaForCausalLM(build_dense16l_cfg(16)),
            "fresh_ks": [None],
        },
        {
            "id": "looped_k2_lr6e3",
            "ckpt": ckpt_root / "looped_k2_muon_fp8_lr6e3/best.pt",
            "kind": "looped",
            "builder": lambda: LoopedLlamaForCausalLM(
                LAB_MODEL_CFG, num_prelude=2, num_coda=2, num_loops=2
            ),
            "fresh_ks": [None],
        },
        {
            "id": "D2_single512_k2fixed_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_single512_k2fixed_lr6e3/best.pt",
            "kind": "routed",
            "builder": lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(2,),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            "fresh_ks": [1, 2],
        },
        {
            "id": "D2_single512_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_single512_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_v2_single512_lr6e3_E/mlps.pt",
            "kind": "routed",
            "builder": lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            "fresh_ks": [1, 2, 4],
        },
        {
            "id": "D2_k12_lr6e3",
            "ckpt": ckpt_root / "routed_loop_v2_k12_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_v2_k12_lr6e3_E/mlps.pt",
            "kind": "routed",
            "builder": lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            "fresh_ks": [1, 2],
        },
        {
            "id": "D2_lr6e3_router",
            "ckpt": ckpt_root / "routed_loop_2B_lr6e3/best.pt",
            "mlp": ckpt_root / "routed_loop_2B_lr6e3_E/mlps.pt",
            "kind": "routed",
            "builder": lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=4,
                adapter_dim=128,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            "fresh_ks": [1, 2],
        },
    ]

    # 1) Régua uniforme FP32 em `fresh` (320 janelas = 327.680 tokens)
    print(f"=== 1) Régua Uniforme FP32 em {args.fresh_windows} janelas fresh ===", flush=True)
    xs_fresh, ys_fresh = load_fresh_windows(n_windows=args.fresh_windows)
    fresh_vecs: dict[str, np.ndarray] = {}
    fresh_summary: dict[str, dict] = {}
    loaded_models: dict[str, tuple[dict, torch.nn.Module]] = {}

    for spec in candidates:
        if not spec["ckpt"].exists():
            print(f"  [SKIP] {spec['id']}: ausente ({spec['ckpt']})", flush=True)
            continue
        mod = _load_ckpt(spec["ckpt"], spec["builder"](), args.device)
        n_params = sum(p.numel() for p in mod.parameters())
        loaded_models[spec["id"]] = (spec, mod)
        if spec["kind"] == "looped":
            pdiff = verify_looped_parity(mod, args.device)
            print(f"  [PARITY looped_step fp32] max_abs_diff = {pdiff:.2e}", flush=True)
        for k in spec["fresh_ks"]:
            key = spec["id"] if k is None else f"{spec['id']}_k{k}"
            t0 = time.perf_counter()
            vec = eval_fresh_fp32(
                mod,
                spec["kind"],
                xs_fresh,
                ys_fresh,
                num_loops=k,
                batch_size=args.fresh_batch_size,
                device=args.device,
            )
            dt = time.perf_counter() - t0
            mean_v = float(vec.mean())
            fresh_vecs[key] = vec
            fresh_summary[key] = {
                "params": n_params,
                "fresh_fp32_nll": round(mean_v, 6),
                "fresh_fp32_ppl": round(math.exp(mean_v), 3),
                "elapsed_s": round(dt, 1),
            }
            print(
                f"  {key:32s} | params={n_params / 1e6:5.2f}M | "
                f"fresh_fp32={mean_v:.5f} (ppl {math.exp(mean_v):5.2f}) [{dt:.1f}s]",
                flush=True,
            )

    # Bootstrap pareado uniforme contra Llama 10L e Llama 16L largo
    fresh_paired: dict[str, list[float]] = {}
    if "dense_10L_lr6e3" in fresh_vecs:
        ref10 = fresh_vecs["dense_10L_lr6e3"]
        for key, vec in fresh_vecs.items():
            if key != "dense_10L_lr6e3":
                fresh_paired[f"{key} - dense_10L_lr6e3"] = _paired_bootstrap_ci(vec, ref10)
    if "dense_16L_lr6e3" in fresh_vecs:
        ref16 = fresh_vecs["dense_16L_lr6e3"]
        for key, vec in fresh_vecs.items():
            if key != "dense_16L_lr6e3":
                fresh_paired[f"{key} - dense_16L_lr6e3"] = _paired_bootstrap_ci(vec, ref16)
    if "D2_single512_lr6e3_k2" in fresh_vecs:
        ref_d2 = fresh_vecs["D2_single512_lr6e3_k2"]
        for key in (
            "dense_16L_narrow_lr6e3",
            "looped_k2_lr6e3",
            "D2_single512_k2fixed_lr6e3_k2",
            "D2_k12_lr6e3_k2",
            "D2_lr6e3_router_k2",
        ):
            if key in fresh_vecs:
                fresh_paired[f"{key} - D2_single512_lr6e3_k2"] = _paired_bootstrap_ci(
                    fresh_vecs[key], ref_d2
                )

    # 2) Benchmark conjunto Qualidade + Latência na MESMA passada incremental (256 e 768 tok)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    warmup = 1 if args.smoke_test else 2
    contexts = [32] if args.smoke_test else [256, 768]

    # Janelas de `fresh` com comprimento >= 768 + eval_len + 1 = 961 (<= 1024!)
    seq_need = max(contexts) + args.eval_len + 1
    assert seq_need <= LAB_SEQ_LEN, f"seq_need={seq_need} > {LAB_SEQ_LEN}"
    joint_seqs = [
        torch.from_numpy(xs_fresh[i : i + 1, :seq_need].copy()).to(args.device)
        for i in range(args.joint_windows)
    ]

    joint_results: dict[str, dict] = {}
    for plen in contexts:
        ctx_key = f"ctx_{plen}"
        print(
            f"\n=== 2) Qualidade + Latência Conjunta ({ctx_key} -> eval={args.eval_len} tok, "
            f"{args.joint_windows - warmup} janelas, bs=1, {dtype}) ===",
            flush=True,
        )
        ctx_stats: dict[str, dict] = {}
        ctx_vecs: dict[str, np.ndarray] = {}
        ctx_paired: dict[str, list[float]] = {}

        for mid, (spec, mod) in loaded_models.items():
            kind = spec["kind"]
            if kind in ("llama", "looped"):
                st, vec, _ = bench_joint_incremental(
                    kind,
                    mod,
                    joint_seqs,
                    prompt_len=plen,
                    eval_len=args.eval_len,
                    device=args.device,
                    dtype=dtype,
                    n_warmup=warmup,
                )
                ctx_stats[mid] = st
                ctx_vecs[mid] = vec
                print(
                    f"  {mid:36s} | k̄={st['mean_k']:.3f} | {st['decode_ms_per_tok_mean']:6.3f} ms "
                    f"({st['decode_tok_s']:5.1f} t/s) | KV={st['kv_cache_mb']:.2f}MB | "
                    f"NLL={st['nll']:.5f} (ppl {st['ppl']:5.2f})",
                    flush=True,
                )
                continue

            # Modelos RoutedLoop / D2
            if "mlp" not in spec or not spec["mlp"].exists():
                # Apenas k=2 fixo (ex.: D2_single512_k2fixed)
                for pre_k in (1, 2):
                    lbl = f"{mid}_k2_pre{pre_k}"
                    st, vec, _ = bench_joint_incremental(
                        "d2",
                        mod,
                        joint_seqs,
                        prompt_len=plen,
                        eval_len=args.eval_len,
                        device=args.device,
                        dtype=dtype,
                        prefill_k=pre_k,
                        fixed_k=2,
                        n_warmup=warmup,
                    )
                    ctx_stats[lbl] = st
                    ctx_vecs[lbl] = vec
                    print(
                        f"  {lbl:36s} | k̄={st['mean_k']:.3f} | "
                        f"{st['decode_ms_per_tok_mean']:6.3f} ms "
                        f"({st['decode_tok_s']:5.1f} t/s) | KV={st['kv_cache_mb']:.2f}MB | "
                        f"NLL={st['nll']:.5f} (ppl {st['ppl']:5.2f})",
                        flush=True,
                    )
                continue

            e2_head = DepthPredictorMLP(out_dim=3)
            e2_head.load_state_dict(
                torch.load(spec["mlp"], map_location="cpu", weights_only=True)["plugB_gain_reg"]
            )

            # Prefill UNIFORME `prefill_k=1` para k=1, E2, Random e k=2 (comparação 100% justa!)
            st_k1, vec_k1, _ = bench_joint_incremental(
                "d2",
                mod,
                joint_seqs,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                prefill_k=1,
                fixed_k=1,
                n_warmup=warmup,
            )
            st_k2, vec_k2, _ = bench_joint_incremental(
                "d2",
                mod,
                joint_seqs,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                prefill_k=1,
                fixed_k=2,
                n_warmup=warmup,
            )
            st_k2_pre2, vec_k2_pre2, _ = bench_joint_incremental(
                "d2",
                mod,
                joint_seqs,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                prefill_k=2,
                fixed_k=2,
                n_warmup=warmup,
            )
            ctx_stats[f"{mid}_k1_pre1"] = st_k1
            ctx_vecs[f"{mid}_k1_pre1"] = vec_k1
            ctx_stats[f"{mid}_k2_pre1"] = st_k2
            ctx_vecs[f"{mid}_k2_pre1"] = vec_k2
            ctx_stats[f"{mid}_k2_pre2"] = st_k2_pre2
            ctx_vecs[f"{mid}_k2_pre2"] = vec_k2_pre2

            for lbl, st in (
                (f"{mid}_k1_pre1", st_k1),
                (f"{mid}_k2_pre1", st_k2),
                (f"{mid}_k2_pre2", st_k2_pre2),
            ):
                print(
                    f"  {lbl:36s} | k̄={st['mean_k']:.3f} | {st['decode_ms_per_tok_mean']:6.3f} ms "
                    f"({st['decode_tok_s']:5.1f} t/s) | KV={st['kv_cache_mb']:.2f}MB | "
                    f"NLL={st['nll']:.5f} (ppl {st['ppl']:5.2f})",
                    flush=True,
                )

            for lam in (0.03, 0.02):
                ltag = f"lam{int(round(lam * 1000)):02d}"
                st_e2, vec_e2, ks_e2 = bench_joint_incremental(
                    "d2",
                    mod,
                    joint_seqs,
                    prompt_len=plen,
                    eval_len=args.eval_len,
                    device=args.device,
                    dtype=dtype,
                    prefill_k=1,
                    e2_head=e2_head,
                    lam=lam,
                    n_warmup=warmup,
                )
                ks_rand = _shuffle_k_schedule(ks_e2, seed=2026 + plen + int(lam * 1000))
                st_rnd, vec_rnd, _ = bench_joint_incremental(
                    "d2",
                    mod,
                    joint_seqs,
                    prompt_len=plen,
                    eval_len=args.eval_len,
                    device=args.device,
                    dtype=dtype,
                    prefill_k=1,
                    forced_k_seq=ks_rand,
                    n_warmup=warmup,
                )
                # Referência linear entre k1_pre1 e k2_pre1 na mesma fração (mean_k - 1)
                frac_k = min(max(st_e2["mean_k"] - 1.0, 0.0), 1.0)
                vec_lin = (1.0 - frac_k) * vec_k1 + frac_k * vec_k2
                gain_denom = float(vec_k1.mean() - vec_k2.mean())
                st_e2["gain_k1_to_k2_preserved_pct"] = (
                    round(100.0 * float(vec_k1.mean() - vec_e2.mean()) / gain_denom, 1)
                    if gain_denom > 1e-4
                    else None
                )
                st_e2["speedup_vs_k2_pre1"] = round(
                    st_k2["decode_ms_per_tok_mean"] / st_e2["decode_ms_per_tok_mean"], 3
                )
                ctx_stats[f"{mid}_E2_{ltag}_pre1"] = st_e2
                ctx_vecs[f"{mid}_E2_{ltag}_pre1"] = vec_e2
                ctx_stats[f"{mid}_RAND_{ltag}_pre1"] = st_rnd
                ctx_vecs[f"{mid}_RAND_{ltag}_pre1"] = vec_rnd
                ctx_paired[f"{mid}_{ltag}_E2_minus_RAND"] = _paired_bootstrap_ci(vec_e2, vec_rnd)
                ctx_paired[f"{mid}_{ltag}_E2_minus_LIN"] = _paired_bootstrap_ci(vec_e2, vec_lin)
                pres_s = (
                    f"{st_e2['gain_k1_to_k2_preserved_pct']:5.1f}%"
                    if st_e2["gain_k1_to_k2_preserved_pct"] is not None
                    else "  n/a "
                )
                print(
                    f"  {mid + '_E2_' + ltag + '_pre1':36s} | k̄={st_e2['mean_k']:.3f} | "
                    f"{st_e2['decode_ms_per_tok_mean']:6.3f} ms ({st_e2['decode_tok_s']:5.1f} t/s, "
                    f"{st_e2['speedup_vs_k2_pre1']:.2f}x) | NLL={st_e2['nll']:.5f} "
                    f"(preserv={pres_s} | "
                    f"Δrand={ctx_paired[f'{mid}_{ltag}_E2_minus_RAND'][0]:+.5f})",
                    flush=True,
                )

        joint_results[ctx_key] = {
            "prompt_len": plen,
            "eval_len": args.eval_len,
            "measured_windows": args.joint_windows - warmup,
            "stats": ctx_stats,
            "paired_bootstrap_ci95": ctx_paired,
        }

    out_data = {
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "fresh_fp32": {
            "n_windows": args.fresh_windows,
            "n_tokens": args.fresh_windows * LAB_SEQ_LEN,
            "models": fresh_summary,
            "paired_bootstrap_ci95": fresh_paired,
        },
        "joint_incremental": joint_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSalvo em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
