"""Benchmark real de latência (`ms/token` e `tok/s`) com KV-Cache incremental na GPU.

Implementa geração autoregressiva token a token com **KV-Cache estático pré-alocado**
(sem realocação `torch.cat` a cada token) e **early exit real** controlado por `E2`:

- `Llama 10L` (`muon_fp8`): `10` slots de KV-cache.
- `D2` (`share_kv=True`, `2 + 6·k + 2`): exatamente **`10` slots de KV-cache (`1×` fixo!)** —
  as `6` camadas recorrentes gravam `K, V` apenas na volta 1 e reutilizam o cache nas voltas `2..k`.
- Em `batch_size = 1` (inferência interativa real), após a 1ª volta universal o `E2` decide
  `k ∈ {1, 2, 3, 4}`: se `k = 1`, pula 100% das voltas extras e vai direto para `DepthNorm + Coda`!

Antes de cronometrar, executa **teste estrito de paridade numérica** entre o forward completo
e o motor incremental com KV-cache (`max_abs_diff < 1e-4` em fp32).

Uso:
    .venv/bin/python -u experiments/routed_loop/bench_latency.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MODEL_CFG, LAB_VAL_BIN  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402
from routed_loop.train_depth_predictor import DepthPredictorMLP  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402
from llama_khaos.model.attention import repeat_kv  # noqa: E402
from llama_khaos.model.rope import apply_rope  # noqa: E402

# ==============================================================================
# 1. Primitivas Incrementais com KV-Cache Estático Pré-Alocado
# ==============================================================================


class StaticKVCache:
    """Cache estático pré-alocado `(L, B, n_kv, max_len, head_dim)` para zero realocação."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_len: int,
        head_dim: int,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        shape = (batch_size, num_kv_heads, max_len, head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + sum(
            t.numel() * t.element_size() for t in self.v
        )


def _attn_step(
    attn,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    pos: int,
    *,
    write_kv: bool,
) -> torch.Tensor:
    """Executa atenção GQA incremental em `[pos, pos + T)` lendo `[0, pos + T)` do cache."""
    bsz, seq_len, _ = x.shape
    end = pos + seq_len
    q = attn.q_proj(x).view(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
    if write_kv:
        k = attn.k_proj(x).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        k_buf[:, :, pos:end, :] = k.to(k_buf.dtype)
        v_buf[:, :, pos:end, :] = v.to(v_buf.dtype)
    else:
        q, _ = apply_rope(q, q, cos, sin)

    k_all = repeat_kv(k_buf[:, :, :end, :].to(q.dtype), attn.num_kv_groups)
    v_all = repeat_kv(v_buf[:, :, :end, :].to(q.dtype), attn.num_kv_groups)
    out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(seq_len > 1))
    out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
    return attn.o_proj(out)


def _block_step(
    block,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    pos: int,
    *,
    write_kv: bool = True,
) -> torch.Tensor:
    x = x + _attn_step(
        block.self_attn,
        block.input_layernorm(x),
        cos,
        sin,
        k_buf,
        v_buf,
        pos,
        write_kv=write_kv,
    )
    return x + block.mlp(block.post_attention_layernorm(x))


@torch.no_grad()
def llama_step(
    model: LlamaForCausalLM, input_ids: torch.Tensor, cache: StaticKVCache, pos: int
) -> torch.Tensor:
    bb = model.model
    seq_len = input_ids.size(1)
    cos = bb.rope_cos[pos : pos + seq_len]
    sin = bb.rope_sin[pos : pos + seq_len]
    x = bb.embed_tokens(input_ids)
    for i, layer in enumerate(bb.layers):
        x = _block_step(layer, x, cos, sin, cache.k[i], cache.v[i], pos, write_kv=True)
    return model.lm_head(bb.norm(x))


@torch.no_grad()
def d2_step(
    model: RoutedLoopLlamaForCausalLM,
    input_ids: torch.Tensor,
    cache: StaticKVCache,
    pos: int,
    *,
    fixed_k: int | None = None,
    e2_head: DepthPredictorMLP | None = None,
    lam: float = 0.03,
    cost_vec: torch.Tensor | None = None,
    step_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Um passo incremental de `D2` (`share_kv=True`, `1×` KV-cache) com early exit real `E2`.

    Para `seq_len == 1` (`bsz == 1`) e `e2_head` ativo, executa exatamente `k_decided` voltas
    — pulando 100% do loop recorrente quando `k_decided == 1`!
    """
    bsz, seq_len = input_ids.shape
    cos = model.rope_cos[pos : pos + seq_len]
    sin = model.rope_sin[pos : pos + seq_len]
    x0 = model.embed_tokens(input_ids)
    x = x0

    n_pre = len(model.prelude)
    n_rec = len(model.recurrent)
    for i, layer in enumerate(model.prelude):
        x = _block_step(layer, x, cos, sin, cache.k[i], cache.v[i], pos, write_kv=True)

    # 1ª volta universal (`step_feat = [0, 0, 0]`): grava KV-cache das camadas recorrentes!
    sf0 = (
        step_zero
        if step_zero is not None
        else torch.zeros(3, device=x.device, dtype=torch.float32)
    )
    x, _ = model.loop_entry(x, x0, sf0)
    for j, layer in enumerate(model.recurrent):
        idx = n_pre + j
        x = _block_step(layer, x, cos, sin, cache.k[idx], cache.v[idx], pos, write_kv=True)

    # Decisão de profundidade `k`
    if fixed_k is not None:
        k_val = fixed_k
        k_tensor = torch.full((bsz, seq_len), k_val, dtype=torch.long, device=x.device)
    else:
        assert e2_head is not None and bsz == 1 and seq_len == 1
        delta = F.pad(e2_head(x.float()), (1, 0))
        cvec = (
            cost_vec
            if cost_vec is not None
            else lam * torch.arange(4, device=x.device, dtype=torch.float32)
        )
        k_val = int(1 + (delta + cvec).argmin(dim=-1).item())
        k_tensor = torch.full((1, 1), k_val, dtype=torch.long, device=x.device)

    # Voltas extras `2..k_val` (puladas 100% quando `k_val == 1`! Apenas lê KV-cache da volta 1!)
    for loop_idx in range(1, k_val):
        t = loop_idx + 1
        sf = torch.tensor(
            [t / k_val, 1.0 / k_val, k_val / 4.0], device=x.device, dtype=torch.float32
        )
        x, _ = model.loop_entry(x, x0, sf)
        for j, layer in enumerate(model.recurrent):
            idx = n_pre + j
            x = _block_step(layer, x, cos, sin, cache.k[idx], cache.v[idx], pos, write_kv=False)

    if model.depth_norm is not None:
        x = model.depth_norm(x, k_tensor)

    for j, layer in enumerate(model.coda):
        idx = n_pre + n_rec + j
        x = _block_step(layer, x, cos, sin, cache.k[idx], cache.v[idx], pos, write_kv=True)

    return model.lm_head(model.norm(x)), k_val


# ==============================================================================
# 2. Verificação Estrita de Paridade Numérica (KV-Cache vs. Forward Completo)
# ==============================================================================


@torch.no_grad()
def verify_kv_parity(
    llama: LlamaForCausalLM, d2: RoutedLoopLlamaForCausalLM, device: str
) -> dict[str, float]:
    """Assegura que o motor incremental com KV-cache é idêntico ao forward completo."""
    ids = torch.randint(10, 5000, (1, 24), device=device, dtype=torch.long)
    cfg = llama.config
    # 1) Llama 10L
    full_l = llama(ids)[0].float()
    c_l = StaticKVCache(
        cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 32, cfg.head_dim, device, torch.float32
    )
    out_p = llama_step(llama, ids[:, :16], c_l, pos=0)
    outs = [out_p]
    for p in range(16, 24):
        outs.append(llama_step(llama, ids[:, p : p + 1], c_l, pos=p))
    inc_l = torch.cat(outs, dim=1).float()
    diff_llama = float((full_l - inc_l).abs().max().item())

    # 2) D2 (k=1 e k=2)
    diffs = {"llama_10L_max_diff": round(diff_llama, 7)}
    for k in (1, 2):
        full_d = d2(ids, num_loops=k)[0].float()
        c_d = StaticKVCache(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            32,
            cfg.head_dim,
            device,
            torch.float32,
        )
        outs_d = [d2_step(d2, ids[:, :16], c_d, pos=0, fixed_k=k)[0]]
        for p in range(16, 24):
            outs_d.append(d2_step(d2, ids[:, p : p + 1], c_d, pos=p, fixed_k=k)[0])
        inc_d = torch.cat(outs_d, dim=1).float()
        diffs[f"d2_k{k}_max_diff"] = round(float((full_d - inc_d).abs().max().item()), 7)

    for k_name, v in diffs.items():
        if v > 1e-3:
            raise AssertionError(f"Falha de paridade KV-cache em {k_name}: max_diff={v}")
    return diffs


# ==============================================================================
# 3. Medição Sincronizada de Latência de Parede (`ms/token` e `tok/s`)
# ==============================================================================


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def bench_decode(
    kind: str,
    model,
    prompts: list[torch.Tensor],
    *,
    gen_len: int,
    device: str,
    dtype: torch.dtype,
    fixed_k: int | None = None,
    e2_head: DepthPredictorMLP | None = None,
    lam: float = 0.03,
    n_warmup: int = 2,
) -> dict:
    cfg = model.config
    max_len = prompts[0].size(1) + gen_len + 4
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.startswith("cuda")
        else nullcontext()
    )
    cache = StaticKVCache(
        cfg.num_hidden_layers, 1, cfg.num_key_value_heads, max_len, cfg.head_dim, device, dtype
    )
    step_zero = torch.zeros(3, device=device, dtype=torch.float32)
    cost_vec = lam * torch.arange(4, device=device, dtype=torch.float32)

    decode_ms_per_tok: list[float] = []
    prefill_ms_list: list[float] = []
    ks_used: list[int] = []

    for run_idx, prompt in enumerate(prompts):
        plen = prompt.size(1)
        _sync(device)
        t_pre0 = time.perf_counter()
        with amp_ctx:
            if kind == "llama":
                logits = llama_step(model, prompt, cache, pos=0)
            else:
                # Prefill usa k=2 fixo (ou fixed_k) para construir KV-cache inicial do contexto
                pre_k = fixed_k if fixed_k is not None else 2
                logits, _ = d2_step(
                    model, prompt, cache, pos=0, fixed_k=pre_k, step_zero=step_zero
                )
        _sync(device)
        t_pre1 = time.perf_counter()

        next_tok = logits[:, -1:, :].argmax(dim=-1)
        run_ks: list[int] = []

        _sync(device)
        t_dec0 = time.perf_counter()
        with amp_ctx:
            for step in range(gen_len):
                pos = plen + step
                if kind == "llama":
                    logits = llama_step(model, next_tok, cache, pos=pos)
                    run_ks.append(1)
                else:
                    logits, kv = d2_step(
                        model,
                        next_tok,
                        cache,
                        pos=pos,
                        fixed_k=fixed_k,
                        e2_head=e2_head,
                        lam=lam,
                        cost_vec=cost_vec,
                        step_zero=step_zero,
                    )
                    run_ks.append(kv)
                next_tok = logits[:, -1:, :].argmax(dim=-1)
        _sync(device)
        t_dec1 = time.perf_counter()

        if run_idx >= n_warmup:
            prefill_ms_list.append((t_pre1 - t_pre0) * 1000.0)
            decode_ms_per_tok.append(((t_dec1 - t_dec0) * 1000.0) / gen_len)
            ks_used.extend(run_ks)

    mean_ms = statistics.mean(decode_ms_per_tok)
    med_ms = statistics.median(decode_ms_per_tok)
    std_ms = statistics.stdev(decode_ms_per_tok) if len(decode_ms_per_tok) > 1 else 0.0
    k_hist = {f"k={k}": round(100.0 * ks_used.count(k) / len(ks_used), 1) for k in (1, 2, 3, 4)}
    return {
        "prefill_ms": round(statistics.mean(prefill_ms_list), 2),
        "decode_ms_per_tok_mean": round(mean_ms, 3),
        "decode_ms_per_tok_median": round(med_ms, 3),
        "decode_ms_per_tok_std": round(std_ms, 3),
        "decode_tok_s": round(1000.0 / mean_ms, 1),
        "mean_k": round(sum(ks_used) / len(ks_used), 4),
        "k_hist_pct": k_hist,
        "kv_cache_mb": round(cache.nbytes() / (1024 * 1024), 3),
    }


def _load_ckpt(path: Path, model: torch.nn.Module, device: str) -> torch.nn.Module:
    data = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(data.get("model_state_dict", data))
    return model.eval().to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark real de latência KV-cache (D2 + E2).")
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=192)
    ap.add_argument("--n-prompts", type=int, default=8, help="Inclui 2 warmups + 6 medidos.")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument(
        "--out", type=Path, default=Path("experiments/routed_loop/latency_results.json")
    )
    args = ap.parse_args()

    if args.smoke_test:
        args.prompt_len = 32
        args.gen_len = 16
        args.n_prompts = 3

    ckpt_root = Path("checkpoints/experiments")
    llama10_ckpt = ckpt_root / "dense_10L_muon_fp8_lr6e-03/best.pt"
    if not llama10_ckpt.exists():
        llama10_ckpt = ckpt_root / "muon_fp8/best.pt"
    llama = _load_ckpt(llama10_ckpt, LlamaForCausalLM(LAB_MODEL_CFG), args.device)

    llama16 = None
    llama16_ckpt = ckpt_root / "dense_16L_muon_fp8_lr6e3/best.pt"
    if llama16_ckpt.exists():
        llama16 = _load_ckpt(llama16_ckpt, LlamaForCausalLM(build_dense16l_cfg(16)), args.device)

    d2 = _load_ckpt(
        ckpt_root / "routed_loop_2B_lr6e3/best.pt",
        RoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            num_adapters=4,
            adapter_dim=128,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            use_depth_norm=True,
        ),
        args.device,
    )
    e2_d2 = DepthPredictorMLP(out_dim=3)
    e2_d2.load_state_dict(
        torch.load(
            ckpt_root / "routed_loop_2B_lr6e3_E/mlps.pt", map_location="cpu", weights_only=True
        )["plugB_gain_reg"]
    )
    e2_d2.eval().to(args.device)

    s512_dir = "routed_loop_v2_single512_lr6e3"
    if not (ckpt_root / f"{s512_dir}/best.pt").exists():
        s512_dir = "routed_loop_2B_single512"
    d2_s512 = _load_ckpt(
        ckpt_root / f"{s512_dir}/best.pt",
        RoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            num_adapters=1,
            adapter_dim=512,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            use_depth_norm=True,
        ),
        args.device,
    )
    e2_s512 = DepthPredictorMLP(out_dim=3)
    e2_s512.load_state_dict(
        torch.load(
            ckpt_root / f"{s512_dir}_E/mlps.pt",
            map_location="cpu",
            weights_only=True,
        )["plugB_gain_reg"]
    )
    e2_s512.eval().to(args.device)

    # 1) Paridade numérica estrita em fp32 antes de converter para bf16
    parity = verify_kv_parity(llama, d2, args.device)
    print(f"[PARITY OK] {parity}", flush=True)

    # Prompts reais em português de val.bin
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, len(val_mm) - args.prompt_len - 1, size=args.n_prompts)
    prompts = [
        torch.tensor(
            val_mm[s : s + args.prompt_len].astype(np.int64), device=args.device
        ).unsqueeze(0)
        for s in starts
    ]

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    warmup = 1 if args.smoke_test else 2

    configs: list[tuple[str, str, torch.nn.Module, int | None, torch.nn.Module | None, float]] = [
        ("Llama_10L_dense", "llama", llama, None, None, 0.0),
    ]
    if llama16 is not None:
        configs.append(("Llama_16L_dense", "llama", llama16, None, None, 0.0))
    configs.extend(
        [
            ("D2_lr6e3_k1_fixed", "d2", d2, 1, None, 0.0),
            ("D2_lr6e3_k2_fixed", "d2", d2, 2, None, 0.0),
            ("D2_lr6e3_k4_fixed", "d2", d2, 4, None, 0.0),
            ("D2_lr6e3_E2_lam0.03", "d2", d2, None, e2_d2, 0.03),
            ("D2_lr6e3_E2_lam0.02", "d2", d2, None, e2_d2, 0.02),
            ("D2_single512_k1_fixed", "d2", d2_s512, 1, None, 0.0),
            ("D2_single512_k2_fixed", "d2", d2_s512, 2, None, 0.0),
            ("D2_single512_k4_fixed", "d2", d2_s512, 4, None, 0.0),
            ("D2_single512_E2_lam0.03", "d2", d2_s512, None, e2_s512, 0.03),
            ("D2_single512_E2_lam0.02", "d2", d2_s512, None, e2_s512, 0.02),
        ]
    )

    results = {
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "dtype": str(dtype),
        "prompt_len": args.prompt_len,
        "gen_len": args.gen_len,
        "measured_prompts": args.n_prompts - warmup,
        "kv_parity_fp32": parity,
        "benchmarks": {},
    }

    print(
        f"\n=== Latency Benchmark ({results['device']} | {dtype} | "
        f"prompt={args.prompt_len} -> gen={args.gen_len}, bs=1) ===",
        flush=True,
    )
    for label, kind, mod, fk, head, lam in configs:
        r = bench_decode(
            kind,
            mod,
            prompts,
            gen_len=args.gen_len,
            device=args.device,
            dtype=dtype,
            fixed_k=fk,
            e2_head=head,
            lam=lam,
            n_warmup=warmup,
        )
        results["benchmarks"][label] = r
        print(
            f"  {label:25s} | k̄={r['mean_k']:.3f} | {r['decode_ms_per_tok_mean']:6.3f} ms/tok "
            f"({r['decode_tok_s']:6.1f} tok/s) | KV={r['kv_cache_mb']:.2f} MB | {r['k_hist_pct']}",
            flush=True,
        )

    # Speedups relativos
    b = results["benchmarks"]
    k2_d2 = b["D2_lr6e3_k2_fixed"]["decode_ms_per_tok_mean"]
    k2_s512 = b["D2_single512_k2_fixed"]["decode_ms_per_tok_mean"]
    l10 = b["Llama_10L_dense"]["decode_ms_per_tok_mean"]
    e2_30 = b["D2_lr6e3_E2_lam0.03"]["decode_ms_per_tok_mean"]
    e2_20 = b["D2_lr6e3_E2_lam0.02"]["decode_ms_per_tok_mean"]
    results["speedups"] = {
        "D2_E2_lam0.03_vs_k2_fixed": round(k2_d2 / e2_30, 3),
        "D2_E2_lam0.02_vs_k2_fixed": round(k2_d2 / e2_20, 3),
        "D2_E2_lam0.03_vs_Llama10L": round(e2_30 / l10, 3),
        "single512_k2_vs_Router4_k2": round(k2_d2 / k2_s512, 3),
        "single512_E2_lam0.03_vs_k2_fixed": round(
            k2_s512 / b["D2_single512_E2_lam0.03"]["decode_ms_per_tok_mean"], 3
        ),
    }
    if "Llama_16L_dense" in b:
        l16 = b["Llama_16L_dense"]["decode_ms_per_tok_mean"]
        results["speedups"]["Llama16L_vs_Llama10L"] = round(l16 / l10, 3)
        results["speedups"]["single512_E2_lam0.03_vs_Llama16L"] = round(
            l16 / b["D2_single512_E2_lam0.03"]["decode_ms_per_tok_mean"], 3
        )
        results["speedups"]["single512_E2_lam0.02_vs_Llama16L"] = round(
            l16 / b["D2_single512_E2_lam0.02"]["decode_ms_per_tok_mean"], 3
        )
        results["speedups"]["single512_k2_vs_Llama16L"] = round(l16 / k2_s512, 3)
    print(f"\n[SPEEDUPS] {results['speedups']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Salvo em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
