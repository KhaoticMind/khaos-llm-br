"""Etapa A: Benchmark Real de Inferência Token a Token + `COUNT + E2` (`k_per_token`).

Mede prefill + decode autoregressivo real (`bs=1`, `bf16`, KV-Cache estático) na RTX 5060 Ti,
incluindo lookup CPU C++ (`count_lookup_last`), transferência H2D, `embedding_bag`, gate `Engram`,
KV-cache, RAM total da tabela (~162,4 MiB) e latência média / p50 / p95 por token.

Passos executados:
1. Verifica exatidão bit a bit de `CountTable.lookup_last` contra `lookup_batch`.
2. Verifica paridade numérica estrita (`FP32`, `max_abs_diff < 1e-4`) entre forward completo e
   motor incremental com KV-cache para `CountLlamaForCausalLM` e `CountRoutedLoopLlamaForCausalLM`
   (`k=1`, `k=2` e `k_per_token` misto).
3. Treina cabeça `E2` (`DepthPredictorMLP`, `plugB_gain_reg`, `~50k` params, `400` lotes com folds
   disjuntos) sobre `count_D2_elastic_post_prelude_lr6e3` congelado (salva em cache se já existir).
4. Executa benchmark conjunto Qualidade (`NLL`) + Latência (`ms/tok`, `p50`, `p95`, breakdown
   lookup/H2D/GPU) em `ctx = 256` e `ctx = 768` (`eval_len = 192`, `32` janelas limpas)
   comparando `dense_10L`, `dense_16L`, `D2_k2fixed`, `D2_elastic (+E2)`, `count_10L_post_prelude`,
   `count_D2_k2fixed` e `count_D2_elastic (+E2 / +RAND)`.

Uso:
    .venv/bin/python -u experiments/count_memory/bench_inference_latency.py --device cuda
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

from common import LAB_MODEL_CFG, LAB_SEED, LAB_SEQ_LEN, LAB_TRAIN_BIN, LAB_VAL_BIN  # noqa: E402
from count_memory.model import CountLlamaForCausalLM, CountRoutedLoopLlamaForCausalLM  # noqa: E402
from count_memory.run_count_suite import (  # noqa: E402
    BACKOFF_ALPHA,
    TOP_J,
    KFoldCountPrefetcher,
    _pack_to_device,
)
from count_memory.table import CountTable  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.bench_latency import (  # noqa: E402
    StaticKVCache,
    _block_step,
    _sync,
    d2_step,
    llama_step,
)
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402
from routed_loop.train_depth_predictor import DepthPredictorMLP  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT / "checkpoints/experiments"
TABLES_DIR = ROOT / ".cache/count_memory/tables"
OUT_JSON = ROOT / "experiments/count_memory/inference_latency_results.json"


def _load_ckpt(path: Path, model: torch.nn.Module, device: str) -> torch.nn.Module:
    data = torch.load(path, map_location="cpu", weights_only=True)
    sd = data.get("model_state_dict", data)
    cleaned = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(cleaned)
    return model.eval().to(device)


def _paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> list[float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(diff.mean()), 6), round(float(lo), 6), round(float(hi), 6)]


def _shuffle_k_schedule(ks_per_win: list[list[int]], seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    out: list[list[int]] = []
    for row in ks_per_win:
        arr = np.asarray(row, dtype=np.int64).copy()
        rng.shuffle(arr)
        out.append(arr.tolist())
    return out


# ==============================================================================
# 1. Primitivas Incrementais com KV-Cache Estático para Modelos `COUNT`
# ==============================================================================


@torch.no_grad()
def count_llama_step(
    model: CountLlamaForCausalLM,
    input_ids: torch.Tensor,
    cache: StaticKVCache,
    pos: int,
    count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    bb = model.backbone.model
    seq_len = input_ids.size(1)
    cos = bb.rope_cos[pos : pos + seq_len]
    sin = bb.rope_sin[pos : pos + seq_len]
    lm_w = model.backbone.lm_head.weight

    h = bb.embed_tokens(input_ids)
    if model.injection == "layer0":
        h = model.count_fusion(h, lm_w, count_pack)

    for i, layer in enumerate(bb.layers):
        h = _block_step(layer, h, cos, sin, cache.k[i], cache.v[i], pos, write_kv=True)
        if model.injection == "post_prelude" and i == model.prelude_layers - 1:
            h = model.count_fusion(h, lm_w, count_pack)

    return model.backbone.lm_head(bb.norm(h))


@torch.no_grad()
def count_d2_step(
    model: CountRoutedLoopLlamaForCausalLM,
    input_ids: torch.Tensor,
    cache: StaticKVCache,
    pos: int,
    count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    *,
    fixed_k: int | None = None,
    e2_head: DepthPredictorMLP | None = None,
    lam: float = 0.02,
    cost_vec: torch.Tensor | None = None,
    step_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Passo incremental com KV-cache `1×` (`share_kv=True`) + fusão `COUNT` + early exit `E2`."""
    m = model.routed
    bsz, seq_len = input_ids.shape
    cos = m.rope_cos[pos : pos + seq_len]
    sin = m.rope_sin[pos : pos + seq_len]
    lm_w = m.lm_head.weight

    x0 = m.embed_tokens(input_ids)
    if model.injection == "layer0":
        x0 = model.count_fusion(x0, lm_w, count_pack)
    x = x0

    n_pre = len(m.prelude)
    n_rec = len(m.recurrent)
    for i, layer in enumerate(m.prelude):
        x = _block_step(layer, x, cos, sin, cache.k[i], cache.v[i], pos, write_kv=True)
    if model.injection == "post_prelude":
        x = model.count_fusion(x, lm_w, count_pack)

    # 1ª volta universal (`step_feat = [0, 0, 0]`): grava KV-cache das camadas recorrentes!
    sf0 = (
        step_zero
        if step_zero is not None
        else torch.zeros(3, device=x.device, dtype=torch.float32)
    )
    x, _ = m.loop_entry(x, x0, sf0)
    for j, layer in enumerate(m.recurrent):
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

    for loop_idx in range(1, k_val):
        t = loop_idx + 1
        sf = torch.tensor(
            [t / k_val, 1.0 / k_val, k_val / 4.0], device=x.device, dtype=torch.float32
        )
        x, _ = m.loop_entry(x, x0, sf)
        for j, layer in enumerate(m.recurrent):
            idx = n_pre + j
            x = _block_step(layer, x, cos, sin, cache.k[idx], cache.v[idx], pos, write_kv=False)

    if m.depth_norm is not None:
        x = m.depth_norm(x, k_tensor)

    for j, layer in enumerate(m.coda):
        idx = n_pre + n_rec + j
        x = _block_step(layer, x, cos, sin, cache.k[idx], cache.v[idx], pos, write_kv=True)

    return m.lm_head(m.norm(x)), k_val


# ==============================================================================
# 2. Verificação Estrita de Paridade (lookup_last + KV-Cache vs. Forward Lote)
# ==============================================================================


def verify_lookup_last_exact(table: CountTable, seq_u16: np.ndarray) -> None:
    """Confirma igualdade bit a bit de `lookup_last` contra `lookup_batch`."""
    batch_out = table.lookup_batch(seq_u16[None, :], top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
    for pos in range(len(seq_u16)):
        ctx = seq_u16[max(0, pos - table.max_order + 1) : pos + 1]
        step_out = table.lookup_last(ctx, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA)
        for bi, si in zip(batch_out, step_out, strict=True):
            if not np.array_equal(bi[0, pos : pos + 1], si[0]):
                raise AssertionError(f"Divergência lookup_last vs lookup_batch na pos={pos}")


@torch.no_grad()
def verify_count_kv_parity(
    c_llama: CountLlamaForCausalLM,
    c_d2: CountRoutedLoopLlamaForCausalLM,
    table: CountTable,
    seq_u16: np.ndarray,
    device: str,
) -> dict[str, float]:
    """Confirma paridade numérica (`FP32`, `< 1e-4`) entre forward em lote e motor incremental."""
    m_l = c_llama.float().eval().to(device)
    m_d = c_d2.float().eval().to(device)
    ids_u16 = seq_u16[None, :24]
    ids = torch.from_numpy(ids_u16.astype(np.int64)).to(device)
    full_pack = _pack_to_device(
        table.lookup_batch(ids_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
        device,
        mode="on",
    )

    # 1) CountLlamaForCausalLM
    full_l = m_l(ids, count_pack=full_pack)[0].float()
    cfg = m_l.config
    c_l = StaticKVCache(
        cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 32, cfg.head_dim, device, torch.float32
    )
    pre_pack = _pack_to_device(
        table.lookup_batch(ids_u16[:, :16], top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
        device,
        mode="on",
    )
    outs = [count_llama_step(m_l, ids[:, :16], c_l, pos=0, count_pack=pre_pack)]
    for p in range(16, 24):
        ctx = seq_u16[max(0, p - table.max_order + 1) : p + 1]
        sp = _pack_to_device(
            table.lookup_last(ctx, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
            device,
            mode="on",
        )
        outs.append(count_llama_step(m_l, ids[:, p : p + 1], c_l, pos=p, count_pack=sp))
    diff_llama = float((full_l - torch.cat(outs, dim=1).float()).abs().max().item())

    # 2) CountRoutedLoopLlamaForCausalLM (k=1, k=2 e k_per_token misto!)
    diffs = {"count_10L_max_diff": round(diff_llama, 7)}
    for k in (1, 2):
        full_d = m_d(ids, num_loops=k, count_pack=full_pack)[0].float()
        c_d = StaticKVCache(
            cfg.num_hidden_layers,
            1,
            cfg.num_key_value_heads,
            32,
            cfg.head_dim,
            device,
            torch.float32,
        )
        outs_d = [
            count_d2_step(m_d, ids[:, :16], c_d, pos=0, count_pack=pre_pack, fixed_k=k)[0]
        ]
        for p in range(16, 24):
            ctx = seq_u16[max(0, p - table.max_order + 1) : p + 1]
            sp = _pack_to_device(
                table.lookup_last(ctx, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                device,
                mode="on",
            )
            outs_d.append(
                count_d2_step(m_d, ids[:, p : p + 1], c_d, pos=p, count_pack=sp, fixed_k=k)[0]
            )
        diffs[f"count_D2_k{k}_max_diff"] = round(
            float((full_d - torch.cat(outs_d, dim=1).float()).abs().max().item()), 7
        )

    # 3) Paridade de k_per_token misto (`prefill=1`, depois alternando k=1/2/3 no decode!)
    k_sched = [1] * 16 + [1, 2, 1, 2, 3, 1, 2, 1]
    k_tok_t = torch.tensor([k_sched], dtype=torch.long, device=device)
    full_m = m_d(ids, k_per_token=k_tok_t, count_pack=full_pack)[0].float()
    c_m = StaticKVCache(
        cfg.num_hidden_layers, 1, cfg.num_key_value_heads, 32, cfg.head_dim, device, torch.float32
    )
    outs_m = [count_d2_step(m_d, ids[:, :16], c_m, pos=0, count_pack=pre_pack, fixed_k=1)[0]]
    for p in range(16, 24):
        ctx = seq_u16[max(0, p - table.max_order + 1) : p + 1]
        sp = _pack_to_device(
            table.lookup_last(ctx, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
            device,
            mode="on",
        )
        outs_m.append(
            count_d2_step(
                m_d, ids[:, p : p + 1], c_m, pos=p, count_pack=sp, fixed_k=k_sched[p]
            )[0]
        )
    diffs["count_D2_mixed_k_max_diff"] = round(
        float((full_m - torch.cat(outs_m, dim=1).float()).abs().max().item()), 7
    )

    if max(diffs.values()) > 1e-4:
        raise AssertionError(f"Paridade KV-cache falhou: {diffs}")
    return diffs


# ==============================================================================
# 3. Treino Rápido da Cabeça `E2` (`plugB_gain_reg`) sobre `count_D2_elastic`
# ==============================================================================


@torch.no_grad()
def _extract_count_oracle_batch(
    model: CountRoutedLoopLlamaForCausalLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ks: tuple[int, ...] = (1, 2, 3, 4),
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrai `(h_plugB, losses[B, T, K])` para `count_D2_elastic` congelado."""
    m = model.routed
    bsz, seq_len = input_ids.shape
    cos = m.rope_cos[:seq_len]
    sin = m.rope_sin[:seq_len]
    lm_w = m.lm_head.weight
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else nullcontext()
    )
    with amp_ctx:
        x0 = m.embed_tokens(input_ids)
        if model.injection == "layer0":
            x0 = model.count_fusion(x0, lm_w, count_pack)
        h_pre = x0
        for layer in m.prelude:
            h_pre = layer(h_pre, cos, sin)
        if model.injection == "post_prelude":
            h_pre = model.count_fusion(h_pre, lm_w, count_pack)

        x1, _ = m.loop_entry(h_pre, x0, torch.zeros(3, device=h_pre.device))
        kv_univ: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(m.recurrent)
        for b_idx, layer in enumerate(m.recurrent):
            x1, kv_out = layer(x1, cos, sin, cached_kv=None)
            if m.share_kv:
                kv_univ[b_idx] = kv_out
        h_plug_b = x1.float().detach()

        loss_list: list[torch.Tensor] = []
        for k in ks:
            x = x1
            k_tensor = torch.full((bsz, seq_len), k, dtype=torch.long, device=x.device)
            for loop_idx in range(1, k):
                t = loop_idx + 1
                kf = k_tensor.float()
                step_feat = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)
                x, _ = m.loop_entry(x, x0, step_feat)
                for b_idx, layer in enumerate(m.recurrent):
                    cached = kv_univ[b_idx] if m.share_kv else None
                    x, _ = layer(x, cos, sin, cached_kv=cached)
            if m.depth_norm is not None:
                x = m.depth_norm(x, k_tensor)
            for layer in m.coda:
                x = layer(x, cos, sin)
            logits = m.lm_head(m.norm(x)).float()
            tok_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
            ).view(bsz, seq_len)
            loss_list.append(tok_loss)

    return h_plug_b, torch.stack(loss_list, dim=-1)


def get_or_train_count_e2(
    model: CountRoutedLoopLlamaForCausalLM,
    device: str,
    *,
    train_batches: int = 400,
    batch_size: int = 8,
    save_cache: bool = True,
) -> DepthPredictorMLP:
    """Treina (ou carrega do cache) o preditor `E2` (`plugB_gain_reg`) para `count_D2_elastic`."""
    save_path = CKPT_ROOT / "count_D2_elastic_post_prelude_lr6e3_E/e2_head.pt"
    head = DepthPredictorMLP(hidden_size=LAB_MODEL_CFG.hidden_size, mlp_dim=128, out_dim=3)
    if save_cache and save_path.exists():
        head.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=True))
        print(f"  [cache] E2 COUNT carregado de {save_path}", flush=True)
        return head.eval().to(device)

    print(
        f"=== Treinando E2 (plugB_gain_reg, {train_batches} lotes, 4-fold) em count_D2_elastic ===",
        flush=True,
    )
    t0 = time.perf_counter()
    torch.manual_seed(LAB_SEED + 77)
    fold_tables = [CountTable.load(TABLES_DIR / f"train_fold{q}_raw_m16.npz") for q in range(4)]
    prefetcher = KFoldCountPrefetcher(
        LAB_TRAIN_BIN,
        fold_tables,
        batch_size=batch_size,
        seq_len=LAB_SEQ_LEN,
        seed=LAB_SEED + 999,
    )
    head = head.to(device).train()
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)

    try:
        for step in range(1, train_batches + 1):
            xb, yb, cpack = prefetcher.next_batch(device)
            h_b, losses = _extract_count_oracle_batch(model, xb, yb, cpack, device=device)
            # Alvo: ΔL_k = clamp(L_k - L_1, -3, 3) para k = 2, 3, 4 (igual a train_depth_predictor)
            target_delta = (losses[..., 1:] - losses[..., :1]).clamp(-3.0, 3.0)
            pred = head(h_b)
            loss = F.smooth_l1_loss(pred, target_delta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0 or step == train_batches:
                print(
                    f"  [E2-COUNT] step {step:3d}/{train_batches} | huber={loss.item():.5f} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    finally:
        prefetcher.close()
        del fold_tables

    if save_cache:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(head.cpu().state_dict(), save_path)
        print(f"  [OK] E2 COUNT salvo em {save_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return head.eval().to(device)


# ==============================================================================
# 4. Benchmark Conjunto Qualidade + Latência Real (com breakdown lookup/H2D/GPU)
# ==============================================================================


@torch.no_grad()
def bench_incremental(
    kind: str,
    model: torch.nn.Module,
    seqs_u16: list[np.ndarray],
    *,
    prompt_len: int,
    eval_len: int,
    device: str,
    dtype: torch.dtype,
    table: CountTable | None = None,
    prefill_k: int = 1,
    fixed_k: int | None = None,
    e2_head: DepthPredictorMLP | None = None,
    lam: float = 0.02,
    forced_k_seq: list[list[int]] | None = None,
    n_warmup: int = 2,
) -> tuple[dict, np.ndarray, list[list[int]]]:
    """Mede prefill + decode token a token (`mean`, `p50`, `p95`, breakdown) e `NLL` juntos."""
    model = model.to(device=device, dtype=dtype).eval()
    if e2_head is not None:
        e2_head = e2_head.to(device=device, dtype=torch.float32).eval()

    cfg = model.config
    max_len = prompt_len + eval_len + 4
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

    # Buffers pré-alocados na CPU (zero alocação no loop de decode!)
    cpu_bufs = None
    if table is not None:
        cpu_bufs = (
            np.empty((1, 1, TOP_J, table.top_m), dtype=np.uint16),
            np.empty((1, 1, TOP_J, table.top_m), dtype=np.float32),
            np.empty((1, 1, TOP_J), dtype=np.float32),
            np.empty((1, 1, TOP_J), dtype=np.uint8),
        )

    is_count = kind in ("count_llama", "count_d2")
    prefill_ms_list: list[float] = []
    per_tok_total_ms: list[float] = []
    per_tok_lookup_ms: list[float] = []
    win_nlls: list[float] = []
    win_top1s: list[float] = []
    ks_per_win: list[list[int]] = []

    # Microbenchmark isolado de H2D (fora do loop de decode para não inserir sync extra!)
    h2d_mean_ms = 0.0
    if is_count and table is not None and cpu_bufs is not None:
        raw_sample = table.lookup_last(
            seqs_u16[0][:4], top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA, buffers=cpu_bufs
        )
        _sync(device)
        th0 = time.perf_counter()
        for _ in range(200):
            _ = (
                torch.from_numpy(raw_sample[0].astype(np.int64)).to(device),
                torch.from_numpy(raw_sample[1]).to(device),
                torch.from_numpy(raw_sample[2]).to(device),
                torch.from_numpy(raw_sample[3]).to(device),
            )
        _sync(device)
        h2d_mean_ms = ((time.perf_counter() - th0) * 1000.0) / 200.0

    for w_idx, seq_u16 in enumerate(seqs_u16):
        seq_t = torch.from_numpy(seq_u16.astype(np.int64)).unsqueeze(0).to(device)
        prompt_t = seq_t[:, :prompt_len]
        prompt_u16 = seq_u16[None, :prompt_len]

        _sync(device)
        t_pre0 = time.perf_counter()
        with amp_ctx:
            if kind == "llama":
                llama_step(model, prompt_t, cache, pos=0)
            elif kind == "d2":
                d2_step(model, prompt_t, cache, pos=0, fixed_k=prefill_k, step_zero=step_zero)
            elif kind == "count_llama":
                assert table is not None
                pre_pack = _pack_to_device(
                    table.lookup_batch(prompt_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                    device,
                    mode="on",
                )
                count_llama_step(model, prompt_t, cache, pos=0, count_pack=pre_pack)
            elif kind == "count_d2":
                assert table is not None
                pre_pack = _pack_to_device(
                    table.lookup_batch(prompt_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                    device,
                    mode="on",
                )
                count_d2_step(
                    model,
                    prompt_t,
                    cache,
                    pos=0,
                    count_pack=pre_pack,
                    fixed_k=prefill_k,
                    step_zero=step_zero,
                )
            else:
                raise ValueError(kind)
        _sync(device)
        t_pre1 = time.perf_counter()

        run_ks: list[int] = []
        fk_list = forced_k_seq[w_idx] if forced_k_seq is not None else None
        step_logits_list: list[torch.Tensor] = []
        win_tok_ms: list[float] = []
        win_lkp_ms: list[float] = []

        with amp_ctx:
            for step in range(eval_len):
                pos = prompt_len + step
                tok_in = seq_t[:, pos : pos + 1]
                _sync(device)
                ts0 = time.perf_counter()

                lkp_ms = 0.0
                spack = None
                if is_count:
                    assert table is not None
                    tl0 = time.perf_counter()
                    ctx = seq_u16[max(0, pos - table.max_order + 1) : pos + 1]
                    raw_p = table.lookup_last(
                        ctx, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA, buffers=cpu_bufs
                    )
                    lkp_ms = (time.perf_counter() - tl0) * 1000.0
                    spack = (
                        torch.from_numpy(raw_p[0].astype(np.int64)).to(device),
                        torch.from_numpy(raw_p[1]).to(device),
                        torch.from_numpy(raw_p[2]).to(device),
                        torch.from_numpy(raw_p[3]).to(device),
                    )

                if kind == "llama":
                    step_logits = llama_step(model, tok_in, cache, pos=pos)
                    kv = 1
                elif kind == "d2":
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
                elif kind == "count_llama":
                    step_logits = count_llama_step(model, tok_in, cache, pos=pos, count_pack=spack)
                    kv = 1
                else:
                    step_fk = fk_list[step] if fk_list is not None else fixed_k
                    step_logits, kv = count_d2_step(
                        model,
                        tok_in,
                        cache,
                        pos=pos,
                        count_pack=spack,
                        fixed_k=step_fk,
                        e2_head=(None if fk_list is not None else e2_head),
                        lam=lam,
                        cost_vec=cost_vec,
                        step_zero=step_zero,
                    )
                _sync(device)
                ts1 = time.perf_counter()

                run_ks.append(kv)
                step_logits_list.append(step_logits[:, 0, :])
                win_tok_ms.append((ts1 - ts0) * 1000.0)
                win_lkp_ms.append(lkp_ms)

        all_step_logits = torch.cat(step_logits_list, dim=0).float()
        targets = seq_t[0, prompt_len + 1 : prompt_len + 1 + eval_len]
        nll = float(F.cross_entropy(all_step_logits, targets).item())
        top1 = float((all_step_logits.argmax(dim=-1) == targets).float().mean().item())

        ks_per_win.append(run_ks)
        if w_idx >= n_warmup:
            prefill_ms_list.append((t_pre1 - t_pre0) * 1000.0)
            per_tok_total_ms.extend(win_tok_ms)
            per_tok_lookup_ms.extend(win_lkp_ms)
            win_nlls.append(nll)
            win_top1s.append(top1)

    measured_ks = [k for row in ks_per_win[n_warmup:] for k in row]
    tot_arr = np.asarray(per_tok_total_ms, dtype=np.float64)
    lkp_arr = np.asarray(per_tok_lookup_ms, dtype=np.float64)
    mean_ms = float(tot_arr.mean())
    p50_ms = float(np.quantile(tot_arr, 0.50))
    p95_ms = float(np.quantile(tot_arr, 0.95))
    mean_nll = statistics.mean(win_nlls)
    k_hist = {
        f"k={k}": round(100.0 * measured_ks.count(k) / len(measured_ks), 2) for k in (1, 2, 3, 4)
    }
    stats = {
        "prefill_ms": round(statistics.mean(prefill_ms_list), 2),
        "decode_ms_mean": round(mean_ms, 3),
        "decode_ms_p50": round(p50_ms, 3),
        "decode_ms_p95": round(p95_ms, 3),
        "decode_tok_s": round(1000.0 / mean_ms, 1),
        "lookup_ms_mean": round(float(lkp_arr.mean()), 4),
        "h2d_ms_mean": round(h2d_mean_ms, 4),
        "gpu_ms_mean": round(max(0.0, mean_ms - float(lkp_arr.mean()) - h2d_mean_ms), 3),
        "nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 3),
        "top1_pct": round(100.0 * statistics.mean(win_top1s), 2),
        "mean_k": round(sum(measured_ks) / len(measured_ks), 4),
        "k_hist_pct": k_hist,
        "kv_cache_mb": round(cache.nbytes() / (1024 * 1024), 3),
        "table_ram_mb": round(table.total_ram_mib, 2) if table is not None else 0.0,
    }
    return stats, np.asarray(win_nlls, dtype=np.float64), ks_per_win


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark real token a token COUNT + D2 + E2.")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--joint-windows", type=int, default=34, help="2 warmups + 32 janelas limpas.")
    ap.add_argument("--eval-len", type=int, default=192)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.joint_windows = 3
        args.eval_len = 24

    t0 = time.perf_counter()
    gv_table = CountTable.load(TABLES_DIR / "train_full600m_raw_m16.npz")
    print(
        f"[TABLE] {gv_table.num_keys:,} keys | payload={gv_table.payload_mib:.1f} MiB | "
        f"total_ram={gv_table.total_ram_mib:.1f} MiB",
        flush=True,
    )

    # Carrega janelas estritamente limpas (`fresh_clean_257`)
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    _orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    clean_idx = np.load(ROOT / ".cache/count_memory/fresh_strict_clean_indices.npy").tolist()
    seq_need = 768 + args.eval_len + 1
    assert seq_need <= LAB_SEQ_LEN + 1
    seqs_u16 = [
        np.asarray(val_mm[fresh_w[i] : fresh_w[i] + seq_need], dtype=np.uint16)
        for i in clean_idx[: args.joint_windows]
    ]

    # 1) Verificação bit a bit de lookup_last + paridade FP32 KV-cache
    verify_lookup_last_exact(gv_table, seqs_u16[0][:64])
    print("[PARITY] lookup_last == lookup_batch: OK (bit a bit)", flush=True)

    c_10l = _load_ckpt(
        CKPT_ROOT / "count_10L_post_prelude_lr6e3/best.pt",
        CountLlamaForCausalLM(LAB_MODEL_CFG, injection="post_prelude"),
        args.device,
    )
    c_d2_fix = _load_ckpt(
        CKPT_ROOT / "count_D2_k2fixed_post_prelude_lr6e3/best.pt",
        CountRoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            injection="post_prelude",
            num_adapters=1,
            adapter_dim=512,
            train_loops=(2,),
            eval_loops=2,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            mixed_depth_train=False,
            use_depth_norm=True,
        ),
        args.device,
    )
    c_d2_el = _load_ckpt(
        CKPT_ROOT / "count_D2_elastic_post_prelude_lr6e3/best.pt",
        CountRoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            injection="post_prelude",
            num_adapters=1,
            adapter_dim=512,
            train_loops=(1, 2, 3, 4),
            eval_loops=2,
            use_x0_inject=True,
            share_kv=True,
            universal_first_loop=True,
            mixed_depth_train=False,
            use_depth_norm=True,
        ),
        args.device,
    )
    parity = verify_count_kv_parity(c_10l, c_d2_el, gv_table, seqs_u16[0], args.device)
    print(f"[PARITY FP32 KV-cache] {parity}", flush=True)

    # 2) Treina ou carrega E2 (`plugB_gain_reg`) para `count_D2_elastic`
    count_e2_head = get_or_train_count_e2(
        c_d2_el,
        args.device,
        train_batches=(20 if args.smoke_test else 400),
        save_cache=(not args.smoke_test),
    )

    # Baselines sem COUNT
    b_10l = _load_ckpt(
        CKPT_ROOT / "dense_10L_muon_fp8_lr6e-03/best.pt",
        LlamaForCausalLM(LAB_MODEL_CFG),
        args.device,
    )
    b_16l = _load_ckpt(
        CKPT_ROOT / "dense_16L_muon_fp8_lr6e3/best.pt",
        LlamaForCausalLM(build_dense16l_cfg(16)),
        args.device,
    )
    b_d2_fix = _load_ckpt(
        CKPT_ROOT / "routed_loop_v2_single512_k2fixed_lr6e3/best.pt",
        RoutedLoopLlamaForCausalLM(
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
        args.device,
    )
    b_d2_el = _load_ckpt(
        CKPT_ROOT / "routed_loop_v2_single512_lr6e3/best.pt",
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
    base_e2_head = DepthPredictorMLP(out_dim=3)
    base_e2_head.load_state_dict(
        torch.load(
            CKPT_ROOT / "routed_loop_v2_single512_lr6e3_E/mlps.pt",
            map_location="cpu",
            weights_only=True,
        )["plugB_gain_reg"]
    )
    base_e2_head = base_e2_head.eval().to(args.device)

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    warmup = 1 if args.smoke_test else 2
    contexts = [64] if args.smoke_test else [256, 768]
    results_by_ctx: dict[str, dict] = {}

    for plen in contexts:
        ckey = f"ctx_{plen}"
        print(
            f"\n=== Benchmark Token a Token ({ckey} -> eval={args.eval_len} tok, "
            f"{args.joint_windows - warmup} janelas limpas, bs=1, {dtype}) ===",
            flush=True,
        )
        stats_map: dict[str, dict] = {}
        vecs_map: dict[str, np.ndarray] = {}
        paired_map: dict[str, list[float]] = {}

        def _rec(
            lbl: str,
            st: dict,
            vec: np.ndarray,
            _smap: dict[str, dict] = stats_map,
            _vmap: dict[str, np.ndarray] = vecs_map,
        ) -> None:
            _smap[lbl] = st
            _vmap[lbl] = vec
            print(
                f"  {lbl:34s} | k̄={st['mean_k']:.3f} | "
                f"mean={st['decode_ms_mean']:6.3f}ms p50={st['decode_ms_p50']:6.3f} "
                f"p95={st['decode_ms_p95']:6.3f} ({st['decode_tok_s']:5.1f} t/s) | "
                f"lkp={st['lookup_ms_mean']:.3f} h2d={st['h2d_ms_mean']:.3f} | "
                f"pre={st['prefill_ms']:5.2f}ms | NLL={st['nll']:.5f}",
                flush=True,
            )

        # Baselines densos & D2
        for lbl, kind, mod, tbl, pk, fk in [
            ("dense_10L", "llama", b_10l, None, 1, None),
            ("dense_16L", "llama", b_16l, None, 1, None),
            ("D2_k2fixed_pre1", "d2", b_d2_fix, None, 1, 2),
            ("D2_k2fixed_pre2", "d2", b_d2_fix, None, 2, 2),
            ("D2_elastic_k2_pre1", "d2", b_d2_el, None, 1, 2),
            ("count_10L_post_prelude", "count_llama", c_10l, gv_table, 1, None),
            ("count_D2_k2fixed_pre1", "count_d2", c_d2_fix, gv_table, 1, 2),
            ("count_D2_k2fixed_pre2", "count_d2", c_d2_fix, gv_table, 2, 2),
            ("count_D2_elastic_k1_pre1", "count_d2", c_d2_el, gv_table, 1, 1),
            ("count_D2_elastic_k2_pre1", "count_d2", c_d2_el, gv_table, 1, 2),
            ("count_D2_elastic_k2_pre2", "count_d2", c_d2_el, gv_table, 2, 2),
        ]:
            st, vec, _ = bench_incremental(
                kind,
                mod,
                seqs_u16,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                table=tbl,
                prefill_k=pk,
                fixed_k=fk,
                n_warmup=warmup,
            )
            _rec(lbl, st, vec)

        # D2_elastic base + E2 (λ=0.02) como referência direta
        st_be2, vec_be2, _ = bench_incremental(
            "d2",
            b_d2_el,
            seqs_u16,
            prompt_len=plen,
            eval_len=args.eval_len,
            device=args.device,
            dtype=dtype,
            prefill_k=1,
            e2_head=base_e2_head,
            lam=0.02,
            n_warmup=warmup,
        )
        _rec("D2_elastic_E2_lam02_pre1", st_be2, vec_be2)

        # COUNT + D2_elastic + E2 (λ=0.03 e λ=0.02) + controle pareado RAND e LIN!
        vec_ck1 = vecs_map["count_D2_elastic_k1_pre1"]
        vec_ck2 = vecs_map["count_D2_elastic_k2_pre1"]
        ms_ck2 = stats_map["count_D2_elastic_k2_pre1"]["decode_ms_mean"]
        for lam in (0.03, 0.02):
            ltag = f"lam{int(round(lam * 100)):02d}"
            st_ce2, vec_ce2, ks_ce2 = bench_incremental(
                "count_d2",
                c_d2_el,
                seqs_u16,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                table=gv_table,
                prefill_k=1,
                e2_head=count_e2_head,
                lam=lam,
                n_warmup=warmup,
            )
            ks_rnd = _shuffle_k_schedule(ks_ce2, seed=2026 + plen + int(lam * 1000))
            st_crnd, vec_crnd, _ = bench_incremental(
                "count_d2",
                c_d2_el,
                seqs_u16,
                prompt_len=plen,
                eval_len=args.eval_len,
                device=args.device,
                dtype=dtype,
                table=gv_table,
                prefill_k=1,
                forced_k_seq=ks_rnd,
                n_warmup=warmup,
            )
            frac_k = min(max(st_ce2["mean_k"] - 1.0, 0.0), 1.0)
            vec_lin = (1.0 - frac_k) * vec_ck1 + frac_k * vec_ck2
            denom = float(vec_ck1.mean() - vec_ck2.mean())
            st_ce2["gain_k1_to_k2_preserved_pct"] = (
                round(100.0 * float(vec_ck1.mean() - vec_ce2.mean()) / denom, 1)
                if denom > 1e-4
                else None
            )
            st_ce2["speedup_vs_count_k2_pre1"] = round(ms_ck2 / st_ce2["decode_ms_mean"], 3)
            st_ce2["speedup_vs_dense_16L"] = round(
                stats_map["dense_16L"]["decode_ms_mean"] / st_ce2["decode_ms_mean"], 3
            )
            _rec(f"count_D2_elastic_E2_{ltag}_pre1", st_ce2, vec_ce2)
            _rec(f"count_D2_elastic_RAND_{ltag}_pre1", st_crnd, vec_crnd)
            paired_map[f"count_E2_{ltag} - RAND_{ltag}"] = _paired_ci(vec_ce2, vec_crnd)
            paired_map[f"count_E2_{ltag} - LIN_{ltag}"] = _paired_ci(vec_ce2, vec_lin)
            paired_map[f"count_E2_{ltag} - dense_16L"] = _paired_ci(vec_ce2, vecs_map["dense_16L"])
            paired_map[f"count_E2_{ltag} - count_D2_k2fixed_pre1"] = _paired_ci(
                vec_ce2, vecs_map["count_D2_k2fixed_pre1"]
            )

        paired_map["count_D2_k2fixed_pre2 - dense_16L"] = _paired_ci(
            vecs_map["count_D2_k2fixed_pre2"], vecs_map["dense_16L"]
        )
        paired_map["count_D2_k2fixed_pre1 - dense_16L"] = _paired_ci(
            vecs_map["count_D2_k2fixed_pre1"], vecs_map["dense_16L"]
        )
        paired_map["count_10L_post_prelude - dense_10L"] = _paired_ci(
            vecs_map["count_10L_post_prelude"], vecs_map["dense_10L"]
        )

        results_by_ctx[ckey] = {
            "prompt_len": plen,
            "eval_len": args.eval_len,
            "measured_windows": args.joint_windows - warmup,
            "stats": stats_map,
            "paired_ci95": paired_map,
        }

    out = {
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "table_info": {
            "num_keys": gv_table.num_keys,
            "payload_mib": round(gv_table.payload_mib, 2),
            "total_ram_mib": round(gv_table.total_ram_mib, 2),
        },
        "kv_parity_fp32": parity,
        "contexts": results_by_ctx,
    }
    if not args.smoke_test:
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n=== ETAPA A CONCLUÍDA em {out['elapsed_s']}s! Salvo em: {OUT_JSON} ===",
            flush=True,
        )
    else:
        print(f"\n=== SMOKE TEST OK em {out['elapsed_s']}s! ===", flush=True)


if __name__ == "__main__":
    main()
