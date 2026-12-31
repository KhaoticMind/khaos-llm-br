"""Pipeline Completo das Fases 1, 2 e 3 do `COUNT` + `Engram` (Memória Condicional Offline).

Executa em sequência (100% retomável por checkpoint e resultado salvo em JSON):
  0. Garante que os 4 folds disjuntos + `full600m` + cartucho `SciELO` existem (`build_folds.py`).
  1. **Fase 1 (`Llama 10L`, `Muon LR=6e-3`, `FP8`, `seed=42`):**
     - `count_10L_layer0` (`COUNT` puro na entrada, stop-gradient + `embedding_bag`);
     - `count_10L_post_prelude` (`Engram` Contextualized Gating pós-camada 2).
     Escolhe automaticamente o melhor modo em `fresh_dedup FP32`.
  2. **Fase 2 (Sinergia com o Núcleo Recorrente, modo vencedor da Fase 1):**
     - `count_D2_k2fixed` (sobre `D2_single512_k2fixed`, controle de qualidade `1,0×` KV);
     - `count_D2_elastic` (sobre `D2_single512` `k∈{1..4}`, controle de adaptação `1,0×` KV).
  3. **Avaliação Uniforme `FP32` + Prova Causal (`on` / `off` / `shuffled`):**
     - `fresh` (`320` janelas), `fresh_dedup` (`300` janelas limpas) e `CALAME-PT` (`2.076` itens);
     - Bootstrap pareado `10.000×` contra `dense_10L_lr6e3`, `D2_single512_k2fixed`, `D2_single512`
       e `dense_16L_lr6e3`.
  4. **Fase 3 ("Cartucho de Domínio" *Training-Free* em `SciELO PT-BR`, `320` janelas disjuntas):**
     - Avalia todos os modelos congelados em `SciELO_test` com 5 modos: `off`, `gigaverbo`,
       `scielo` (puro), `scielo_backoff_gv` (cartucho c/ fallback para GigaVerbo) e `shuffled`.

Uso:
    # Smoke test rápido (~15s em GPU)
    .venv/bin/python -u experiments/count_memory/run_count_suite.py --smoke-test

    # Execução completa (build 4-fold + Fases 1, 2 e 3)
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
      .venv/bin/python -u experiments/count_memory/run_count_suite.py
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_BYTES_PER_TOKEN,
    LAB_EVAL_BATCHES,
    LAB_EVAL_INTERVAL,
    LAB_GRAD_ACCUM,
    LAB_GRAD_CLIP,
    LAB_LOG_INTERVAL,
    LAB_MAX_STEPS,
    LAB_MICRO_BATCH,
    LAB_MODEL_CFG,
    LAB_SEED,
    LAB_SEQ_LEN,
    LAB_TOKENIZER_PATH,
    LAB_TRAIN_BIN,
    LAB_VAL_BIN,
    LAB_WARMUP_STEPS,
    LAB_WEIGHT_DECAY,
    build_muon_hybrid_optimizers,
    seed_everything,
)
from count_memory.build_folds import NUM_FOLDS, build_all_tables  # noqa: E402
from count_memory.model import (  # noqa: E402
    CountLlamaForCausalLM,
    CountRoutedLoopLlamaForCausalLM,
)
from count_memory.table import CountTable  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.run_dense16l import build_dense16l_cfg  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402
from llama_khaos.train.optim import get_cosine_lr  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / ".cache/count_memory"
CKPT_ROOT = ROOT / "checkpoints/experiments"
EXP_ROOT = ROOT / "experiments"
OUT_SUMMARY = ROOT / "experiments/count_memory/count_suite_results.json"

LR_6E3 = 6e-3
TOP_J = 2
BACKOFF_ALPHA = 0.4


# ==============================================================================
# 1. Utilitários de Lookup, Prefetch 4-Fold Anti-Vazamento e FP8 Seguro
# ==============================================================================


def _lookup_with_backoff(
    primary: CountTable,
    fallback: CountTable | None,
    raw_batch: np.ndarray,
    *,
    top_j: int = TOP_J,
    backoff_alpha: float = BACKOFF_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Consulta `primary`; se `fallback` existir, preenche apenas posições com miss ou n=1 fraco."""
    tok_ids, weights, log_cnt, orders = primary.lookup_batch(
        raw_batch, top_j=top_j, backoff_alpha=backoff_alpha
    )
    if fallback is None:
        return tok_ids, weights, log_cnt, orders

    fb_tok, fb_w, fb_lc, fb_ord = fallback.lookup_batch(
        raw_batch, top_j=top_j, backoff_alpha=backoff_alpha
    )
    # Usa fallback quando o cartucho teve miss (`orders[..., 0] == 0`) OU quando o cartucho
    # só achou unigrama raro (`orders[..., 0] <= 1` e `log_cnt[..., 0] < log1p(20)`) e o
    # fallback achou n-grama mais longo (`fb_ord[..., 0] >= 2`)!
    use_fb = (orders[..., 0] == 0) | (
        (orders[..., 0] <= 1) & (log_cnt[..., 0] < math.log1p(20.0)) & (fb_ord[..., 0] >= 2)
    )
    if np.any(use_fb):
        tok_ids[use_fb] = fb_tok[use_fb]
        weights[use_fb] = fb_w[use_fb]
        log_cnt[use_fb] = fb_lc[use_fb]
        orders[use_fb] = fb_ord[use_fb]
    return tok_ids, weights, log_cnt, orders


def _pack_to_device(
    pack_np: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    device: str,
    *,
    mode: str = "on",
    shuffle_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if mode == "off":
        return None
    tok_ids, weights, log_cnt, orders = pack_np
    if mode == "shuffled":
        # Embaralha entradas completas entre posições (preserva taxa de hit e normas exatas!)
        rng = np.random.default_rng(shuffle_seed)
        bsz, seq_len = tok_ids.shape[:2]
        perm = rng.permutation(bsz * seq_len)
        tok_ids = tok_ids.reshape(bsz * seq_len, *tok_ids.shape[2:])[perm].reshape(tok_ids.shape)
        weights = weights.reshape(bsz * seq_len, *weights.shape[2:])[perm].reshape(weights.shape)
        log_cnt = log_cnt.reshape(bsz * seq_len, *log_cnt.shape[2:])[perm].reshape(log_cnt.shape)
        orders = orders.reshape(bsz * seq_len, *orders.shape[2:])[perm].reshape(orders.shape)
    non_block = device.startswith("cuda")
    return (
        torch.from_numpy(tok_ids.astype(np.int64)).to(device, non_blocking=non_block),
        torch.from_numpy(weights).to(device, non_blocking=non_block),
        torch.from_numpy(log_cnt).to(device, non_blocking=non_block),
        torch.from_numpy(orders).to(device, non_blocking=non_block),
    )


class KFoldCountPrefetcher:
    """Amostra micro-batches de `train.bin` com 4-fold estritamente contido em cada quadrante."""

    def __init__(
        self,
        bin_path: Path,
        fold_tables: list[CountTable] | None,
        *,
        num_folds: int = 4,
        seq_len: int = LAB_SEQ_LEN,
        batch_size: int = LAB_MICRO_BATCH,
        seed: int = LAB_SEED,
        queue_size: int = 4,
    ) -> None:
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.num_folds = len(fold_tables) if fold_tables is not None else num_folds
        self.q_len = self.n_tokens // self.num_folds
        self.fold_tables = fold_tables
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self._q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _sample_one(self):
        # Garante matematicamente que NENHUMA janela [s, s + seq_len + 1) cruze fronteiras!
        n_f = self.num_folds
        quads = self.rng.integers(0, n_f, size=self.batch_size)
        starts = np.empty(self.batch_size, dtype=np.int64)
        for i in range(self.batch_size):
            q = int(quads[i])
            q_start = q * self.q_len
            q_end = (q + 1) * self.q_len if q < n_f - 1 else self.n_tokens
            max_s = q_end - self.seq_len - 1
            starts[i] = int(self.rng.integers(q_start, max_s))

        x_u16 = np.stack([self.data[s : s + self.seq_len] for s in starts])
        y_u16 = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts])
        x_t = torch.from_numpy(x_u16.astype(np.int64)).pin_memory()
        y_t = torch.from_numpy(y_u16.astype(np.int64)).pin_memory()

        if self.fold_tables is None:
            return x_t, y_t, None

        # Cada janela consulta EXCLUSIVAMENTE o fold que exclui seu próprio quadrante!
        top_m = self.fold_tables[0].top_m
        tok_ids = np.empty((self.batch_size, self.seq_len, TOP_J, top_m), dtype=np.uint16)
        weights = np.empty((self.batch_size, self.seq_len, TOP_J, top_m), dtype=np.float32)
        log_cnt = np.empty((self.batch_size, self.seq_len, TOP_J), dtype=np.float32)
        orders = np.empty((self.batch_size, self.seq_len, TOP_J), dtype=np.uint8)

        for q in range(n_f):
            idxs = np.flatnonzero(quads == q)
            if len(idxs) == 0:
                continue
            t_q, w_q, lc_q, o_q = self.fold_tables[q].lookup_batch(
                x_u16[idxs], top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA
            )
            tok_ids[idxs] = t_q
            weights[idxs] = w_q
            log_cnt[idxs] = lc_q
            orders[idxs] = o_q

        c_tok = torch.from_numpy(tok_ids.astype(np.int64)).pin_memory()
        c_w = torch.from_numpy(weights).pin_memory()
        c_lc = torch.from_numpy(log_cnt).pin_memory()
        c_ord = torch.from_numpy(orders).pin_memory()
        return x_t, y_t, (c_tok, c_w, c_lc, c_ord)

    def _worker(self) -> None:
        while not self._stop.is_set():
            item = self._sample_one()
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self, device: str):
        x_t, y_t, pack = self._q.get()
        nb = device.startswith("cuda")
        if pack is None:
            return x_t.to(device, non_blocking=nb), y_t.to(device, non_blocking=nb), None
        c_tok, c_w, c_lc, c_ord = pack
        return (
            x_t.to(device, non_blocking=nb),
            y_t.to(device, non_blocking=nb),
            (
                c_tok.to(device, non_blocking=nb),
                c_w.to(device, non_blocking=nb),
                c_lc.to(device, non_blocking=nb),
                c_ord.to(device, non_blocking=nb),
            ),
        )

    def close(self) -> None:
        self._stop.set()
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)


def apply_fp8_count_safe(model: torch.nn.Module) -> None:
    """Ativa FP8 alinhado a `routed_loop/run.py::apply_fp8_safe` (inclui adaptadores loop_entry)."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")

    def _filter(m: torch.nn.Module, fqn: str) -> bool:
        blocked = ("lm_head", "count_fusion", "step_proj", "router", "depth_norm")
        return (
            not any(b in fqn for b in blocked)
            and isinstance(m, torch.nn.Linear)
            and m.in_features % 16 == 0
            and m.out_features % 16 == 0
        )

    convert_to_float8_training(model, module_filter_fn=_filter, config=fp8_cfg)


# ==============================================================================
# 2. Loop de Treino 100% Paritário com `common.py` (`Muon LR=6e-3`, `FP8`)
# ==============================================================================


@torch.no_grad()
def _eval_val_loss(
    model: torch.nn.Module,
    val_mm: np.memmap,
    val_table: CountTable | None,
    *,
    num_batches: int,
    batch_size: int,
    device: str,
    seed: int,
    amp_ctx,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    max_start = len(val_mm) - LAB_SEQ_LEN - 1
    losses: list[float] = []
    for _ in range(num_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        x_u16 = np.stack([val_mm[s : s + LAB_SEQ_LEN] for s in starts])
        y_u16 = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN] for s in starts])
        x = torch.from_numpy(x_u16.astype(np.int64)).to(device)
        y = torch.from_numpy(y_u16.astype(np.int64)).to(device)
        cpack = (
            _pack_to_device(
                val_table.lookup_batch(x_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                device,
                mode="on",
            )
            if val_table is not None
            else None
        )
        with amp_ctx:
            _, loss = model(x, y, count_pack=cpack)
        losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / len(losses))


def train_count_model(
    *,
    exp_name: str,
    model_builder,
    fold_tables: list[CountTable],
    val_table: CountTable,
    max_steps: int,
    max_lr: float = LR_6E3,
    seed: int = LAB_SEED,
    device: str = "cuda",
    use_fp8: bool = True,
    use_compile: bool = True,
    notes: str = "",
) -> dict:
    ckpt_dir = CKPT_ROOT / exp_name
    exp_dir = EXP_ROOT / exp_name
    best_ckpt = ckpt_dir / "best.pt"
    sum_path = exp_dir / "summary.json"
    if best_ckpt.exists() and sum_path.exists():
        print(f"  [cache] {exp_name} já treinado — pulando.", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(seed)
    model = model_builder(seed=seed)
    n_params = sum(p.numel() for p in model.parameters())
    if use_fp8 and device.startswith("cuda"):
        apply_fp8_count_safe(model)
    model = model.to(device)

    optimizers = build_muon_hybrid_optimizers(
        model, lr=max_lr, weight_decay=LAB_WEIGHT_DECAY, use_fused=device.startswith("cuda")
    )
    compiled = torch.compile(model) if (use_compile and device.startswith("cuda")) else model
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else nullcontext()
    )

    tokens_per_step = LAB_MICRO_BATCH * LAB_GRAD_ACCUM * LAB_SEQ_LEN
    print(f"\n=== COUNT Lab 22M | {exp_name} ===", flush=True)
    print(
        f"  Params: {n_params:,} ({n_params / 1e6:.2f}M) | steps={max_steps:,} | "
        f"LR={max_lr:.1e} | FP8={use_fp8} | seed={seed}",
        flush=True,
    )

    prefetcher = KFoldCountPrefetcher(
        LAB_TRAIN_BIN,
        fold_tables,
        seq_len=LAB_SEQ_LEN,
        batch_size=LAB_MICRO_BATCH,
        seed=seed,
    )
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    t_log = t_start
    best_val = float("inf")
    val_history: list[dict] = []
    final_train_loss = float("nan")
    min_lr = max_lr * 0.1
    eval_interval = min(LAB_EVAL_INTERVAL, max_steps)

    try:
        compiled.train()
        for step in range(1, max_steps + 1):
            lr = get_cosine_lr(
                step=step - 1,
                max_lr=max_lr,
                min_lr=min_lr,
                warmup_steps=LAB_WARMUP_STEPS,
                max_steps=max_steps,
            )
            for opt in optimizers:
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(LAB_GRAD_ACCUM):
                x, y, cpack = prefetcher.next_batch(device)
                with amp_ctx:
                    _, loss = compiled(x, y, count_pack=cpack)
                    scaled = loss / LAB_GRAD_ACCUM
                scaled.backward()
                loss_accum += float(loss.item()) / LAB_GRAD_ACCUM

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), LAB_GRAD_CLIP))
            for opt in optimizers:
                opt.step()
            final_train_loss = loss_accum

            if step == 1 or step % LAB_LOG_INTERVAL == 0 or step == max_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-6)
                steps_w = 1 if step == 1 else (step % LAB_LOG_INTERVAL or LAB_LOG_INTERVAL)
                tok_s = (steps_w * tokens_per_step) / dt
                vram = (
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if device.startswith("cuda")
                    else 0.0
                )
                print(
                    f"step {step:5d}/{max_steps} | loss {loss_accum:.4f} "
                    f"(ppl {math.exp(min(loss_accum, 20.0)):6.1f}) | lr {lr:.2e} | "
                    f"grad {grad_norm:.2f} | {tok_s:8,.0f} tok/s | vram {vram:.2f} GiB",
                    flush=True,
                )
                t_log = now

            if step % eval_interval == 0 or step == max_steps:
                val_on = _eval_val_loss(
                    compiled,
                    val_mm,
                    val_table,
                    num_batches=min(LAB_EVAL_BATCHES, max_steps),
                    batch_size=LAB_MICRO_BATCH,
                    device=device,
                    seed=LAB_SEED + 10_000,
                    amp_ctx=amp_ctx,
                )
                bpb = val_on / (LAB_BYTES_PER_TOKEN * math.log(2.0))
                val_history.append(
                    {
                        "step": step,
                        "val_loss": round(val_on, 5),
                        "val_ppl": round(math.exp(val_on), 2),
                        "bpb": round(bpb, 4),
                    }
                )
                print(
                    f"  [val] step {step:5d} | val_loss {val_on:.4f} "
                    f"(ppl {math.exp(val_on):.2f} | bpb {bpb:.3f})",
                    flush=True,
                )
                if val_on < best_val:
                    best_val = val_on
                    # Salva state_dict em precisão limpa (sem wrappers Float8)
                    raw_sd = {
                        k: (v.to_original_precision() if hasattr(v, "to_original_precision") else v)
                        for k, v in model.state_dict().items()
                    }
                    torch.save(
                        {
                            "step": step,
                            "val_loss": val_on,
                            "seed": seed,
                            "model_state_dict": raw_sd,
                        },
                        best_ckpt,
                    )
    finally:
        prefetcher.close()

    elapsed_s = time.perf_counter() - t_start
    avg_tok_s = (max_steps * tokens_per_step) / max(elapsed_s, 1e-6)
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3) if device.startswith("cuda") else 0.0
    )
    summary = {
        "name": exp_name,
        "notes": notes,
        "seed": seed,
        "params": n_params,
        "max_steps": max_steps,
        "tokens_seen": max_steps * tokens_per_step,
        "final_train_loss": round(final_train_loss, 5),
        "best_val_loss": round(best_val, 5),
        "best_val_ppl": round(math.exp(best_val), 2),
        "best_bpb": round(best_val / (LAB_BYTES_PER_TOKEN * math.log(2.0)), 4),
        "avg_tok_s": round(avg_tok_s, 1),
        "peak_vram_gib": round(peak_vram, 2),
        "elapsed_seconds": round(elapsed_s, 1),
        "val_history": val_history,
    }
    txt = json.dumps(summary, indent=2, ensure_ascii=False)
    sum_path.write_text(txt, encoding="utf-8")
    (ckpt_dir / "summary.json").write_text(txt, encoding="utf-8")
    print(
        f"=== Fim ({exp_name}) | {elapsed_s / 60:.1f} min | {avg_tok_s:,.0f} tok/s | "
        f"vram {peak_vram:.2f} GiB | best_val={best_val:.5f} ===",
        flush=True,
    )
    return summary


# ==============================================================================
# 3. Avaliação Uniforme FP32 + Prova Causal + CALAME-PT + Fase 3 SciELO
# ==============================================================================


def _paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> list[float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(diff.mean()), 6), round(float(lo), 6), round(float(hi), 6)]


@torch.no_grad()
def eval_windows_fp32(
    model: torch.nn.Module,
    xs_u16: np.ndarray,
    ys_u16: np.ndarray,
    *,
    is_count: bool,
    primary_table: CountTable | None = None,
    fallback_table: CountTable | None = None,
    mode: str = "on",
    num_loops: int | None = None,
    batch_size: int = 8,
    device: str = "cuda",
) -> np.ndarray:
    """Retorna vetor `(N_windows,)` de NLL médio por janela em FP32 puro."""
    m = model.float().eval().to(device)
    out: list[float] = []
    for i in range(0, len(xs_u16), batch_size):
        xb_u16 = xs_u16[i : i + batch_size]
        yb_u16 = ys_u16[i : i + batch_size]
        xb = torch.from_numpy(xb_u16.astype(np.int64)).to(device)
        yb = torch.from_numpy(yb_u16.astype(np.int64)).to(device)
        if is_count:
            cpack = (
                _pack_to_device(
                    _lookup_with_backoff(primary_table, fallback_table, xb_u16),
                    device,
                    mode=mode,
                    shuffle_seed=2026 + i,
                )
                if (primary_table is not None and mode != "off")
                else None
            )
            if isinstance(m, CountRoutedLoopLlamaForCausalLM):
                logits = m(xb, num_loops=num_loops, count_pack=cpack)[0]
            else:
                logits = m(xb, count_pack=cpack)[0]
        elif isinstance(m, RoutedLoopLlamaForCausalLM):
            logits = m(xb, num_loops=num_loops)[0]
        else:
            logits = m(xb)[0]

        per_tok = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
        ).view(xb.size(0), xb.size(1))
        out.extend(per_tok.mean(dim=1).cpu().tolist())
    return np.asarray(out, dtype=np.float64)


@torch.no_grad()
def eval_calame_fp32(
    model: torch.nn.Module,
    *,
    is_count: bool,
    table: CountTable | None = None,
    mode: str = "on",
    num_loops: int | None = None,
    batch_size: int = 32,
    device: str = "cuda",
    max_items: int = 0,
) -> dict:
    """Avalia CALAME-PT (2.076 parágrafos) em FP32 puro com/sem tabela COUNT."""
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    ds = load_dataset("NOVA-vision-language/calame-pt", split="train")
    if max_items > 0:
        ds = ds.select(range(min(max_items, len(ds))))

    m = model.float().eval().to(device)
    seqs: list[list[int]] = []
    starts: list[int] = []
    total_bytes = 0
    for row in ds:
        sent = row["sentence"].strip()
        lw = row["last_word"].strip()
        ctx = sent[: sent.rfind(lw)].rstrip()
        full_ids = tok.encode(sent).ids
        ctx_ids = tok.encode(ctx).ids
        if len(full_ids) <= len(ctx_ids) or len(full_ids) > LAB_SEQ_LEN:
            continue
        seqs.append(full_ids)
        starts.append(len(ctx_ids))
        total_bytes += len(sent.encode("utf-8"))

    order = sorted(range(len(seqs)), key=lambda idx: len(seqs[idx]))
    n_ok = 0
    sum_last_nll = 0.0
    sum_all_nll = 0.0
    sum_last_toks = 0

    for i in range(0, len(order), batch_size):
        b_idx = order[i : i + batch_size]
        max_l = max(len(seqs[k]) for k in b_idx)
        bsz = len(b_idx)
        arr = np.zeros((bsz, max_l), dtype=np.uint16)
        for bi, k in enumerate(b_idx):
            arr[bi, : len(seqs[k])] = seqs[k]

        xb_u16 = arr[:, :-1]
        xb = torch.from_numpy(xb_u16.astype(np.int64)).to(device)
        if is_count:
            cpack = (
                _pack_to_device(
                    table.lookup_batch(xb_u16, top_j=TOP_J, backoff_alpha=BACKOFF_ALPHA),
                    device,
                    mode=mode,
                    shuffle_seed=9000 + i,
                )
                if (table is not None and mode != "off")
                else None
            )
            if isinstance(m, CountRoutedLoopLlamaForCausalLM):
                logits = m(xb, num_loops=num_loops, count_pack=cpack)[0]
            else:
                logits = m(xb, count_pack=cpack)[0]
        elif isinstance(m, RoutedLoopLlamaForCausalLM):
            logits = m(xb, num_loops=num_loops)[0]
        else:
            logits = m(xb)[0]

        logp = F.log_softmax(logits.float(), dim=-1)
        for bi, k in enumerate(b_idx):
            s_ids = seqs[k]
            st = starts[k]
            ln = len(s_ids)
            tgt = torch.tensor(s_ids[1:], device=device, dtype=torch.long)
            tok_lp = logp[bi, : ln - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            sum_all_nll += float((-tok_lp).sum().item())
            lw_lp = tok_lp[st - 1 : ln - 1]
            sum_last_nll += float((-lw_lp).sum().item())
            sum_last_toks += int(ln - st)
            pred = logits[bi, st - 1 : ln - 1].argmax(dim=-1)
            if bool((pred == tgt[st - 1 : ln - 1]).all().item()):
                n_ok += 1

    n = len(seqs)
    mean_lw_nll = sum_last_nll / n
    bpb = sum_all_nll / (total_bytes * math.log(2.0))
    return {
        "n": n,
        "em_pct": round(100.0 * n_ok / n, 2),
        "em_hits": n_ok,
        "last_word_nll": round(mean_lw_nll, 4),
        "last_word_ppl": round(math.exp(mean_lw_nll), 2),
        "last_tok_nll": round(sum_last_nll / max(1, sum_last_toks), 4),
        "bpb": round(bpb, 4),
    }


def _load_clean(ckpt_path: Path, model: torch.nn.Module) -> torch.nn.Module:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(data.get("model_state_dict", data))
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline COUNT+Engram Fases 1, 2 e 3.")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.max_steps = 4

    t_global = time.perf_counter()

    # 0) Carrega ou constrói tabelas (no smoke-test usa uma mini-tabela sintética para ir em 10s!)
    if args.smoke_test:
        from count_memory.table import build_identity_map

        tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
        cmap = build_identity_map(tok.get_vocab_size())
        mini_toks = np.asarray(
            np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")[:500_000], dtype=np.uint16
        )
        mini_tbl = CountTable.build(
            mini_toks,
            raw_to_canon=cmap,
            max_order=4,
            top_m=16,
            min_count=3,
            max_keys=50_000,
            cms_log2=18,
            num_shards=2,
        )
        fold_tables = [mini_tbl] * NUM_FOLDS
        full_table = mini_tbl
        scielo_table = mini_tbl
    else:
        print("=== [0/3] Garantindo tabelas 4-fold + full600m + SciELO ===", flush=True)
        tpaths = build_all_tables()
        fold_tables = [CountTable.load(tpaths[f"fold{q}"]) for q in range(NUM_FOLDS)]
        full_table = CountTable.load(tpaths["full"])
        scielo_table = CountTable.load(tpaths["scielo"])
        print(
            f"  Tabelas RAM: 4 folds ({fold_tables[0].payload_mib:.1f} MiB) + "
            f"full ({full_table.payload_mib:.1f} MiB) + SciELO ({scielo_table.payload_mib:.1f})",
            flush=True,
        )

    # Carrega splits de avaliação (fresh 320, fresh_dedup 300, scielo_test 320)
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    _orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    xs_fresh = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    ys_fresh = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    dedup_idx = np.load(CACHE_DIR / "fresh_dedup_indices.npy")
    xs_sci = np.load(CACHE_DIR / "scielo_test_x.npy")
    ys_sci = np.load(CACHE_DIR / "scielo_test_y.npy")

    if args.smoke_test:
        xs_fresh, ys_fresh = xs_fresh[:8], ys_fresh[:8]
        dedup_idx = np.arange(6)
        xs_sci, ys_sci = xs_sci[:8], ys_sci[:8]

    # Baselines sem COUNT já treinados em `Muon LR=6e-3 + FP8` (mesma régua FP32!)
    print("\n=== Avaliando baselines de referência na régua FP32 (fresh + SciELO) ===", flush=True)
    ref_specs = [
        (
            "dense_10L_lr6e3",
            CKPT_ROOT / "dense_10L_muon_fp8_lr6e-03/best.pt",
            lambda: LlamaForCausalLM(LAB_MODEL_CFG),
            None,
        ),
        (
            "dense_16L_lr6e3",
            CKPT_ROOT / "dense_16L_muon_fp8_lr6e3/best.pt",
            lambda: LlamaForCausalLM(build_dense16l_cfg(16)),
            None,
        ),
        (
            "D2_single512_k2fixed",
            CKPT_ROOT / "routed_loop_v2_single512_k2fixed_lr6e3/best.pt",
            lambda: RoutedLoopLlamaForCausalLM(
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
            2,
        ),
        (
            "D2_single512_elastic_k2",
            CKPT_ROOT / "routed_loop_v2_single512_lr6e3/best.pt",
            lambda: RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                use_depth_norm=True,
            ),
            2,
        ),
    ]
    ref_fresh: dict[str, np.ndarray] = {}
    ref_sci: dict[str, np.ndarray] = {}
    results: dict = {
        "phase": "count_memory_suite",
        "smoke_test": args.smoke_test,
        "table_config": {
            "keys": "raw",
            "orders": [1, 2, 3, 4],
            "top_j": TOP_J,
            "top_m": 16,
            "backoff_alpha": BACKOFF_ALPHA,
            "num_folds": NUM_FOLDS,
        },
        "baselines_fp32": {},
        "phase1_10L": {},
        "phase2_D2": {},
        "phase3_scielo_cartridge": {},
    }

    for rname, rckpt, rbuild, rk in ref_specs:
        rmod = _load_clean(rckpt, rbuild())
        v_f = eval_windows_fp32(
            rmod, xs_fresh, ys_fresh, is_count=False, num_loops=rk, device=args.device
        )
        v_s = eval_windows_fp32(
            rmod, xs_sci, ys_sci, is_count=False, num_loops=rk, device=args.device
        )
        ref_fresh[rname] = v_f
        ref_sci[rname] = v_s
        results["baselines_fp32"][rname] = {
            "fresh": round(float(v_f.mean()), 6),
            "fresh_dedup": round(float(v_f[dedup_idx].mean()), 6),
            "scielo": round(float(v_s.mean()), 6),
        }
        print(
            f"  [REF] {rname:24s} | fresh={v_f.mean():.5f} | dedup={v_f[dedup_idx].mean():.5f} | "
            f"SciELO={v_s.mean():.5f}",
            flush=True,
        )
        del rmod

    def _eval_count_entry(
        exp_name: str,
        model_builder,
        *,
        baseline_key: str,
        num_loops: int | None = None,
    ) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
        mod = _load_clean(CKPT_ROOT / exp_name / "best.pt", model_builder(seed=LAB_SEED))
        f_vecs: dict[str, np.ndarray] = {}
        eval_out: dict = {
            "fresh_fp32": {},
            "fresh_dedup_fp32": {},
            "calame_fp32": {},
            "paired_ci": {},
        }

        for mode in ("on", "off", "shuffled"):
            vf = eval_windows_fp32(
                mod,
                xs_fresh,
                ys_fresh,
                is_count=True,
                primary_table=full_table,
                mode=mode,
                num_loops=num_loops,
                device=args.device,
            )
            f_vecs[mode] = vf
            eval_out["fresh_fp32"][mode] = round(float(vf.mean()), 6)
            eval_out["fresh_dedup_fp32"][mode] = round(float(vf[dedup_idx].mean()), 6)
            eval_out["calame_fp32"][mode] = eval_calame_fp32(
                mod,
                is_count=True,
                table=full_table,
                mode=mode,
                num_loops=num_loops,
                device=args.device,
                max_items=(32 if args.smoke_test else 0),
            )

        # Contraste causal (on vs off/shuffled) + contraste vs baseline sem COUNT (dedup e fresh)
        eval_out["paired_ci"]["dedup_on_minus_baseline"] = _paired_ci(
            f_vecs["on"][dedup_idx], ref_fresh[baseline_key][dedup_idx]
        )
        eval_out["paired_ci"]["fresh_on_minus_baseline"] = _paired_ci(
            f_vecs["on"], ref_fresh[baseline_key]
        )
        eval_out["paired_ci"]["dedup_on_minus_off"] = _paired_ci(
            f_vecs["on"][dedup_idx], f_vecs["off"][dedup_idx]
        )
        eval_out["paired_ci"]["dedup_on_minus_shuffled"] = _paired_ci(
            f_vecs["on"][dedup_idx], f_vecs["shuffled"][dedup_idx]
        )
        eval_out["paired_ci"]["dedup_on_minus_16L"] = _paired_ci(
            f_vecs["on"][dedup_idx], ref_fresh["dense_16L_lr6e3"][dedup_idx]
        )

        # Fase 3: Cartucho de Domínio SciELO (training-free, 0 passos de gradiente!)
        sci_vecs: dict[str, np.ndarray] = {}
        sci_modes: list[tuple[str, CountTable | None, CountTable | None, str]] = [
            ("off", None, None, "off"),
            ("gigaverbo", full_table, None, "on"),
            ("scielo", scielo_table, None, "on"),
            ("scielo_backoff_gv", scielo_table, full_table, "on"),
            ("shuffled_scielo", scielo_table, None, "shuffled"),
        ]
        for s_lbl, p_tbl, fb_tbl, s_mode in sci_modes:
            sci_vecs[s_lbl] = eval_windows_fp32(
                mod,
                xs_sci,
                ys_sci,
                is_count=True,
                primary_table=p_tbl,
                fallback_table=fb_tbl,
                mode=s_mode,
                num_loops=num_loops,
                device=args.device,
            )

        sci_report = {
            "means": {k: round(float(v.mean()), 6) for k, v in sci_vecs.items()},
            "ppls": {k: round(math.exp(float(v.mean())), 3) for k, v in sci_vecs.items()},
            "paired_ci": {
                "scielo_minus_gigaverbo": _paired_ci(sci_vecs["scielo"], sci_vecs["gigaverbo"]),
                "scielo_backoff_minus_gigaverbo": _paired_ci(
                    sci_vecs["scielo_backoff_gv"], sci_vecs["gigaverbo"]
                ),
                "scielo_backoff_minus_off": _paired_ci(
                    sci_vecs["scielo_backoff_gv"], sci_vecs["off"]
                ),
                "scielo_minus_baseline": _paired_ci(sci_vecs["scielo"], ref_sci[baseline_key]),
                "scielo_backoff_minus_baseline": _paired_ci(
                    sci_vecs["scielo_backoff_gv"], ref_sci[baseline_key]
                ),
                "scielo_minus_shuffled": _paired_ci(
                    sci_vecs["scielo"], sci_vecs["shuffled_scielo"]
                ),
            },
        }
        del mod
        return eval_out, sci_report, f_vecs

    # ==========================================================================
    # FASE 1: Llama 10L — Ablação `layer0` (COUNT puro) vs `post_prelude` (Engram-gate)
    # ==========================================================================
    print("\n=== [FASE 1] Llama 10L + COUNT: layer0 vs post_prelude ===", flush=True)
    p1_tag = "_smoke" if args.smoke_test else ""
    p1_candidates = [
        ("layer0", f"count_10L_layer0_lr6e3{p1_tag}"),
        ("post_prelude", f"count_10L_post_prelude_lr6e3{p1_tag}"),
    ]
    for inj, ename in p1_candidates:
        def _b10(seed: int = LAB_SEED, _inj: str = inj):
            seed_everything(seed)
            return CountLlamaForCausalLM(LAB_MODEL_CFG, injection=_inj, table_dropout=0.15)

        tr = train_count_model(
            exp_name=ename,
            model_builder=_b10,
            fold_tables=fold_tables,
            val_table=full_table,
            max_steps=args.max_steps,
            use_compile=(not args.smoke_test),
            notes=f"Fase 1 COUNT Llama 10L ({inj}, raw m=16 J=2, 4-fold, Muon LR=6e-3, FP8).",
        )
        ev, sci_r, _ = _eval_count_entry(ename, _b10, baseline_key="dense_10L_lr6e3")
        results["phase1_10L"][inj] = {"train": tr, "eval": ev}
        results["phase3_scielo_cartridge"][ename] = sci_r
        OUT_SUMMARY.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [P1 {inj:12s}] dedup on={ev['fresh_dedup_fp32']['on']:.5f} "
            f"(Δbase={ev['paired_ci']['dedup_on_minus_baseline'][0]:+.5f}, "
            f"Δoff={ev['paired_ci']['dedup_on_minus_off'][0]:+.5f}, "
            f"Δshuf={ev['paired_ci']['dedup_on_minus_shuffled'][0]:+.5f}) | "
            f"CALAME EM={ev['calame_fp32']['on']['em_pct']:.2f}% "
            f"PPL={ev['calame_fp32']['on']['last_word_ppl']:.2f} | "
            f"SciELO gv={sci_r['means']['gigaverbo']:.5f} -> "
            f"sci={sci_r['means']['scielo']:.5f} / bk={sci_r['means']['scielo_backoff_gv']:.5f}",
            flush=True,
        )

    # Escolhe automaticamente o modo vencedor da Fase 1 pela régua uniforme `fresh_dedup`!
    l0_dedup = results["phase1_10L"]["layer0"]["eval"]["fresh_dedup_fp32"]["on"]
    pp_dedup = results["phase1_10L"]["post_prelude"]["eval"]["fresh_dedup_fp32"]["on"]
    best_inj = "post_prelude" if pp_dedup <= l0_dedup else "layer0"
    results["phase1_winner_injection"] = best_inj
    print(
        f"\n>>> Vencedor da Fase 1 (`fresh_dedup FP32`): `{best_inj}` "
        f"(layer0={l0_dedup:.5f} vs post_prelude={pp_dedup:.5f}) <<<",
        flush=True,
    )

    # ==========================================================================
    # FASE 2: Sinergia com D2_single512_k2fixed e D2_single512 elástico
    # ==========================================================================
    print(f"\n=== [FASE 2] D2 + COUNT (`{best_inj}`) ===", flush=True)
    p2_specs = [
        (
            "D2_k2fixed",
            f"count_D2_k2fixed_{best_inj}_lr6e3{p1_tag}",
            "D2_single512_k2fixed",
            {
                "num_adapters": 1,
                "adapter_dim": 512,
                "train_loops": (2,),
                "eval_loops": 2,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "mixed_depth_train": False,
                "use_depth_norm": True,
            },
            2,
        ),
        (
            "D2_elastic",
            f"count_D2_elastic_{best_inj}_lr6e3{p1_tag}",
            "D2_single512_elastic_k2",
            {
                "num_adapters": 1,
                "adapter_dim": 512,
                "train_loops": (1, 2, 3, 4),
                "eval_loops": 2,
                "use_x0_inject": True,
                "share_kv": True,
                "universal_first_loop": True,
                "mixed_depth_train": True,
                "use_depth_norm": True,
            },
            2,
        ),
    ]

    for tag, ename, base_key, rkwargs, eval_k in p2_specs:
        def _bd2(seed: int = LAB_SEED, _kw: dict = rkwargs):
            seed_everything(seed)
            return CountRoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                injection=best_inj,
                table_dropout=0.15,
                seed=seed,
                **_kw,
            )

        tr = train_count_model(
            exp_name=ename,
            model_builder=_bd2,
            fold_tables=fold_tables,
            val_table=full_table,
            max_steps=args.max_steps,
            use_compile=(not args.smoke_test),
            notes=f"Fase 2 COUNT {tag} ({best_inj}, raw m=16 J=2, 4-fold, Muon LR=6e-3, FP8).",
        )
        ev, sci_r, _ = _eval_count_entry(
            ename, _bd2, baseline_key=base_key, num_loops=eval_k
        )
        entry_p2: dict = {"train": tr, "eval_k2": ev}
        if tag == "D2_elastic":
            ev_k1, _, _ = _eval_count_entry(
                ename, _bd2, baseline_key="dense_10L_lr6e3", num_loops=1
            )
            entry_p2["eval_k1"] = ev_k1
        results["phase2_D2"][tag] = entry_p2
        results["phase3_scielo_cartridge"][ename] = sci_r
        OUT_SUMMARY.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [P2 {tag:10s}] dedup on={ev['fresh_dedup_fp32']['on']:.5f} "
            f"(Δbase={ev['paired_ci']['dedup_on_minus_baseline'][0]:+.5f}, "
            f"Δoff={ev['paired_ci']['dedup_on_minus_off'][0]:+.5f}, "
            f"Δ16L={ev['paired_ci']['dedup_on_minus_16L'][0]:+.5f}) | "
            f"CALAME EM={ev['calame_fp32']['on']['em_pct']:.2f}% "
            f"PPL={ev['calame_fp32']['on']['last_word_ppl']:.2f} | "
            f"SciELO gv={sci_r['means']['gigaverbo']:.5f} -> "
            f"sci={sci_r['means']['scielo']:.5f} / bk={sci_r['means']['scielo_backoff_gv']:.5f}",
            flush=True,
        )

    results["total_elapsed_min"] = round((time.perf_counter() - t_global) / 60.0, 1)
    if not args.smoke_test:
        OUT_SUMMARY.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n=== SUITE COUNT CONCLUÍDA em {results['total_elapsed_min']} min! "
            f"Salvo em: {OUT_SUMMARY} ===",
            flush=True,
        )
    else:
        dt_s = time.perf_counter() - t_global
        print(f"\n=== SMOKE TEST COUNT OK em {dt_s:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
