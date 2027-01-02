"""Loop oficial de pré-treinamento da `Khaos-v2` (`FP8 + Muon + AdamW + COUNT K-fold`).

Diferenças principais em relação ao `trainer.py` do `Khaos-v1`:
1. **Conversão `FP8` controlada** (`apply_fp8_training`) aplicada **antes** de construir os
   otimizadores e antes do `torch.compile`, preservando `lm_head` e `count_fusion` em `bf16`.
2. **Otimizador híbrido `Muon + AdamW`** (`build_muon_hybrid_optimizers`) com taxas de
   aprendizado independentes (`muon_lr` e `adam_lr` escalados juntos pelo *cosine decay*).
3. **`KFoldCountPrefetcher` com validação de proveniência:** sobrepõe o lookup C++17 OpenMP
   em CPU ao passo na GPU sem vazamento *in-fold*.
4. **Avaliação rigorosa por domínio e controles causais:** avalia janelas fixas distribuídas
   uniformemente em `val.bin` e em `val_{pt_general, pt_scielo, python, en_tech}.bin`, além
   de comparar `COUNT` nos modos `on`, `off` e `shuffled` causal + telemetria do gate `α`.
5. **Geração qualitativa real:** usa `StaticKVCache` + `CountTable.lookup_last` em prompts
   fixos de PT-BR e Python durante o treino.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from khaos_core.memory import (
    CountTable,
    KFoldCountPrefetcher,
    compute_array_fingerprint,
    pack_to_device,
)
from khaos_core.optim import (
    apply_fp8_training,
    build_muon_hybrid_optimizers,
    get_cosine_lr,
    set_optimizers_lr,
)
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train.config import PretrainV2Config

_VAL_DOMAIN_FILES: tuple[tuple[str, str], ...] = (
    ("pt_general", "val_pt_general.bin"),
    ("pt_scielo", "val_pt_scielo.bin"),
    ("python", "val_python.bin"),
    ("en_tech", "val_en_tech.bin"),
)


class _SimpleMemmapBatcher:
    """Amostrador simples sem `COUNT` (usado apenas quando `use_count=False` em ablações)."""

    def __init__(self, data: np.ndarray, batch_size: int, seq_len: int, seed: int) -> None:
        self.data = data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self._high = len(data) - seq_len
        if self._high <= 0:
            raise ValueError(f"Shard muito curto ({len(data)}) para seq_len={seq_len}.")

    def next_batch(self, device: str | torch.device):
        starts = self.rng.integers(0, self._high, size=self.batch_size)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunk = self.data[starts[:, None] + offsets]
        dev = torch.device(device)
        nb = dev.type == "cuda"
        x = torch.from_numpy(chunk[:, :-1].astype(np.int64)).to(dev, non_blocking=nb)
        y = torch.from_numpy(chunk[:, 1:].astype(np.int64)).to(dev, non_blocking=nb)
        return x, y, None

    def close(self) -> None:
        pass


def _build_fixed_eval_windows(
    bin_path: Path,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrai janelas determinísticas espalhadas uniformemente ao longo de todo `val*.bin`."""
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    total_win = batch_size * num_batches
    max_start = arr.size - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"{bin_path} muito curto ({arr.size} tok) para seq_len={seq_len}.")
    n_win = min(total_win, max(1, (arr.size - 1) // seq_len))
    # Garante múltiplo de `batch_size` (ou `batch_size = 1` em splits minúsculos de teste)
    eff_bs = min(batch_size, n_win)
    eff_batches = max(1, n_win // eff_bs)
    n_win = eff_bs * eff_batches
    starts = np.linspace(0, max_start, num=n_win, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    chunks = arr[starts[:, None] + offsets]
    xs = np.ascontiguousarray(chunks[:, :-1].reshape(eff_batches, eff_bs, seq_len), dtype=np.uint16)
    ys = np.ascontiguousarray(chunks[:, 1:].reshape(eff_batches, eff_bs, seq_len), dtype=np.uint16)
    return xs, ys


@torch.no_grad()
def evaluate_split_loss(
    model: KhaosV2ForCausalLM,
    val_path: Path,
    *,
    seq_len: int,
    batch_size: int,
    num_batches: int,
    device: str,
    autocast_ctx,
    eval_table: CountTable | None = None,
    count_mode: str = "on",
    count_top_j: int = 2,
    count_backoff_alpha: float = 0.4,
    count_ref_tokens: float = 1_000_000_000.0,
    collect_gate_stats: bool = False,
) -> dict[str, float]:
    """Avalia cross-entropy média em janelas fixas distribuídas de `val_path`."""
    raw_model = getattr(model, "_orig_mod", model)
    was_training = model.training
    model.eval()

    xs_all, ys_all = _build_fixed_eval_windows(
        val_path, seq_len=seq_len, batch_size=batch_size, num_batches=num_batches
    )
    losses: list[float] = []
    alpha_means: list[float] = []
    hit_rates: list[float] = []

    for b_idx in range(xs_all.shape[0]):
        xb_u16 = xs_all[b_idx]
        yb_u16 = ys_all[b_idx]
        x_t = torch.from_numpy(xb_u16.astype(np.int64)).to(device)
        y_t = torch.from_numpy(yb_u16.astype(np.int64)).to(device)

        cpack = None
        if eval_table is not None and count_mode != "off":
            raw_pack = eval_table.lookup_batch(
                xb_u16,
                top_j=count_top_j,
                backoff_alpha=count_backoff_alpha,
                normalize_conf=True,
                ref_tokens=count_ref_tokens,
            )
            cpack = pack_to_device(raw_pack, device, mode=count_mode, shuffle_seed=123 + b_idx)

        with autocast_ctx:
            _, loss = model(x_t, labels=y_t, count_pack=cpack)
        assert loss is not None
        losses.append(float(loss.detach().item()))

        if (
            collect_gate_stats
            and cpack is not None
            and raw_model.count_fusion is not None
            and b_idx < 4
        ):
            # Mede a ativação média do gate `alpha` nos primeiros lotes para detectar saturação
            _measure_gate_stats(raw_model, x_t, cpack, autocast_ctx, alpha_means, hit_rates)

    if was_training:
        model.train()

    mean_loss = sum(losses) / max(1, len(losses))
    out: dict[str, float] = {
        "loss": round(mean_loss, 5),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 3),
    }
    if alpha_means:
        out["alpha_mean"] = round(sum(alpha_means) / len(alpha_means), 4)
        out["hit_rate_pct"] = round(100.0 * sum(hit_rates) / len(hit_rates), 2)
    return out


@torch.no_grad()
def _measure_gate_stats(
    raw_model: KhaosV2ForCausalLM,
    x_t: torch.Tensor,
    cpack,
    autocast_ctx,
    alpha_means: list[float],
    hit_rates: list[float],
) -> None:
    """Computa `alpha_mean` e `hit_rate` diretamente no ponto de injeção `post_prelude`."""
    cf = raw_model.count_fusion
    if cf is None:
        return
    seq_len = x_t.size(1)
    cos = raw_model.rope_cos[:seq_len]
    sin = raw_model.rope_sin[:seq_len]
    with autocast_ctx:
        h = raw_model.embed_tokens(x_t)
        if raw_model.config.count_injection == "post_prelude":
            for idx in range(raw_model.config.count_prelude_layers):
                h = raw_model.layers[idx](h, cos, sin)
        tok_ids, weights, log_cnt, orders = cpack
        has_hit = (orders.max(dim=-1).values > 0).to(h.dtype)
        hit_rates.append(float(has_hit.mean().item()))
        if not bool((has_hit > 0).any()):
            alpha_means.append(0.0)
            return
        from khaos_core.nn.count_memory import gather_count_embedding

        f = gather_count_embedding(raw_model.lm_head.weight, tok_ids, weights).to(h.dtype)
        f_norm = cf.mem_norm(f)
        k_norm = cf.k_norm(cf.key_proj(f_norm))
        h_norm = cf.q_norm(h)
        sim = (h_norm * k_norm).sum(dim=-1) / math.sqrt(raw_model.config.hidden_size)
        conf = log_cnt.max(dim=-1).values.to(h.dtype) / 10.0
        alpha = torch.sigmoid(sim + cf.conf_weight.to(h.dtype) * conf + cf.conf_bias.to(h.dtype))
        alpha_active = (alpha * has_hit).sum() / has_hit.sum().clamp_min(1.0)
        alpha_means.append(float(alpha_active.item()))


@torch.no_grad()
def sample_preview_v2(
    model: KhaosV2ForCausalLM,
    tokenizer: Tokenizer | None,
    prompt: str,
    *,
    device: str,
    autocast_ctx,
    eval_table: CountTable | None = None,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 40,
    count_top_j: int = 2,
    count_backoff_alpha: float = 0.4,
    count_ref_tokens: float = 1_000_000_000.0,
) -> str | None:
    """Gera texto usando o caminho real de inferência da v2 (`StaticKVCache` + `lookup_last`)."""
    if tokenizer is None:
        return None
    raw_model = getattr(model, "_orig_mod", model)
    was_training = raw_model.training
    raw_model.eval()

    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        return None
    max_ctx = raw_model.config.max_position_embeddings
    ids = ids[-(max_ctx - max_new_tokens) :]
    eos_id = tokenizer.token_to_id("<|end_of_text|>")

    use_cuda_gen = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda_gen else torch.float32
    cache = raw_model.create_kv_cache(
        batch_size=1,
        max_seq_len=min(max_ctx, len(ids) + max_new_tokens + 1),
        dtype=dtype,
        device=device,
    )

    ctx_list = list(ids)
    x_pre = torch.tensor([ctx_list], dtype=torch.long, device=device)
    pre_pack = None
    if eval_table is not None:
        raw_pre = eval_table.lookup_batch(
            np.array([ctx_list], dtype=np.uint16),
            top_j=count_top_j,
            backoff_alpha=count_backoff_alpha,
            normalize_conf=True,
            ref_tokens=count_ref_tokens,
        )
        pre_pack = pack_to_device(raw_pre, device, mode="on")

    with autocast_ctx:
        logits, _ = raw_model(x_pre, count_pack=pre_pack, kv_cache=cache, start_pos=0)
    cache.advance(len(ctx_list))

    gen_rng = torch.Generator(device=device).manual_seed(1234)
    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float() / max(1e-5, temperature)
        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("inf")
        probs = torch.softmax(next_logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1, generator=gen_rng).item())
        ctx_list.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
        if cache.seq_len >= cache.max_seq_len:
            break

        x_step = torch.tensor([[nxt]], dtype=torch.long, device=device)
        step_pack = None
        if eval_table is not None:
            raw_step = eval_table.lookup_last(
                np.array(ctx_list, dtype=np.uint16),
                top_j=count_top_j,
                backoff_alpha=count_backoff_alpha,
                normalize_conf=True,
                ref_tokens=count_ref_tokens,
            )
            step_pack = pack_to_device(raw_step, device, mode="on")
        with autocast_ctx:
            logits, _ = raw_model(
                x_step, count_pack=step_pack, kv_cache=cache, start_pos=cache.seq_len
            )
        cache.advance(1)

    if was_training:
        raw_model.train()
    return tokenizer.decode(ctx_list, skip_special_tokens=False)


def save_v2_checkpoint(
    path: Path,
    *,
    model: KhaosV2ForCausalLM,
    optimizers: list[torch.optim.Optimizer],
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    model_cfg: KhaosV2Config,
    train_cfg: PretrainV2Config,
    train_fingerprint: str,
) -> None:
    """Salva checkpoint atômico compatível tanto com retomada FP8 quanto com inferência limpa."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.part")
    raw_model = getattr(model, "_orig_mod", model)

    # Salva sempre tensores puros (desembrulhando eventuais subclasses FP8) para portabilidade
    clean_state = {
        k: v.detach().to(dtype=v.dtype).cpu() if not hasattr(v, "_data") else v.detach().cpu()
        for k, v in raw_model.state_dict().items()
    }
    payload = {
        "schema_version": "2.0",
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "train_fingerprint": train_fingerprint,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "model_state_dict": clean_state,
        "optimizers_state_dict": [opt.state_dict() for opt in optimizers],
        "torch_rng_state": torch.get_rng_state(),
    }
    if train_cfg.device.startswith("cuda") and torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state()
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_v2_checkpoint(
    ckpt_path: Path,
    *,
    model: KhaosV2ForCausalLM,
    optimizers: list[torch.optim.Optimizer],
    device: str,
) -> tuple[int, int, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    opt_states = ckpt.get("optimizers_state_dict", [])
    if len(opt_states) != len(optimizers):
        raise ValueError(
            f"Checkpoint possui {len(opt_states)} otimizador(es), mas a execução atual "
            f"instanciou {len(optimizers)}."
        )
    for opt, st in zip(optimizers, opt_states, strict=True):
        opt.load_state_dict(st)
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
    if device.startswith("cuda") and torch.cuda.is_available() and "cuda_rng_state" in ckpt:
        torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu())
    return int(ckpt["step"]), int(ckpt.get("tokens_seen", 0)), float(ckpt["best_val_loss"])


def pretrain_v2(
    model_cfg: KhaosV2Config,
    train_cfg: PretrainV2Config,
    *,
    resume_from: Path | None = None,
    stop_at_step: int | None = None,
) -> dict:
    """Executa o pré-treinamento completo da `Khaos-v2` com `FP8 + Muon + COUNT K-fold`."""
    use_cuda = train_cfg.device.startswith("cuda") and torch.cuda.is_available()
    eff_device = train_cfg.device if use_cuda else "cpu"

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if use_cuda:
        torch.cuda.manual_seed(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    train_bin = train_cfg.shards_dir / "train.bin"
    val_bin = train_cfg.shards_dir / "val.bin"
    if not train_bin.exists() or not val_bin.exists():
        raise FileNotFoundError(
            f"Shards ausentes em {train_cfg.shards_dir}. Rode `scripts/v2/prepare_shards.py`."
        )

    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
    train_fp = compute_array_fingerprint(train_mm)
    tokenizer = (
        Tokenizer.from_file(str(train_cfg.tokenizer_path))
        if train_cfg.tokenizer_path.exists()
        else None
    )

    # 1) Monta modelo -> aplica FP8 ANTES de construir otimizadores e ANTES de torch.compile
    model = KhaosV2ForCausalLM(model_cfg).to(eff_device)
    fp8_report = None
    if train_cfg.use_fp8 and use_cuda:
        fp8_report = apply_fp8_training(model, recipe=train_cfg.fp8_recipe)

    optimizers, part = build_muon_hybrid_optimizers(
        model,
        lr=train_cfg.muon_lr,
        adam_lr=train_cfg.adam_lr,
        weight_decay=train_cfg.weight_decay,
        use_fused=use_cuda,
    )

    start_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    if resume_from is not None:
        start_step, tokens_seen, best_val_loss = _load_v2_checkpoint(
            resume_from, model=model, optimizers=optimizers, device=eff_device
        )

    compiled_model: KhaosV2ForCausalLM | torch.nn.Module = model
    if train_cfg.use_compile and use_cuda:
        compiled_model = torch.compile(model, mode=train_cfg.compile_mode)

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_cuda and train_cfg.use_bf16)
        else nullcontext()
    )

    # 2) Carrega tabelas COUNT (`fold_0..3.npz` para treino, `full.npz` para validação)
    eval_table: CountTable | None = None
    batcher: KFoldCountPrefetcher | _SimpleMemmapBatcher
    if train_cfg.use_count and model_cfg.count_injection != "none":
        fold_tables = [
            CountTable.load(train_cfg.count_dir / f"fold_{q}.npz")
            for q in range(train_cfg.num_folds)
        ]
        full_path = train_cfg.count_dir / "full.npz"
        eval_table = CountTable.load(full_path) if full_path.exists() else fold_tables[0]
        batcher = KFoldCountPrefetcher(
            train_mm,
            fold_tables,
            batch_size=train_cfg.micro_batch_size,
            seq_len=train_cfg.seq_len,
            seed=train_cfg.seed + start_step,
            top_j=train_cfg.count_top_j,
            backoff_alpha=train_cfg.count_backoff_alpha,
            normalize_conf=True,
            ref_tokens=train_cfg.count_ref_tokens,
            queue_size=train_cfg.prefetch_queue_size,
            pin_memory=use_cuda,
            verify_provenance=True,
        )
    else:
        batcher = _SimpleMemmapBatcher(
            train_mm,
            batch_size=train_cfg.micro_batch_size,
            seq_len=train_cfg.seq_len,
            seed=train_cfg.seed + start_step,
        )

    train_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = train_cfg.output_dir / "metrics.jsonl"
    run_meta = {
        "profile": train_cfg.profile,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "train_fingerprint": train_fp,
        "num_parameters": model.num_parameters(),
        "fp8_converted": fp8_report.num_converted if fp8_report is not None else 0,
        "fp8_skipped": fp8_report.num_skipped if fp8_report is not None else 0,
        "muon_tensors": part.muon_tensors,
        "muon_params": part.muon_params,
        "adam_decay_tensors": part.adam_decay_tensors,
        "adam_no_decay_tensors": part.adam_no_decay_tensors,
        "effective_device": eff_device,
    }
    (train_cfg.output_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"=== Khaos-v2 Pretrain | profile={train_cfg.profile} ===", flush=True)
    print(
        f"  params={model.num_parameters():,} | device={eff_device} | bf16={train_cfg.use_bf16} | "
        f"fp8={fp8_report.num_converted if fp8_report else 0} | "
        f"muon={part.muon_tensors} | count={eval_table is not None}",
        flush=True,
    )
    print(
        f"  steps={start_step}..{train_cfg.max_steps} | tok/step={train_cfg.tokens_per_step:,} | "
        f"total={train_cfg.total_tokens / 1e9:.3f}B | muon_lr={train_cfg.muon_lr} | "
        f"adam_lr={train_cfg.adam_lr} | train_fp={train_fp[:12]}",
        flush=True,
    )

    end_step = (
        min(train_cfg.max_steps, stop_at_step)
        if stop_at_step is not None
        else train_cfg.max_steps
    )
    last_summary: dict = {}
    t_run = time.perf_counter()

    try:
        compiled_model.train()
        t_log = time.perf_counter()
        log_tokens = 0
        queue_wait_acc = 0.0
        queue_calls = 0

        for step in range(start_step + 1, end_step + 1):
            lr = get_cosine_lr(
                step - 1,
                max_lr=train_cfg.muon_lr,
                min_lr=train_cfg.min_lr,
                warmup_steps=train_cfg.warmup_steps,
                max_steps=train_cfg.max_steps,
            )
            set_optimizers_lr(optimizers, lr, adam_scale=train_cfg.adam_scale)

            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            loss_accum_t = torch.zeros((), device=eff_device, dtype=torch.float32)
            for _ in range(train_cfg.grad_accum_steps):
                tw0 = time.perf_counter()
                x, y, cpack = batcher.next_batch(eff_device)
                queue_wait_acc += time.perf_counter() - tw0
                queue_calls += 1

                with autocast_ctx:
                    _, loss = compiled_model(
                        x, labels=y, count_pack=cpack, return_logits=False
                    )
                    assert loss is not None
                    scaled_loss = loss / train_cfg.grad_accum_steps
                scaled_loss.backward()
                loss_accum_t.add_(loss.detach())

            loss_accum = float((loss_accum_t / train_cfg.grad_accum_steps).item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
            )
            if not math.isfinite(loss_accum) or not math.isfinite(grad_norm):
                raise RuntimeError(
                    f"Instabilidade no step {step}: loss={loss_accum}, grad_norm={grad_norm}"
                )

            for opt in optimizers:
                opt.step()

            tokens_seen += train_cfg.tokens_per_step
            log_tokens += train_cfg.tokens_per_step

            # Logging periódico de treino
            if step % train_cfg.log_interval == 0 or step == start_step + 1 or step == end_step:
                dt = max(1e-6, time.perf_counter() - t_log)
                tok_s = log_tokens / dt
                q_wait_ms = 1000.0 * queue_wait_acc / max(1, queue_calls)
                vram_mib = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
                )
                cf_w = (
                    round(float(model.count_fusion.conf_weight.detach().item()), 4)
                    if model.count_fusion is not None
                    else None
                )
                cf_b = (
                    round(float(model.count_fusion.conf_bias.detach().item()), 4)
                    if model.count_fusion is not None
                    else None
                )
                rec = {
                    "type": "train",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "loss": round(loss_accum, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr_muon": lr,
                    "lr_adam": lr * train_cfg.adam_scale,
                    "tok_per_s": round(tok_s, 1),
                    "queue_wait_ms": round(q_wait_ms, 3),
                    "vram_peak_mib": round(vram_mib, 1),
                    "count_conf_weight": cf_w,
                    "count_conf_bias": cf_b,
                    "elapsed_s": round(time.perf_counter() - t_run, 1),
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(
                    f"step {step:6d}/{train_cfg.max_steps} | tok={tokens_seen / 1e6:7.1f}M | "
                    f"loss={loss_accum:.4f} | gnorm={grad_norm:.2f} | lr={lr:.2e} | "
                    f"{tok_s / 1e3:6.1f}k tok/s | qwait={q_wait_ms:.2f}ms | "
                    f"vram={vram_mib:.0f}MiB",
                    flush=True,
                )
                t_log = time.perf_counter()
                log_tokens = 0
                queue_wait_acc = 0.0
                queue_calls = 0

            # Avaliação periódica em `val.bin` (+ controles causais e domínios)
            is_eval = (step % train_cfg.eval_interval == 0) or (step == end_step)
            is_domain_eval = (step % train_cfg.eval_domain_interval == 0) or (step == end_step)
            if is_eval:
                val_on = evaluate_split_loss(
                    compiled_model,  # type: ignore[arg-type]
                    val_bin,
                    seq_len=train_cfg.seq_len,
                    batch_size=train_cfg.eval_batch_size,
                    num_batches=train_cfg.eval_batches,
                    device=eff_device,
                    autocast_ctx=autocast_ctx,
                    eval_table=eval_table,
                    count_mode="on",
                    count_top_j=train_cfg.count_top_j,
                    count_backoff_alpha=train_cfg.count_backoff_alpha,
                    count_ref_tokens=train_cfg.count_ref_tokens,
                    collect_gate_stats=(eval_table is not None),
                )
                eval_rec: dict = {
                    "type": "eval",
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "val_on": val_on,
                }
                val_loss = val_on["loss"]

                if is_domain_eval:
                    if eval_table is not None:
                        eval_rec["val_off"] = evaluate_split_loss(
                            compiled_model,  # type: ignore[arg-type]
                            val_bin,
                            seq_len=train_cfg.seq_len,
                            batch_size=train_cfg.eval_batch_size,
                            num_batches=max(4, train_cfg.eval_batches // 2),
                            device=eff_device,
                            autocast_ctx=autocast_ctx,
                            eval_table=eval_table,
                            count_mode="off",
                        )
                        eval_rec["val_shuffled"] = evaluate_split_loss(
                            compiled_model,  # type: ignore[arg-type]
                            val_bin,
                            seq_len=train_cfg.seq_len,
                            batch_size=train_cfg.eval_batch_size,
                            num_batches=max(4, train_cfg.eval_batches // 2),
                            device=eff_device,
                            autocast_ctx=autocast_ctx,
                            eval_table=eval_table,
                            count_mode="shuffled",
                            count_top_j=train_cfg.count_top_j,
                            count_backoff_alpha=train_cfg.count_backoff_alpha,
                            count_ref_tokens=train_cfg.count_ref_tokens,
                        )
                    domains_out: dict[str, dict] = {}
                    for dom_name, fname in _VAL_DOMAIN_FILES:
                        dp = train_cfg.shards_dir / fname
                        if dp.exists():
                            domains_out[dom_name] = evaluate_split_loss(
                                compiled_model,  # type: ignore[arg-type]
                                dp,
                                seq_len=train_cfg.seq_len,
                                batch_size=train_cfg.eval_batch_size,
                                num_batches=max(4, train_cfg.eval_batches // 2),
                                device=eff_device,
                                autocast_ctx=autocast_ctx,
                                eval_table=eval_table,
                                count_mode="on",
                                count_top_j=train_cfg.count_top_j,
                                count_backoff_alpha=train_cfg.count_backoff_alpha,
                                count_ref_tokens=train_cfg.count_ref_tokens,
                            )
                    eval_rec["domains"] = domains_out

                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(eval_rec) + "\n")

                extra = ""
                if "val_off" in eval_rec and "val_shuffled" in eval_rec:
                    extra += (
                        f" | off={eval_rec['val_off']['loss']:.4f} "
                        f"| shuf={eval_rec['val_shuffled']['loss']:.4f}"
                    )
                if "alpha_mean" in val_on:
                    extra += f" | alpha={val_on['alpha_mean']:.3f}"
                if "domains" in eval_rec and eval_rec["domains"]:
                    dstr = " ".join(
                        f"{k}={v['loss']:.3f}" for k, v in eval_rec["domains"].items()
                    )
                    extra += f" | {dstr}"
                print(
                    f"  [eval step {step}] val_on={val_loss:.4f} (ppl={val_on['ppl']:.2f}){extra}",
                    flush=True,
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_v2_checkpoint(
                        train_cfg.output_dir / "best.pt",
                        model=model,
                        optimizers=optimizers,
                        step=step,
                        tokens_seen=tokens_seen,
                        best_val_loss=best_val_loss,
                        model_cfg=model_cfg,
                        train_cfg=train_cfg,
                        train_fingerprint=train_fp,
                    )
                last_summary = eval_rec

            # Geração qualitativa periódica (PT-BR + Python)
            if (step % train_cfg.sample_interval == 0 or step == end_step) and tokenizer:
                s_pt = sample_preview_v2(
                    model,
                    tokenizer,
                    "A inteligência artificial no Brasil",
                    device=eff_device,
                    autocast_ctx=autocast_ctx,
                    eval_table=eval_table,
                    max_new_tokens=36,
                )
                s_py = sample_preview_v2(
                    model,
                    tokenizer,
                    "def calcular_media(valores: list[float]) -> float:\n",
                    device=eff_device,
                    autocast_ctx=autocast_ctx,
                    eval_table=eval_table,
                    max_new_tokens=36,
                )
                print(f"  [sample pt] {s_pt!r}", flush=True)
                print(f"  [sample py] {s_py!r}", flush=True)

            # Checkpoint periódico e final:
            # - `latest.pt` atualiza a cada `min(1000, save_interval)` steps (~30 min no 150M)
            #   sobrescrevendo atomicamente o mesmo arquivo (sem crescer uso de disco);
            # - `step_XXXXXX.pt` guarda snapshots permanentes a cada `save_interval` steps.
            latest_interval = min(1000, train_cfg.save_interval)
            is_latest_save = (step % latest_interval == 0) or (step == end_step)
            if is_latest_save:
                save_v2_checkpoint(
                    train_cfg.output_dir / "latest.pt",
                    model=model,
                    optimizers=optimizers,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    train_fingerprint=train_fp,
                )
            if step % train_cfg.save_interval == 0:
                save_v2_checkpoint(
                    train_cfg.output_dir / f"step_{step:06d}.pt",
                    model=model,
                    optimizers=optimizers,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    train_fingerprint=train_fp,
                )

            # Não conta tempo de eval/sample/checkpoint dentro do throughput de treino
            if (
                is_eval
                or is_latest_save
                or (step % train_cfg.sample_interval == 0)
                or (step % train_cfg.save_interval == 0)
            ):
                t_log = time.perf_counter()
                log_tokens = 0
                queue_wait_acc = 0.0
                queue_calls = 0
    finally:
        batcher.close()

    total_elapsed = round(time.perf_counter() - t_run, 1)
    summary = {
        "profile": train_cfg.profile,
        "final_step": end_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": round(best_val_loss, 5),
        "last_eval": last_summary,
        "vram_peak_mib": round(
            torch.cuda.max_memory_allocated() / (1024 * 1024), 1
        )
        if use_cuda
        else 0.0,
        "elapsed_s": total_elapsed,
    }
    (train_cfg.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
