"""Loop oficial de SFT da `Khaos-v2` (`AdamW bf16` + `COUNT=ON` + máscara `-100`).

Decisões técnicas específicas da `Khaos-v2`:
- **Sem FP8 no SFT:** o ajuste fino usa `LR` baixo (`2e-5`–`5e-5`) e orçamento curto
  (`20M–80M` tokens em 1–3 épocas), onde `bf16` puro + `AdamW` evita ruído de quantização
  e preserva melhor o conhecimento do pré-treino.
- **`COUNT=ON` com `full.npz` e `table_dropout=0.15`:** como `full.npz` vem do corpus de
  pré-treino (e não do corpus SFT), não há vazamento; manter o cartucho ativo com 15% de
  *table dropout* adapta o *gate* `α` ao estilo de chat/código sem colapsar `COUNT=OFF`.
- **Checkpoints compatíveis:** salva `best.pt` e `latest.pt` no mesmo formato exato do
  pré-treino (`model_config`, `model_state_dict`, `step`, `tokens_seen`, `best_val_loss`),
  prontos para `KhaosV2Backend`, `scripts/v2/eval_pilot.py` e `scripts/v2/generate.py`.
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from khaos_core.memory import CountTable, pack_to_device
from khaos_core.optim import get_cosine_lr
from khaos_core.sft.chat_format import DEFAULT_SYSTEM_PROMPT, format_chat_prompt
from khaos_core.sft.dataset import (
    SFTExample,
    build_length_grouped_order,
    collate_sft_batch,
)
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train.trainer import sample_preview_v2


@dataclass
class SFTV2Config:
    """Hiperparâmetros explícitos do SFT da `Khaos-v2`."""

    base_checkpoint: Path
    output_dir: Path = Path("outputs/sft/pilot_60m")
    tokenizer_path: Path = Path("outputs/tokenizers/khaos_v2_32k/tokenizer.json")
    count_table_path: Path | None = Path("outputs/count_tables/v2/full.npz")

    epochs: int = 2
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    max_lr: float = 5e-5
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    use_bf16: bool = True
    use_count: bool = True
    count_table_dropout: float = 0.15
    count_top_j: int = 2
    count_backoff_alpha: float = 0.4
    count_ref_tokens: float = 1_000_000_000.0

    log_interval: int = 50
    eval_interval: int = 250
    eval_max_batches: int = 64
    seed: int = 42
    device: str = "cuda"

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for k in ("base_checkpoint", "output_dir", "tokenizer_path", "count_table_path"):
            if d[k] is not None:
                d[k] = str(d[k])
        return d


def _lookup_sft_count_pack(
    table: CountTable | None,
    x: torch.Tensor,
    *,
    device: str,
    top_j: int,
    backoff_alpha: float,
    ref_tokens: float,
    mode: str = "on",
):
    if table is None or mode == "off":
        return None
    x_u16 = x.detach().cpu().numpy().astype(np.uint16, copy=False)
    raw = table.lookup_batch(
        x_u16,
        top_j=top_j,
        backoff_alpha=backoff_alpha,
        normalize_conf=True,
        ref_tokens=ref_tokens,
    )
    return pack_to_device(raw, device, mode=mode)


@torch.no_grad()
def evaluate_sft_loss(
    model: KhaosV2ForCausalLM,
    val_examples: list[SFTExample],
    *,
    pad_id: int,
    batch_size: int,
    max_batches: int,
    device: str,
    autocast_ctx,
    count_table: CountTable | None,
    count_mode: str = "on",
    count_top_j: int = 2,
    count_backoff_alpha: float = 0.4,
    count_ref_tokens: float = 1_000_000_000.0,
) -> dict[str, float]:
    """Avalia `val_loss` ponderada por número de tokens supervisionados (`y != -100`)."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_sup = 0
    n_batches = 0

    for start in range(0, len(val_examples), batch_size):
        if n_batches >= max_batches:
            break
        batch = val_examples[start : start + batch_size]
        x, y = collate_sft_batch(batch, pad_id=pad_id, device=device)
        sup_tokens = int((y != -100).sum().item())
        if sup_tokens == 0:
            continue
        cpack = _lookup_sft_count_pack(
            count_table,
            x,
            device=device,
            top_j=count_top_j,
            backoff_alpha=count_backoff_alpha,
            ref_tokens=count_ref_tokens,
            mode=count_mode,
        )
        with autocast_ctx:
            _, loss = model(x, labels=y, count_pack=cpack)
        assert loss is not None
        total_nll += float(loss.item()) * sup_tokens
        total_sup += sup_tokens
        n_batches += 1

    if was_training:
        model.train()

    mean_loss = total_nll / max(total_sup, 1)
    return {
        "loss": round(mean_loss, 5),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "supervised_tokens": total_sup,
    }


def save_sft_checkpoint(
    path: Path,
    *,
    model: KhaosV2ForCausalLM,
    step: int,
    epoch: int,
    tokens_seen: int,
    best_val_loss: float,
    model_cfg: KhaosV2Config,
    sft_cfg: SFTV2Config,
) -> None:
    """Grava checkpoint SFT de forma atômica, compatível com `KhaosV2Backend` e `generate.py`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "step": step,
        "epoch": epoch,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg.to_dict(),
        "sft_config": sft_cfg.to_dict(),
        "train_config": {"profile": f"{sft_cfg.output_dir.name}", "stage": "sft"},
        "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def sft_train_v2(
    train_examples: list[SFTExample],
    val_examples: list[SFTExample],
    sft_cfg: SFTV2Config,
    *,
    tokenizer: Tokenizer,
    data_stats: dict[str, object] | None = None,
) -> dict[str, object]:
    """Executa o loop completo de SFT da `Khaos-v2` a partir de um checkpoint base."""
    torch.manual_seed(sft_cfg.seed)
    np.random.seed(sft_cfg.seed)
    rng = np.random.default_rng(sft_cfg.seed)

    use_cuda = sft_cfg.device.startswith("cuda") and torch.cuda.is_available()
    eff_device = sft_cfg.device if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.manual_seed_all(sft_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    ckpt = torch.load(sft_cfg.base_checkpoint, map_location="cpu", weights_only=False)
    model_cfg = replace(
        KhaosV2Config.from_dict(ckpt["model_config"]),
        count_table_dropout=float(sft_cfg.count_table_dropout),
    )

    model = KhaosV2ForCausalLM(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(eff_device)

    count_table: CountTable | None = None
    if (
        sft_cfg.use_count
        and model_cfg.count_injection != "none"
        and sft_cfg.count_table_path is not None
        and Path(sft_cfg.count_table_path).exists()
    ):
        count_table = CountTable.load(Path(sft_cfg.count_table_path))

    pad_id = tokenizer.token_to_id("<|pad|>")
    pad_id = 2 if pad_id is None else int(pad_id)

    # AdamW separado: weight_decay apenas em matrizes >= 2D (nunca em RMSNorm/escalares)
    decay_params = []
    no_decay_params = []
    seen: set[int] = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": sft_cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=sft_cfg.max_lr,
        betas=(0.9, 0.95),
        fused=use_cuda,
    )

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_cuda and sft_cfg.use_bf16)
        else nullcontext()
    )

    micro_batches_per_epoch = math.ceil(len(train_examples) / sft_cfg.micro_batch_size)
    steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / sft_cfg.grad_accum_steps))
    total_steps = steps_per_epoch * sft_cfg.epochs
    warmup_steps = max(1, int(total_steps * sft_cfg.warmup_ratio))
    min_lr = sft_cfg.max_lr * sft_cfg.min_lr_ratio

    sft_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = sft_cfg.output_dir / "metrics.jsonl"
    meta = {
        "base_checkpoint": str(sft_cfg.base_checkpoint),
        "base_step": int(ckpt.get("step", 0)),
        "base_tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "num_parameters": model.num_parameters(),
        "model_config": model_cfg.to_dict(),
        "sft_config": sft_cfg.to_dict(),
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "has_count_table": count_table is not None,
        "data_stats": data_stats or {},
    }
    (sft_cfg.output_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"=== Khaos-v2 SFT | out={sft_cfg.output_dir} ===", flush=True)
    print(
        f"  base={sft_cfg.base_checkpoint.name} (step={ckpt.get('step', 0)}) | "
        f"params={model.num_parameters():,} | device={eff_device} | bf16={sft_cfg.use_bf16} | "
        f"count={count_table is not None}",
        flush=True,
    )
    print(
        f"  train={len(train_examples):,} | val={len(val_examples):,} | "
        f"epochs={sft_cfg.epochs} | steps={total_steps:,} | lr={sft_cfg.max_lr:.1e}",
        flush=True,
    )

    # Avaliação inicial (passo 0, antes de mexer nos pesos)
    val0_on = evaluate_sft_loss(
        model,
        val_examples,
        pad_id=pad_id,
        batch_size=sft_cfg.micro_batch_size,
        max_batches=sft_cfg.eval_max_batches,
        device=eff_device,
        autocast_ctx=autocast_ctx,
        count_table=count_table,
        count_mode="on",
        count_top_j=sft_cfg.count_top_j,
        count_backoff_alpha=sft_cfg.count_backoff_alpha,
        count_ref_tokens=sft_cfg.count_ref_tokens,
    )
    val0_off = (
        evaluate_sft_loss(
            model,
            val_examples,
            pad_id=pad_id,
            batch_size=sft_cfg.micro_batch_size,
            max_batches=max(8, sft_cfg.eval_max_batches // 2),
            device=eff_device,
            autocast_ctx=autocast_ctx,
            count_table=count_table,
            count_mode="off",
        )
        if count_table is not None
        else None
    )
    print(
        f"  [eval step 0] val_sft_on={val0_on['loss']:.4f} (ppl={val0_on['ppl']:.2f})"
        + (f" | val_sft_off={val0_off['loss']:.4f}" if val0_off else ""),
        flush=True,
    )
    with metrics_path.open("a", encoding="utf-8") as mf:
        rec0 = {"type": "eval", "step": 0, "epoch": 0, "val_on": val0_on, "val_off": val0_off}
        mf.write(json.dumps(rec0) + "\n")

    best_val_loss = float("inf")
    global_step = 0
    tokens_seen = 0
    last_eval: dict[str, object] = {"val_on": val0_on, "val_off": val0_off}
    t_run = time.perf_counter()
    t_log = t_run
    log_tokens = 0

    model.train()
    for epoch in range(1, sft_cfg.epochs + 1):
        order = build_length_grouped_order(train_examples, sft_cfg.micro_batch_size, rng)
        micro_batches = [
            order[i : i + sft_cfg.micro_batch_size]
            for i in range(0, len(order), sft_cfg.micro_batch_size)
        ]

        idx_mb = 0
        while idx_mb < len(micro_batches):
            global_step += 1
            lr = get_cosine_lr(
                global_step,
                warmup_steps=warmup_steps,
                max_steps=total_steps,
                max_lr=sft_cfg.max_lr,
                min_lr=min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            chunk_mbs = micro_batches[idx_mb : idx_mb + sft_cfg.grad_accum_steps]
            idx_mb += len(chunk_mbs)
            n_acc = len(chunk_mbs)
            loss_accum = 0.0

            for mb_indices in chunk_mbs:
                batch = [train_examples[k] for k in mb_indices]
                x, y = collate_sft_batch(batch, pad_id=pad_id, device=eff_device)
                cpack = _lookup_sft_count_pack(
                    count_table,
                    x,
                    device=eff_device,
                    top_j=sft_cfg.count_top_j,
                    backoff_alpha=sft_cfg.count_backoff_alpha,
                    ref_tokens=sft_cfg.count_ref_tokens,
                    mode="on",
                )
                with autocast_ctx:
                    _, loss = model(x, labels=y, count_pack=cpack)
                assert loss is not None
                (loss / n_acc).backward()
                loss_accum += float(loss.item()) / n_acc
                n_tok = int(x.numel())
                tokens_seen += n_tok
                log_tokens += n_tok

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), sft_cfg.grad_clip).item()
            )
            optimizer.step()

            if (
                global_step == 1
                or global_step % sft_cfg.log_interval == 0
                or global_step == total_steps
            ):
                dt = max(time.perf_counter() - t_log, 1e-6)
                tok_s = log_tokens / dt
                vram_mib = (
                    torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
                )
                rec = {
                    "type": "train",
                    "step": global_step,
                    "epoch": epoch,
                    "tokens_seen": tokens_seen,
                    "loss": round(loss_accum, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tok_per_s": round(tok_s, 1),
                    "vram_peak_mib": round(vram_mib, 1),
                    "elapsed_s": round(time.perf_counter() - t_run, 1),
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")
                print(
                    f"[ep {epoch}/{sft_cfg.epochs} | step {global_step:5d}/{total_steps}] "
                    f"loss={loss_accum:.4f} | gnorm={grad_norm:.2f} | lr={lr:.2e} | "
                    f"{tok_s / 1e3:5.1f}k tok/s | vram={vram_mib:.0f}MiB",
                    flush=True,
                )
                t_log = time.perf_counter()
                log_tokens = 0

            is_eval = (global_step % sft_cfg.eval_interval == 0) or (global_step == total_steps)
            if is_eval:
                val_on = evaluate_sft_loss(
                    model,
                    val_examples,
                    pad_id=pad_id,
                    batch_size=sft_cfg.micro_batch_size,
                    max_batches=sft_cfg.eval_max_batches,
                    device=eff_device,
                    autocast_ctx=autocast_ctx,
                    count_table=count_table,
                    count_mode="on",
                    count_top_j=sft_cfg.count_top_j,
                    count_backoff_alpha=sft_cfg.count_backoff_alpha,
                    count_ref_tokens=sft_cfg.count_ref_tokens,
                )
                val_off = (
                    evaluate_sft_loss(
                        model,
                        val_examples,
                        pad_id=pad_id,
                        batch_size=sft_cfg.micro_batch_size,
                        max_batches=max(8, sft_cfg.eval_max_batches // 2),
                        device=eff_device,
                        autocast_ctx=autocast_ctx,
                        count_table=count_table,
                        count_mode="off",
                    )
                    if count_table is not None
                    else None
                )
                eval_rec = {
                    "type": "eval",
                    "step": global_step,
                    "epoch": epoch,
                    "tokens_seen": tokens_seen,
                    "val_on": val_on,
                    "val_off": val_off,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(eval_rec) + "\n")
                print(
                    f"  [eval step {global_step}] val_sft_on={val_on['loss']:.4f} "
                    f"(ppl={val_on['ppl']:.2f})"
                    + (f" | val_sft_off={val_off['loss']:.4f}" if val_off else ""),
                    flush=True,
                )
                if val_on["loss"] <= best_val_loss:
                    best_val_loss = val_on["loss"]
                    save_sft_checkpoint(
                        sft_cfg.output_dir / "best.pt",
                        model=model,
                        step=global_step,
                        epoch=epoch,
                        tokens_seen=tokens_seen,
                        best_val_loss=best_val_loss,
                        model_cfg=model_cfg,
                        sft_cfg=sft_cfg,
                    )
                last_eval = eval_rec
                t_log = time.perf_counter()
                log_tokens = 0

    save_sft_checkpoint(
        sft_cfg.output_dir / "latest.pt",
        model=model,
        step=global_step,
        epoch=sft_cfg.epochs,
        tokens_seen=tokens_seen,
        best_val_loss=best_val_loss,
        model_cfg=model_cfg,
        sft_cfg=sft_cfg,
    )

    # Preview rápido de chat ao final do treino
    preview_prompt = format_chat_prompt(
        [{"role": "user", "content": "Explique em duas frases o que é a fotossíntese."}],
        default_system_prompt=DEFAULT_SYSTEM_PROMPT,
        add_generation_prompt=True,
    )
    sample_chat = sample_preview_v2(
        model,
        tokenizer,
        preview_prompt,
        device=eff_device,
        autocast_ctx=autocast_ctx,
        eval_table=count_table,
        max_new_tokens=64,
        temperature=0.4,
    )
    print(f"  [chat preview] {sample_chat!r}", flush=True)

    summary = {
        "base_checkpoint": str(sft_cfg.base_checkpoint),
        "final_step": global_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": round(best_val_loss, 5),
        "last_eval": last_eval,
        "chat_preview": sample_chat,
        "elapsed_s": round(time.perf_counter() - t_run, 1),
    }
    (sft_cfg.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
