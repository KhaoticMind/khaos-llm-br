"""Loop de atualização GRPO Offline da `Khaos-v2` (Fase C — `ratio + clip + KL k3`).

Atualiza os pesos do `Khaos-v2` em mini-batches sobre um arquivo `scored.jsonl` gerado nas
Fases A e B, usando as três travas matemáticas do PPO/GRPO:
1. **Importance Sampling:** `ratio = exp(new_logprob - old_logprob)` corrige a mudança de
   pesos entre o momento da geração (`old_logprobs`) e o passo atual de gradiente;
2. **Clipping (`[1 - eps, 1 + eps]`):** zera o gradiente nos tokens em que a política já se
   afastou além da zona segura;
3. **Penalidade KL não-negativa (Schulman k3) contra o modelo SFT congelado** + **freio
   automático (*early stop*)** caso `clip_fraction` ou `kl_mean` ultrapassem o teto seguro.
"""

from __future__ import annotations

import dataclasses
import json
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from khaos_core.memory import CountTable, pack_to_device
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train.sft_trainer import SFTV2Config, save_sft_checkpoint


@dataclass
class GRPOV2Config:
    """Hiperparâmetros explícitos da Fase C (GRPO Offline)."""

    policy_checkpoint: Path
    ref_checkpoint: Path
    output_dir: Path = Path("outputs/grpo/pilot_60m/round_1")
    count_table_path: Path | None = Path("outputs/count_tables/v2/full.npz")

    epochs: int = 1
    micro_batch_size: int = 4
    grad_accum_steps: int = 8
    lr: float = 5e-6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    max_clip_frac: float = 0.25
    max_kl: float = 0.25

    use_bf16: bool = True
    use_count: bool = True
    count_top_j: int = 2
    count_backoff_alpha: float = 0.4
    count_ref_tokens: float = 1_000_000_000.0
    pad_id: int = 2
    seed: int = 42
    device: str = "cuda"

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for k in ("policy_checkpoint", "ref_checkpoint", "output_dir", "count_table_path"):
            if d[k] is not None:
                d[k] = str(d[k])
        return d


@dataclass
class GRPOSample:
    """Um par `(prompt_ids, response_ids, old_logprobs, advantage)` pronto para treino."""

    prompt_ids: list[int]
    response_ids: list[int]
    old_logprobs: list[float]
    advantage: float


def load_scored_grpo_samples(scored_path: Path, max_seq_len: int) -> list[GRPOSample]:
    """Lê `scored.jsonl` da Fase B e achata em amostras válidas com `|advantage| > 0`."""
    samples: list[GRPOSample] = []
    with scored_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            grp = json.loads(line)
            p_ids = [int(t) for t in grp["prompt_ids"]]
            for r in grp["responses"]:
                r_ids = [int(t) for t in r["response_ids"]]
                old_lps = [float(v) for v in r["old_logprobs"]]
                adv = float(r.get("advantage", 0.0))
                if not r_ids or len(r_ids) != len(old_lps) or abs(adv) < 1e-6:
                    continue
                if len(p_ids) + len(r_ids) > max_seq_len + 1:
                    continue
                samples.append(
                    GRPOSample(
                        prompt_ids=p_ids,
                        response_ids=r_ids,
                        old_logprobs=old_lps,
                        advantage=adv,
                    )
                )
    return samples


def _collate_grpo_batch(
    batch: list[GRPOSample],
    *,
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Empacota micro-batch GRPO com máscaras apenas nos tokens da resposta."""
    seqs = [s.prompt_ids + s.response_ids for s in batch]
    max_len = max(len(seq) - 1 for seq in seqs)
    bsz = len(batch)

    x = torch.full((bsz, max_len), fill_value=pad_id, dtype=torch.long)
    y = torch.zeros((bsz, max_len), dtype=torch.long)
    resp_mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    old_lps = torch.zeros((bsz, max_len), dtype=torch.float32)
    advs = torch.tensor([s.advantage for s in batch], dtype=torch.float32)

    for i, (s, seq) in enumerate(zip(batch, seqs, strict=True)):
        seq_len = len(seq) - 1
        x[i, :seq_len] = torch.tensor(seq[:-1], dtype=torch.long)
        y[i, :seq_len] = torch.tensor(seq[1:], dtype=torch.long)
        r_start = len(s.prompt_ids) - 1
        r_end = r_start + len(s.response_ids)
        resp_mask[i, r_start:r_end] = 1.0
        old_lps[i, r_start:r_end] = torch.tensor(s.old_logprobs, dtype=torch.float32)

    return (
        x.to(device),
        y.to(device),
        resp_mask.to(device),
        old_lps.to(device),
        advs.to(device),
    )


def _gather_token_logprobs(
    model: KhaosV2ForCausalLM,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    cpack,
    autocast_ctx,
) -> torch.Tensor:
    with autocast_ctx:
        logits, _ = model(x, count_pack=cpack)
    lp = F.log_softmax(logits.float(), dim=-1)
    return lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def grpo_train_v2(
    samples: list[GRPOSample],
    cfg: GRPOV2Config,
) -> dict[str, object]:
    """Executa a Fase C do GRPO Offline com clipping PPO, KL k3 e early-stop automático."""
    if not samples:
        raise ValueError("Nenhuma amostra GRPO válida encontrada.")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    eff_device = cfg.device if use_cuda else "cpu"
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_cuda and cfg.use_bf16)
        else nullcontext()
    )

    pol_ckpt = torch.load(cfg.policy_checkpoint, map_location="cpu", weights_only=False)
    model_cfg = KhaosV2Config.from_dict(pol_ckpt["model_config"])
    # Em GRPO/PPO, desligamos `count_table_dropout` na política para que `new_lps`,
    # `old_logprobs` e `ref_lps` avaliem exatamente o mesmo grafo determinístico (evita
    # picos artificiais de KL/gradiente quando COUNT cai aleatoriamente só na política).
    pol_model_cfg = dataclasses.replace(model_cfg, count_table_dropout=0.0)
    policy = KhaosV2ForCausalLM(pol_model_cfg)
    policy.load_state_dict(pol_ckpt["model_state_dict"], strict=True)
    policy = policy.to(eff_device)

    ref_ckpt = torch.load(cfg.ref_checkpoint, map_location="cpu", weights_only=False)
    ref_model = KhaosV2ForCausalLM(KhaosV2Config.from_dict(ref_ckpt["model_config"]))
    ref_model.load_state_dict(ref_ckpt["model_state_dict"], strict=True)
    ref_model = ref_model.to(
        eff_device, dtype=(torch.bfloat16 if (use_cuda and cfg.use_bf16) else torch.float32)
    ).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    table: CountTable | None = None
    if (
        cfg.use_count
        and model_cfg.count_injection != "none"
        and cfg.count_table_path is not None
        and Path(cfg.count_table_path).exists()
    ):
        table = CountTable.load(Path(cfg.count_table_path))

    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
        fused=use_cuda,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = cfg.output_dir / "metrics.jsonl"

    global_step = 0
    early_stopped = False
    stop_reason = ""
    t0 = time.perf_counter()
    policy.train()

    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(samples)).tolist()
        mbs = [
            order[i : i + cfg.micro_batch_size]
            for i in range(0, len(order), cfg.micro_batch_size)
        ]

        idx = 0
        while idx < len(mbs):
            chunk = mbs[idx : idx + cfg.grad_accum_steps]
            idx += len(chunk)
            n_acc = len(chunk)
            global_step += 1

            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            kl_acc = 0.0
            clip_acc = 0.0

            for mb_idx in chunk:
                batch = [samples[k] for k in mb_idx]
                x, y, mask, old_lps, advs = _collate_grpo_batch(
                    batch, pad_id=cfg.pad_id, device=eff_device
                )
                cpack = None
                if table is not None:
                    x_u16 = x.detach().cpu().numpy().astype(np.uint16, copy=False)
                    raw = table.lookup_batch(
                        x_u16,
                        top_j=cfg.count_top_j,
                        backoff_alpha=cfg.count_backoff_alpha,
                        normalize_conf=True,
                        ref_tokens=cfg.count_ref_tokens,
                    )
                    cpack = pack_to_device(raw, eff_device, mode="on")

                new_lps = _gather_token_logprobs(
                    policy, x, y, cpack=cpack, autocast_ctx=autocast_ctx
                )
                with torch.no_grad():
                    ref_lps = _gather_token_logprobs(
                        ref_model, x, y, cpack=cpack, autocast_ctx=autocast_ctx
                    )

                log_ratio = (new_lps - old_lps).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_2d = advs.unsqueeze(1)
                surr1 = ratio * adv_2d
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_2d
                pg_loss_tok = -torch.minimum(surr1, surr2)

                # Estimador KL não-negativo de Schulman (k3): exp(ref - new) - (ref - new) - 1
                diff_ref = (ref_lps - new_lps).clamp(-10.0, 10.0)
                kl_tok = torch.exp(diff_ref) - diff_ref - 1.0

                denom = mask.sum().clamp_min(1.0)
                mb_loss = ((pg_loss_tok + cfg.kl_beta * kl_tok) * mask).sum() / denom
                (mb_loss / n_acc).backward()

                with torch.no_grad():
                    clipped = ((ratio - 1.0).abs() > cfg.clip_eps).float()
                    loss_acc += float(mb_loss.item()) / n_acc
                    kl_acc += float((kl_tok * mask).sum().item() / denom.item()) / n_acc
                    clip_acc += float((clipped * mask).sum().item() / denom.item()) / n_acc

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip).item()
            )
            optimizer.step()

            rec = {
                "step": global_step,
                "epoch": epoch,
                "loss": round(loss_acc, 5),
                "kl_mean": round(kl_acc, 5),
                "clip_frac": round(clip_acc, 4),
                "grad_norm": round(grad_norm, 4),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if global_step == 1 or global_step % 10 == 0:
                print(
                    f"[grpo ep {epoch} | step {global_step:4d}] loss={loss_acc:+.4f} | "
                    f"kl={kl_acc:.4f} | clip={100 * clip_acc:.1f}% | gnorm={grad_norm:.2f}",
                    flush=True,
                )

            if global_step >= 5 and (clip_acc > cfg.max_clip_frac or kl_acc > cfg.max_kl):
                early_stopped = True
                stop_reason = f"clip={clip_acc:.3f}, kl={kl_acc:.3f}"
                print(f"  [early-stop GRPO] {stop_reason}", flush=True)
                break
        if early_stopped:
            break

    # Salva checkpoint no mesmo formato compatível com SFT/eval_pilot/generate
    dummy_sft = SFTV2Config(
        base_checkpoint=cfg.policy_checkpoint,
        output_dir=cfg.output_dir,
    )
    save_sft_checkpoint(
        cfg.output_dir / "best.pt",
        model=policy,
        step=global_step,
        epoch=cfg.epochs,
        tokens_seen=int(pol_ckpt.get("tokens_seen", 0)),
        best_val_loss=float(pol_ckpt.get("best_val_loss", float("nan"))),
        model_cfg=model_cfg,
        sft_cfg=dummy_sft,
    )
    summary = {
        "steps": global_step,
        "num_samples": len(samples),
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "config": cfg.to_dict(),
    }
    (cfg.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
