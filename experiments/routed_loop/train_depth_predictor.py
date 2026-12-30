"""Variante E: Mini-Modelo Preditor de `k` (*Oracle Cost-Aware Depth Predictor*).

Treina cabeças MLP leves e desacopladas (`~50k` params, `.detach()`) sobre o checkpoint
congelado da **Variante D** (`k ∈ {1, 2, 3, 4}` + `x0` + 4 adaptadores roteados) para prever,
token a token, o número de voltas `k` que minimiza o custo-benefício:

    J_i(k) = L_i(k) + λ · (k − 1),    k ∈ {1, 2, 3, 4}

Testa **3 formulações** em ambos os pontos de acoplamento (`plugA` = pré-loop camada 2,
`plugB` = pós-volta 1 camada 8):
1. **`hard_ce` / `soft_grpo`:** classificação contra `k*` / `softmax(-J/τ)` (exibe o colapso
   de classe majoritária sob `argmax` puro quando `k=1` domina 50–70% dos tokens!).
2. **`gain_reg` (Regressor de Ganho Marginal — aproximação de utilidade esperada):** uma única
   cabeça MLP prevê diretamente `ΔL̂_k(h)` para `k=2,3,4` (com `ΔL̂_1 = 0`), via Huber loss
   truncada em `[-3, 3]`. Na inferência, para **qualquer** orçamento contínuo `λ` (sem retreinar!),
   escolhe `k̂ = argmin_k (ΔL̂_k(h) + λ · (k − 1))` — eliminando o colapso de classe majoritária
   e gerando uma curva Pareto contínua em `k̄ ∈ [1,0 ; 3,0]`.
   *(Nota teórica: a regra seria estritamente Bayes-ótima sob MSE não truncado com esperanças
   condicionais exatas; Huber + clamp `[-3, 3]` é uma aproximação robusta a outliers. Além disso,
   esta avaliação é **offline** em trajetórias uniformes — use `audit.py` para avaliar o impacto
   em execução adaptativa **mista** real!)*
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_BYTES_PER_TOKEN,
    LAB_MODEL_CFG,
    LAB_SEED,
    LAB_SEQ_LEN,
    LAB_TRAIN_BIN,
    LAB_VAL_BIN,
)
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402

from llama_khaos.model import RMSNorm  # noqa: E402
from llama_khaos.train.dataset import MemmapBatchSampler  # noqa: E402


class DepthPredictorMLP(nn.Module):
    """Mini-MLP desacoplado (`~50k` params) para prever logits ou ganhos `ΔL_k`."""

    def __init__(self, hidden_size: int = 384, mlp_dim: int = 128, out_dim: int = 4) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=1e-5)
        self.fc1 = nn.Linear(hidden_size, mlp_dim, bias=True)
        self.fc2 = nn.Linear(mlp_dim, out_dim, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(h))))


@torch.no_grad()
def extract_oracle_batch(
    model: RoutedLoopLlamaForCausalLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ks: tuple[int, ...] = (1, 2, 3, 4),
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extrai `(h_plugA, h_plugB, losses[B,T,K], entropies[B,T,K])` com o LLM congelado."""
    bsz, seq_len = input_ids.shape
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else nullcontext()
    )
    cos = model.rope_cos[:seq_len]
    sin = model.rope_sin[:seq_len]

    with autocast_ctx:
        x0 = model.embed_tokens(input_ids)
        h_pre = x0
        for layer in model.prelude:
            h_pre = layer(h_pre, cos, sin)

        h_plug_a = h_pre.float().detach()
        h_plug_b: torch.Tensor | None = None

        loss_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []

        if model.universal_first_loop:
            # Em D2 a 1ª volta é universal: computa h_plug_b e kv_caches UMA única vez!
            x1, _ = model.loop_entry(h_pre, x0, torch.zeros(3, device=h_pre.device))
            kv_univ: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(model.recurrent)
            for b_idx, layer in enumerate(model.recurrent):
                x1, kv_out = layer(x1, cos, sin, cached_kv=None)
                if model.share_kv:
                    kv_univ[b_idx] = kv_out
            h_plug_b = x1.float().detach()

            for k in ks:
                x = x1
                k_tensor = torch.full((bsz, seq_len), k, dtype=torch.long, device=x.device)
                for loop_idx in range(1, k):
                    t = loop_idx + 1
                    kf = k_tensor.float()
                    step_feat = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)
                    x, _ = model.loop_entry(x, x0, step_feat)
                    for b_idx, layer in enumerate(model.recurrent):
                        cached = kv_univ[b_idx] if model.share_kv else None
                        x, _ = layer(x, cos, sin, cached_kv=cached)
                if model.depth_norm is not None:
                    x = model.depth_norm(x, k_tensor)
                for layer in model.coda:
                    x = layer(x, cos, sin)
                logits = model.lm_head(model.norm(x)).float()
                tok_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).view(bsz, seq_len)
                log_probs = F.log_softmax(logits, dim=-1)
                ent = -(log_probs.exp() * log_probs).sum(dim=-1)
                loss_list.append(tok_loss)
                ent_list.append(ent)
        else:
            for k in ks:
                x = h_pre
                kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(
                    model.recurrent
                )
                for loop_idx in range(k):
                    t = loop_idx + 1
                    step_feat = torch.tensor(
                        [t / k, 1.0 / k, k / 4.0], device=x.device, dtype=torch.float32
                    )
                    x, _ = model.loop_entry(x, x0, step_feat)
                    for b_idx, layer in enumerate(model.recurrent):
                        cached = kv_caches[b_idx] if (model.share_kv and loop_idx > 0) else None
                        x, kv_out = layer(x, cos, sin, cached_kv=cached)
                        if model.share_kv and loop_idx == 0:
                            kv_caches[b_idx] = kv_out
                    if k == 1 and loop_idx == 0:
                        h_plug_b = x.float().detach()

                for layer in model.coda:
                    x = layer(x, cos, sin)
                logits = model.lm_head(model.norm(x)).float()

                tok_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="none",
                ).view(bsz, seq_len)

                log_probs = F.log_softmax(logits, dim=-1)
                ent = -(log_probs.exp() * log_probs).sum(dim=-1)

                loss_list.append(tok_loss)
                ent_list.append(ent)

    assert h_plug_b is not None
    return h_plug_a, h_plug_b, torch.stack(loss_list, dim=-1), torch.stack(ent_list, dim=-1)


def _summarize_choice(
    losses: torch.Tensor,
    chosen_idx: torch.Tensor,
    ks: tuple[int, ...],
    oracle_idx: torch.Tensor | None = None,
) -> dict:
    """Calcula `val_loss`, `val_ppl`, `bpb`, `mean_k`, histograma `%` e acerto vs oráculo."""
    n = losses.size(0)
    picked_loss = losses[torch.arange(n, device=losses.device), chosen_idx]
    avg_loss = picked_loss.mean().item()
    ppl = math.exp(min(avg_loss, 20.0))
    bpb = avg_loss / (math.log(2.0) * LAB_BYTES_PER_TOKEN)

    ks_t = torch.tensor(ks, dtype=torch.float32, device=losses.device)
    mean_k = ks_t[chosen_idx].mean().item()
    hist = {
        f"k={k}": round(100.0 * (chosen_idx == i).float().mean().item(), 2)
        for i, k in enumerate(ks)
    }
    out = {
        "val_loss": round(avg_loss, 5),
        "val_ppl": round(ppl, 2),
        "bpb": round(bpb, 4),
        "mean_k": round(mean_k, 3),
        "k_pct": hist,
    }
    if oracle_idx is not None:
        out["oracle_acc_pct"] = round(
            100.0 * (chosen_idx == oracle_idx).float().mean().item(), 2
        )
    return out


def _eval_confidence_halting(
    losses: torch.Tensor, entropies: torch.Tensor, ks: tuple[int, ...], target_mean_k: float
) -> dict:
    """Calibra limiar de entropia τ para parar cedo no mesmo `mean_k` alvo."""
    best_entry: dict | None = None
    best_diff = 1e9
    qs = torch.linspace(0.0, 1.0, steps=101, device=losses.device)
    thresholds = torch.quantile(entropies[:, 0], qs)
    n = losses.size(0)
    k_max_idx = len(ks) - 1
    for tau in thresholds:
        chosen = torch.full((n,), k_max_idx, dtype=torch.long, device=losses.device)
        for idx in range(k_max_idx - 1, -1, -1):
            chosen = torch.where(entropies[:, idx] <= tau, torch.full_like(chosen, idx), chosen)
        entry = _summarize_choice(losses, chosen, ks)
        diff = abs(entry["mean_k"] - target_mean_k)
        if diff < best_diff:
            best_diff = diff
            entry["entropy_tau"] = round(tau.item(), 3)
            best_entry = entry
    assert best_entry is not None
    return best_entry


def _eval_random_matched(
    losses: torch.Tensor, pred_idx: torch.Tensor, ks: tuple[int, ...], seed: int
) -> dict:
    """Controle nulo: sorteia k aleatório com exatamente a mesma distribuição empírica."""
    g = torch.Generator().manual_seed(seed)
    probs = torch.tensor(
        [(pred_idx == i).float().mean().item() for i in range(len(ks))], dtype=torch.float32
    )
    rand_idx = torch.multinomial(probs, num_samples=losses.size(0), replacement=True, generator=g)
    return _summarize_choice(losses, rand_idx, ks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Variante E: Mini-MLP Preditor de k.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/experiments/routed_loop_D_varK_x0_muon_fp8/best.pt"),
    )
    parser.add_argument("--share-kv", action="store_true")
    parser.add_argument("--no-share-kv", action="store_true")
    parser.add_argument("--no-depth-norm", action="store_true")
    parser.add_argument("--num-adapters", type=int, default=4)
    parser.add_argument("--adapter-dim", type=int, default=128)
    parser.add_argument(
        "--variant",
        type=str,
        default="D",
        choices=["D", "D2"],
        help="D = baseline Fase 1; D2 = 1ª volta universal + share-kv + DepthNorm.",
    )
    parser.add_argument("--train-batches", type=int, default=400)
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mlp-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=LAB_SEED, help="Seed do treino do preditor E2.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("experiments/routed_loop_E_depth_predictor")
    )
    parser.add_argument(
        "--ckpt-out",
        type=Path,
        default=Path("checkpoints/experiments/routed_loop_E_depth_predictor/mlps.pt"),
    )
    args = parser.parse_args()

    ks = (1, 2, 3, 4)
    k_cost_cpu = torch.tensor([k - 1 for k in ks], dtype=torch.float32)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed(args.seed)

    print(f"=== Variante E (Bayes-Optimal Gain Regressor + Class-Balanced) | {args.ckpt} ===")
    is_d2 = args.variant == "D2"
    model = RoutedLoopLlamaForCausalLM(
        LAB_MODEL_CFG,
        num_adapters=args.num_adapters,
        adapter_dim=args.adapter_dim,
        train_loops=ks,
        eval_loops=2,
        use_x0_inject=True,
        share_kv=(not args.no_share_kv if is_d2 else args.share_kv),
        universal_first_loop=is_d2,
        use_depth_norm=(not args.no_depth_norm if is_d2 else False),
    ).to(args.device)
    ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 2 Regressores de ganho esperado ΔL_k = L(k) - L(1) (k=2,3,4) — 1 para plugA e 1 para plugB!
    # Regra Bayes-ótima na inferência: k̂(h; λ) = argmin_k (ΔL̂_k(h) + λ · (k − 1))
    # + 2 Classificadores balanceados (plugA/plugB) sobre o oráculo λ=0.05 para comparação direta
    reg_mlps = {
        "plugA_gain_reg": DepthPredictorMLP(LAB_MODEL_CFG.hidden_size, args.mlp_dim, 3).to(
            args.device
        ),
        "plugB_gain_reg": DepthPredictorMLP(LAB_MODEL_CFG.hidden_size, args.mlp_dim, 3).to(
            args.device
        ),
    }
    cls_mlps = {
        "plugA_bal_ce": DepthPredictorMLP(LAB_MODEL_CFG.hidden_size, args.mlp_dim, 4).to(
            args.device
        ),
        "plugB_bal_ce": DepthPredictorMLP(LAB_MODEL_CFG.hidden_size, args.mlp_dim, 4).to(
            args.device
        ),
    }
    all_mlps: dict[str, DepthPredictorMLP] = {**reg_mlps, **cls_mlps}
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01)
        for k, m in all_mlps.items()
    }
    k_cost_gpu = k_cost_cpu.to(args.device)
    n_mlp_params = sum(p.numel() for p in reg_mlps["plugB_gain_reg"].parameters())

    total_train_toks = args.train_batches * args.batch_size * LAB_SEQ_LEN
    print(
        f"Treinando 4 cabeças mini-MLP ({n_mlp_params:,} params cada) por {args.train_batches} "
        f"batches ({total_train_toks:,} tokens)..."
    )

    train_sampler = MemmapBatchSampler(LAB_TRAIN_BIN, LAB_SEQ_LEN, seed=args.seed + 77)
    t0 = time.perf_counter()
    for step in range(1, args.train_batches + 1):
        x, y = train_sampler.next_batch(args.batch_size, device=args.device)
        h_a, h_b, losses, _ = extract_oracle_batch(model, x, y, ks=ks, device=args.device)
        h_a_flat = h_a.reshape(-1, h_a.size(-1))
        h_b_flat = h_b.reshape(-1, h_b.size(-1))
        l_flat = losses.reshape(-1, len(ks))  # (N, 4)

        # Alvo do Regressor de Ganho Esperado: ΔL_k = L(k) - L(1) para k = 2, 3, 4 (clamp suave)
        delta_target = (l_flat[:, 1:] - l_flat[:, :1]).clamp(-3.0, 3.0)
        for key, mlp in reg_mlps.items():
            h_in = h_a_flat if key.startswith("plugA") else h_b_flat
            pred_delta = mlp(h_in)
            loss = F.huber_loss(pred_delta, delta_target, delta=0.5)
            opts[key].zero_grad(set_to_none=True)
            loss.backward()
            opts[key].step()

        # Alvo do Classificador Balanceado (pesos inversos à frequência do batch, λ=0.05)
        j05 = l_flat + 0.05 * k_cost_gpu.view(1, -1)
        target_cls = j05.argmin(dim=-1)
        counts = torch.bincount(target_cls, minlength=4).float().clamp(min=1.0)
        cls_w = (counts.sum() / (4.0 * counts)).clamp(max=5.0)
        for key, mlp in cls_mlps.items():
            h_in = h_a_flat if key.startswith("plugA") else h_b_flat
            loss = F.cross_entropy(mlp(h_in), target_cls, weight=cls_w)
            opts[key].zero_grad(set_to_none=True)
            loss.backward()
            opts[key].step()

        if step % 100 == 0 or step == args.train_batches:
            dt = time.perf_counter() - t0
            print(f"  [treino] batch {step:4d}/{args.train_batches} ({dt:.1f}s)", flush=True)

    train_elapsed = time.perf_counter() - t0
    print(f"\nAvaliando fronteira de Pareto em {args.eval_batches} batches fixos de val.bin...")
    val_sampler = MemmapBatchSampler(LAB_VAL_BIN, LAB_SEQ_LEN, seed=LAB_SEED + 10_000)

    all_losses: list[torch.Tensor] = []
    all_ent: list[torch.Tensor] = []
    pred_deltas: dict[str, list[torch.Tensor]] = {k: [] for k in reg_mlps}
    pred_cls: dict[str, list[torch.Tensor]] = {k: [] for k in cls_mlps}
    for m in all_mlps.values():
        m.eval()

    with torch.no_grad():
        for _ in range(args.eval_batches):
            x, y = val_sampler.next_batch(args.batch_size, device=args.device)
            h_a, h_b, losses, ent = extract_oracle_batch(model, x, y, ks=ks, device=args.device)
            h_a_flat = h_a.reshape(-1, h_a.size(-1))
            h_b_flat = h_b.reshape(-1, h_b.size(-1))
            all_losses.append(losses.reshape(-1, len(ks)).cpu())
            all_ent.append(ent.reshape(-1, len(ks)).cpu())
            for k, m in reg_mlps.items():
                h_in = h_a_flat if k.startswith("plugA") else h_b_flat
                pred_deltas[k].append(m(h_in).cpu())
            for k, m in cls_mlps.items():
                h_in = h_a_flat if k.startswith("plugA") else h_b_flat
                pred_cls[k].append(m(h_in).argmax(dim=-1).cpu())

    val_losses = torch.cat(all_losses, dim=0)  # (N_val, 4)
    val_ent = torch.cat(all_ent, dim=0)  # (N_val, 4)
    n_val = val_losses.size(0)

    # 1. Políticas Fixas (k = 1..4)
    fixed_results: dict[str, dict] = {}
    print("\n--- 1. Políticas Fixas (k = 1..4) ---")
    for i, k in enumerate(ks):
        entry = _summarize_choice(val_losses, torch.full((n_val,), i, dtype=torch.long), ks)
        fixed_results[f"k={k}"] = entry
        print(f"  Fixo k={k} | val_loss={entry['val_loss']:.5f} (ppl {entry['val_ppl']:5.2f})")

    # Assimetria pareada k=4 vs k=2 (mais rigorosa que P(L4 > min L), que dá ~75% até em ruído)
    w42 = (val_losses[:, 3] > val_losses[:, 1] + 0.1).float().mean().item()
    b42 = (val_losses[:, 3] < val_losses[:, 1] - 0.1).float().mean().item()
    worse42_pct = round(100.0 * w42, 2)
    better42_pct = round(100.0 * b42, 2)
    print(
        f"  Assimetria k=4 vs k=2: piorou >0.1 nat em {worse42_pct:.2f}% | "
        f"melhorou >0.1 nat em {better42_pct:.2f}%"
    )

    # 2. Curva Pareto contínua do Regressor de Ganho Esperado (sem retreinar!)
    # Varre um slider contínuo de λ para comparar em k̄ ~ 1.15 até 2.80!
    lambda_grid = [0.06, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.005, 0.0]
    pareto_results: dict[str, list[dict]] = {}

    for reg_key in ("plugA_gain_reg", "plugB_gain_reg"):
        p_delta = torch.cat(pred_deltas[reg_key], dim=0)  # (N_val, 3)
        full_delta = torch.cat([torch.zeros((n_val, 1)), p_delta], dim=-1)  # (N_val, 4)
        # Correlação de Pearson entre ΔL̂_2 previsto e ΔL_2 real (mede sinal preditivo puro!)
        real_d2 = val_losses[:, 1] - val_losses[:, 0]
        pred_d2 = p_delta[:, 0]
        corr_d2 = torch.corrcoef(torch.stack([real_d2, pred_d2]))[0, 1].item()

        print(f"\n--- 2. Curva Pareto: {reg_key} (corr(ΔL̂2, ΔL2) = {corr_d2:+.4f}) ---")
        rows: list[dict] = []
        for lam in lambda_grid:
            chosen = (full_delta + lam * k_cost_cpu.view(1, -1)).argmin(dim=-1)
            oracle_idx = (val_losses + lam * k_cost_cpu.view(1, -1)).argmin(dim=-1)
            mlp_e = _summarize_choice(val_losses, chosen, ks, oracle_idx=oracle_idx)
            rand_e = _eval_random_matched(val_losses, chosen, ks, seed=args.seed + int(lam * 1000))
            conf_e = _eval_confidence_halting(val_losses, val_ent, ks, mlp_e["mean_k"])
            ora_e = _summarize_choice(val_losses, oracle_idx, ks)

            d_rand = round(mlp_e["val_loss"] - rand_e["val_loss"], 5)
            d_conf = round(mlp_e["val_loss"] - conf_e["val_loss"], 5)
            row = {
                "lambda": lam,
                "corr_d2": round(corr_d2, 4),
                "mlp": mlp_e,
                "random_same_dist": {
                    "val_loss": rand_e["val_loss"],
                    "val_ppl": rand_e["val_ppl"],
                    "mean_k": rand_e["mean_k"],
                },
                "confidence_halting": {
                    "val_loss": conf_e["val_loss"],
                    "val_ppl": conf_e["val_ppl"],
                    "mean_k": conf_e["mean_k"],
                    "entropy_tau": conf_e["entropy_tau"],
                },
                "oracle": {
                    "val_loss": ora_e["val_loss"],
                    "val_ppl": ora_e["val_ppl"],
                    "mean_k": ora_e["mean_k"],
                },
                "delta_vs_random": d_rand,
                "delta_vs_conf": d_conf,
            }
            rows.append(row)
            print(
                f"  λ={lam:5.3f} | k̄={mlp_e['mean_k']:.3f} | MLP={mlp_e['val_loss']:.5f} "
                f"(Δrand={d_rand:+.5f} | Δconf={d_conf:+.5f}) | "
                f"Ora={ora_e['val_loss']:.5f} (k̄={ora_e['mean_k']:.2f}) | hist={mlp_e['k_pct']}"
            )
        pareto_results[reg_key] = rows

    # 3. Classificadores Balanceados (λ = 0.05)
    bal_results: dict[str, dict] = {}
    oracle_05 = (val_losses + 0.05 * k_cost_cpu.view(1, -1)).argmin(dim=-1)
    print("\n--- 3. Classificadores Balanceados (CE com pesos inversos, alvo λ=0.05) ---")
    for cls_key in ("plugA_bal_ce", "plugB_bal_ce"):
        chosen = torch.cat(pred_cls[cls_key], dim=0)
        mlp_e = _summarize_choice(val_losses, chosen, ks, oracle_idx=oracle_05)
        rand_e = _eval_random_matched(val_losses, chosen, ks, seed=args.seed + 999)
        conf_e = _eval_confidence_halting(val_losses, val_ent, ks, mlp_e["mean_k"])
        d_rand = round(mlp_e["val_loss"] - rand_e["val_loss"], 5)
        d_conf = round(mlp_e["val_loss"] - conf_e["val_loss"], 5)
        bal_results[cls_key] = {
            "mlp": mlp_e,
            "random_same_dist": {"val_loss": rand_e["val_loss"], "mean_k": rand_e["mean_k"]},
            "confidence_halting": {"val_loss": conf_e["val_loss"], "mean_k": conf_e["mean_k"]},
            "delta_vs_random": d_rand,
            "delta_vs_conf": d_conf,
        }
        print(
            f"  [{cls_key:12s}] k̄={mlp_e['mean_k']:.3f} | MLP={mlp_e['val_loss']:.5f} "
            f"(Δrand={d_rand:+.5f} | Δconf={d_conf:+.5f}) | "
            f"acc_k*={mlp_e['oracle_acc_pct']:5.2f}% | hist={mlp_e['k_pct']}"
        )

    summary = {
        "name": "routed_loop_E_depth_predictor",
        "source_ckpt": str(args.ckpt),
        "mlp_params": n_mlp_params,
        "train_batches": args.train_batches,
        "train_tokens": total_train_toks,
        "val_tokens": n_val,
        "train_elapsed_s": round(train_elapsed, 1),
        "k4_vs_k2_worse_gt01_pct": worse42_pct,
        "k4_vs_k2_better_gt01_pct": better42_pct,
        "fixed": fixed_results,
        "pareto_gain_regressor": pareto_results,
        "balanced_classifiers_lam05": bal_results,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.state_dict() for k, v in all_mlps.items()}, args.ckpt_out)
    print(f"\nResumo salvo em: {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
