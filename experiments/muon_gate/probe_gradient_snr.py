"""Experimento M1 — SNR Real do Espectro Singular de Gradientes (100% CPU-safe).

Mede empiricamente, em pesos REAIS congelados (sem simulação sintética!), se as menores
direções singulares (cauda do espectro) realmente carregam majoritariamente chiado de
amostragem de mini-lote, e se o pré-filtro espectral do `Muon-Gate` aumenta o alinhamento
da atualização Newton-Schulz com o gradiente populacional de referência (`G_oracle`).

Métricas calculadas em matrizes 2D das camadas ocultas:
1. **Acordo singular entre lotes independentes (`r_i = u_iᵀ G_B v_i / σ_i`):**
   - `r_i ≈ 1,0` → direção persistente (sinal real);
   - `r_i ≈ 0,0` → direção não-reprodutível entre lotes (chiado puro de amostragem).
   Agregado por faixas do espectro: `Top 10%`, `10–25%`, `25–50%`, `50–75%`, `Cauda 25%`.
2. **Alinhamento com o gradiente populacional (`G_oracle`, média de M lotes independentes):**
   - Compara `cos(NS(G_batch), G_oracle)` para `Muon (β=0)`, `Muon-Gate (β=0,5, p=1)`,
     `Muon-Gate (β=1,0, p=1)` e `Muon-Gate (β=1,0, p=2)` (e também usando momentum acumulado!).

Uso (100% em CPU, sem tocar na GPU!):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -u experiments/muon_gate/probe_gradient_snr.py \\
        --ckpt checkpoints/experiments/muon_fp8/best.pt \\
        --out experiments/muon_gate/m1_gradient_snr_llm22m.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_MODEL_CFG,
    LAB_SEQ_LEN,
    LAB_TRAIN_BIN,
)

from llama_khaos.model import LlamaForCausalLM  # noqa: E402
from llama_khaos.train.dataset import MemmapBatchSampler  # noqa: E402


def _collect_2d_grads(
    model: LlamaForCausalLM,
    sampler: MemmapBatchSampler,
    batch_size: int,
    grad_accum: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """Calcula 1 gradiente médio de `batch_size * grad_accum` sequências sem alterar pesos."""
    model.zero_grad(set_to_none=True)
    for _ in range(grad_accum):
        x, y = sampler.next_batch(batch_size, device=device)
        _, loss = model(x, targets=y)
        assert loss is not None
        (loss / grad_accum).backward()

    grads: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.grad is not None and p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            grads[name] = p.grad.detach().float().cpu().clone()
    return grads


def _spectrum_agreement(g_a: torch.Tensor, g_b: torch.Tensor) -> dict[str, float]:
    """Calcula `r_i = (u_iᵀ G_B v_i) / σ_i` agregado em 5 faixas do espectro singular."""
    u, s, vh = torch.linalg.svd(g_a, full_matrices=False)
    # Projeção diagonal u_iᵀ G_B v_i = sum_j (u_iᵀ G_B)_j * v_i_j
    proj = ((u.T @ g_b) * vh).sum(dim=1)
    r = proj / s.clamp(min=1e-12)
    n = r.numel()

    def _slice_mean(lo: float, hi: float) -> float:
        i0 = int(lo * n)
        i1 = max(i0 + 1, int(hi * n))
        return float(r[i0:i1].mean().item())

    return {
        "top_10pct": _slice_mean(0.00, 0.10),
        "p10_25pct": _slice_mean(0.10, 0.25),
        "p25_50pct": _slice_mean(0.25, 0.50),
        "p50_75pct": _slice_mean(0.50, 0.75),
        "tail_25pct": _slice_mean(0.75, 1.00),
        "sigma_ratio_top10_vs_tail25": float(
            (s[: max(1, int(0.10 * n))].mean() / s[int(0.75 * n) :].mean().clamp(min=1e-12)).item()
        ),
    }


def _ns5_fast(
    g: torch.Tensor,
    beta_gate: float = 0.0,
    gate_power: int = 1,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Newton-Schulz em float32 (AVX2 rápido em CPU, mesma matemática do pré-filtro espectral)."""
    a, b, c = 3.4445, -4.775, 2.0315
    x = g.float().clone()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x.div_(x.norm().clamp(min=eps))
    if beta_gate > 0.0:
        a0 = x @ x.T
        x_pow = a0 @ x
        for _ in range(max(0, gate_power - 1)):
            x_pow = a0 @ x_pow
        x_pow.div_(x_pow.norm().clamp(min=eps))
        x = (1.0 - beta_gate) * x + beta_gate * x_pow
        x.div_(x.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = x @ x.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_update, x, beta=a)
    return x.T if transposed else x


def _effective_rank(mat: torch.Tensor) -> float:
    """Rank efetivo de Roy & Vetterli (2007): `exp(H(p))`, com `p_i = σ_i / Σ σ_j`."""
    s = torch.linalg.svdvals(mat.float())
    s_sum = s.sum().clamp(min=1e-12)
    p = (s / s_sum).clamp(min=1e-12)
    entropy = -(p * p.log()).sum()
    return float(entropy.exp().item())


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float((af @ bf) / (af.norm() * bf.norm()).clamp(min=1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experimento M1: SNR real do espectro de gradientes."
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/experiments/muon_fp8/best.pt"),
        help="Checkpoint real congelado do Llama-Khaos 22M (ignorado com --init-only).",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Avalia no passo 0 (inicialização aleatória, sem carregar checkpoint).",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Micro-batch em CPU (padrão: 4).")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Passos de acumulação por mini-lote (4×4×1024 = 16.384 tokens/lote).",
    )
    parser.add_argument(
        "--num-batches",
        type=int,
        default=8,
        help="Total de mini-lotes independentes (metade para pares A/B, todos para G_oracle).",
    )
    parser.add_argument("--seq-len", type=int, default=LAB_SEQ_LEN)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/muon_gate/m1_gradient_snr_llm22m.json"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== Experimento M1: SNR Real do Espectro Singular ({args.device}) ===", flush=True)
    print(f"  Checkpoint: {args.ckpt}", flush=True)
    print(
        f"  Lotes: {args.num_batches} × ({args.batch_size}×{args.grad_accum}×{args.seq_len} = "
        f"{args.batch_size * args.grad_accum * args.seq_len:,} tokens/lote)",
        flush=True,
    )

    torch.manual_seed(42)
    model = LlamaForCausalLM(LAB_MODEL_CFG).to(args.device)
    ckpt_label = "step_0_random_init"
    if not args.init_only:
        blob = torch.load(args.ckpt, map_location=args.device, weights_only=True)
        model.load_state_dict(blob["model_state_dict"])
        ckpt_label = str(args.ckpt)
    model.eval()

    sampler = MemmapBatchSampler(LAB_TRAIN_BIN, args.seq_len, seed=777)
    batch_grads: list[dict[str, torch.Tensor]] = []
    for i in range(args.num_batches):
        tb = time.perf_counter()
        g = _collect_2d_grads(model, sampler, args.batch_size, args.grad_accum, args.device)
        batch_grads.append(g)
        dt_b = time.perf_counter() - tb
        print(
            f"  [lote {i + 1:2d}/{args.num_batches}] gradientes coletados ({dt_b:.1f}s)",
            flush=True,
        )

    layer_names = sorted(batch_grads[0].keys())
    print(f"  Analisando SVD e alinhamento em {len(layer_names)} matrizes 2D...", flush=True)

    # 1. Acordo singular entre pares independentes (G_0 vs G_1, G_2 vs G_3, ...)
    bands = (
        "top_10pct",
        "p10_25pct",
        "p25_50pct",
        "p50_75pct",
        "tail_25pct",
        "sigma_ratio_top10_vs_tail25",
    )
    band_vals: dict[str, list[float]] = {b: [] for b in bands}
    by_proj_type: dict[str, dict[str, list[float]]] = {}

    num_pairs = args.num_batches // 2
    for name in layer_names:
        proj = name.split(".")[-2]  # q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
        by_proj_type.setdefault(proj, {b: [] for b in bands})
        for pair_i in range(num_pairs):
            ga = batch_grads[2 * pair_i][name]
            gb = batch_grads[2 * pair_i + 1][name]
            res = _spectrum_agreement(ga, gb)
            for b in bands:
                band_vals[b].append(res[b])
                by_proj_type[proj][b].append(res[b])

    # 2. Alinhamento com G_oracle leave-one-out + Rank Efetivo (Pareto SNR × Rank!)
    configs: list[tuple[str, float, int]] = [
        ("raw_grad_sgd", -1.0, 0),
        ("muon_g0", 0.0, 1),
        ("muon_gate_g50_p1", 0.5, 1),
        ("muon_gate_g100_p1", 1.0, 1),
        ("muon_gate_g100_p2", 1.0, 2),
    ]
    align_single: dict[str, list[float]] = {c[0]: [] for c in configs}
    align_ema: dict[str, list[float]] = {c[0]: [] for c in configs}
    erank_ema: dict[str, list[float]] = {c[0]: [] for c in configs}

    def _apply_cfg(mat: torch.Tensor, beta: float, power: int) -> torch.Tensor:
        if beta < 0.0:
            return mat.float()
        return _ns5_fast(mat, beta_gate=beta, gate_power=power)

    for name in layer_names:
        stack = torch.stack([bg[name] for bg in batch_grads], dim=0)  # (M, r, c)
        total_sum = stack.sum(dim=0)
        m_cnt = stack.size(0)

        # (a) Gradiente de 1 mini-lote vs média leave-one-out dos outros M-1 lotes
        for i in range(min(4, m_cnt)):
            g_one = stack[i]
            g_oracle = (total_sum - g_one) / (m_cnt - 1)
            for cname, beta, power in configs:
                upd = _apply_cfg(g_one, beta, power)
                align_single[cname].append(_cos_sim(upd, g_oracle))

        # (b) Momentum EMA de metade dos lotes vs média dos outros lotes (mais fiel ao Muon real!)
        half = m_cnt // 2
        ema = torch.zeros_like(stack[0])
        for i in range(half):
            ema.lerp_(stack[i], 0.05) if i > 0 else ema.copy_(stack[i])
        g_oracle_holdout = stack[half:].mean(dim=0)
        for cname, beta, power in configs:
            upd = _apply_cfg(ema, beta, power)
            align_ema[cname].append(_cos_sim(upd, g_oracle_holdout))
            erank_ema[cname].append(_effective_rank(upd))

    overall_bands = {b: round(statistics.mean(band_vals[b]), 4) for b in bands}
    proj_summary = {
        proj: {b: round(statistics.mean(vs[b]), 4) for b in bands}
        for proj, vs in sorted(by_proj_type.items())
    }
    single_summary = {k: round(statistics.mean(v), 5) for k, v in align_single.items()}
    ema_summary = {k: round(statistics.mean(v), 5) for k, v in align_ema.items()}
    erank_summary = {k: round(statistics.mean(v), 1) for k, v in erank_ema.items()}

    report = {
        "experiment": "M1_gradient_spectrum_snr",
        "checkpoint": ckpt_label,
        "tokens_per_batch": args.batch_size * args.grad_accum * args.seq_len,
        "num_batches": args.num_batches,
        "num_2d_matrices": len(layer_names),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "cross_batch_singular_agreement_overall": overall_bands,
        "cross_batch_singular_agreement_by_proj": proj_summary,
        "oracle_alignment_single_batch": single_summary,
        "oracle_alignment_ema_momentum": ema_summary,
        "effective_rank_ema": erank_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RESULTADO M1: Acordo Singular Entre Lotes (r_i = u_iᵀ G_B v_i / σ_i) ===")
    print(f"  Top 10% maiores valores singulares : {overall_bands['top_10pct']:+.4f}")
    print(f"  10% – 25%                          : {overall_bands['p10_25pct']:+.4f}")
    print(f"  25% – 50%                          : {overall_bands['p25_50pct']:+.4f}")
    print(f"  50% – 75%                          : {overall_bands['p50_75pct']:+.4f}")
    print(f"  Cauda (últimos 25% menores)        : {overall_bands['tail_25pct']:+.4f}")
    ratio_s = overall_bands["sigma_ratio_top10_vs_tail25"]
    print(f"  Razão σ(Top 10%) / σ(Cauda 25%)    : {ratio_s:.1f}x")

    print("\n=== Pareto: Alinhamento com G_oracle × Rank Efetivo (EMA) ===")
    print(f"  {'Método':20s} | {'Cos (1 lote)':>12s} | {'Cos (EMA)':>10s} | {'Eff. Rank':>10s}")
    print(f"  {'-' * 20}-+-{'-' * 12}-+-{'-' * 10}-+-{'-' * 10}")
    for cname, _, _ in configs:
        print(
            f"  {cname:20s} | {single_summary[cname]:12.5f} | "
            f"{ema_summary[cname]:10.5f} | {erank_summary[cname]:10.1f}"
        )
    print(f"\nRelatório salvo em {args.out} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
