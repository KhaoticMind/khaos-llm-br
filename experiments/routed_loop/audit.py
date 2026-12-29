"""Auditoria independente e simulador de profundidade mista para `experiments/routed_loop`.

Incorpora e torna 100% reprodutível a bateria de diagnósticos da auditoria independente
(executada originalmente em `.cache/routed_review/` sobre os checkpoints do passo 6.700):
1. **Paridade estrita em BF16** entre `muon_fp8` (base), `A` (`looped_k2`), `B`, `C` e `D`
   (`k = 1, 2, 3, 4, 6, 8`) em duas amostras de validação sem sobreposição (`320` janelas ×
   `1.024` tokens = `327.680` posições cada).
2. **Offline vs. Execução Adaptativa Mista Real (Variante E):** simula tokens da mesma sequência
   executando profundidades `k` diferentes sob atenção causal (com primeira volta comum de `k=1`
   e preservação dos `K, V` da última volta ativa), comparando contra seleção offline, referência
   linear por sequência e escolhas permutadas, com **IC 95% via bootstrap pareado (`10.000`
   reamostragens)**.
3. **Intervenções pós-treino em D:**
   - Substituição individual/combinada de `[t/k, 1/k, k/4]` por `0,5` em `k = 4` e `k = 8`;
   - Entropia por token e probabilidade máxima do Router + ablação forçando Router uniforme `25%`;
   - Zerar o coeficiente `x0_scale`.
4. **Métrica rigorosa de *overthinking* (`k=4 vs k=2`):** assimetria de piora/melhora `> 0,1 nat`
   e taxa real de *flips* top-1 (`certo→errado` vs. `errado→certo`).

Uso:
    .venv/bin/python -u experiments/routed_loop/audit.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MODEL_CFG, LAB_VAL_BIN  # noqa: E402
from looped.run import LoopedLlamaForCausalLM  # noqa: E402
from routed_loop.run import RoutedLoopLlamaForCausalLM  # noqa: E402
from routed_loop.train_depth_predictor import (  # noqa: E402
    DepthPredictorMLP,
    extract_oracle_batch,
)

from llama_khaos.model import LlamaForCausalLM  # noqa: E402


def _load_bf16(ckpt_path: Path, model: torch.nn.Module, device: str) -> torch.nn.Module:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = data.get("model_state_dict", data)
    model.load_state_dict(sd)
    return model.eval().to(device)


def _sample_non_overlapping_windows(
    n_tokens: int, n_windows: int = 320, seq_len: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    orig = np.random.default_rng(10042).integers(0, n_tokens - (seq_len + 1), n_windows)
    rng = np.random.default_rng(20261227)
    fresh: list[int] = []
    while len(fresh) < n_windows:
        s = int(rng.integers(0, n_tokens - (seq_len + 1)))
        if np.abs(np.r_[orig, fresh] - s).min() > seq_len:
            fresh.append(s)
    return orig, np.array(fresh, dtype=np.int64)


def _token_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), reduction="none"
    ).view_as(targets)


@torch.no_grad()
def simulate_mixed_depth(
    model: RoutedLoopLlamaForCausalLM,
    first_state: tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]],
    targets: torch.Tensor,
    k_per_token: torch.Tensor,
) -> torch.Tensor:
    """Simula execução mista real por token (1ª volta comum de `k=1`, atenção causal densa)."""
    x0, x, prev = first_state
    pos = (model.rope_cos[: targets.size(1)], model.rope_sin[: targets.size(1)])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for t in range(2, int(k_per_token.max().item()) + 1):
            active = (k_per_token >= t).unsqueeze(-1)
            done = x
            for j in range(t, 5):
                feat = torch.tensor([t / j, 1.0 / j, j / 4.0], device=x.device)
                cand, _ = model.loop_entry(done, x0, feat)
                x = torch.where((k_per_token == j).unsqueeze(-1), cand, x)
            cur: list[torch.Tensor] = []
            for layer, last in zip(model.recurrent, prev, strict=True):
                x = torch.where(active, x, last)
                cur.append(x)
                x, _ = layer(x, *pos)
            prev = cur
            x = torch.where(active, x, done)
        for layer in model.coda:
            x = layer(x, *pos)
        return _token_nll(model.lm_head(model.norm(x)), targets)


@torch.no_grad()
def _eval_batch(
    model_d: RoutedLoopLlamaForCausalLM,
    ref_models: dict[str, torch.nn.Module],
    head: DepthPredictorMLP,
    val_data: np.memmap,
    starts: np.ndarray,
    *,
    run_interventions: bool,
    device: str,
) -> dict[str, np.ndarray]:
    tokens = torch.tensor(
        np.stack([val_data[i : i + 1025] for i in starts]).astype(np.int64), device=device
    )
    ids, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    states: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_pre_hook(lambda _layer, args: states.append(args[0]))
        for layer in model_d.recurrent
    ]
    pre_h, h_loop1, losses_14, _ = extract_oracle_batch(model_d, ids, y, device=device)
    for hook in hooks:
        hook.remove()

    x0 = model_d.embed_tokens(ids)
    first = (x0, h_loop1, states[:6])
    delta = F.pad(head(h_loop1), (1, 0))

    out: dict[str, torch.Tensor] = {f"k{j + 1}": v for j, v in enumerate(losses_14.unbind(-1))}
    out["worse42_gt01"] = (losses_14[..., 3] > losses_14[..., 1] + 0.1).float()
    out["better42_gt01"] = (losses_14[..., 3] < losses_14[..., 1] - 0.1).float()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        # Flips reais de top-1 entre k=2 e k=4 (certo->errado vs errado->certo)
        logits_k2 = model_d(ids, num_loops=2)[0]
        logits_k4 = model_d(ids, num_loops=4)[0]
        ok2 = logits_k2.argmax(dim=-1) == y
        ok4 = logits_k4.argmax(dim=-1) == y
        out["top1_k2"] = ok2.float()
        out["top1_k4"] = ok4.float()
        out["flip_ok2_to_err4"] = (ok2 & ~ok4).float()
        out["flip_err2_to_ok4"] = (~ok2 & ok4).float()

        for name, ref_m in ref_models.items():
            out[name] = _token_nll(ref_m(ids)[0], y)
        for j in (6, 8):
            out[f"k{j}"] = _token_nll(model_d(ids, num_loops=j)[0], y)

        if run_interventions:
            entry = model_d.loop_entry
            if entry.router is not None:
                first_feat = (
                    torch.zeros(3, device=device)
                    if model_d.universal_first_loop
                    else torch.tensor([1.0, 1.0, 0.25], device=device)
                )
                _, p1 = entry(pre_h, x0, first_feat)
                assert p1 is not None
                p1_f = p1.float()
                out["router_max_prob"] = p1_f.amax(dim=-1)
                out["router_entropy"] = -(p1_f * p1_f.clamp_min(1e-8).log()).sum(dim=-1)

                # Ablação do Router -> uniforme 25%
                w_bak, b_bak = entry.router.weight.clone(), entry.router.bias.clone()
                entry.router.weight.zero_()
                entry.router.bias.zero_()
                for j in (2, 6, 8):
                    out[f"uniform_k{j}"] = _token_nll(model_d(ids, num_loops=j)[0], y)
                entry.router.weight.copy_(w_bak)
                entry.router.bias.copy_(b_bak)

            # Ablação de x0 -> zero
            x0_bak = entry.x0_scale.clone()
            entry.x0_scale.zero_()
            for j in (2, 6, 8):
                out[f"no_x0_k{j}"] = _token_nll(model_d(ids, num_loops=j)[0], y)
            entry.x0_scale.copy_(x0_bak)

            # Intervenções no sinal [t/k, 1/k, k/4]
            orig_proj = entry._project_step
            for tag, mask_idx in [
                ("fix_t", (0,)),
                ("fix_invk", (1,)),
                ("fix_k4", (2,)),
                ("fix_invk_k4", (1, 2)),
                ("fix_all", (0, 1, 2)),
            ]:

                def _replace(feat: torch.Tensor, dtype: torch.dtype, idxs=mask_idx):
                    f = feat.clone()
                    for idx in idxs:
                        f[..., idx] = 0.5
                    return orig_proj(f, dtype)

                entry._project_step = _replace  # type: ignore[method-assign]
                for j in (4, 8):
                    out[f"{tag}_k{j}"] = _token_nll(model_d(ids, num_loops=j)[0], y)
            entry._project_step = orig_proj  # type: ignore[method-assign]

    for lam_milli in (30, 20) if run_interventions else (30,):
        lam = lam_milli / 1000.0
        k_choice = 1 + (delta + lam * torch.arange(4, device=device)).argmin(dim=-1)
        p = f"lam{lam_milli}_"
        out[p + "mean_k"] = k_choice.float()
        out[p + "offline"] = losses_14.gather(-1, (k_choice - 1).unsqueeze(-1)).squeeze(-1)
        perm = k_choice.flatten()[torch.randperm(k_choice.numel(), device=device)].view_as(k_choice)
        if model_d.universal_first_loop:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out[p + "mixed"] = _token_nll(model_d(ids, k_per_token=k_choice)[0], y)
                out[p + "shuffled"] = _token_nll(model_d(ids, k_per_token=perm)[0], y)
        else:
            out[p + "mixed"] = simulate_mixed_depth(model_d, first, y, k_choice)
            out[p + "shuffled"] = simulate_mixed_depth(model_d, first, y, perm)
        out[p + "linear_ref"] = losses_14[..., 0] + (k_choice.float().mean() - 1.0) * (
            losses_14[..., 1] - losses_14[..., 0]
        )

    return {k: v.mean(dim=1).cpu().numpy() for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoria BF16 + simulação mista routed_loop.")
    parser.add_argument("--ckpt-root", type=Path, default=Path("checkpoints/experiments"))
    parser.add_argument(
        "--variant",
        type=str,
        default="D",
        choices=["D", "D2"],
        help="D = auditoria Fase 1; D2 = Fase 2A (volta 1 universal + mista + DepthNorm).",
    )
    parser.add_argument("--no-share-kv", action="store_true")
    parser.add_argument("--no-depth-norm", action="store_true")
    parser.add_argument("--num-adapters", type=int, default=4)
    parser.add_argument("--adapter-dim", type=int, default=128)
    parser.add_argument("--model-ckpt", type=Path, default=None)
    parser.add_argument("--mlp-ckpt", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    torch.manual_seed(2026)
    root = args.ckpt_root
    is_d2 = args.variant == "D2"
    model_ckpt = args.model_ckpt or (
        root / "routed_loop_D2_mixed_univ1_dnorm_sharekv_muon_fp8/best.pt"
        if is_d2
        else root / "routed_loop_D_varK_x0_muon_fp8/best.pt"
    )
    mlp_ckpt = args.mlp_ckpt or (
        root / "routed_loop_E2_depth_predictor/mlps.pt"
        if is_d2
        else root / "routed_loop_E_depth_predictor/mlps.pt"
    )
    out_path = args.out or (
        Path("experiments/routed_loop_E2_depth_predictor/audit_summary.json")
        if is_d2
        else Path("experiments/routed_loop_E_depth_predictor/audit_summary.json")
    )

    model_d = _load_bf16(
        model_ckpt,
        RoutedLoopLlamaForCausalLM(
            LAB_MODEL_CFG,
            num_adapters=args.num_adapters,
            adapter_dim=args.adapter_dim,
            use_x0_inject=True,
            share_kv=(not args.no_share_kv if is_d2 else False),
            universal_first_loop=is_d2,
            use_depth_norm=(not args.no_depth_norm if is_d2 else False),
        ),
        args.device,
    )
    assert isinstance(model_d, RoutedLoopLlamaForCausalLM)
    ref_models = {
        "base_muon_fp8": _load_bf16(
            root / "muon_fp8/best.pt", LlamaForCausalLM(LAB_MODEL_CFG), args.device
        ),
        "A_looped_k2": _load_bf16(
            root / "looped_k2_muon_fp8/best.pt", LoopedLlamaForCausalLM(LAB_MODEL_CFG), args.device
        ),
        "B_single_k2": _load_bf16(
            root / "routed_loop_B_single_k2_muon_fp8/best.pt",
            RoutedLoopLlamaForCausalLM(LAB_MODEL_CFG),
            args.device,
        ),
        "C_router4_k2": _load_bf16(
            root / "routed_loop_C_router4_k2_muon_fp8/best.pt",
            RoutedLoopLlamaForCausalLM(LAB_MODEL_CFG, num_adapters=4, adapter_dim=128),
            args.device,
        ),
    }

    mlp_weights = torch.load(mlp_ckpt, map_location="cpu", weights_only=True)
    head = DepthPredictorMLP(out_dim=3)
    head.load_state_dict(mlp_weights["plugB_gain_reg"])
    head.eval().to(args.device)

    val_data = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    orig_w, fresh_w = _sample_non_overlapping_windows(len(val_data))
    boot_rng = np.random.default_rng(20261227)
    boot_idx = boot_rng.integers(0, len(orig_w), (10_000, len(orig_w)))

    report: dict[str, dict] = {}
    for split, starts in [("orig", orig_w), ("fresh", fresh_w)]:
        batches = [
            _eval_batch(
                model_d,
                ref_models,
                head,
                val_data,
                starts[i : i + 8],
                run_interventions=(split == "fresh"),
                device=args.device,
            )
            for i in range(0, len(starts), 8)
        ]
        res = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        means = {k: round(float(v.mean()), 6) for k, v in res.items()}
        cis: dict[str, list[float]] = {}
        for a, b in [
            ("B_single_k2", "A_looped_k2"),
            ("k3", "k2"),
            ("k4", "k2"),
            ("lam30_offline", "lam30_linear_ref"),
            ("lam30_mixed", "lam30_linear_ref"),
            ("lam30_mixed", "lam30_offline"),
            ("lam30_mixed", "lam30_shuffled"),
            ("lam20_mixed", "lam20_shuffled"),
            ("lam20_mixed", "lam20_linear_ref"),
            ("uniform_k2", "k2"),
            ("uniform_k8", "k8"),
            ("fix_k4_k8", "k8"),
        ]:
            if a in res and b in res:
                diff = res[a] - res[b]
                lo, hi = np.quantile(diff[boot_idx].mean(axis=1), [0.025, 0.975])
                cis[f"{a} - {b}"] = [
                    round(float(diff.mean()), 6),
                    round(float(lo), 6),
                    round(float(hi), 6),
                ]
        report[split] = {"means": means, "paired_bootstrap_ci95": cis}
        print(f"=== Split: {split} ===")
        print(json.dumps(report[split], indent=2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Salvo em: {out_path}")


if __name__ == "__main__":
    main()
