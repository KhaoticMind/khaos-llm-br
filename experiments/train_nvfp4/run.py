"""Experimento `train_nvfp4`: Treino Nativo em 4 bits (`NVFP4`) nos Tensor Cores Blackwell.

Implementação didática e fiel ao formato NVIDIA **NVFP4** (`E2M1` + escalas `E4M3` em
blocos de 16 + escala global `fp32` em 2 níveis) usando `torch._scaled_mm` nativo da
RTX 5060 Ti (`sm_120`):
- **Pesos mestres:** mantidos em `fp32` (atualizados pelo `Muon` ou `Muon-Gate`).
- **Forward (`Y = X @ W^T`):** `X` e `W` quantizados para `NVFP4` (round-to-nearest) e
  multiplicados no Tensor Core `float4_e2m1fn_x2`.
- **Backward (`dX = dY @ W` e `dW = dY^T @ X`):** ambos executados nos Tensor Cores
  `NVFP4` usando **Stochastic Rounding (arredondamento estocástico)** sobre `dY` para
  eliminar viés de quantização nos gradientes pequenos (receita do paper NVIDIA NVFP4).
- **Exceções de estabilidade:** `embed_tokens`, `lm_head` e `RMSNorm` ficam em alta
  precisão (`bf16`/`fp32`), igual ao experimento `FP8`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchao.prototype.mx_formats.nvfp4_tensor import (
    E4M3_EPS,
    F4_E2M1_MAX,
    F8E4M3_MAX,
    f32_to_f4_unpacked,
    pack_uint4,
    per_tensor_amax_to_scale,
    to_blocked,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_MAX_STEPS, LAB_MODEL_CFG, run_lab_experiment  # noqa: E402

from llama_khaos.model import LlamaForCausalLM  # noqa: E402

# Grade positiva exata do formato FP4 E2M1: 8 níveis positivos (+ sinal = 16 valores)
_FP4_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _stochastic_round_fp4_grid(x: torch.Tensor) -> torch.Tensor:
    """Arredondamento estocástico sem viés para a grade exata FP4 E2M1 em [-6, 6].

    Para cada valor `|x|` entre dois degraus `[lo, hi]` da grade FP4, sorteia `u ~ U(0, 1)`
    e escolhe `hi` com probabilidade `(|x| - lo) / (hi - lo)`, senão `lo`.
    Em média estatística, `E[SR(x)] = x` exatamente — evitando que gradientes pequenos
    morram sistematicamente em zero!
    """
    sign = torch.sign(x)
    ax = x.abs().clamp(max=F4_E2M1_MAX)

    # Intervalos da grade FP4 E2M1: [0,0.5], [0.5,1], [1,1.5], [1.5,2], [2,3], [3,4], [4,6]
    lo = torch.where(
        ax < 2.0,
        torch.floor(ax * 2.0) * 0.5,
        torch.where(ax < 4.0, torch.floor(ax), torch.full_like(ax, 4.0)),
    )
    step = torch.where(
        ax < 2.0,
        torch.full_like(ax, 0.5),
        torch.where(ax < 4.0, torch.full_like(ax, 1.0), torch.full_like(ax, 2.0)),
    )
    hi = (lo + step).clamp(max=F4_E2M1_MAX)
    prob_hi = (ax - lo) / step
    pick_hi = torch.rand_like(ax) < prob_hi
    rounded = torch.where(pick_hi, hi, lo)
    return sign * rounded


def _quantize_nvfp4_2d(
    tensor_2d: torch.Tensor,
    *,
    stochastic_rounding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantiza matriz 2D `(R, K)` (`K % 16 == 0`) para NVFP4 (bloco 16 + escala 2 níveis)."""
    x = tensor_2d.contiguous().float()
    r, k = x.shape
    global_scale = per_tensor_amax_to_scale(torch.amax(torch.abs(x))).clamp(min=1e-12)

    x_blk = x.view(r, k // 16, 16)
    max_abs = torch.amax(torch.abs(x_blk), dim=-1)
    block_scale = max_abs / F4_E2M1_MAX

    scaled_blk = torch.clamp(block_scale / global_scale, min=E4M3_EPS, max=F8E4M3_MAX)
    blk_fp8 = scaled_blk.to(torch.float8_e4m3fn)
    blk_fp32 = blk_fp8.to(torch.float32)

    inv_scale = (1.0 / global_scale) / blk_fp32
    x_scaled = torch.clamp(x_blk * inv_scale.unsqueeze(-1), -F4_E2M1_MAX, F4_E2M1_MAX).view(r, k)

    if stochastic_rounding:
        x_scaled = _stochastic_round_fp4_grid(x_scaled)

    qdata = pack_uint4(f32_to_f4_unpacked(x_scaled)).view(torch.float4_e2m1fn_x2)
    swizzled_scales = to_blocked(blk_fp8).view(torch.float8_e4m3fn)
    return qdata, swizzled_scales, global_scale


def _nvfp4_mm(
    a_2d: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    sr_a: bool = False,
    sr_b: bool = False,
) -> torch.Tensor:
    """Calcula `a_2d @ b_2d.T` no Tensor Core Blackwell NVFP4 (`a: [M,K]`, `b: [N,K]`)."""
    qa, sa, ga = _quantize_nvfp4_2d(a_2d, stochastic_rounding=sr_a)
    qb, sb, gb = _quantize_nvfp4_2d(b_2d, stochastic_rounding=sr_b)
    out = torch._scaled_mm(qa, qb.t(), sa, sb.t(), out_dtype=out_dtype)
    return out * (ga * gb).to(dtype=out_dtype)


class _NVFP4LinearFn(torch.autograd.Function):
    """Linear sem bias com Forward, dX e dW executados em Tensor Cores NVFP4."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        ctx.save_for_backward(x_2d, weight)
        ctx.orig_shape = orig_shape

        # Fallback seguro para sequências curtas na inferência/generate (ex.: M não múltiplo de 16)
        m, k = x_2d.shape
        n = weight.shape[0]
        if m % 16 != 0 or k % 16 != 0 or n % 16 != 0:
            return F.linear(x, weight.to(dtype=x.dtype))

        out_2d = _nvfp4_mm(x_2d, weight, out_dtype=x.dtype, sr_a=False, sr_b=False)
        return out_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])

        m, n = dy_2d.shape
        k = weight.shape[1]
        if m % 16 != 0 or k % 16 != 0 or n % 16 != 0:
            dx = dy_2d @ weight.to(dtype=dy_2d.dtype)
            dw = dy_2d.t() @ x_2d.to(dtype=dy_2d.dtype)
            return dx.view(orig_shape), dw.to(dtype=weight.dtype)

        # dX = dY @ W  (usa Stochastic Rounding no gradiente dY)
        dx_2d = _nvfp4_mm(dy_2d, weight.t(), out_dtype=x_2d.dtype, sr_a=True, sr_b=False)
        # dW = dY^T @ X (usa Stochastic Rounding no gradiente dY^T)
        dw = _nvfp4_mm(dy_2d.t(), x_2d.t(), out_dtype=weight.dtype, sr_a=True, sr_b=False)
        return dx_2d.view(orig_shape), dw


class NVFP4Linear(nn.Module):
    """Substituto drop-in de `nn.Linear(bias=False)` para treino nativo NVFP4."""

    def __init__(self, orig_linear: nn.Linear) -> None:
        super().__init__()
        assert orig_linear.bias is None, "NVFP4Linear assume camadas sem bias (padrão Llama)."
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.weight = orig_linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _NVFP4LinearFn.apply(x, self.weight)


def convert_to_nvfp4_training(model: nn.Module) -> int:
    """Converte todas as camadas lineares ocultas para `NVFP4Linear`, mantendo `lm_head`."""
    replaced = 0

    def _walk(module: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(module.named_children()):
            fqn = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and fqn != "lm_head":
                setattr(module, child_name, NVFP4Linear(child))
                replaced += 1
            else:
                _walk(child, fqn)

    _walk(model)
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento NVFP4 (4 bits Blackwell) no Lab 22M.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="muon",
        choices=["adamw", "muon", "muon_gate"],
    )
    parser.add_argument("--gate-max", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = LlamaForCausalLM(LAB_MODEL_CFG)
    n_replaced = convert_to_nvfp4_training(model)
    assert model.lm_head.weight is model.model.embed_tokens.weight, (
        "weight tying quebrado após NVFP4!"
    )
    print(f"[NVFP4] {n_replaced} camadas lineares convertidas para NVFP4Linear (lm_head em bf16).")

    exp_name = f"nvfp4_{args.optimizer}"
    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type=args.optimizer,
        gate_max=args.gate_max,
        max_steps=args.max_steps,
        notes=(
            f"Treino nativo NVFP4 (E2M1 + E4M3 blk16 + SR no backward, "
            f"{n_replaced} lineares, {args.optimizer})."
        ),
    )


if __name__ == "__main__":
    main()
