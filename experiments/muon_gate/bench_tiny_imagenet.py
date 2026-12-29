"""Benchmark Tiny ImageNet (`ViT 4,8M`, `6.000` steps): `Muon` vs `Muon-Gate` vs `EchoMuon`.

Replica o cenário onde o paper *EchoMuon* (Mastromichalakis, 2026 — `final3_TIA_a1abs_s1`)
registrou seu maior ganho (`+1,65 pp`, `t = +7,4`):
- Dataset: **Tiny ImageNet-200** (`100k` imagens `64×64` treino, `10k` validação, `200` classes)
- Arquitetura: **ViT 6 camadas**, `dim = 256`, `n_head = 4`, `patch_size = 8` (`64` patches + CLS,
  `~4,8M` parâmetros), *RandomCrop(64, pad=8) + RandomHorizontalFlip* 100% vetorizado na GPU
- Orçamento: **`6.000` steps** (`batch = 128`, `cosine` LR schedule, `grad_clip = 1,0`)
- Protocolo anti-*LR Confound* (2 etapas 100% retomáveis com persistência a cada run):
  1. **`lr_sweep`:** varre `LR ∈ {1e-3, 2e-3, 4e-3, 8e-3}` (`seed = 42`) para cada otimizador
     independentemente (`muon`, `muon_gate_g50`, `muon_gate_g100`, `echomuon`).
  2. **`multi_seed`:** roda **`5` seeds pareadas (`42..46`)** no melhor `LR` individual de cada
     otimizador e reporta média ± dp + teste t pareado (`df = 4`).

100% autocontido (pode rodar direto no Google Colab T4 via `colab exec`, salvando JSON no Drive!).

Uso:
    # Smoke test rápido em CPU (verifica todos os 4 otimizadores sem tocar na GPU)
    .venv/bin/python experiments/muon_gate/bench_tiny_imagenet.py --smoke-test

    # Execução completa no Colab T4 salvando snapshot a cada run no Google Drive
    python -u bench_tiny_imagenet.py --noises 0.0 0.2 \\
        --out /content/drive/MyDrive/llama-khaos/tiny_imagenet_t4.json
"""

from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TINY_IMAGENET_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
DEFAULT_METHODS = ("muon", "muon_gate_g50", "muon_gate_g100", "echomuon")
EXTRA_ABLATION_METHODS = (
    "muon_norm_matched",
    "muon_gate_const50",
    "muon_gate_const100",
    "muon_gate_p2_cos",
    "muon_gate_p2_const100",
)


def _has_native_bf16(device: str) -> bool:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8 and torch.cuda.is_bf16_supported()


# ==============================================================================
# 1. Otimizadores: Muon / Muon-Gate (0 VRAM extra) e EchoMuon fiel (MStamatis)
# ==============================================================================
def _newton_schulz_5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    gate_beta: float = 0.0,
    gate_power: int = 1,
) -> torch.Tensor:
    """Ortogonalização Newton-Schulz (5 passos) com pré-filtro espectral `(X Xᵀ)^p X`."""
    assert G.ndim == 2
    compute_dtype = (
        torch.bfloat16
        if (G.is_cuda and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float32
    )
    X = G.to(compute_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)

    if gate_beta > 0.0:
        A0 = X @ X.T
        X_pow = A0 @ X
        for _ in range(max(0, gate_power - 1)):
            X_pow = A0 @ X_pow
        X_pow = X_pow / (X_pow.norm() + eps)
        X = (1.0 - gate_beta) * X + gate_beta * X_pow
        X = X / (X.norm() + eps)

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X


class GatedMuonOptimizer(torch.optim.Optimizer):
    """Muon padrão (`gate_beta = 0`) ou nosso `Muon-Gate` espectral cúbico (`0` VRAM extra)."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            gate_beta=0.0,
            gate_power=1,
            norm_matched=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            gate_beta = float(group.get("gate_beta", 0.0))
            gate_power = int(group.get("gate_power", 1))
            norm_matched = bool(group.get("norm_matched", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                upd = g.lerp(buf, beta) if nesterov else buf
                if norm_matched and gate_beta > 0.0:
                    orth_muon = _newton_schulz_5(upd, steps=ns_steps, gate_beta=0.0)
                    orth_gated = _newton_schulz_5(
                        upd, steps=ns_steps, gate_beta=gate_beta, gate_power=gate_power
                    )
                    ratio = orth_gated.norm() / (orth_muon.norm() + 1e-8)
                    orth = orth_muon * ratio
                else:
                    orth = _newton_schulz_5(
                        upd, steps=ns_steps, gate_beta=gate_beta, gate_power=gate_power
                    )
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss


class EchoMuonOptimizer(torch.optim.Optimizer):
    """Implementação fiel de `MStamatis/echomuon` (Mastromichalakis, 2026) — `abscal` post-NS."""

    def __init__(
        self,
        params,
        lr: float = 2e-3,
        momentum: float = 0.95,
        slow_beta: float = 0.99,
        weight_decay: float = 0.0,
        nesterov: bool = True,
        ns_steps: int = 5,
        gate_every: int = 25,
        gate_floor: float = 0.1,
        gate_lambda: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            slow_beta=slow_beta,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            gate_every=gate_every,
            gate_floor=gate_floor,
            gate_lambda=gate_lambda,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            slow_beta = group["slow_beta"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            gate_every = int(group["gate_every"])
            gate_floor = float(group["gate_floor"])
            gate_lambda = float(group["gate_lambda"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                    state["slow_buffer"] = torch.zeros_like(g)
                    state["step"] = 0
                    state["gate_U"] = None
                    state["gate_g"] = None

                state["step"] += 1
                buf = state["momentum_buffer"]
                slow = state["slow_buffer"]
                buf.lerp_(g, 1.0 - beta)
                slow.lerp_(g, 1.0 - slow_beta)

                upd = g.lerp(buf, beta) if nesterov else buf
                orth = _newton_schulz_5(upd, steps=ns_steps, gate_beta=0.0)

                if gate_lambda > 0.0:
                    if state["gate_U"] is None or (state["step"] % gate_every == 1):
                        m1 = buf.float()
                        m2 = slow.float()
                        transposed = m1.size(0) > m1.size(1)
                        if transposed:
                            m1 = m1.T
                            m2 = m2.T
                        gram = m1 @ m1.T
                        if torch.isfinite(gram).all():
                            try:
                                evals, U = torch.linalg.eigh(gram)
                                cross = (U.T @ m2) @ (m1.T @ U)
                                c = cross.diagonal() / (evals + 1e-8)
                                c_pos = c.clamp(min=0.0)
                                med = c_pos.median().clamp(min=1e-8)
                                g_vec = (c_pos / med).clamp(min=gate_floor, max=1.0)
                                state["gate_U"] = U.to(orth.dtype)
                                state["gate_g"] = g_vec.to(orth.dtype)
                                state["gate_transposed"] = transposed
                            except RuntimeError:
                                pass

                    U = state["gate_U"]
                    if U is not None:
                        g_eff = (1.0 - gate_lambda) + gate_lambda * state["gate_g"]
                        delta = (1.0 - g_eff).unsqueeze(1)
                        if state["gate_transposed"]:
                            ot = orth.T
                            ot = ot - U @ (delta * (U.T @ ot))
                            orth = ot.T
                        else:
                            orth = orth - U @ (delta * (U.T @ orth))

                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss


# ==============================================================================
# 2. ViT 4,8M para Tiny ImageNet (64×64, patch 8 → 64 patches + CLS, 200 classes)
# ==============================================================================
class ViTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * mlp_ratio, bias=False)
        self.fc2 = nn.Linear(d_model * mlp_ratio, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class TinyImageNetViT(nn.Module):
    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 4,
        num_classes: int = 200,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x[:, 0]))


def build_optimizers(
    model: nn.Module,
    method: str,
    lr: float,
    adam_lr: float,
    device: str,
    gate_every: int = 25,
):
    muon_params: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_nodecay: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    if method == "echomuon":
        opt_muon: torch.optim.Optimizer = EchoMuonOptimizer(
            muon_params,
            lr=lr,
            momentum=0.95,
            slow_beta=0.99,
            weight_decay=0.0,
            gate_every=gate_every,
            gate_floor=0.1,
            gate_lambda=1.0,
        )
    else:
        opt_muon = GatedMuonOptimizer(muon_params, lr=lr, momentum=0.95, weight_decay=0.0)

    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": 0.05},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adam_lr,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )
    return opt_muon, opt_adam


# ==============================================================================
# 3. Carregamento GPU-residente em uint8 (~1,2 GB VRAM) do Tiny ImageNet-200
# ==============================================================================
def _decode_rgb_64(raw_bytes: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_tiny_imagenet_gpu(data_dir: Path, device: str):
    """Baixa/cacheia Tiny ImageNet-200 e carrega uint8 direto na GPU (~1,2 GB VRAM)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_pt = data_dir / "tiny_imagenet_200_uint8.pt"

    if cache_pt.exists():
        print(f"Carregando cache binário {cache_pt} ...", flush=True)
        blob = torch.load(cache_pt, map_location="cpu", weights_only=True)
        tr_x, tr_y, va_x, va_y = blob["tr_x"], blob["tr_y"], blob["va_x"], blob["va_y"]
    else:
        zip_path = data_dir / "tiny-imagenet-200.zip"
        if not zip_path.exists():
            print(f"Baixando Tiny ImageNet-200 (~236 MB) de {TINY_IMAGENET_URL} ...", flush=True)
            urllib.request.urlretrieve(TINY_IMAGENET_URL, zip_path)

        print("Decodificando 100k treino + 10k validação em tensor uint8 compacto...", flush=True)
        t0 = time.perf_counter()
        with zipfile.ZipFile(zip_path, "r") as zf:
            wnids = [
                line.strip()
                for line in zf.read("tiny-imagenet-200/wnids.txt").decode("utf-8").splitlines()
                if line.strip()
            ]
            wnid_to_idx = {w: i for i, w in enumerate(wnids)}

            # Validação
            val_lines = (
                zf.read("tiny-imagenet-200/val/val_annotations.txt").decode("utf-8").splitlines()
            )
            val_items: list[tuple[bytes, int]] = []
            for line in val_lines:
                parts = line.split("\t")
                fname, wnid = parts[0], parts[1]
                val_items.append(
                    (zf.read(f"tiny-imagenet-200/val/images/{fname}"), wnid_to_idx[wnid])
                )

            # Treino
            train_items: list[tuple[bytes, int]] = []
            for info in zf.infolist():
                name = info.filename
                if name.startswith("tiny-imagenet-200/train/") and name.endswith(".JPEG"):
                    wnid = name.split("/")[2]
                    train_items.append((zf.read(info), wnid_to_idx[wnid]))

        with ThreadPoolExecutor(max_workers=8) as ex:
            tr_arrs = list(ex.map(_decode_rgb_64, [b for b, _ in train_items]))
            va_arrs = list(ex.map(_decode_rgb_64, [b for b, _ in val_items]))

        tr_x = torch.from_numpy(np.stack(tr_arrs, axis=0))  # (100000, 64, 64, 3) uint8
        tr_y = torch.tensor([y for _, y in train_items], dtype=torch.long)
        va_x = torch.from_numpy(np.stack(va_arrs, axis=0))  # (10000, 64, 64, 3) uint8
        va_y = torch.tensor([y for _, y in val_items], dtype=torch.long)
        torch.save({"tr_x": tr_x, "tr_y": tr_y, "va_x": va_x, "va_y": va_y}, cache_pt)
        print(f"Cache salvo em {cache_pt} em {time.perf_counter() - t0:.1f}s.", flush=True)

    return (
        tr_x.to(device, non_blocking=True),
        tr_y.to(device, non_blocking=True),
        va_x.to(device, non_blocking=True),
        va_y.to(device, non_blocking=True),
    )


def gpu_augment_batch_64(
    x_u8: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    grid_y: torch.Tensor,
    grid_x: torch.Tensor,
    batch_idx: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """Converte uint8 -> float normalizado + RandomCrop(64, pad=8) + HFlip na GPU."""
    # x_u8: (B, 64, 64, 3) -> (B, 3, 64, 64)
    x = x_u8.permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
    bsz = x.size(0)
    padded = F.pad(x, (8, 8, 8, 8), mode="constant", value=0.0)
    dy = torch.randint(0, 17, (bsz, 1, 1), generator=gen, device=x.device)
    dx = torch.randint(0, 17, (bsz, 1, 1), generator=gen, device=x.device)
    ys = grid_y + dy
    xs = grid_x + dx
    crops = padded[batch_idx, :, ys, xs].permute(0, 3, 1, 2)
    flip = torch.rand((bsz, 1, 1, 1), generator=gen, device=x.device) < 0.5
    return torch.where(flip, crops.flip(-1), crops)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_x_u8: torch.Tensor,
    val_y: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    amp_dtype: torch.dtype,
    batch_size: int = 256,
) -> tuple[float, float]:
    model.eval()
    correct = 0
    total_loss = 0.0
    n = val_x_u8.size(0)
    use_amp = device.startswith("cuda")
    for i in range(0, n, batch_size):
        xb = (
            val_x_u8[i : i + batch_size]
            .permute(0, 3, 1, 2)
            .float()
            .div_(255.0)
            .sub_(mean)
            .div_(std)
        )
        yb = val_y[i : i + batch_size]
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, reduction="sum")
        total_loss += float(loss.item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return 100.0 * correct / n, total_loss / n


# ==============================================================================
# 4. Execução de uma rodada (exatamente `steps` passos, cosine schedule)
# ==============================================================================
def run_single(
    *,
    method: str,
    noise_rate: float,
    lr: float,
    adam_lr: float,
    seed: int,
    steps: int,
    batch_size: int,
    train_x: torch.Tensor,
    clean_train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    device: str,
    gate_every: int = 25,
    compile_model: bool = True,
) -> dict:
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()

    is_cuda = device.startswith("cuda")
    use_bf16 = _has_native_bf16(device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = is_cuda and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model = TinyImageNetViT().to(device)
    train_model = torch.compile(model) if (compile_model and is_cuda) else model
    opt_muon, opt_adam = build_optimizers(
        model, method=method, lr=lr, adam_lr=adam_lr, device=device, gate_every=gate_every
    )

    gate_max = (
        0.50
        if method in ("muon_gate_g50", "muon_gate_const50")
        else (
            1.00
            if method
            in (
                "muon_gate_g100",
                "muon_norm_matched",
                "muon_gate_const100",
                "muon_gate_p2_cos",
                "muon_gate_p2_const100",
            )
            else 0.0
        )
    )
    gate_power = 2 if method in ("muon_gate_p2_cos", "muon_gate_p2_const100") else 1
    gate_constant = method in ("muon_gate_const50", "muon_gate_const100", "muon_gate_p2_const100")
    norm_matched = method == "muon_norm_matched"

    # Ruído simétrico de rótulo determinístico
    train_y = clean_train_y.clone()
    if noise_rate > 0.0:
        noise_gen = torch.Generator(device=device).manual_seed(seed * 1009 + 7)
        mask = torch.rand(train_y.size(0), generator=noise_gen, device=device) < noise_rate
        rand_lbl = torch.randint(0, 200, (train_y.size(0),), generator=noise_gen, device=device)
        train_y = torch.where(mask, rand_lbl, train_y)

    mean = torch.tensor((0.4802, 0.4481, 0.3975), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2302, 0.2265, 0.2262), device=device).view(1, 3, 1, 1)

    aug_gen = torch.Generator(device=device).manual_seed(seed * 31 + 13)
    perm_gen = torch.Generator(device=device).manual_seed(seed * 97 + 3)
    base_grid = torch.arange(64, device=device)
    grid_y, grid_x = torch.meshgrid(base_grid, base_grid, indexing="ij")
    grid_y = grid_y.unsqueeze(0)
    grid_x = grid_x.unsqueeze(0)
    batch_idx = torch.arange(batch_size, device=device).view(-1, 1, 1)

    n_train = train_x.size(0)
    warmup_steps = max(1, int(0.05 * steps))
    perm = torch.randperm(n_train, generator=perm_gen, device=device)
    cursor = 0

    t0 = time.perf_counter()
    train_model.train()
    for step in range(steps):
        if cursor + batch_size > n_train:
            perm = torch.randperm(n_train, generator=perm_gen, device=device)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        xb = gpu_augment_batch_64(train_x[idx], mean, std, grid_y, grid_x, batch_idx, aug_gen)
        yb = train_y[idx]

        # Cosine schedule
        if step < warmup_steps:
            lr_mult = float(step + 1) / warmup_steps
            gate_beta = 0.0
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            gate_beta = (
                gate_max if gate_constant else gate_max * 0.5 * (1.0 - math.cos(math.pi * prog))
            )

        for g in opt_muon.param_groups:
            g["lr"] = lr * lr_mult
            if "gate_beta" in g:
                g["gate_beta"] = gate_beta
                g["gate_power"] = gate_power
                g["norm_matched"] = norm_matched
        for g in opt_adam.param_groups:
            g["lr"] = adam_lr * lr_mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=is_cuda):
            logits = train_model(xb)
            loss = F.cross_entropy(logits, yb)

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt_muon)
            scaler.unscale_(opt_adam)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt_muon)
            scaler.step(opt_adam)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()

    if is_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    val_acc, val_loss = evaluate(model, val_x, val_y, mean, std, device, amp_dtype)
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if is_cuda else 0.0
    return {
        "method": method,
        "noise": noise_rate,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "val_acc": round(val_acc, 2),
        "val_loss": round(val_loss, 4),
        "elapsed_s": round(elapsed_s, 1),
        "peak_vram_gib": round(peak_vram, 2),
    }


def _paired_t_p(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Retorna `(delta_mean, t_stat, p_two_sided)` via distribuição t exata para df=2..4."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    m = statistics.mean(diffs)
    if n < 2:
        return m, 0.0, 1.0
    s = statistics.stdev(diffs)
    if s == 0.0:
        return m, 0.0, 1.0
    t = m / (s / math.sqrt(n))
    at = abs(t)
    df = n - 1
    try:
        from scipy import stats as scipy_stats

        p = float(2.0 * scipy_stats.t.sf(at, df))
    except ImportError:
        if df == 2:
            p = 1.0 - at / math.sqrt(at * at + 2.0)
        elif df == 4:
            u = at / math.sqrt(at * at + 4.0)
            p = 1.0 - 0.5 * u * (3.0 - u * u)
        else:
            p = math.erfc(at / math.sqrt(2.0))
    return m, t, max(0.0, min(1.0, p))


def _exact_sign_test_p(a: list[float], b: list[float]) -> tuple[int, int, float]:
    """Teste exato bilateral de sinais (não-paramétrico): retorna `(wins, n_nonzero, p)`."""
    wins = sum(1 for x, y in zip(a, b, strict=True) if x > y)
    losses = sum(1 for x, y in zip(a, b, strict=True) if x < y)
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return wins, n, min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny ImageNet ViT: Muon vs Muon-Gate vs EchoMuon")
    parser.add_argument("--stage", choices=["lr_sweep", "multi_seed", "both"], default="both")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.2])
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 2e-3, 4e-3, 8e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--fixed-lr", type=float, default=0.0, help="Se > 0, fixa LR na Etapa 2.")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--adam-lr", type=float, default=2e-3)
    parser.add_argument("--gate-every", type=int, default=25)
    parser.add_argument("--data-dir", type=Path, default=Path("/content/data/tiny_imagenet"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/content/drive/MyDrive/llama-khaos/tiny_imagenet_t4.json"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        print("=== Smoke test sintético em CPU (8 métodos × 6 steps) ===")
        tr_x = torch.randint(0, 255, (64, 64, 64, 3), dtype=torch.uint8)
        tr_y = torch.randint(0, 200, (64,), dtype=torch.long)
        va_x = torch.randint(0, 255, (32, 64, 64, 3), dtype=torch.uint8)
        va_y = torch.randint(0, 200, (32,), dtype=torch.long)
        for m in (*DEFAULT_METHODS, *EXTRA_ABLATION_METHODS):
            r = run_single(
                method=m,
                noise_rate=0.0,
                lr=2e-3,
                adam_lr=2e-3,
                seed=42,
                steps=6,
                batch_size=16,
                train_x=tr_x,
                clean_train_y=tr_y,
                val_x=va_x,
                val_y=va_y,
                device="cpu",
                gate_every=2,
                compile_model=False,
            )
            print(
                f"  [ok] {m:15s} -> acc={r['val_acc']:5.2f}% "
                f"loss={r['val_loss']:.4f} ({r['elapsed_s']}s)"
            )
        print("Smoke test PASSOU!")
        return

    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    device = args.device if is_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    amp_name = "bf16" if _has_native_bf16(device) else ("fp16" if is_cuda else "fp32")
    if is_cuda:
        torch.set_float32_matmul_precision("high")
    print(f"Device: {gpu_name} | amp={amp_name} | steps={args.steps} | out={args.out}", flush=True)

    train_x, clean_train_y, val_x, val_y = load_tiny_imagenet_gpu(args.data_dir, device)

    payload: dict = {
        "benchmark": "tiny_imagenet_vit_4.8m",
        "device": gpu_name,
        "amp": amp_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "adam_lr": args.adam_lr,
        "gate_every": args.gate_every,
        "best_lr_by_noise_method": {},
        "summary": {},
        "runs": [],
    }
    if args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        payload["runs"] = list(prev.get("runs", []))
        payload["best_lr_by_noise_method"] = dict(prev.get("best_lr_by_noise_method", {}))
        print(f"Retomando {len(payload['runs'])} runs já salvos em {args.out}", flush=True)

    runs: list[dict] = payload["runs"]
    done = {(r["noise"], r["method"], r["lr"], r["seed"]) for r in runs}

    def _save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload["runs"] = runs
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for noise in args.noises:
        nkey = f"noise={noise}"
        payload["best_lr_by_noise_method"].setdefault(nkey, {})

        # Etapa 1: LR sweep (seed 42)
        if args.stage in ("lr_sweep", "both"):
            print(
                f"\n=== [noise={noise:.0%}] ETAPA 1: LR SWEEP (seed={args.seeds[0]}) ===",
                flush=True,
            )
            for method in args.methods:
                for lr in args.lrs:
                    key = (noise, method, lr, args.seeds[0])
                    if key in done:
                        continue
                    res = run_single(
                        method=method,
                        noise_rate=noise,
                        lr=lr,
                        adam_lr=args.adam_lr,
                        seed=args.seeds[0],
                        steps=args.steps,
                        batch_size=args.batch_size,
                        train_x=train_x,
                        clean_train_y=clean_train_y,
                        val_x=val_x,
                        val_y=val_y,
                        device=device,
                        gate_every=args.gate_every,
                        compile_model=not args.no_compile,
                    )
                    runs.append(res)
                    done.add(key)
                    _save()
                    print(
                        f"  [sweep n={noise:.1f}] {method:15s} lr={lr:.0e} s={args.seeds[0]} -> "
                        f"acc={res['val_acc']:5.2f}% loss={res['val_loss']:.4f} "
                        f"({res['elapsed_s']:.1f}s | {res['peak_vram_gib']:.2f} GiB)",
                        flush=True,
                    )

                sub = [
                    r
                    for r in runs
                    if r["noise"] == noise and r["method"] == method and r["seed"] == args.seeds[0]
                ]
                if sub:
                    best = max(sub, key=lambda r: r["val_acc"])
                    payload["best_lr_by_noise_method"][nkey][method] = best["lr"]
                    print(
                        f"  >>> Melhor LR ({method:15s}, n={noise:.0%}): "
                        f"{best['lr']:.0e} (acc={best['val_acc']:.2f}%)",
                        flush=True,
                    )
            _save()

        # Etapa 2: Multi-seed (5 seeds pareadas no melhor LR individual de cada método)
        if args.stage in ("multi_seed", "both"):
            print(
                f"\n=== [noise={noise:.0%}] ETAPA 2: MULTI-SEED (seeds={args.seeds}) ===",
                flush=True,
            )
            for method in args.methods:
                lr = (
                    args.fixed_lr
                    if args.fixed_lr > 0
                    else payload["best_lr_by_noise_method"][nkey].get(method, 2e-3)
                )
                for seed in args.seeds:
                    key = (noise, method, lr, seed)
                    if key in done:
                        continue
                    res = run_single(
                        method=method,
                        noise_rate=noise,
                        lr=lr,
                        adam_lr=args.adam_lr,
                        seed=seed,
                        steps=args.steps,
                        batch_size=args.batch_size,
                        train_x=train_x,
                        clean_train_y=clean_train_y,
                        val_x=val_x,
                        val_y=val_y,
                        device=device,
                        gate_every=args.gate_every,
                        compile_model=not args.no_compile,
                    )
                    runs.append(res)
                    done.add(key)
                    _save()
                    print(
                        f"  [multi n={noise:.1f}] {method:15s} lr={lr:.0e} s={seed} -> "
                        f"acc={res['val_acc']:5.2f}% loss={res['val_loss']:.4f} "
                        f"({res['elapsed_s']:.1f}s)",
                        flush=True,
                    )

            # Resumo estatístico da célula
            cell_summary: dict = {}
            accs_by_m: dict[str, list[float]] = {}
            losses_by_m: dict[str, list[float]] = {}
            seed_set = set(args.seeds)
            for method in args.methods:
                lr = (
                    args.fixed_lr
                    if args.fixed_lr > 0
                    else payload["best_lr_by_noise_method"][nkey].get(method, 2e-3)
                )
                sub = sorted(
                    [
                        r
                        for r in runs
                        if r["noise"] == noise
                        and r["method"] == method
                        and r["lr"] == lr
                        and r["seed"] in seed_set
                    ],
                    key=lambda r: r["seed"],
                )
                if not sub:
                    continue
                accs = [r["val_acc"] for r in sub]
                losses = [r["val_loss"] for r in sub]
                times = [r["elapsed_s"] for r in sub]
                accs_by_m[method] = accs
                losses_by_m[method] = losses
                cell_summary[method] = {
                    "best_lr": lr,
                    "n_seeds": len(accs),
                    "mean_acc": round(statistics.mean(accs), 2),
                    "std_acc": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                    "mean_loss": round(statistics.mean(losses), 4),
                    "std_loss": round(statistics.stdev(losses), 4) if len(losses) > 1 else 0.0,
                    "mean_elapsed_s": round(statistics.mean(times), 1),
                    "per_seed_acc": accs,
                }

            if "muon" in accs_by_m:
                for method in args.methods:
                    if method == "muon" or method not in accs_by_m:
                        continue
                    if len(accs_by_m[method]) == len(accs_by_m["muon"]) >= 2:
                        da, ta, pa = _paired_t_p(accs_by_m[method], accs_by_m["muon"])
                        dl, tl, pl = _paired_t_p(losses_by_m[method], losses_by_m["muon"])
                        wins, n_nz, p_sign = _exact_sign_test_p(
                            accs_by_m[method], accs_by_m["muon"]
                        )
                        cell_summary[method]["vs_muon"] = {
                            "delta_acc_pp": round(da, 2),
                            "t_acc": round(ta, 2),
                            "p_acc": round(pa, 4),
                            "wins_of_n": f"{wins}/{n_nz}",
                            "p_sign_exact": round(p_sign, 4),
                            "delta_loss": round(dl, 4),
                            "t_loss": round(tl, 2),
                            "p_loss": round(pl, 4),
                        }

            payload["summary"][nkey] = cell_summary
            _save()
            print(f"\n=== RESUMO TINY IMAGENET (noise={noise:.0%}) ===", flush=True)
            print(json.dumps(cell_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
