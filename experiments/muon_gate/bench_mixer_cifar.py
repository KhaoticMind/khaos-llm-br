"""Benchmark externo 2 (`MLP-Mixer` em `CIFAR-100`, limpo + 20% ruído) para `Muon-Gate`.

Segunda arquitetura independente (100% matrizes lineares 2D — zero Attention, zero Convoluções
no backbone) para testar a generalidade do `Muon-Gate` fora de LLMs e ViTs:
- Arquitetura: MLP-Mixer moderno de 6 blocos (`dim=256`, patch `4×4` -> `64` tokens,
  Token-Mixing MLP `64->256->64` + Channel-Mixing SwiGLU `256->768->256`, ~`3,8M` params).
- Regimes: `CIFAR-100` limpo (`noise=0.0`) e com `20%` de ruído simétrico de rótulo (`noise=0.2`).
- Otimizadores comparados: `Muon` (`gate_max=0.0`), `Muon-Gate (0.50)` e `Muon-Gate (1.00)`.
- Grade de `LR` independente para Muon (`5e-4, 1e-3, 2e-3, 4e-3`; `AdamW` fixo em `1e-3` para IO)
  × `3` seeds pareadas (`42, 43, 44`), comparando cada método no seu próprio melhor `LR`.
- Otimizado para alta velocidade em GPU: CIFAR-100 residente em VRAM + augmentation vetorizado +
  Newton-Schulz em lote (`bmm`) + `torch.compile` reutilizado + auto `bf16`/`fp16 + GradScaler`.

Uso via Colab CLI:
    colab run --gpu T4 -s mixer_t4 experiments/muon_gate/bench_mixer_cifar.py
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import statistics
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _has_native_bf16(device: str) -> bool:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


def _newton_schulz_batched(
    stack: torch.Tensor,
    beta_gate: float = 0.0,
    ns_steps: int = 5,
    ns_coeffs: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
    eps: float = 1e-7,
    use_bf16: bool = False,
) -> torch.Tensor:
    """Newton-Schulz + Noise Gate cúbico vetorizado sobre `(K, M, N)` com `M <= N`."""
    a, b, c = ns_coeffs
    x = stack.to(dtype=torch.bfloat16 if use_bf16 else torch.float32)

    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1) + eps
    x = x / norms
    if beta_gate > 0.0:
        x3 = (x @ x.transpose(-2, -1)) @ x
        x3 = x3 / (x3.flatten(1).norm(dim=1).view(-1, 1, 1) + eps)
        x = (1.0 - beta_gate) * x + beta_gate * x3
        x = x / (x.flatten(1).norm(dim=1).view(-1, 1, 1) + eps)

    for _ in range(ns_steps):
        gram = x @ x.transpose(-2, -1)
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x
    return x


class MuonGateOptimizer(torch.optim.Optimizer):
    """Muon padrão (`gate_beta=0`) ou Spectral-Gated Muon com Newton-Schulz em lote."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.05,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        gate_beta: float = 0.0,
        use_bf16_ns: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_beta=gate_beta,
            use_bf16_ns=use_bf16_ns,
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
            wd = group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            gate_beta = group["gate_beta"]
            use_bf16_ns = group["use_bf16_ns"]

            buckets: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor, bool]]] = (
                defaultdict(list)
            )
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if nesterov else buf
                transposed = upd.size(0) > upd.size(1)
                if transposed:
                    upd = upd.T
                buckets[(upd.size(0), upd.size(1))].append((p, upd, transposed))

            for (_m, n), items in buckets.items():
                stack = torch.stack([upd for _, upd, _ in items], dim=0)
                ortho_stack = _newton_schulz_batched(
                    stack,
                    beta_gate=gate_beta,
                    ns_steps=ns_steps,
                    eps=eps,
                    use_bf16=use_bf16_ns and stack.is_cuda,
                )
                adj_lr = lr * 0.2 * math.sqrt(n)
                for idx, (p, _, transposed) in enumerate(items):
                    ortho = ortho_stack[idx].T if transposed else ortho_stack[idx]
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho.to(dtype=p.dtype), alpha=-adj_lr)
        return loss


def get_cosine_lr(step: int, max_lr: float, min_lr: float, warmup: int, total: int) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def get_cosine_gate(step: int, warmup: int, total: int, gate_max: float) -> float:
    if step < warmup or gate_max <= 0.0:
        return 0.0
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return gate_max * 0.5 * (1.0 - math.cos(math.pi * prog))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class MixerBlock(nn.Module):
    """Bloco MLP-Mixer: Token-Mixing MLP + Channel-Mixing SwiGLU (100% matrizes 2D)."""

    def __init__(
        self, num_tokens: int = 64, dim: int = 256, token_mlp: int = 256, channel_mlp: int = 768
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.tok_fc1 = nn.Linear(num_tokens, token_mlp, bias=False)
        self.tok_fc2 = nn.Linear(token_mlp, num_tokens, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ch_gate = nn.Linear(dim, channel_mlp, bias=False)
        self.ch_up = nn.Linear(dim, channel_mlp, bias=False)
        self.ch_down = nn.Linear(channel_mlp, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).transpose(1, 2)
        h = self.tok_fc2(F.gelu(self.tok_fc1(h))).transpose(1, 2)
        x = x + h
        h2 = self.norm2(x)
        x = x + self.ch_down(F.silu(self.ch_gate(h2)) * self.ch_up(h2))
        return x


class CompactMLPMixer(nn.Module):
    """MLP-Mixer compacto (6 blocos, dim=256, patch=4 -> 64 tokens, ~3,8M params)."""

    def __init__(
        self,
        num_classes: int = 100,
        dim: int = 256,
        depth: int = 6,
        token_mlp: int = 256,
        channel_mlp: int = 768,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        num_tokens = (32 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [MixerBlock(num_tokens, dim, token_mlp, channel_mlp) for _ in range(depth)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_optimizers(
    model: nn.Module,
    lr: float,
    adam_lr: float,
    weight_decay: float,
    device: str,
    use_bf16_ns: bool,
):
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_io = any(k in name for k in ("patch_embed", "head"))
        if p.ndim == 2 and not is_io:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    opt_muon = MuonGateOptimizer(
        muon_params,
        lr=lr,
        weight_decay=weight_decay,
        momentum=0.95,
        nesterov=True,
        use_bf16_ns=use_bf16_ns,
    )
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=adam_lr,
        betas=(0.9, 0.95),
        fused=device.startswith("cuda"),
    )
    return opt_muon, opt_adam


def _load_cifar100_arrays(data_dir: Path) -> tuple[np.ndarray, list[int], np.ndarray, list[int]]:
    """Carrega CIFAR-100 via `torchvision` (se instalado) ou tar oficial em stdlib puro."""
    try:
        from torchvision import datasets

        tr = datasets.CIFAR100(str(data_dir), train=True, download=True)
        te = datasets.CIFAR100(str(data_dir), train=False, download=True)
        return tr.data, list(tr.targets), te.data, list(te.targets)
    except ImportError:
        pass

    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / "cifar-100-python"
    tar_path = data_dir / "cifar-100-python.tar.gz"
    if not (extracted / "train").exists():
        if not tar_path.exists():
            url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
            print(f"Baixando CIFAR-100 oficial de {url} ...", flush=True)
            urllib.request.urlretrieve(url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(data_dir, filter="data")

    with (extracted / "train").open("rb") as f:
        tr_d = pickle.load(f, encoding="bytes")
    with (extracted / "test").open("rb") as f:
        te_d = pickle.load(f, encoding="bytes")
    tr_x = tr_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    te_x = te_d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return tr_x, list(tr_d[b"fine_labels"]), te_x, list(te_d[b"fine_labels"])


def load_cifar100_gpu(data_dir: Path, device: str):
    """Carrega CIFAR-100 uma única vez já normalizado direto na GPU (~700 MB VRAM)."""
    tr_np, tr_lbl, te_np, te_lbl = _load_cifar100_arrays(data_dir)

    mean = torch.tensor((0.5071, 0.4867, 0.4408), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2675, 0.2565, 0.2761), device=device).view(1, 3, 1, 1)

    train_x = torch.from_numpy(tr_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    train_x = (train_x / 255.0 - mean) / std
    train_y = torch.tensor(tr_lbl, dtype=torch.long, device=device)

    test_x = torch.from_numpy(te_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    test_x = (test_x / 255.0 - mean) / std
    test_y = torch.tensor(te_lbl, dtype=torch.long, device=device)
    return train_x, train_y, test_x, test_y


def gpu_augment_batch(
    x: torch.Tensor,
    grid_y: torch.Tensor,
    grid_x: torch.Tensor,
    batch_idx: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """RandomCrop(32, pad=4) + RandomHorizontalFlip(0.5) 100% vetorizado na GPU."""
    bsz = x.size(0)
    padded = F.pad(x, (4, 4, 4, 4), mode="constant", value=0.0)
    dy = torch.randint(0, 9, (bsz, 1, 1), generator=gen, device=x.device)
    dx = torch.randint(0, 9, (bsz, 1, 1), generator=gen, device=x.device)
    ys = grid_y + dy
    xs = grid_x + dx
    crops = padded[batch_idx, :, ys, xs].permute(0, 3, 1, 2)
    flip = torch.rand((bsz, 1, 1, 1), generator=gen, device=x.device) < 0.5
    return torch.where(flip, crops.flip(-1), crops)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    device: str,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, test_x.size(0)
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    for i in range(0, total, 512):
        imgs = test_x[i : i + 512]
        labels = test_y[i : i + 512]
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += loss.item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
    model.train()
    return total_loss / total, 100.0 * correct / total


def run_single(
    *,
    model: CompactMLPMixer,
    train_model: nn.Module,
    train_x: torch.Tensor,
    clean_train_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    noise_rate: float,
    gate_max: float,
    lr: float,
    adam_lr: float,
    seed: int,
    epochs: int,
    batch_size: int,
    device: str,
) -> dict:
    torch.manual_seed(seed)
    is_cuda = device.startswith("cuda")
    if is_cuda:
        torch.cuda.manual_seed(seed)
    native_bf16 = _has_native_bf16(device)
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    use_amp = is_cuda
    use_scaler = is_cuda and not native_bf16
    dev_type = "cuda" if is_cuda else "cpu"

    if noise_rate > 0.0:
        g_noise = torch.Generator(device=device).manual_seed(seed + 999)
        mask = torch.rand(clean_train_y.size(0), generator=g_noise, device=device) < noise_rate
        rand_labels = torch.randint(
            0, 100, (clean_train_y.size(0),), generator=g_noise, device=device
        )
        train_y = torch.where(mask, rand_labels, clean_train_y)
    else:
        train_y = clean_train_y

    torch.manual_seed(seed)
    fresh = CompactMLPMixer()
    model.load_state_dict(fresh.state_dict())
    opt_muon, opt_adam = build_optimizers(
        model,
        lr=lr,
        adam_lr=adam_lr,
        weight_decay=0.05,
        device=device,
        use_bf16_ns=native_bf16,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    n_samples = train_x.size(0)
    steps_per_epoch = n_samples // batch_size
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * 0.08))

    ar = torch.arange(32, device=device)
    grid_y = ar.view(1, 32, 1).expand(batch_size, 32, 32)
    grid_x = ar.view(1, 1, 32).expand(batch_size, 32, 32)
    batch_idx = torch.arange(batch_size, device=device).view(batch_size, 1, 1)
    g_aug = torch.Generator(device=device).manual_seed(seed)

    step = 0
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    train_model.train()
    for _epoch in range(epochs):
        perm = torch.randperm(n_samples, generator=g_aug, device=device)
        for b in range(steps_per_epoch):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            imgs = gpu_augment_batch(train_x[idx], grid_y, grid_x, batch_idx, g_aug)
            labels = train_y[idx]

            cur_lr = get_cosine_lr(step, lr, lr * 0.05, warmup_steps, total_steps)
            cur_adam_lr = get_cosine_lr(step, adam_lr, adam_lr * 0.05, warmup_steps, total_steps)
            cur_gate = get_cosine_gate(step, warmup_steps, total_steps, gate_max)
            for g in opt_muon.param_groups:
                g["lr"] = cur_lr
                g["gate_beta"] = cur_gate
            for g in opt_adam.param_groups:
                g["lr"] = cur_adam_lr

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
                logits = train_model(imgs)
                loss = F.cross_entropy(logits, labels)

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
            step += 1

    if is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    test_loss, test_acc = evaluate(model, test_x, test_y, device, amp_dtype, use_amp)
    return {
        "noise": noise_rate,
        "gate_max": gate_max,
        "lr": lr,
        "seed": seed,
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 2),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MLP-Mixer CIFAR-100: Muon vs Gate.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/cifar100"))
    parser.add_argument("--out", type=Path, default=Path("/tmp/mixer_cifar100_results.json"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.2])
    parser.add_argument("--gates", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--lrs", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3, 4e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    is_cuda = args.device.startswith("cuda")
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"
    native_bf16 = _has_native_bf16(args.device)
    amp_name = "bf16" if native_bf16 else "fp16"
    if is_cuda:
        torch.set_float32_matmul_precision("high")
    print(f"Device: {gpu_name} | native_bf16={native_bf16} | amp={amp_name}")
    total_runs = len(args.noises) * len(args.gates) * len(args.lrs) * len(args.seeds)
    print(f"MLP-Mixer CIFAR-100 | Total de runs: {total_runs} ({args.epochs} épocas, GPU-resident)")

    train_x, clean_train_y, test_x, test_y = load_cifar100_gpu(args.data_dir, args.device)
    base_model = CompactMLPMixer().to(args.device)
    train_model = torch.compile(base_model) if (not args.no_compile and is_cuda) else base_model

    runs: list[dict] = []
    idx = 0
    for noise in args.noises:
        for gate in args.gates:
            for lr in args.lrs:
                for seed in args.seeds:
                    idx += 1
                    res = run_single(
                        model=base_model,
                        train_model=train_model,
                        train_x=train_x,
                        clean_train_y=clean_train_y,
                        test_x=test_x,
                        test_y=test_y,
                        noise_rate=noise,
                        gate_max=gate,
                        lr=lr,
                        adam_lr=args.adam_lr,
                        seed=seed,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        device=args.device,
                    )
                    runs.append(res)
                    print(
                        f"[{idx:2d}/{total_runs}] noise={noise:.1f} gate={gate:.2f} "
                        f"lr={lr:.0e} seed={seed} -> acc={res['test_acc']:5.2f}% "
                        f"loss={res['test_loss']:.4f} ({res['elapsed_s']:.1f}s)",
                        flush=True,
                    )
                    args.out.write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")

    summary: dict = {}
    print("\n================ RESUMO FINAL MLP-MIXER (Melhor LR por otimizador) ================")
    for noise in args.noises:
        summary[f"noise={noise}"] = {}
        print(f"\n--- CIFAR-100 (noise={noise:.0%}) ---")
        for gate in args.gates:
            best_lr_entry = None
            for lr in args.lrs:
                sub = [
                    r
                    for r in runs
                    if r["noise"] == noise and r["gate_max"] == gate and r["lr"] == lr
                ]
                accs = [r["test_acc"] for r in sub]
                losses = [r["test_loss"] for r in sub]
                entry = {
                    "lr": lr,
                    "mean_acc": round(statistics.mean(accs), 2),
                    "std_acc": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
                    "mean_loss": round(statistics.mean(losses), 4),
                    "std_loss": round(statistics.stdev(losses), 4) if len(losses) > 1 else 0.0,
                }
                if best_lr_entry is None or entry["mean_acc"] > best_lr_entry["mean_acc"]:
                    best_lr_entry = entry
            assert best_lr_entry is not None
            label = "Muon (0.00)" if gate == 0.0 else f"Muon-Gate ({gate:.2f})"
            summary[f"noise={noise}"][label] = best_lr_entry
            print(
                f"  {label:18s} | best_lr={best_lr_entry['lr']:.0e} | "
                f"acc={best_lr_entry['mean_acc']:5.2f} ± {best_lr_entry['std_acc']:.2f}% | "
                f"loss={best_lr_entry['mean_loss']:.4f} ± {best_lr_entry['std_loss']:.4f}"
            )

    payload = {
        "benchmark": "mlp_mixer_cifar100",
        "device": gpu_name,
        "amp": amp_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "adam_lr": args.adam_lr,
        "summary": summary,
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n===JSON_START===")
    print(json.dumps(payload))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
