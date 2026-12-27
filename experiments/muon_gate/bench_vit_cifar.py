"""Benchmark externo reprodutível (`ViT` em `CIFAR-100`, limpo + 20% ruído) para `Muon-Gate`.

Inspirado no protocolo do paper *EchoMuon* (Mastromichalakis, 2026) para eliminar o
*Learning-Rate Confound* e testar generalidade fora de LLMs:
- Arquitetura: ViT moderno de 6 camadas (`dim=256`, `4` heads, `SwiGLU`, patch `4×4`, ~`4,8M`).
- Regimes: `CIFAR-100` limpo (`noise=0.0`) e com `20%` de ruído simétrico de rótulo (`noise=0.2`).
- Otimizadores comparados: `Muon` (`gate_max=0.0`), `Muon-Gate (0.50)` e `Muon-Gate (1.00)`.
- Grade de `LR` independente para Muon (`5e-4, 1e-3, 2e-3, 4e-3`; `AdamW` fixo em `1e-3` para IO)
  × `3` seeds pareadas (`42, 43, 44`), comparando cada método no seu próprio melhor `LR`.
- Zero dependências extras além de `torch` e `torchvision` (roda direto no Google Colab L4/A100!).

Uso no Colab L4:
    python -u experiments/muon_gate/bench_vit_cifar.py --out vit_cifar100_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _newton_schulz_gated(
    g: torch.Tensor,
    beta_gate: float = 0.0,
    ns_steps: int = 5,
    ns_coeffs: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
    eps: float = 1e-7,
) -> torch.Tensor:
    """Ortogonalização Newton-Schulz com pré-filtro Noise Gate cúbico (`s -> s^3`)."""
    a, b, c = ns_coeffs
    x = g.to(dtype=torch.bfloat16 if g.is_cuda else torch.float32)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x = x / (x.norm() + eps)
    if beta_gate > 0.0:
        x3 = (x @ x.T) @ x
        x3 = x3 / (x3.norm() + eps)
        x = (1.0 - beta_gate) * x + beta_gate * x3
        x = x / (x.norm() + eps)

    for _ in range(ns_steps):
        gram = x @ x.T
        gram2 = gram @ gram
        x = a * x + (b * gram + c * gram2) @ x

    if transposed:
        x = x.T
    return x


class MuonGateOptimizer(torch.optim.Optimizer):
    """Muon padrão (`gate_beta=0`) ou Spectral-Gated Muon (`gate_beta > 0`)."""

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
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_beta=gate_beta,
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

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mu).add_(g)
                update_in = g.add(buf, alpha=mu) if nesterov else buf

                ortho = _newton_schulz_gated(
                    update_in, beta_gate=gate_beta, ns_steps=ns_steps, eps=eps
                ).to(dtype=p.dtype)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                adj_lr = lr * 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                p.add_(ortho, alpha=-adj_lr)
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


class ViTBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 4, mlp_dim: int = 768) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.gate_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.up_proj = nn.Linear(dim, mlp_dim, bias=False)
        self.down_proj = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, n, d))
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class CompactViT(nn.Module):
    """ViT compacto (6 camadas, dim=256, patch=4 -> 65 tokens) para CIFAR-100."""

    def __init__(
        self,
        num_classes: int = 100,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        mlp_dim: int = 768,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        num_patches = (32 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(dim, num_heads, mlp_dim) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x[:, 0]))


def build_optimizers(
    model: nn.Module, lr: float, adam_lr: float, weight_decay: float, device: str
):
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_io = any(k in name for k in ("patch_embed", "head", "pos_embed", "cls_token"))
        if p.ndim == 2 and not is_io:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    opt_muon = MuonGateOptimizer(
        muon_params, lr=lr, weight_decay=weight_decay, momentum=0.95, nesterov=True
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


def make_cifar100_loaders(
    data_dir: Path, batch_size: int, noise_rate: float, seed: int, pin_memory: bool = True
):
    from torchvision import datasets, transforms

    mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    tf_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_ds = datasets.CIFAR100(str(data_dir), train=True, download=True, transform=tf_train)
    test_ds = datasets.CIFAR100(str(data_dir), train=False, download=True, transform=tf_test)

    if noise_rate > 0.0:
        g = torch.Generator().manual_seed(seed + 999)
        targets = torch.tensor(train_ds.targets, dtype=torch.long)
        mask = torch.rand(len(targets), generator=g) < noise_rate
        rand_labels = torch.randint(0, 100, (len(targets),), generator=g)
        targets = torch.where(mask, rand_labels, targets)
        train_ds.targets = targets.tolist()

    g_loader = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=pin_memory,
        persistent_workers=True,
        drop_last=True,
        generator=g_loader,
    )
    test_loader = DataLoader(
        test_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=pin_memory
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: str, use_bf16: bool
) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += loss.item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        total += labels.size(0)
    model.train()
    return total_loss / total, 100.0 * correct / total


def run_single(
    *,
    data_dir: Path,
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
    use_bf16 = is_cuda and torch.cuda.is_bf16_supported()
    dev_type = "cuda" if is_cuda else "cpu"

    train_loader, test_loader = make_cifar100_loaders(
        data_dir, batch_size, noise_rate, seed, pin_memory=is_cuda
    )
    model = CompactViT().to(device)
    opt_muon, opt_adam = build_optimizers(
        model, lr=lr, adam_lr=adam_lr, weight_decay=0.05, device=device
    )

    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(total_steps * 0.08))
    step = 0
    t0 = time.perf_counter()

    model.train()
    for _epoch in range(epochs):
        for imgs, labels in train_loader:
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
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(imgs)
                loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step()
            opt_adam.step()
            step += 1

    elapsed = time.perf_counter() - t0
    test_loss, test_acc = evaluate(model, test_loader, device, use_bf16)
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
    parser = argparse.ArgumentParser(description="Benchmark ViT CIFAR-100: Muon vs Muon-Gate.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/cifar100"))
    parser.add_argument("--out", type=Path, default=Path("vit_cifar100_muon_gate_results.json"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--adam-lr", type=float, default=1e-3)
    parser.add_argument("--noises", type=float, nargs="+", default=[0.0, 0.2])
    parser.add_argument("--gates", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--lrs", type=float, nargs="+", default=[5e-4, 1e-3, 2e-3, 4e-3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    if args.device.startswith("cuda"):
        print(f"GPU: {torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()}")
    total_runs = len(args.noises) * len(args.gates) * len(args.lrs) * len(args.seeds)
    print(f"Total de runs planejados: {total_runs} ({args.epochs} épocas cada)")

    runs: list[dict] = []
    done_keys: set[tuple[float, float, float, int]] = set()
    if args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        runs = list(prev.get("runs", []))
        done_keys = {(r["noise"], r["gate_max"], r["lr"], r["seed"]) for r in runs}
        if done_keys:
            print(f"Retomando {len(done_keys)} runs já salvos em {args.out}")

    idx = 0
    for noise in args.noises:
        for gate in args.gates:
            for lr in args.lrs:
                for seed in args.seeds:
                    idx += 1
                    key = (noise, gate, lr, seed)
                    if key in done_keys:
                        continue
                    res = run_single(
                        data_dir=args.data_dir,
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
                        f"loss={res['test_loss']:.4f} ({res['elapsed_s']:.1f}s)"
                    )
                    args.out.write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")

    # Resumo por (noise, gate): seleciona o melhor LR por média de test_acc e reporta média ± dp
    summary: dict = {}
    print("\n================ RESUMO FINAL (Melhor LR por otimizador, média ± dp) ================")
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

    args.out.write_text(
        json.dumps({"summary": summary, "runs": runs}, indent=2), encoding="utf-8"
    )
    print(f"\nSalvo em: {args.out}")


if __name__ == "__main__":
    main()
