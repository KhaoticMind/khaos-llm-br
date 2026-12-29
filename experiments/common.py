"""Infraestrutura compartilhada do Mini-Lab `~22M` (`experiments/`).

Garante controle científico estrito entre TODOS os experimentos arquiteturais:
- Mesmo orçamento de dados: `6.700` steps × `65.536` tok/step = `~439,1M` tokens (Chinchilla `20x`).
- Mesma `seed = 42`, mesmos lotes de `train.bin` e mesma amostra fixa de `val.bin`.
- Mesmo otimizador (`AdamW`, `max_lr = 1e-3`, warmup `200` steps + cosine decay até `1e-4`),
  `bf16` + `torch.compile`, e relatório JSON padronizado em `checkpoints/experiments/<nome>/`.
"""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

from llama_khaos.model import LlamaConfig
from llama_khaos.train.dataset import MemmapBatchSampler
from llama_khaos.train.optim import build_adamw_optimizer, get_cosine_lr
from llama_khaos.train.trainer import evaluate_loss

# Configuração padrão do Mini-Lab: 10 camadas, 22.028.160 parâmetros (22,03M)
LAB_MODEL_CFG = LlamaConfig(
    vocab_size=16_384,
    max_position_embeddings=1_024,
    hidden_size=384,
    intermediate_size=1_024,
    num_hidden_layers=10,
    num_attention_heads=6,
    num_key_value_heads=2,  # GQA 3:1, head_dim = 64
    rms_norm_eps=1e-5,
    rope_theta=10_000.0,
    tie_word_embeddings=True,
)

# Hiperparâmetros fixos de treino para comparação justa (100% constantes entre experimentos)
LAB_TRAIN_BIN = Path("data/shards/train.bin")
LAB_VAL_BIN = Path("data/shards/val.bin")
LAB_TOKENIZER_PATH = Path("outputs/tokenizers/gigaverbo_00/tokenizer.json")
LAB_BYTES_PER_TOKEN = 4.240  # taxa medida do nosso BPE em pt-BR (para calcular BPB)

LAB_SEQ_LEN = 1_024
LAB_MICRO_BATCH = 16
LAB_GRAD_ACCUM = 4  # 16 × 4 × 1024 = 65.536 tokens/step
LAB_MAX_STEPS = 6_700  # 6.700 × 65.536 = 439.091.200 tokens (~20× 22M)
LAB_WARMUP_STEPS = 200
LAB_MAX_LR = 1e-3  # modelos menores (~22M) toleram e rendem melhor com LR um pouco maior que 100M
LAB_MIN_LR = 1e-4
LAB_WEIGHT_DECAY = 0.1
LAB_GRAD_CLIP = 1.0
LAB_EVAL_INTERVAL = 500
LAB_EVAL_BATCHES = 20
LAB_LOG_INTERVAL = 50
LAB_SEED = 42


def seed_everything(seed: int = LAB_SEED) -> None:
    """Fixa seeds globais (Python, NumPy, PyTorch CPU/CUDA) antes da inicialização do modelo."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_khaos_score(exp: dict, baseline: dict) -> float:
    """Calcula o Score do Mini-Lab (`baseline = 100.0`, quanto maior melhor).

    Fórmula multiplicativa por elasticidade:
        Score = 100
              * (exp(val_loss_base - val_loss_exp)) ** 1.5   # Qualidade (7,5x vel | 15x VRAM)
              * (tok_s_exp / tok_s_base)            ** 0.20  # Velocidade (2x VRAM)
              * (vram_base / vram_exp)              ** 0.10  # Memória (desempate leve)
    """
    ppl_ratio = math.exp(baseline["best_val_loss"] - exp["best_val_loss"])
    tps_ratio = exp["avg_tok_s"] / max(baseline["avg_tok_s"], 1e-6)
    vram_ratio = (
        baseline["peak_vram_gib"] / max(exp["peak_vram_gib"], 1e-6)
        if exp["peak_vram_gib"] > 0 and baseline["peak_vram_gib"] > 0
        else 1.0
    )
    return round(100.0 * (ppl_ratio**1.5) * (tps_ratio**0.20) * (vram_ratio**0.10), 2)


def _newton_schulz_gated(
    g: torch.Tensor,
    beta_gate: float = 0.0,
    ns_steps: int = 5,
    ns_coeffs: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
    eps: float = 1e-7,
    gate_power: int = 1,
) -> torch.Tensor:
    """Ortogonalização Newton-Schulz alinhada ao `torch.optim._muon` + pré-filtro `(X Xᵀ)^p X`."""
    assert g.ndim == 2
    a, b, c = ns_coeffs
    x = g.to(dtype=torch.bfloat16, copy=True)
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

    if transposed:
        x = x.T
    return x


class MuonGateOptimizer(torch.optim.Optimizer):
    """Muon com Noise Gate espectral (`v2`: paridade exata com `torch.optim.Muon` em `beta=0`)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        gate_beta: float = 0.0,
        gate_power: int = 1,
        norm_matched: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_beta=gate_beta,
            gate_power=gate_power,
            norm_matched=norm_matched,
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
            gate_beta = float(group["gate_beta"])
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
                buf.lerp_(g, 1.0 - mu)
                update_in = g.lerp(buf, mu) if nesterov else buf

                if norm_matched and gate_beta > 0.0:
                    ortho_muon = _newton_schulz_gated(
                        update_in, beta_gate=0.0, ns_steps=ns_steps, eps=eps
                    )
                    ortho_gated = _newton_schulz_gated(
                        update_in,
                        beta_gate=gate_beta,
                        ns_steps=ns_steps,
                        eps=eps,
                        gate_power=gate_power,
                    )
                    ratio = ortho_gated.norm() / ortho_muon.norm().clamp(min=eps)
                    ortho = (ortho_muon * ratio).to(dtype=p.dtype)
                else:
                    ortho = _newton_schulz_gated(
                        update_in,
                        beta_gate=gate_beta,
                        ns_steps=ns_steps,
                        eps=eps,
                        gate_power=gate_power,
                    ).to(dtype=p.dtype)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                adj_lr = lr * 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                p.add_(ortho, alpha=-adj_lr)

        return loss


class EchoMuonOptimizer(torch.optim.Optimizer):
    """EchoMuon fiel a Mastromichalakis (2026) alinhado ao `lerp_` do `torch.optim.Muon`."""

    def __init__(
        self,
        params,
        lr: float = LAB_MAX_LR,
        weight_decay: float = LAB_WEIGHT_DECAY,
        momentum: float = 0.95,
        slow_beta: float = 0.99,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        gate_every: int = 100,
        gate_floor: float = 0.1,
        gate_lambda: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            slow_beta=slow_beta,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            gate_every=max(1, gate_every),
            gate_floor=gate_floor,
            gate_lambda=gate_lambda,
        )
        super().__init__(params, defaults)
        self._t = 0

    @torch.no_grad()
    def _refresh_gate(self, p: torch.Tensor, group: dict) -> None:
        st = self.state[p]
        m1 = st["buf"].float()
        m2 = st["buf2"].float()
        if m1.size(0) > m1.size(1):
            m1, m2 = m1.T, m2.T
        gram = m1 @ m1.T
        if not torch.isfinite(gram).all():
            return
        try:
            evals, u_mat = torch.linalg.eigh(gram)
        except RuntimeError:
            return
        evals = evals.clamp_min(1e-12)
        c_diag = (u_mat.T @ (m2 @ m1.T) @ u_mat).diagonal() / evals
        med = torch.quantile(c_diag, 0.5).clamp_min(1e-12)
        st["gate_U"] = u_mat
        st["gate_g"] = (c_diag / med).clamp(group["gate_floor"], 1.0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._t += 1

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            slow_beta = group["slow_beta"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            gate_lambda = group["gate_lambda"]
            refresh = self._t % group["gate_every"] == 0

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                    st["buf2"] = torch.zeros_like(g)
                if refresh:
                    self._refresh_gate(p, group)
                buf, buf2 = st["buf"], st["buf2"]
                buf.lerp_(g, 1.0 - mu)
                buf2.lerp_(g, 1.0 - slow_beta)
                update_in = g.lerp(buf, mu) if nesterov else buf
                ortho = _newton_schulz_gated(
                    update_in, beta_gate=0.0, ns_steps=ns_steps, eps=eps
                ).float()
                if "gate_U" in st and gate_lambda > 0.0:
                    u_mat, gate_g = st["gate_U"], st["gate_g"]
                    g_eff = 1.0 - gate_lambda * (1.0 - gate_g)
                    transposed = ortho.size(0) > ortho.size(1)
                    o_mat = ortho.T if transposed else ortho
                    o_mat = o_mat - u_mat @ ((1.0 - g_eff).unsqueeze(1) * (u_mat.T @ o_mat))
                    ortho = o_mat.T if transposed else o_mat
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                adj_lr = lr * 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                p.add_(ortho.to(dtype=p.dtype), alpha=-adj_lr)
        return loss


def get_cosine_gate_beta(step: int, warmup_steps: int, max_steps: int, gate_max: float) -> float:
    """`0.0` durante o warmup (Muon puro) e sobe em curva cosseno até `gate_max` no final."""
    if step < warmup_steps or gate_max <= 0.0:
        return 0.0
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return gate_max * 0.5 * (1.0 - math.cos(math.pi * progress))


def _split_muon_adam_params(
    model: nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Separa matrizes 2D internas (Muon) de embeddings/cabeça e vetores 1D (AdamW)."""
    seen: set[int] = set()
    muon_params: list[torch.nn.Parameter] = []
    adam_decay: list[torch.nn.Parameter] = []
    adam_no_decay: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_emb_or_head = "embed_tokens" in name or "lm_head" in name
        if p.ndim == 2 and not is_emb_or_head:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)
    return muon_params, adam_decay, adam_no_decay


def build_muon_hybrid_optimizers(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    use_fused: bool = True,
) -> list[torch.optim.Optimizer]:
    """Cria o par oficial `(Muon, AdamW)` estilo Moonshot/DeepSeek."""
    muon_params, adam_decay, adam_no_decay = _split_muon_adam_params(model)
    optim_muon = torch.optim.Muon(
        muon_params,
        lr=lr,
        weight_decay=weight_decay,
        momentum=0.95,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    optim_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    return [optim_muon, optim_adam]


def build_muon_gate_hybrid_optimizers(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    use_fused: bool = True,
) -> list[torch.optim.Optimizer]:
    """Cria o par `(MuonGateOptimizer, AdamW)` com a mesma partição exata do `Muon`."""
    muon_params, adam_decay, adam_no_decay = _split_muon_adam_params(model)
    optim_muon = MuonGateOptimizer(
        muon_params,
        lr=lr,
        weight_decay=weight_decay,
        momentum=0.95,
        nesterov=True,
    )
    optim_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    return [optim_muon, optim_adam]


def build_echomuon_hybrid_optimizers(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    use_fused: bool = True,
) -> list[torch.optim.Optimizer]:
    """Cria o par `(EchoMuonOptimizer, AdamW)` com a mesma partição exata do `Muon`."""
    muon_params, adam_decay, adam_no_decay = _split_muon_adam_params(model)
    optim_echo = EchoMuonOptimizer(
        muon_params,
        lr=lr,
        weight_decay=weight_decay,
        momentum=0.95,
        slow_beta=0.99,
        nesterov=True,
        gate_every=100,
        gate_floor=0.1,
        gate_lambda=1.0,
    )
    optim_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": weight_decay},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )
    return [optim_echo, optim_adam]


def apply_fp8_tensorwise(model: nn.Module) -> None:
    """Converte todas as camadas lineares internas para FP8 `tensorwise`, mantendo `lm_head`."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
    convert_to_float8_training(
        model, module_filter_fn=lambda _m, fqn: fqn != "lm_head", config=fp8_cfg
    )


def run_lab_experiment(
    name: str,
    model: nn.Module,
    *,
    device: str = "cuda",
    use_bf16: bool = True,
    compile_model: bool = True,
    optimizer_type: str = "adamw",
    gate_max: float = 1.0,
    gate_power: int = 1,
    gate_constant: bool = False,
    norm_matched: bool = False,
    max_steps: int = LAB_MAX_STEPS,
    micro_batch_size: int = LAB_MICRO_BATCH,
    grad_accum_steps: int = LAB_GRAD_ACCUM,
    max_lr: float = LAB_MAX_LR,
    min_lr: float = LAB_MIN_LR,
    warmup_steps: int = LAB_WARMUP_STEPS,
    eval_interval: int = LAB_EVAL_INTERVAL,
    log_interval: int = LAB_LOG_INTERVAL,
    seed: int = LAB_SEED,
    notes: str = "",
    extra_summary_fn=None,
) -> dict:
    """Executa um experimento padronizado do Mini-Lab `22M` e salva métricas e `summary.json`."""
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    out_dir = Path("checkpoints/experiments") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path("experiments") / name
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = results_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()

    n_params = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    if optimizer_type == "muon":
        optimizers = build_muon_hybrid_optimizers(
            model, lr=max_lr, weight_decay=LAB_WEIGHT_DECAY, use_fused=device.startswith("cuda")
        )
    elif optimizer_type == "muon_gate":
        optimizers = build_muon_gate_hybrid_optimizers(
            model, lr=max_lr, weight_decay=LAB_WEIGHT_DECAY, use_fused=device.startswith("cuda")
        )
    elif optimizer_type == "echomuon":
        optimizers = build_echomuon_hybrid_optimizers(
            model, lr=max_lr, weight_decay=LAB_WEIGHT_DECAY, use_fused=device.startswith("cuda")
        )
    elif optimizer_type == "adamw":
        optimizers = [
            build_adamw_optimizer(
                model,
                lr=max_lr,
                weight_decay=LAB_WEIGHT_DECAY,
                betas=(0.9, 0.95),
                use_fused=device.startswith("cuda"),
            )
        ]
    else:
        raise ValueError(
            f"optimizer_type inválido: {optimizer_type!r}. Use 'adamw', 'muon' ou 'muon_gate'."
        )

    if compile_model and device.startswith("cuda"):
        model = torch.compile(model)  # type: ignore[assignment]

    train_sampler = MemmapBatchSampler(LAB_TRAIN_BIN, LAB_SEQ_LEN, seed=seed)
    val_sampler = MemmapBatchSampler(LAB_VAL_BIN, LAB_SEQ_LEN, seed=seed + 1)
    tokenizer = (
        Tokenizer.from_file(str(LAB_TOKENIZER_PATH)) if LAB_TOKENIZER_PATH.exists() else None
    )

    use_autocast = use_bf16 and device.startswith("cuda")
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_autocast
        else nullcontext()
    )

    tokens_per_step = micro_batch_size * grad_accum_steps * LAB_SEQ_LEN
    print(
        f"=== Mini-Lab 22M | Experimento: {name} ===\n"
        f"  Parâmetros:  {n_params:,} ({n_params / 1e6:.2f}M)\n"
        f"  Tokens/step: {tokens_per_step:,} "
        f"(micro={micro_batch_size} × accum={grad_accum_steps})\n"
        f"  Passos:      {max_steps:,} (~{max_steps * tokens_per_step / 1e6:.1f}M tokens)\n"
        f"  Otimizador:  {optimizer_type} | Dispositivo: {device} "
        f"(bf16={use_autocast}, compile={compile_model})\n"
        f"  Notas:       {notes or '—'}"
    )

    t_start = time.perf_counter()
    t_log = t_start
    best_val_loss = float("inf")
    last_train_loss = float("nan")
    val_history: list[dict] = []
    tps_samples: list[float] = []

    model.train()
    for step in range(1, max_steps + 1):
        lr = get_cosine_lr(
            step=step - 1,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
        )
        if optimizer_type == "muon_gate":
            if gate_constant:
                gate_beta = 0.0 if (step - 1) < warmup_steps else gate_max
            else:
                gate_beta = get_cosine_gate_beta(
                    step=step - 1,
                    warmup_steps=warmup_steps,
                    max_steps=max_steps,
                    gate_max=gate_max,
                )
        else:
            gate_beta = 0.0
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = lr
                if "gate_beta" in group:
                    group["gate_beta"] = gate_beta
                    group["gate_power"] = gate_power
                    group["norm_matched"] = norm_matched
            opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_sampler.next_batch(micro_batch_size, device=device)
            with autocast_ctx:
                _, loss = model(x, targets=y)
                assert loss is not None
                scaled = loss / grad_accum_steps
            scaled.backward()
            accum_loss += loss.item() / grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), LAB_GRAD_CLIP).item()
        for opt in optimizers:
            opt.step()
        last_train_loss = accum_loss

        if step % log_interval == 0 or step == 1 or step == max_steps:
            now = time.perf_counter()
            dt = max(now - t_log, 1e-6)
            rem = step % log_interval
            steps_since = 1 if step == 1 else (log_interval if rem == 0 else rem)
            tps = (steps_since * tokens_per_step) / dt
            if step > 1:
                tps_samples.append(tps)
            t_log = now
            ppl = math.exp(min(accum_loss, 20.0))
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if device.startswith("cuda") and torch.cuda.is_available()
                else 0.0
            )
            gate_str = f" | gate {gate_beta:.2f}" if optimizer_type == "muon_gate" else ""
            print(
                f"step {step:5d}/{max_steps} | loss {accum_loss:.4f} (ppl {ppl:7.1f}) | "
                f"lr {lr:.2e}{gate_str} | grad {grad_norm:.2f} | "
                f"{tps:8,.0f} tok/s | vram {vram_gb:.2f} GiB"
            )
            metric_row = {
                "step": step,
                "train_loss": round(accum_loss, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tok_s": round(tps, 1),
            }
            if optimizer_type == "muon_gate":
                metric_row["gate_beta"] = round(gate_beta, 4)
            with metrics_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metric_row) + "\n")

        if step % eval_interval == 0 or step == max_steps:
            val_loss = evaluate_loss(
                model=model,
                val_sampler=val_sampler,
                batch_size=micro_batch_size,
                num_batches=LAB_EVAL_BATCHES,
                device=device,
                autocast_ctx=autocast_ctx,
                eval_seed=seed + 10_000,
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            bpb = val_loss / (math.log(2.0) * LAB_BYTES_PER_TOKEN)
            print(
                f"  [val] step {step:5d} | val_loss {val_loss:.4f} "
                f"(ppl {val_ppl:.2f} | bpb {bpb:.3f})"
            )
            val_history.append(
                {
                    "step": step,
                    "val_loss": round(val_loss, 5),
                    "val_ppl": round(val_ppl, 2),
                    "bpb": round(bpb, 4),
                }
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                raw_model = getattr(model, "_orig_mod", model)
                torch.save(
                    {
                        "name": name,
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "model_state_dict": raw_model.state_dict(),
                    },
                    out_dir / "best.pt",
                )

            if tokenizer is not None and (step == max_steps or step % (eval_interval * 2) == 0):
                raw_model = getattr(model, "_orig_mod", model)
                if hasattr(raw_model, "generate"):
                    prompt = "A inteligência artificial no Brasil"
                    p_ids = tokenizer.encode(prompt).ids
                    p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
                    gen = raw_model.generate(p_tensor, max_new_tokens=40, temperature=0.0)
                    raw_model.train()
                    txt = tokenizer.decode(gen[0].tolist()).replace("\n", "\\n")
                    print(f"  [sample] {txt}")

    elapsed = time.perf_counter() - t_start
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    avg_tps = sum(tps_samples) / max(len(tps_samples), 1)
    best_ppl = math.exp(min(best_val_loss, 20.0))
    best_bpb = best_val_loss / (math.log(2.0) * LAB_BYTES_PER_TOKEN)

    summary = {
        "name": name,
        "notes": notes,
        "params": n_params,
        "max_steps": max_steps,
        "tokens_seen": max_steps * tokens_per_step,
        "final_train_loss": round(last_train_loss, 5),
        "best_val_loss": round(best_val_loss, 5),
        "best_val_ppl": round(best_ppl, 2),
        "best_bpb": round(best_bpb, 4),
        "avg_tok_s": round(avg_tps, 1),
        "peak_vram_gib": round(peak_vram, 2),
        "elapsed_seconds": round(elapsed, 1),
        "val_history": val_history,
    }
    if extra_summary_fn is not None:
        raw_model = getattr(model, "_orig_mod", model)
        summary.update(extra_summary_fn(raw_model))
    summary_txt = json.dumps(summary, indent=2, ensure_ascii=False)
    (out_dir / "summary.json").write_text(summary_txt, encoding="utf-8")
    (results_dir / "summary.json").write_text(summary_txt, encoding="utf-8")
    print(
        f"\n=== Fim ({name}) | {elapsed / 60:.1f} min | {avg_tps:,.0f} tok/s | "
        f"vram {peak_vram:.2f} GiB | best_val_loss={best_val_loss:.4f} "
        f"(ppl {best_ppl:.2f} | bpb {best_bpb:.3f}) ==="
    )
    return summary
