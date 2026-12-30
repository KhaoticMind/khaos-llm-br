"""Experimento Autoral `routed_loop`: Adaptadores Roteáveis + Sinal Contínuo `(t/k, 1/k, k/4)`.

Escada científica controlada (todos em `Muon + FP8`, régua A = `looped_k2_muon_fp8` = `3,1846`):
- **Variante B (`--variant B`):** 1 adaptador SwiGLU fino (`384 -> 256 -> 384`) na entrada do
  miolo compartilhado de 6 camadas, condicionado no vetor de passo `(t/k, 1/k, k/4)`. Sem router.
- **Variante C (`--variant C`):** 4 adaptadores SwiGLU finos em paralelo (`384 -> 128 -> 384`)
  + Router (`Softmax`) condicionado em `(x, step_emb)` misturando os 4 adaptadores a cada volta
  (com pequena *load-balancing loss* auxiliar para evitar colapso do router).
- **Variante D (`--variant D`):** Arquitetura de C + `k` sorteado por passo (`k ∈ {1,2,3,4}`)
  + reinjeção aprendível de `x0` na entrada do loop (estilo Huginn, para evitar deriva ao
  extrapolar para `k = 6, 8` na inferência).

Suporta ainda `--share-kv` (*First-Loop KV Sharing*: calcula `K, V` só na volta 0 e reutiliza
nas voltas seguintes — mantendo KV-Cache `1×` constante mesmo em `k = 8`!).

Ao final do treino, avalia automaticamente o mesmo checkpoint na validação em
`k ∈ {1, 2, 3, 4, 6, 8}` e exporta o mapa de uso do Router por volta no `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_BYTES_PER_TOKEN,
    LAB_EVAL_BATCHES,
    LAB_MAX_STEPS,
    LAB_MICRO_BATCH,
    LAB_MODEL_CFG,
    LAB_SEED,
    LAB_SEQ_LEN,
    LAB_VAL_BIN,
    run_lab_experiment,
    seed_everything,
)

from llama_khaos.model import LlamaConfig, RMSNorm, apply_rope, precompute_rope_cache  # noqa: E402
from llama_khaos.model.block import LlamaBlock  # noqa: E402
from llama_khaos.model.mlp import LlamaMLP  # noqa: E402
from llama_khaos.train.dataset import MemmapBatchSampler  # noqa: E402


class ThinSwiGLUAdapter(nn.Module):
    """Adaptador fino residual SwiGLU (`384 -> adapter_dim -> 384`), compatível com FP8."""

    def __init__(self, hidden_size: int, adapter_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, adapter_dim, bias=False)
        self.up_proj = nn.Linear(hidden_size, adapter_dim, bias=False)
        self.down_proj = nn.Linear(adapter_dim, hidden_size, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class LoopEntryModule(nn.Module):
    """Prepara `x` antes de cada volta do miolo usando `(t/k, 1/k, k/4)` + 1 ou 4 adaptadores."""

    def __init__(
        self,
        hidden_size: int,
        num_adapters: int,
        adapter_dim: int,
        rms_norm_eps: float = 1e-5,
        use_x0_inject: bool = False,
    ) -> None:
        super().__init__()
        self.num_adapters = num_adapters
        self.use_x0_inject = use_x0_inject
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.step_proj = nn.Sequential(
            nn.Linear(3, 64, bias=True),
            nn.SiLU(),
            nn.Linear(64, hidden_size, bias=True),
        )
        self.adapters = nn.ModuleList(
            [ThinSwiGLUAdapter(hidden_size, adapter_dim) for _ in range(num_adapters)]
        )
        self.router = nn.Linear(hidden_size, num_adapters, bias=True) if num_adapters > 1 else None
        if use_x0_inject:
            # Escalares 1D (AdamW sem decay) para reinjetar x0 na entrada de cada volta
            self.x_scale = nn.Parameter(torch.ones(1))
            self.x0_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        x0: torch.Tensor,
        step_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_x0_inject:
            x = self.x_scale.to(x.dtype) * x + self.x0_scale.to(x.dtype) * x0

        step_emb = self._project_step(step_feat, x.dtype)
        h = self.norm(x) + step_emb

        if self.router is None:
            return x + self.adapters[0](h), None

        logits = self.router(h.to(dtype=self.router.weight.dtype))
        probs = F.softmax(logits, dim=-1).to(dtype=x.dtype)  # (B, T, num_adapters)
        mixed = torch.zeros_like(x)
        for j, adapter in enumerate(self.adapters):
            mixed = mixed + probs[..., j : j + 1] * adapter(h)
        return x + mixed, probs

    @torch.compiler.disable
    def _project_step(self, step_feat: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Projeta `(3,)` ou `(B, T, 3)` fora da fusão Inductor (evita bug de redução com FP8)."""
        w_dtype = self.step_proj[0].weight.dtype
        if step_feat.ndim == 1:
            return (
                self.step_proj(step_feat.view(1, 3).to(dtype=w_dtype)).to(target_dtype).unsqueeze(1)
            )
        return self.step_proj(step_feat.to(dtype=w_dtype)).to(target_dtype)


class DepthOutputNorm(nn.Module):
    """Alinha escala e distribuição de estados de profundidades mistas `k_i` antes da Coda."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_size, eps=eps)
        self.proj = nn.Sequential(
            nn.Linear(2, 32, bias=True),
            nn.SiLU(),
            nn.Linear(32, 2 * hidden_size, bias=True),
        )

    @torch.compiler.disable
    def _depth_params(
        self, k_per_token: torch.Tensor, target_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kf = k_per_token.float()
        feat = torch.stack([1.0 / kf, kf / 4.0], dim=-1)  # (B, T, 2)
        w_dtype = self.proj[0].weight.dtype
        out = self.proj(feat.to(dtype=w_dtype)).to(target_dtype)
        gamma, beta = out.chunk(2, dim=-1)
        return gamma, beta

    def forward(self, x: torch.Tensor, k_per_token: torch.Tensor) -> torch.Tensor:
        gamma, beta = self._depth_params(k_per_token, x.dtype)
        return x + self.norm(x) * gamma + beta


class KVShareAttention(nn.Module):
    """Atenção GQA idêntica à `LlamaAttention`, com opção de reutilizar `(K, V)` da volta 0."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if cached_kv is None:
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            kv_out = (k, v)
        else:
            k, v = cached_kv
            # Aplica RoPE somente em Q (K já foi rotacionado na volta 0)
            q, _ = apply_rope(q, q, cos, sin)
            kv_out = cached_kv

        if self.num_kv_groups > 1:
            k_attn = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn, v_attn = k, v

        out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out), kv_out


class SharedRecurrentBlock(nn.Module):
    """Bloco Llama compartilhado no miolo (100% compartilhado; consciência vem do LoopEntry)."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = KVShareAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, kv_out = self.self_attn(self.input_layernorm(x), cos, sin, cached_kv=cached_kv)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv_out


class RoutedLoopLlamaForCausalLM(nn.Module):
    """Llama `2 + 6×k + 2` com adaptadores roteáveis + `(t/k, 1/k, k/4)` na entrada do miolo."""

    def __init__(
        self,
        config: LlamaConfig,
        *,
        num_adapters: int = 1,
        adapter_dim: int = 256,
        train_loops: tuple[int, ...] = (2,),
        eval_loops: int = 2,
        use_x0_inject: bool = False,
        share_kv: bool = False,
        aux_balance_weight: float = 0.01,
        num_prelude: int = 2,
        num_coda: int = 2,
        universal_first_loop: bool = False,
        mixed_depth_train: bool = False,
        use_depth_norm: bool = False,
        seed: int = LAB_SEED,
    ) -> None:
        super().__init__()
        num_recurrent = config.num_hidden_layers - num_prelude - num_coda
        if num_recurrent <= 0:
            raise ValueError("Configuração inválida de prelude/coda.")

        self.config = config
        self.train_loops = train_loops
        self.eval_loops = eval_loops
        self.share_kv = share_kv
        self.aux_balance_weight = aux_balance_weight
        self.universal_first_loop = universal_first_loop
        self.mixed_depth_train = mixed_depth_train
        self.use_depth_norm = use_depth_norm
        self._rng = random.Random(seed)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList([LlamaBlock(config) for _ in range(num_prelude)])
        self.loop_entry = LoopEntryModule(
            hidden_size=config.hidden_size,
            num_adapters=num_adapters,
            adapter_dim=adapter_dim,
            rms_norm_eps=config.rms_norm_eps,
            use_x0_inject=use_x0_inject,
        )
        self.recurrent = nn.ModuleList(
            [SharedRecurrentBlock(config) for _ in range(num_recurrent)]
        )
        self.depth_norm = (
            DepthOutputNorm(config.hidden_size, eps=config.rms_norm_eps)
            if use_depth_norm
            else None
        )
        self.coda = nn.ModuleList([LlamaBlock(config) for _ in range(num_coda)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        cos, sin = precompute_rope_cache(
            head_dim=config.head_dim,
            max_seq_len=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Inicializa projeção de saída dos adaptadores perto de zero (partida suave)
        for adapter in self.loop_entry.adapters:
            nn.init.normal_(adapter.down_proj.weight, mean=0.0, std=0.005)
        # Inicializa DepthOutputNorm como identidade exata (gamma=0, beta=0)
        if self.depth_norm is not None:
            nn.init.zeros_(self.depth_norm.proj[2].weight)
            nn.init.zeros_(self.depth_norm.proj[2].bias)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.compiler.disable
    def _choose_loops(self, num_loops: int | None) -> int:
        if num_loops is not None:
            return num_loops
        if self.training and len(self.train_loops) > 1:
            return self._rng.choice(self.train_loops)
        return self.eval_loops if not self.training else self.train_loops[0]

    @torch.compiler.disable
    def _sample_mixed_k(
        self, bsz: int, seq_len: int, device: torch.device
    ) -> tuple[int, torch.Tensor]:
        """Sorteia profundidade uniforme (35%) ou mista por token com pesos Dirichlet (65%)."""
        if self._rng.random() < 0.35:
            k = self._rng.choice(self.train_loops)
            return k, torch.full((bsz, seq_len), k, dtype=torch.long, device=device)

        mixed_choices = [k for k in self.train_loops if k >= 2]
        k_max = self._rng.choice(mixed_choices) if mixed_choices else self.train_loops[-1]
        # Pesos Dirichlet(1,...,1) cobrem todo o espectro de histogramas que a Variante E produz
        raw = [-math.log(max(1e-6, self._rng.random())) for _ in range(k_max)]
        total = sum(raw)
        probs = torch.tensor([w / total for w in raw], dtype=torch.float32)
        g = torch.Generator().manual_seed(self._rng.randrange(1 << 31))
        k_tok = (
            torch.multinomial(probs, bsz * seq_len, replacement=True, generator=g).view(
                bsz, seq_len
            )
            + 1
        )
        return k_max, k_tok.to(device=device, non_blocking=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        num_loops: int | None = None,
        k_per_token: torch.Tensor | None = None,
        return_router_stats: bool = False,
    ):
        bsz, seq_len = input_ids.shape
        x0 = self.embed_tokens(input_ids)
        x = x0
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.prelude:
            x = layer(x, cos, sin)

        k_tensor: torch.Tensor | None = None
        if k_per_token is not None:
            k_tensor = k_per_token
            k_max = int(k_per_token.max().item())
        elif num_loops is not None:
            k_max = num_loops
            if self.universal_first_loop or self.use_depth_norm:
                k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)
        elif self.mixed_depth_train and self.training:
            k_max, k_tensor = self._sample_mixed_k(bsz, seq_len, x.device)
        else:
            k_max = self._choose_loops(None)
            if self.universal_first_loop or self.use_depth_norm:
                k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)

        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.recurrent)
        last_layer_in: list[torch.Tensor | None] = [None] * len(self.recurrent)
        balance_losses: list[torch.Tensor] = []
        router_means: list[list[float]] = []
        router_entropies: list[float] = []
        router_max_probs: list[float] = []

        for loop_idx in range(k_max):
            t = loop_idx + 1
            if self.universal_first_loop:
                if loop_idx == 0:
                    step_feat = torch.zeros(3, device=x.device, dtype=torch.float32)
                else:
                    assert k_tensor is not None
                    kf = k_tensor.float().clamp(min=float(t))
                    step_feat = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)
            else:
                step_feat = torch.tensor(
                    [t / k_max, 1.0 / k_max, k_max / 4.0], device=x.device, dtype=torch.float32
                )

            x_prev = x
            x_cand, probs = self.loop_entry(x_prev, x0, step_feat)
            active = (k_tensor >= t) if (k_tensor is not None and loop_idx > 0) else None

            if probs is not None:
                p_f32 = probs.float()
                if active is not None:
                    act_f = active.float().unsqueeze(-1)
                    denom = act_f.sum().clamp(min=1.0)
                    mean_p = (p_f32 * act_f).sum(dim=(0, 1)) / denom
                else:
                    mean_p = p_f32.mean(dim=(0, 1))
                if self.training and self.aux_balance_weight > 0.0:
                    uniform = 1.0 / mean_p.numel()
                    balance_losses.append(((mean_p - uniform) ** 2).sum() * mean_p.numel())
                if return_router_stats:
                    router_means.append([round(v, 4) for v in mean_p.detach().cpu().tolist()])
                    ent = -(p_f32 * p_f32.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
                    max_p = p_f32.amax(dim=-1).mean().item()
                    router_entropies.append(round(ent, 4))
                    router_max_probs.append(round(max_p, 4))

            for b_idx, layer in enumerate(self.recurrent):
                if not self.share_kv and k_tensor is not None:
                    if active is not None:
                        prev_in = last_layer_in[b_idx]
                        assert prev_in is not None
                        x_cand = torch.where(active.unsqueeze(-1), x_cand, prev_in)
                    last_layer_in[b_idx] = x_cand
                cached = kv_caches[b_idx] if (self.share_kv and loop_idx > 0) else None
                x_cand, kv_out = layer(x_cand, cos, sin, cached_kv=cached)
                if self.share_kv and loop_idx == 0:
                    kv_caches[b_idx] = kv_out

            if active is not None:
                x = torch.where(active.unsqueeze(-1), x_cand, x_prev)
            else:
                x = x_cand

        if self.depth_norm is not None:
            assert k_tensor is not None
            x = self.depth_norm(x, k_tensor)

        for layer in self.coda:
            x = layer(x, cos, sin)

        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if balance_losses:
                aux = torch.stack(balance_losses).mean()
                loss = loss + self.aux_balance_weight * aux

        if return_router_stats:
            stats = {
                "mean_usage_by_loop": router_means,
                "token_entropy_by_loop": router_entropies,
                "token_max_prob_by_loop": router_max_probs,
            }
            return logits, loss, stats
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 40,
        temperature: float = 0.0,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.config.max_position_embeddings :]
            logits, _ = self(ctx, num_loops=num_loops)
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_id], dim=1)
        return out


def apply_fp8_safe(model: nn.Module) -> None:
    """Aplica FP8 apenas em `nn.Linear` internas com dimensões múltiplas de 16 (preserva router)."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
    convert_to_float8_training(
        model,
        module_filter_fn=lambda m, fqn: (
            not any(skip in fqn for skip in ("lm_head", "step_proj", "router", "depth_norm"))
            and isinstance(m, nn.Linear)
            and m.in_features % 16 == 0
            and m.out_features % 16 == 0
        ),
        config=fp8_cfg,
    )


@torch.no_grad()
def evaluate_multi_k(
    model: RoutedLoopLlamaForCausalLM,
    ks: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    *,
    device: str = "cuda",
) -> dict:
    """Avalia o mesmo modelo treinado em múltiplos `k` na validação fixa + mapa do Router."""
    model.eval()
    val_sampler = MemmapBatchSampler(LAB_VAL_BIN, LAB_SEQ_LEN, seed=LAB_SEED + 1)
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda")
        else nullcontext()
    )
    results: dict[str, dict] = {}
    for k in ks:
        val_sampler.reset(LAB_SEED + 10_000)
        losses: list[float] = []
        last_router: dict = {}
        for b_i in range(LAB_EVAL_BATCHES):
            x, y = val_sampler.next_batch(LAB_MICRO_BATCH, device=device)
            with autocast_ctx:
                out = model(x, targets=y, num_loops=k, return_router_stats=(b_i == 0))
            if b_i == 0:
                _, loss, last_router = out
            else:
                _, loss = out
            assert loss is not None
            losses.append(loss.item())
        avg_loss = sum(losses) / len(losses)
        ppl = math.exp(min(avg_loss, 20.0))
        bpb = avg_loss / (math.log(2.0) * LAB_BYTES_PER_TOKEN)
        entry: dict = {
            "val_loss": round(avg_loss, 5),
            "val_ppl": round(ppl, 2),
            "bpb": round(bpb, 4),
        }
        if last_router and last_router.get("mean_usage_by_loop"):
            entry["router_usage_by_loop"] = last_router["mean_usage_by_loop"]
            entry["router_token_entropy_by_loop"] = last_router["token_entropy_by_loop"]
            entry["router_token_max_prob_by_loop"] = last_router["token_max_prob_by_loop"]
        results[f"k={k}"] = entry
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento Routed Loop (variantes B, C e D).")
    parser.add_argument(
        "--variant",
        type=str,
        default="B",
        choices=["B", "C", "D", "D2"],
        help=(
            "B = 1 adaptador (k=2); C = 4 adaptadores + router (k=2); "
            "D = C + k∈{1..4} + x0; "
            "D2 = D + volta 1 universal + treino misto + share-kv + DepthNorm."
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="muon",
        choices=["adamw", "muon", "muon_gate"],
    )
    parser.add_argument("--gate-max", type=float, default=0.5)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument(
        "--share-kv",
        action="store_true",
        help="Ativa First-Loop KV Sharing (1x KV-Cache fixo entre todas as voltas).",
    )
    parser.add_argument("--no-share-kv", action="store_true", help="Desliga share-kv em D2.")
    parser.add_argument("--no-depth-norm", action="store_true", help="Desliga DepthOutputNorm.")
    parser.add_argument("--no-mixed-depth", action="store_true", help="Desliga treino misto.")
    parser.add_argument("--num-adapters", type=int, default=None)
    parser.add_argument("--adapter-dim", type=int, default=None)
    parser.add_argument(
        "--train-k-max",
        type=int,
        default=None,
        help="Sobrescreve `train_loops` para `(1..k_max)` (ex.: 2 para testar só k∈{1,2}).",
    )
    parser.add_argument(
        "--fixed-k",
        type=int,
        default=None,
        help="Trava `train_loops=(k,)` e desliga `mixed_depth` (ex.: D2 exclusivo em k=2).",
    )
    parser.add_argument("--seed", type=int, default=LAB_SEED, help="Seed global e do RNG de k.")
    parser.add_argument("--lr", type=float, default=None, help="Override do max_lr.")
    parser.add_argument("--exp-name", type=str, default=None, help="Nome explícito do experimento.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    universal_first = False
    mixed_depth = False
    use_depth_norm = False
    share_kv = args.share_kv

    if args.variant == "B":
        num_adapters, adapter_dim = 1, 256
        train_loops, eval_loops, use_x0 = (2,), 2, False
        base_tag = "routed_loop_B_single_k2"
    elif args.variant == "C":
        num_adapters, adapter_dim = 4, 128
        train_loops, eval_loops, use_x0 = (2,), 2, False
        base_tag = "routed_loop_C_router4_k2"
    elif args.variant == "D":
        num_adapters, adapter_dim = 4, 128
        train_loops, eval_loops, use_x0 = (1, 2, 3, 4), 2, True
        base_tag = "routed_loop_D_varK_x0"
    else:
        num_adapters, adapter_dim = 4, 128
        train_loops, eval_loops, use_x0 = (1, 2, 3, 4), 2, True
        universal_first = True
        mixed_depth = not args.no_mixed_depth
        use_depth_norm = not args.no_depth_norm
        share_kv = not args.no_share_kv
        base_tag = "routed_loop_D2_mixed_univ1_dnorm"

    if args.num_adapters is not None:
        num_adapters = args.num_adapters
    if args.adapter_dim is not None:
        adapter_dim = args.adapter_dim
    if args.train_k_max is not None:
        train_loops = tuple(range(1, args.train_k_max + 1))
    if args.fixed_k is not None:
        train_loops = (args.fixed_k,)
        eval_loops = args.fixed_k
        mixed_depth = False

    # Fixa seeds ANTES da inicialização do modelo para 100% de reprodutibilidade dos pesos
    seed_everything(args.seed)
    model = RoutedLoopLlamaForCausalLM(
        LAB_MODEL_CFG,
        num_adapters=num_adapters,
        adapter_dim=adapter_dim,
        train_loops=train_loops,
        eval_loops=eval_loops,
        use_x0_inject=use_x0,
        share_kv=share_kv,
        universal_first_loop=universal_first,
        mixed_depth_train=mixed_depth,
        use_depth_norm=use_depth_norm,
        seed=args.seed,
    )

    opt_tag = args.optimizer
    if args.optimizer == "muon_gate" and abs(args.gate_max - 1.0) > 1e-6:
        opt_tag = f"muon_gate_g{int(round(args.gate_max * 100)):02d}"

    parts = [base_tag]
    if share_kv:
        parts.append("sharekv")
    parts.append(opt_tag)
    if args.fp8:
        apply_fp8_safe(model)
        parts.append("fp8")
    exp_name = args.exp_name or "_".join(parts)

    # Em B/C (`k=2` fixo) compila 1 grafo; em D/D2 (`k_max∈{1,2,3,4}`) compila 4 grafos
    use_compile = not args.no_compile
    lr_kwargs = {}
    if args.lr is not None:
        lr_kwargs = {"max_lr": args.lr, "min_lr": args.lr * 0.1}

    summary = run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=use_compile,
        optimizer_type=args.optimizer,
        gate_max=args.gate_max,
        max_steps=args.max_steps,
        seed=args.seed,
        **lr_kwargs,
        notes=(
            f"RoutedLoop variante {args.variant} (adapters={num_adapters}×{adapter_dim}, "
            f"train_k={train_loops}, x0={use_x0}, share_kv={share_kv}, "
            f"universal_first={universal_first}, mixed_depth={mixed_depth}, "
            f"depth_norm={use_depth_norm}, lr={args.lr or 'default'}, "
            f"{opt_tag}, {'FP8' if args.fp8 else 'bf16'})."
        ),
    )

    # Avaliação zero-shot de extrapolação em k = 1, 2, 3, 4, 6, 8 sempre em BF16 limpo
    # (recarrega best.pt sem Float8Linear para paridade exata entre modelos FP8 e BF16!)
    best_ckpt = Path("checkpoints/experiments") / exp_name / "best.pt"
    eval_model = RoutedLoopLlamaForCausalLM(
        LAB_MODEL_CFG,
        num_adapters=num_adapters,
        adapter_dim=adapter_dim,
        train_loops=train_loops,
        eval_loops=eval_loops,
        use_x0_inject=use_x0,
        share_kv=share_kv,
        universal_first_loop=universal_first,
        mixed_depth_train=False,
        use_depth_norm=use_depth_norm,
    ).to(args.device)
    ckpt_data = torch.load(best_ckpt, map_location=args.device, weights_only=True)
    eval_model.load_state_dict(ckpt_data["model_state_dict"])
    extrap = evaluate_multi_k(eval_model, ks=(1, 2, 3, 4, 6, 8), device=args.device)
    summary["multi_k_eval_precision"] = "bf16"
    summary["multi_k_eval"] = extrap
    summary_txt = json.dumps(summary, indent=2, ensure_ascii=False)
    (Path("experiments") / exp_name / "summary.json").write_text(summary_txt, encoding="utf-8")
    (Path("checkpoints/experiments") / exp_name / "summary.json").write_text(
        summary_txt, encoding="utf-8"
    )

    print("\n=== Extrapolação de Voltas na Validação (`k = 1, 2, 3, 4, 6, 8`) ===")
    for k_str, vals in extrap.items():
        r_info = (
            f" | router={vals['router_usage_by_loop']}" if "router_usage_by_loop" in vals else ""
        )
        print(
            f"  {k_str:4s} | val_loss={vals['val_loss']:.4f} "
            f"(ppl {vals['val_ppl']:5.2f} | bpb {vals['bpb']:.3f}){r_info}"
        )


if __name__ == "__main__":
    main()
