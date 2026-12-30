"""Experimento Looped Transformer (`2 + 6×k + 2`) com `RMSNorm` exclusivo por volta.

Inspirado em Dory 1/2 (NVIDIA), Inkling 2 Mini (Thinking Machines) e MobileLLM (Meta):
- `2` camadas de entrada (`prelude`)
- `6` camadas centrais compartilhadas executadas `k` vezes em loop fixo (`k = 2, 3 ou 4`):
  - Matrizes pesadas (`self_attn` e `mlp`, 99,98% dos pesos) são 100% compartilhadas;
  - Cada volta `loop_idx` possui os seus próprios `RMSNorm` (`+4.608` params por volta extra!),
    dando "consciência da volta" ao modelo e mantendo 100% de compatibilidade ao desenrolar
    (*unroll*) para o formato Llama padrão / GGUF!
- `2` camadas de saída (`coda`)

Total de camadas lógicas: `k=2 -> 16`, `k=3 -> 22`, `k=4 -> 28` com ~`22,03M` pesos físicos!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import (  # noqa: E402
    LAB_MAX_LR,
    LAB_MAX_STEPS,
    LAB_MODEL_CFG,
    LAB_SEED,
    run_lab_experiment,
    seed_everything,
)

from llama_khaos.model import LlamaConfig, RMSNorm, precompute_rope_cache  # noqa: E402
from llama_khaos.model.attention import LlamaAttention  # noqa: E402
from llama_khaos.model.block import LlamaBlock  # noqa: E402
from llama_khaos.model.mlp import LlamaMLP  # noqa: E402


class LoopedLlamaBlock(nn.Module):
    """Bloco com matrizes QKV/O e MLP compartilhadas, mas RMSNorm exclusivo por volta."""

    def __init__(self, config: LlamaConfig, num_loops: int) -> None:
        super().__init__()
        self.num_loops = num_loops
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorms = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(num_loops)]
        )
        self.post_attention_layernorms = nn.ModuleList(
            [RMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(num_loops)]
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorms[loop_idx](x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorms[loop_idx](x))
        return x


class LoopedLlamaForCausalLM(nn.Module):
    """Llama com miolo recorrente (`prelude` + `recurrent × k` + `coda`) e weight tying."""

    def __init__(
        self,
        config: LlamaConfig,
        num_prelude: int = 2,
        num_coda: int = 2,
        num_loops: int = 2,
    ) -> None:
        super().__init__()
        num_recurrent = config.num_hidden_layers - num_prelude - num_coda
        if num_recurrent <= 0 or num_loops < 1:
            raise ValueError("Configuração inválida de prelude/coda/num_loops.")

        self.config = config
        self.num_loops = num_loops
        self.logical_layers = num_prelude + num_recurrent * num_loops + num_coda

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.prelude = nn.ModuleList([LlamaBlock(config) for _ in range(num_prelude)])
        self.recurrent = nn.ModuleList(
            [LoopedLlamaBlock(config, num_loops=num_loops) for _ in range(num_recurrent)]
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
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.prelude:
            x = layer(x, cos, sin)
        for loop_idx in range(self.num_loops):
            for layer in self.recurrent:
                x = layer(x, cos, sin, loop_idx=loop_idx)
        for layer in self.coda:
            x = layer(x, cos, sin)

        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 40,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.config.max_position_embeddings :]
            logits, _ = self(ctx)
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_id], dim=1)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento Looped Transformer (2 + 6×k + 2).")
    parser.add_argument("--loops", type=int, default=2, help="Número de voltas k no miolo (2..4).")
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument("--muon", action="store_true", help="Usa Muon nas matrizes 2D internas.")
    parser.add_argument("--lr", type=float, default=LAB_MAX_LR, help="LR máximo (ex.: 1e-3, 6e-3).")
    parser.add_argument("--seed", type=int, default=LAB_SEED, help="Seed global.")
    parser.add_argument("--exp-name", type=str, default=None, help="Nome explícito do experimento.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    # Semeadura ANTES de instanciar o modelo para reprodutibilidade exata dos pesos iniciais
    seed_everything(args.seed)
    model = LoopedLlamaForCausalLM(LAB_MODEL_CFG, num_prelude=2, num_coda=2, num_loops=args.loops)
    exp_name = f"looped_k{args.loops}"
    tags: list[str] = []
    if args.muon:
        exp_name = f"{exp_name}_muon"
        tags.append("Muon")
    else:
        tags.append("AdamW")
    if args.fp8:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        fp8_cfg = Float8LinearConfig.from_recipe_name("tensorwise")
        convert_to_float8_training(
            model, module_filter_fn=lambda _m, fqn: fqn != "lm_head", config=fp8_cfg
        )
        exp_name = f"{exp_name}_fp8"
        tags.append("FP8 tensorwise")
    else:
        tags.append("bf16")
    if abs(args.lr - LAB_MAX_LR) > 1e-12:
        exp_name = f"{exp_name}_lr{args.lr:.0e}".replace("+", "")
    if args.seed != LAB_SEED:
        exp_name = f"{exp_name}_s{args.seed}"
    if args.exp_name:
        exp_name = args.exp_name

    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type="muon" if args.muon else "adamw",
        max_steps=args.max_steps,
        max_lr=args.lr,
        min_lr=args.lr * 0.1,
        seed=args.seed,
        notes=(
            f"Looped 2 + 6×{args.loops} + 2 = {model.logical_layers} camadas lógicas "
            f"(RMSNorm próprio por volta, LR={args.lr:.1e}, {', '.join(tags)})."
        ),
    )


if __name__ == "__main__":
    main()
