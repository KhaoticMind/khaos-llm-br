"""Experimento `depth_rnn`: Depth-wise GRU Compartilhada ao Longo das Camadas.

Ideia autoral + inspiração em GTrXL (Parisotto et al., ICML 2020):
- Em vez de apenas SOMAR (`x = x + delta`) camada após camada no mesmo vetor residual,
  adicionamos um "caderno de rascunho" `s` gerenciado por uma **única GRU compartilhada**
  entre todas as 10 camadas:

      Camada i produz delta = block_i(s) - s
      r = sigmoid(W_r(norm(delta)) + U_r(norm(s)))        # portão de borracha (reset)
      z = sigmoid(W_z(norm(delta)) + U_z(norm(s)) - 2.0)  # portão de escrita (update)
      h = tanh(W_g(norm(delta)) + U_g(r * norm(s)))
      s = (1 - z) * s + z * (out_scale * h)

- Diferença fundamental para RNN clássica no tempo:
  - A recorrência acontece no eixo das **10 camadas** (profundidade), e NÃO dos 1.024 tokens;
  - Logo, os 1.024 tokens continuam **100% paralelos na GPU**!
- Custo de parâmetros: +`0,88M` (pesos 100% compartilhados entre as 10 camadas -> `~22,92M`),
  com todas as projeções lineares compatíveis com `FP8 tensorwise`, `Muon` e `Muon-Gate`.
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
    LAB_MAX_STEPS,
    LAB_MODEL_CFG,
    apply_fp8_tensorwise,
    run_lab_experiment,
)

from llama_khaos.model import LlamaConfig, RMSNorm, precompute_rope_cache  # noqa: E402
from llama_khaos.model.block import LlamaBlock  # noqa: E402


class SharedDepthGRUCell(nn.Module):
    """Célula GRU compartilhada que gerencia o estado residual ao longo da profundidade."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, gate_bias: float = 2.0) -> None:
        super().__init__()
        self.norm_delta = RMSNorm(hidden_size, eps=eps)
        self.norm_state = RMSNorm(hidden_size, eps=eps)

        # Projeções separadas sem bias (compatíveis com FP8 tensorwise + Muon)
        self.w_rz = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.u_rz = nn.Linear(hidden_size, 2 * hidden_size, bias=False)
        self.w_g = nn.Linear(hidden_size, hidden_size, bias=False)
        self.u_g = nn.Linear(hidden_size, hidden_size, bias=False)

        # Biases 1D (roteados para AdamW sem weight_decay): z começa fechado (~0.12) por segurança
        self.b_r = nn.Parameter(torch.zeros(hidden_size))
        self.b_z = nn.Parameter(torch.full((hidden_size,), -gate_bias))
        self.out_scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, delta: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        d = self.norm_delta(delta)
        s = self.norm_state(state)

        rz = self.w_rz(d) + self.u_rz(s)
        r_pre, z_pre = rz.chunk(2, dim=-1)
        r = torch.sigmoid(r_pre + self.b_r.to(dtype=r_pre.dtype))
        z = torch.sigmoid(z_pre + self.b_z.to(dtype=z_pre.dtype))

        cand = torch.tanh(self.w_g(d) + self.u_g(r * s))
        scale = self.out_scale.to(dtype=state.dtype)
        return (1.0 - z) * state + z * (scale * cand)


class DepthRNNLlamaForCausalLM(nn.Module):
    """Llama 10 camadas com GRU compartilhada substituindo a soma residual inter-camadas."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaBlock(config) for _ in range(config.num_hidden_layers)])
        self.depth_gru = SharedDepthGRUCell(config.hidden_size, eps=config.rms_norm_eps)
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
        state = self.embed_tokens(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for layer in self.layers:
            y = layer(state, cos, sin)
            delta = y - state
            state = self.depth_gru(delta, state)

        logits = self.lm_head(self.norm(state))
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
    parser = argparse.ArgumentParser(description="Experimento depth_rnn no Mini-Lab 22M.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="muon",
        choices=["adamw", "muon", "muon_gate"],
    )
    parser.add_argument("--gate-max", type=float, default=1.0)
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = DepthRNNLlamaForCausalLM(LAB_MODEL_CFG)
    opt_tag = args.optimizer
    if args.optimizer == "muon_gate" and abs(args.gate_max - 1.0) > 1e-6:
        opt_tag = f"muon_gate_g{int(round(args.gate_max * 100)):02d}"
    parts = ["depth_rnn", opt_tag]
    tags = [opt_tag]
    if args.fp8:
        apply_fp8_tensorwise(model)
        parts.append("fp8")
        tags.append("FP8 tensorwise")
    else:
        tags.append("bf16")
    exp_name = "_".join(parts)

    run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type=args.optimizer,
        gate_max=args.gate_max,
        max_steps=args.max_steps,
        notes=(
            "Depth-wise GRU compartilhada entre as 10 camadas "
            f"(lápis+borracha, {', '.join(tags)})."
        ),
    )


if __name__ == "__main__":
    main()
