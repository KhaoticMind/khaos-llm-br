"""Experimento `residual_2nd`: Conexão Residual de 2ª Ordem (`w1 * x_{L} + w2 * x_{L-1}`).

Inspirado em integradores numéricos de 2ª ordem (*Leapfrog* / *DenseFormer*):
- Em vez de a camada `i` enxergar apenas o estado imediatamente anterior `x_curr`,
  ela recebe uma combinação linear aprendível do estado atual e do estado retrasado:

      x_in = w_curr[i - 1] * x_curr + w_prev[i - 1] * x_prev

- Inicialização exata de identidade: `w_curr = 1.0`, `w_prev = 0.0` (18 escalares 1D no
  modelo de 10 camadas, roteados automaticamente para `AdamW` sem `weight_decay`).
- Permite que o gradiente aprenda tanto suavização (`w_prev > 0`) quanto extrapolação /
  diferença finita ao longo da profundidade (`w_prev < 0`).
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


class Residual2ndLlamaForCausalLM(nn.Module):
    """Llama de 10 camadas com conexão residual de 2ª ordem (`x_{L-1}, x_L -> camada L`)."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaBlock(config) for _ in range(config.num_hidden_layers)])

        # Vetores 1D (um par de escalares por camada i >= 1 -> AdamW sem weight_decay)
        num_mixes = config.num_hidden_layers - 1
        self.w_curr = nn.Parameter(torch.ones(num_mixes))
        self.w_prev = nn.Parameter(torch.zeros(num_mixes))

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
        x_prev = self.embed_tokens(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        x_curr = self.layers[0](x_prev, cos, sin)
        for i in range(1, len(self.layers)):
            wc = self.w_curr[i - 1].to(dtype=x_curr.dtype)
            wp = self.w_prev[i - 1].to(dtype=x_curr.dtype)
            x_in = wc * x_curr + wp * x_prev
            x_next = self.layers[i](x_in, cos, sin)
            x_prev, x_curr = x_curr, x_next

        logits = self.lm_head(self.norm(x_curr))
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

    def export_learned_weights(self) -> dict:
        """Retorna `(w_curr, w_prev)` aprendidos por camada para auditoria."""
        weights = []
        wc_vals = self.w_curr.detach().float().cpu().tolist()
        wp_vals = self.w_prev.detach().float().cpu().tolist()
        for i, (wc, wp) in enumerate(zip(wc_vals, wp_vals, strict=True), start=1):
            weights.append({"layer": i, "w_curr": round(wc, 4), "w_prev": round(wp, 4)})
        return {"learned_2nd_order_weights": weights}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento residual_2nd no Mini-Lab 22M.")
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

    model = Residual2ndLlamaForCausalLM(LAB_MODEL_CFG)
    parts = ["residual_2nd", args.optimizer]
    tags = [args.optimizer]
    if args.fp8:
        apply_fp8_tensorwise(model)
        parts.append("fp8")
        tags.append("FP8 tensorwise")
    else:
        tags.append("bf16")
    exp_name = "_".join(parts)

    summary = run_lab_experiment(
        name=exp_name,
        model=model,
        device=args.device,
        compile_model=not args.no_compile,
        optimizer_type=args.optimizer,
        gate_max=args.gate_max,
        max_steps=args.max_steps,
        notes=f"Residual de 2ª ordem (w1*x_L + w2*x_(L-1), 10 camadas, {', '.join(tags)}).",
        extra_summary_fn=lambda m: m.export_learned_weights(),
    )

    print("\nPesos aprendidos (w_curr * x_L + w_prev * x_{L-1}):")
    for w in summary.get("learned_2nd_order_weights", []):
        print(
            f"  camada {w['layer']:2d} | w_curr = {w['w_curr']:+.4f} "
            f"| w_prev = {w['w_prev']:+.4f}"
        )


if __name__ == "__main__":
    main()
