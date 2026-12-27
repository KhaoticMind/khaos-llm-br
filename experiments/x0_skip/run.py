"""Experimento `x0_skip`: Rodovia Direta da Entrada (`a_i * x + b_i * x0`).

Inspirado no `modded-nanogpt` (Keller Jordan) e na injeção de entrada de modelos recorrentes
(*Huginn / Recurrent Depth*):
- Guarda o embedding original `x0 = embed_tokens(input_ids)`.
- Antes de cada camada lógica `i >= 1`, aplica uma combinação linear escalar aprendível:

      x = resid_lambdas[i - 1] * x + x0_lambdas[i - 1] * x0

- Inicialização exata de identidade: `resid_lambdas = 1.0`, `x0_lambdas = 0.0`.
  No passo 0, a rede é 100% idêntica ao Llama / Looped Llama padrão; o próprio gradiente
  decide quais camadas (ex.: reentrada da volta 2 ou camadas finais) precisam puxar `x0`.
- Suporta tanto o modelo padrão (`--loops 1`, 10 camadas) quanto a combinação com
  Looped Transformer (`--loops 2`, `2 + 6×2 + 2 = 16` camadas lógicas), além de
  `--fp8` e `--optimizer {adamw,muon,muon_gate}`.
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
from llama_khaos.model.attention import LlamaAttention  # noqa: E402
from llama_khaos.model.block import LlamaBlock  # noqa: E402
from llama_khaos.model.mlp import LlamaMLP  # noqa: E402


class LoopedLlamaBlock(nn.Module):
    """Bloco com matrizes QKV/O e MLP compartilhadas e RMSNorm exclusivo por volta."""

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


class X0SkipLlamaForCausalLM(nn.Module):
    """Llama (padrão ou Looped) com rodovia direta `a_i * x + b_i * x0` em cada camada lógica."""

    def __init__(
        self,
        config: LlamaConfig,
        num_loops: int = 1,
        num_prelude: int = 2,
        num_coda: int = 2,
    ) -> None:
        super().__init__()
        if num_loops < 1:
            raise ValueError(f"num_loops deve ser >= 1, recebido {num_loops}")

        self.config = config
        self.num_loops = num_loops
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        if num_loops == 1:
            self.logical_layers = config.num_hidden_layers
            self.layers = nn.ModuleList([LlamaBlock(config) for _ in range(self.logical_layers)])
            self.prelude = None
            self.recurrent = None
            self.coda = None
        else:
            num_recurrent = config.num_hidden_layers - num_prelude - num_coda
            if num_recurrent <= 0:
                raise ValueError("Configuração inválida de prelude/coda para modo looped.")
            self.logical_layers = num_prelude + num_recurrent * num_loops + num_coda
            self.layers = None
            self.prelude = nn.ModuleList([LlamaBlock(config) for _ in range(num_prelude)])
            self.recurrent = nn.ModuleList(
                [LoopedLlamaBlock(config, num_loops=num_loops) for _ in range(num_recurrent)]
            )
            self.coda = nn.ModuleList([LlamaBlock(config) for _ in range(num_coda)])

        # Dois vetores 1D (um escalar por camada lógica i >= 1):
        # 1D garante roteamento automático para AdamW sem weight_decay (nunca Muon!).
        num_skips = self.logical_layers - 1
        self.resid_lambdas = nn.Parameter(torch.ones(num_skips))
        self.x0_lambdas = nn.Parameter(torch.zeros(num_skips))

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

    def _mix_x0(self, x: torch.Tensor, x0: torch.Tensor, logical_idx: int) -> torch.Tensor:
        if logical_idx == 0:
            return x
        a = self.resid_lambdas[logical_idx - 1].to(dtype=x.dtype)
        b = self.x0_lambdas[logical_idx - 1].to(dtype=x.dtype)
        return a * x + b * x0

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        x0 = self.embed_tokens(input_ids)
        x = x0
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        logical_idx = 0
        if self.layers is not None:
            for layer in self.layers:
                x = self._mix_x0(x, x0, logical_idx)
                x = layer(x, cos, sin)
                logical_idx += 1
        else:
            assert self.prelude is not None and self.recurrent is not None and self.coda is not None
            for layer in self.prelude:
                x = self._mix_x0(x, x0, logical_idx)
                x = layer(x, cos, sin)
                logical_idx += 1
            for loop_idx in range(self.num_loops):
                for layer in self.recurrent:
                    x = self._mix_x0(x, x0, logical_idx)
                    x = layer(x, cos, sin, loop_idx=loop_idx)
                    logical_idx += 1
            for layer in self.coda:
                x = self._mix_x0(x, x0, logical_idx)
                x = layer(x, cos, sin)
                logical_idx += 1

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

    def export_learned_gates(self) -> dict:
        """Retorna os pesos aprendidos `(a_i, b_i)` por camada lógica para auditoria."""
        gates = []
        a_vals = self.resid_lambdas.detach().float().cpu().tolist()
        b_vals = self.x0_lambdas.detach().float().cpu().tolist()
        for i, (a, b) in enumerate(zip(a_vals, b_vals, strict=True), start=1):
            gates.append(
                {"logical_layer": i, "resid_lambda": round(a, 4), "x0_lambda": round(b, 4)}
            )
        return {"learned_x0_gates": gates}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento x0_skip (+ opcional Looped/FP8).")
    parser.add_argument("--loops", type=int, default=1, help="1 = padrão 10L; 2 = looped 2+6×2+2.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="muon",
        choices=["adamw", "muon", "muon_gate"],
        help="Otimizador a usar (padrão: muon).",
    )
    parser.add_argument("--gate-max", type=float, default=1.0, help="gate_max para muon_gate.")
    parser.add_argument("--fp8", action="store_true", help="Ativa FP8 (tensorwise) via torchao.")
    parser.add_argument("--max-steps", type=int, default=LAB_MAX_STEPS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    model = X0SkipLlamaForCausalLM(LAB_MODEL_CFG, num_loops=args.loops)
    opt_tag = args.optimizer
    if args.optimizer == "muon_gate" and abs(args.gate_max - 1.0) > 1e-6:
        opt_tag = f"muon_gate_g{int(round(args.gate_max * 100)):02d}"
    parts = [f"looped_k{args.loops}_x0_skip" if args.loops > 1 else "x0_skip", opt_tag]
    tags = [opt_tag]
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
        notes=(
            f"x0_skip (a*x + b*x0, {model.logical_layers} camadas lógicas, "
            f"loops={args.loops}, {', '.join(tags)})."
        ),
        extra_summary_fn=lambda m: m.export_learned_gates(),
    )

    print("\nPesos aprendidos da rodovia x0 (a_i * x + b_i * x0):")
    for g in summary.get("learned_x0_gates", []):
        print(
            f"  camada {g['logical_layer']:2d} | resid_a = {g['resid_lambda']:+.4f} "
            f"| x0_b = {g['x0_lambda']:+.4f}"
        )


if __name__ == "__main__":
    main()
