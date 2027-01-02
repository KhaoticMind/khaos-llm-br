"""Montagem top-down da arquitetura oficial `KhaosV2ForCausalLM` (`src/khaos_v2/model/model.py`).

Conecta de forma explícita e legível todas as primitivas promovidas para `khaos_core.nn`:
1. `embed_tokens` (`32.768 × d`, compartilhada via *weight tying* com `lm_head`);
2. `layers[0..N-1]` (`TransformerBlock` com GQA + `QK-Norm` + `RoPE` + `StaticKVCache` + SwiGLU);
3. `count_fusion` (`CountFusionModule` injetado em `post_prelude`, logo após a camada 2,
   lendo `stop_grad(lm_head.weight)` e `count_pack` com confiança normalizada);
4. `norm` (`RMSNorm`) → `lm_head` (`[B, T, vocab_size]`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from khaos_core.memory.prefetcher import CountPackTorch
from khaos_core.nn import (
    CountFusionModule,
    RMSNorm,
    StaticKVCache,
    TransformerBlock,
    precompute_rope_cache,
)
from khaos_v2.model.config import KhaosV2Config


class KhaosV2ForCausalLM(nn.Module):
    """Modelo de linguagem `Khaos-v2` (Llama denso + `QK-Norm` + `COUNT post_prelude`)."""

    def __init__(self, config: KhaosV2Config) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    num_attention_heads=config.num_attention_heads,
                    num_key_value_heads=config.num_key_value_heads,
                    rms_norm_eps=config.rms_norm_eps,
                    use_qk_norm=config.use_qk_norm,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )

        if config.count_injection != "none":
            self.count_fusion: CountFusionModule | None = CountFusionModule(
                config.hidden_size,
                injection=config.count_injection,
                rms_norm_eps=config.rms_norm_eps,
                table_dropout=config.count_table_dropout,
            )
        else:
            self.count_fusion = None

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        cos, sin = precompute_rope_cache(
            head_dim=config.head_dim,
            max_seq_len=config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self) -> None:
        """Inicialização padrão Llama + escalonamento residual `1 / sqrt(2 * L)`."""
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.config.num_hidden_layers)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

        for layer in self.layers:
            assert isinstance(layer, TransformerBlock)
            nn.init.normal_(layer.self_attn.q_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.k_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.v_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.mlp.gate_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.up_proj.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=resid_std)
        # `CountFusionModule` mantém sua própria inicialização calibrada (`val_proj std=0.005`)

    def create_kv_cache(
        self,
        batch_size: int = 1,
        *,
        max_seq_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> StaticKVCache:
        """Instancia um `StaticKVCache` compatível com as dimensões desta `KhaosV2ForCausalLM`."""
        ref_param = self.embed_tokens.weight
        return StaticKVCache(
            num_layers=self.config.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=self.config.num_key_value_heads,
            max_seq_len=max_seq_len or self.config.max_position_embeddings,
            head_dim=self.config.head_dim,
            dtype=dtype or ref_param.dtype,
            device=device or ref_param.device,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        count_pack: CountPackTorch | None = None,
        kv_cache: StaticKVCache | None = None,
        start_pos: int = 0,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Forward completo (treino) ou incremental (`kv_cache` + `start_pos`).

        Entradas:
          input_ids : `[B, T]` (int64)
          labels    : `[B, T]` (int64 opcional, **já deslocados em +1 token**; suporta
                      `ignore_index=-100` para SFT e trata lotes 100% mascarados sem `NaN`)
          count_pack: tupla `(tok_ids, weights, log_cnt, orders)` com shape inicial `[B, T, ...]`
                      ou `None` (modo `off`)
          kv_cache  : `StaticKVCache` opcional (`kv_cache.seq_len == start_pos`)
          start_pos : posição inicial na sequência ao usar `kv_cache`
        """
        bsz, seq_len = input_ids.shape
        end_pos = start_pos + seq_len
        if end_pos > self.config.max_position_embeddings:
            raise ValueError(
                f"Sequência ({start_pos}..{end_pos}) excede "
                f"max_position_embeddings={self.config.max_position_embeddings}."
            )
        if kv_cache is not None and kv_cache.seq_len != start_pos:
            raise ValueError(
                f"start_pos={start_pos} diverge de kv_cache.seq_len={kv_cache.seq_len}."
            )
        if count_pack is not None and count_pack[0].shape[:2] != (bsz, seq_len):
            raise ValueError(
                f"count_pack shape {tuple(count_pack[0].shape[:2])} incompatível com "
                f"input_ids {(bsz, seq_len)} (evita broadcasting silencioso em B>1)."
            )

        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]
        lm_w = self.lm_head.weight

        h = self.embed_tokens(input_ids)
        if self.count_fusion is not None and self.config.count_injection == "layer0":
            h = self.count_fusion(h, lm_w, count_pack)

        prelude_idx = self.config.count_prelude_layers - 1
        for idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin, kv_cache=kv_cache, layer_idx=idx, start_pos=start_pos)
            if (
                self.count_fusion is not None
                and self.config.count_injection == "post_prelude"
                and idx == prelude_idx
            ):
                h = self.count_fusion(h, lm_w, count_pack)

        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            flat_labels = labels.reshape(-1)
            if not return_logits:
                # Caminho direto do pré-treino: evita graph break no `torch.compile`, evita
                # sync CPU↔GPU de `.any()` e libera os `logits` imediatamente ao retornar `None`.
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    flat_labels,
                    ignore_index=-100,
                )
                return None, loss
            if (flat_labels != -100).any():
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    flat_labels,
                    ignore_index=-100,
                )
            else:
                loss = logits.sum() * 0.0
        return logits, loss

    def num_parameters(self, *, unique_only: bool = True) -> int:
        """Conta parâmetros exatos (deduplicando `embed_tokens`/`lm_head` por padrão)."""
        if not unique_only:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def parameter_breakdown(self) -> dict[str, int]:
        """Decompõe exatamente onde mora cada parâmetro do modelo."""
        emb = self.embed_tokens.weight.numel()
        lm_head = 0 if self.config.tie_word_embeddings else self.lm_head.weight.numel()
        attn = sum(p.numel() for layer in self.layers for p in layer.self_attn.parameters())
        mlp = sum(p.numel() for layer in self.layers for p in layer.mlp.parameters())
        norms = self.norm.weight.numel() + sum(
            layer.input_layernorm.weight.numel() + layer.post_attention_layernorm.weight.numel()
            for layer in self.layers
        )
        count_mod = (
            sum(p.numel() for p in self.count_fusion.parameters())
            if self.count_fusion is not None
            else 0
        )
        return {
            "embeddings": emb,
            "lm_head_extra": lm_head,
            "attention_with_qknorm": attn,
            "mlp_swiglu": mlp,
            "rmsnorms": norms,
            "count_fusion": count_mod,
            "total": emb + lm_head + attn + mlp + norms + count_mod,
        }
