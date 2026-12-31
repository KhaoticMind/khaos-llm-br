"""Módulos Neurais de Fusão COUNT + Engram para `Llama 10L` e `RoutedLoop D2`.

Implementa duas arquiteturas de injeção com zero parâmetros treináveis na tabela offline:
1. **`layer0` (`COUNT` puro, Magnusson et al. out/2026):**
   Agrega via `F.embedding_bag` os `top-m` vetores da matriz `lm_head.weight.detach()`
   (stop-gradient!), projeta com `RMSNorm -> Linear` e injeta (`h_0 = e_t + g * proj(f_t)`),
   onde `g = sigmoid(w_c * conf_t + b_c) * has_hit`.
2. **`post_prelude` (`Engram` Contextualized Gating, DeepSeek jan/2026):**
   Injeta após as 2 primeiras camadas (`prelude`), quando `h_t` já carrega o contexto global:
       alpha_t = sigmoid((RMSNorm(h_t) . RMSNorm(W_K f_t)) / sqrt(d) + w_c * conf_t + b_c) * has_hit
       h_t <- h_t + alpha_t * W_V(RMSNorm(f_t))

Suporta `table_dropout` durante o treino (força vetor vazio em `p` dos tokens para estabilidade
sem tabela e na troca de cartucho) e `mode ∈ {"on", "off", "shuffled"}` na avaliação causal!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from routed_loop.run import RoutedLoopLlamaForCausalLM

from llama_khaos.model import LlamaConfig, LlamaForCausalLM, RMSNorm


def gather_count_embedding(
    lm_head_weight: torch.Tensor,
    tok_ids: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Computa `f_t = sum_{j,m} w_{t,j,m} * stop_grad(B[tok_id])` em 1 kernel `embedding_bag`.

    Entradas:
      lm_head_weight: `[V, d]`
      tok_ids:        `[B, T, J, m]` (int64 ou uint16 -> int64)
      weights:        `[B, T, J, m]` (float32/bf16)
    Saída:
      f_t:            `[B, T, d]` no mesmo dtype de `lm_head_weight`
    """
    bsz, seq_len, top_j, top_m = tok_ids.shape
    k_flat = top_j * top_m
    n_pos = bsz * seq_len

    # stop-gradient explícito (COUNT out/2026): não distorce embeddings de tokens raros!
    b_detached = lm_head_weight.detach()
    idx_2d = tok_ids.reshape(n_pos, k_flat).long()
    w_2d = weights.reshape(n_pos, k_flat).to(dtype=b_detached.dtype)
    out = F.embedding_bag(idx_2d, b_detached, per_sample_weights=w_2d, mode="sum")
    return out.view(bsz, seq_len, -1)


class CountFusionModule(nn.Module):
    """Módulo leve (`148k` ou `296k` params) de injeção `COUNT` (`layer0` ou `post_prelude`)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        injection: str = "post_prelude",
        rms_norm_eps: float = 1e-5,
        table_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if injection not in ("layer0", "post_prelude"):
            raise ValueError(f"injection inválido: {injection}")
        self.injection = injection
        self.hidden_size = hidden_size
        self.table_dropout = table_dropout

        self.mem_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.val_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.005)

        if injection == "post_prelude":
            self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.q_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
            self.k_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
            nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.02)
        else:
            self.key_proj = None
            self.q_norm = None
            self.k_norm = None

        # Parâmetros escalares de confiança (`log1p(count) / 10`) com partida suave
        self.conf_weight = nn.Parameter(torch.tensor(0.5))
        self.conf_bias = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        h: torch.Tensor,
        lm_head_weight: torch.Tensor,
        count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        if count_pack is None:
            return h
        tok_ids, weights, log_cnt, orders = count_pack
        # Máscara de hit real (`[B, T, 1]`): 0 se não houve nenhum match na tabela
        has_hit = (orders[..., 0] > 0).to(dtype=h.dtype).unsqueeze(-1)
        if self.training and self.table_dropout > 0.0:
            keep = (
                torch.rand((h.size(0), h.size(1), 1), device=h.device) >= self.table_dropout
            ).to(dtype=h.dtype)
            has_hit = has_hit * keep

        f_raw = gather_count_embedding(lm_head_weight, tok_ids, weights).to(dtype=h.dtype)
        f_norm = self.mem_norm(f_raw)
        v = self.val_proj(f_norm)

        # Confiança escalar máxima entre os J sufixos recuperados, escalonada por 1/10
        conf = (log_cnt.max(dim=-1, keepdim=True).values / 10.0).to(dtype=h.dtype)
        gate_logit = self.conf_weight.to(dtype=h.dtype) * conf + self.conf_bias.to(dtype=h.dtype)

        if self.injection == "post_prelude":
            assert (
                self.key_proj is not None and self.q_norm is not None and self.k_norm is not None
            )
            q = self.q_norm(h)
            k = self.k_norm(self.key_proj(f_norm))
            sim = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate_logit = gate_logit + sim

        alpha = torch.sigmoid(gate_logit) * has_hit
        return h + alpha * v


class CountLlamaForCausalLM(nn.Module):
    """`LlamaForCausalLM` aumentado com memória condicional `COUNT` (`layer0` ou `post_prelude`)."""

    def __init__(
        self,
        config: LlamaConfig,
        *,
        injection: str = "post_prelude",
        prelude_layers: int = 2,
        table_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.config = config
        self.injection = injection
        self.prelude_layers = prelude_layers
        self.backbone = LlamaForCausalLM(config)
        self.count_fusion = CountFusionModule(
            config.hidden_size,
            injection=injection,
            rms_norm_eps=config.rms_norm_eps,
            table_dropout=table_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bb = self.backbone.model
        _bsz, seq_len = input_ids.shape
        cos = bb.rope_cos[:seq_len]
        sin = bb.rope_sin[:seq_len]
        lm_w = self.backbone.lm_head.weight

        h = bb.embed_tokens(input_ids)
        if self.injection == "layer0":
            h = self.count_fusion(h, lm_w, count_pack)

        for idx, layer in enumerate(bb.layers):
            h = layer(h, cos, sin)
            if self.injection == "post_prelude" and idx == self.prelude_layers - 1:
                h = self.count_fusion(h, lm_w, count_pack)

        h = bb.norm(h)
        logits = self.backbone.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        return logits, loss


class CountRoutedLoopLlamaForCausalLM(nn.Module):
    """`RoutedLoopLlamaForCausalLM` (`D2`) aumentado com `COUNT` (`layer0` ou `post_prelude`)."""

    def __init__(
        self,
        config: LlamaConfig,
        *,
        injection: str = "post_prelude",
        table_dropout: float = 0.15,
        **routed_kwargs,
    ) -> None:
        super().__init__()
        self.config = config
        self.injection = injection
        self.routed = RoutedLoopLlamaForCausalLM(config, **routed_kwargs)
        self.count_fusion = CountFusionModule(
            config.hidden_size,
            injection=injection,
            rms_norm_eps=config.rms_norm_eps,
            table_dropout=table_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        num_loops: int | None = None,
        k_per_token: torch.Tensor | None = None,
        count_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        m = self.routed
        bsz, seq_len = input_ids.shape
        cos = m.rope_cos[:seq_len]
        sin = m.rope_sin[:seq_len]
        lm_w = m.lm_head.weight

        x0 = m.embed_tokens(input_ids)
        if self.injection == "layer0":
            x0 = self.count_fusion(x0, lm_w, count_pack)

        x = x0
        for layer in m.prelude:
            x = layer(x, cos, sin)
        if self.injection == "post_prelude":
            x = self.count_fusion(x, lm_w, count_pack)

        # Lógica 100% idêntica a `RoutedLoopLlamaForCausalLM.forward` (inclui `k_per_token`)!
        k_tensor: torch.Tensor | None = None
        if k_per_token is not None:
            k_tensor = k_per_token.to(device=x.device, dtype=torch.long)
            k_max = int(k_tensor.max().item())
        elif num_loops is not None:
            k_max = num_loops
            if m.universal_first_loop or m.use_depth_norm:
                k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)
        elif m.mixed_depth_train and self.training:
            k_max, k_tensor = m._sample_mixed_k(bsz, seq_len, x.device)
        else:
            k_max = m._choose_loops(None)
            if m.universal_first_loop or m.use_depth_norm:
                k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)

        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(m.recurrent)
        balance_losses: list[torch.Tensor] = []

        for loop_idx in range(k_max):
            t = loop_idx + 1
            if m.universal_first_loop:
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
            x_cand, probs = m.loop_entry(x_prev, x0, step_feat)
            active = (k_tensor >= t) if (k_tensor is not None and loop_idx > 0) else None

            if probs is not None and self.training and m.aux_balance_weight > 0.0:
                p_f32 = probs.float()
                if active is not None:
                    act_f = active.float().unsqueeze(-1)
                    mean_p = (p_f32 * act_f).sum(dim=(0, 1)) / act_f.sum().clamp(min=1.0)
                else:
                    mean_p = p_f32.mean(dim=(0, 1))
                uniform = 1.0 / mean_p.numel()
                balance_losses.append(((mean_p - uniform) ** 2).sum() * mean_p.numel())

            for b_idx, layer in enumerate(m.recurrent):
                cached = kv_caches[b_idx] if (m.share_kv and loop_idx > 0) else None
                x_cand, kv_out = layer(x_cand, cos, sin, cached_kv=cached)
                if m.share_kv and loop_idx == 0:
                    kv_caches[b_idx] = kv_out

            x = torch.where(active.unsqueeze(-1), x_cand, x_prev) if active is not None else x_cand

        if m.depth_norm is not None:
            assert k_tensor is not None
            x = m.depth_norm(x, k_tensor)

        for layer in m.coda:
            x = layer(x, cos, sin)

        logits = m.lm_head(m.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            if balance_losses:
                loss = loss + m.aux_balance_weight * torch.stack(balance_losses).mean()
        return logits, loss
