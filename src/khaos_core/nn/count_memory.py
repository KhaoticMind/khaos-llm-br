"""Memória Condicional COUNT (`v2+`): normalização de confiança e fusão multi-cartucho.

Evoluções incorporadas a partir dos experimentos do Mini-Lab `22M` (Linhas `#11` e `#11c`):
1. **Normalização por tamanho do corpus (`normalized_log_rate`):**
   Converte `log1p(count)` bruto em `log1p(count * ref_tokens / corpus_tokens)`, permitindo
   combinar cartuchos de portes muito distintos (ex.: `600M` tokens geral vs. `5,4M` Python
   ou `66,5M` SciELO) na mesma escala de confiança para o *gate* contextual.
2. **Mistura dinâmica por token (`mix_cartridge_packs(..., policy="dynamic")`):**
   Em vez de peso fixo `50/50` (que ajuda comentários/docstrings mas dilui código puro),
   pondera cada cartucho ativo por posição `(b, t)` usando sua ordem de *hit* e sua taxa
   normalizada — cedendo peso ao cartucho especializado em sintaxe de domínio e ao cartucho
   geral em prosa/comentários.
3. **Módulo `CountFusionModule` (`post_prelude` / `layer0`):**
   Reutiliza `lm_head.weight.detach()` (stop-gradient, zero parâmetros treináveis nas tabelas)
   e *Contextualized Gating* (estilo Engram).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llama_khaos.model.rmsnorm import RMSNorm

# Tupla numpy retornada por `CountTable.lookup_batch`:
# (tok_ids [B,T,J,M], weights [B,T,J,M], log_cnt [B,T,J], orders [B,T,J])
CountPackNp = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def normalized_log_rate(
    log_cnt: np.ndarray,
    corpus_tokens: float,
    *,
    ref_tokens: float = 1_000_000_000.0,
) -> np.ndarray:
    """Converte `log1p(count)` bruto em taxa normalizada `log1p(count * ref / corpus)`.

    Invariantes:
    - `log_cnt <= 0` (sem *hit*) mapeia exatamente para `0.0`.
    - Se `corpus_tokens == ref_tokens`, é a função identidade (compatível com checkpoints
      treinados em tabelas de referência de `600M` tokens usando `ref_tokens=600_000_000.0`).
    """
    if corpus_tokens <= 0:
        raise ValueError(f"corpus_tokens deve ser > 0, recebido {corpus_tokens}")
    if ref_tokens <= 0:
        raise ValueError(f"ref_tokens deve ser > 0, recebido {ref_tokens}")

    arr = np.asarray(log_cnt, dtype=np.float32)
    scale = float(ref_tokens) / float(corpus_tokens)
    if abs(scale - 1.0) < 1e-7:
        return np.maximum(arr, 0.0).astype(np.float32, copy=False)

    # Evita overflow numérico mantendo exatidão para contagens realistas
    raw_cnt = np.expm1(np.clip(arr, 0.0, 40.0))
    out = np.log1p(raw_cnt * scale)
    out = np.where(arr > 0.0, out, 0.0)
    return out.astype(np.float32, copy=False)


def mix_cartridge_packs(
    packs: list[CountPackNp],
    corpus_tokens: list[float] | None = None,
    *,
    policy: str = "dynamic",
    fixed_weights: list[float] | None = None,
    ref_tokens: float = 1_000_000_000.0,
    order_bonus: float = 1.5,
    temperature: float = 1.0,
    priors: list[float] | None = None,
    normalize_confidence: bool = True,
    already_normalized: bool = False,
) -> CountPackNp:
    """Combina `N >= 1` cartuchos `COUNT` por posição `(B, T)`.

    Parâmetros:
    - `packs`: lista de `CountPackNp` retornados por `CountTable.lookup_batch`.
    - `corpus_tokens`: número de tokens usados para construir cada tabela (para normalizar
      a confiança de cartuchos de portes distintos). Se `None`, assume `ref_tokens`.
    - `already_normalized`: marque `True` quando os `packs` já vieram de `CountTable.lookup_*`
      com `normalize_conf=True`, impedindo normalização dupla da confiança.
    - `policy`:
      - `"dynamic"`: softmax por token sobre `(order_bonus * max_order + conf_norm + prior) / T`,
        restrito aos cartuchos que tiveram *hit* (`max_order > 0`);
      - `"fixed"`: pesos estáticos (`fixed_weights`), redistribuídos automaticamente entre
        os cartuchos com *hit* naquela posição;
      - `"backoff"`: escolhe o cartucho de maior ordem de *hit* (em empate, último da lista
        tem prioridade — convenção `[geral, especializado]`).
    """
    n_carts = len(packs)
    if n_carts == 0:
        raise ValueError("packs não pode estar vazio.")
    if already_normalized:
        normalize_confidence = False
    if corpus_tokens is None:
        toks = [ref_tokens] * n_carts
    else:
        if len(corpus_tokens) != n_carts:
            raise ValueError("corpus_tokens deve ter o mesmo comprimento de packs.")
        toks = [float(t) for t in corpus_tokens]

    if n_carts == 1:
        ids, w, lc, ord_ = packs[0]
        if normalize_confidence:
            lc = normalized_log_rate(lc, toks[0], ref_tokens=ref_tokens)
        return ids, w, lc, ord_

    if policy not in ("dynamic", "fixed", "backoff"):
        raise ValueError(f"policy inválida: {policy!r}")

    # Dimensões comuns: ids/w são [B, T, J_c, M], lc/ord são [B, T, J_c]
    max_orders = np.stack([p[3].max(axis=-1) for p in packs], axis=-1).astype(np.float32)  # [B,T,C]
    active = max_orders > 0.0  # [B, T, C]
    any_active = active.any(axis=-1, keepdims=True)  # [B, T, 1]

    raw_max_lc = [p[2].max(axis=-1) for p in packs]  # list of [B, T]
    norm_max_lc = np.stack(
        [
            normalized_log_rate(lc, t, ref_tokens=ref_tokens) if normalize_confidence else lc
            for lc, t in zip(raw_max_lc, toks, strict=True)
        ],
        axis=-1,
    ).astype(np.float32)  # [B, T, C]

    if policy == "fixed":
        if fixed_weights is None:
            fw = np.full((n_carts,), 1.0 / n_carts, dtype=np.float32)
        else:
            if len(fixed_weights) != n_carts:
                raise ValueError("fixed_weights deve ter o mesmo comprimento de packs.")
            fw = np.asarray(fixed_weights, dtype=np.float32)
        cart_w = np.where(active, fw.reshape(1, 1, n_carts), 0.0)
        denom = cart_w.sum(axis=-1, keepdims=True)
        cart_w = np.where(denom > 0.0, cart_w / np.maximum(denom, 1e-12), 0.0)
    elif policy == "backoff":
        # Desempate favorece índices mais altos (ex.: especializado após geral)
        tie_break = np.arange(n_carts, dtype=np.float32).reshape(1, 1, n_carts) * 1e-4
        score = np.where(active, max_orders + tie_break, -1e9)
        best = np.argmax(score, axis=-1)  # [B, T]
        cart_w = np.zeros_like(max_orders, dtype=np.float32)
        b_idx, t_idx = np.indices(best.shape)
        cart_w[b_idx, t_idx, best] = np.where(any_active[..., 0], 1.0, 0.0)
    else:
        if temperature <= 0.0:
            raise ValueError(f"temperature deve ser > 0, recebido {temperature}")
        prior_arr = (
            np.asarray(priors, dtype=np.float32).reshape(1, 1, n_carts)
            if priors is not None
            else np.zeros((1, 1, n_carts), dtype=np.float32)
        )
        logits = (order_bonus * max_orders + norm_max_lc + prior_arr) / float(temperature)
        logits = np.where(active, logits, -1e9)
        max_l = logits.max(axis=-1, keepdims=True)
        exps = np.where(active, np.exp(logits - max_l), 0.0)
        denom = exps.sum(axis=-1, keepdims=True)
        cart_w = np.where(denom > 0.0, exps / np.maximum(denom, 1e-12), 0.0)

    # Concatena no eixo J (exato para F.embedding_bag(..., mode="sum"))
    ids_cat = np.concatenate([p[0] for p in packs], axis=2)
    weights_cat = np.concatenate(
        [p[1] * cart_w[..., c : c + 1, None] for c, p in enumerate(packs)],
        axis=2,
    ).astype(np.float32, copy=False)

    # Confiança agregada ponderada pelos mesmos pesos por token (`[B, T, 1]`)
    conf_agg = (cart_w * norm_max_lc).sum(axis=-1, keepdims=True).astype(np.float32)
    ord_agg = np.maximum.reduce([p[3].max(axis=-1, keepdims=True) for p in packs]).astype(np.uint8)
    return ids_cat, weights_cat, conf_agg, ord_agg


def gather_count_embedding(
    lm_head_weight: torch.Tensor,
    tok_ids: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Agrega `f_t = sum_{j,m} w_{t,j,m} * stop_grad(B[tok_id])` via `F.embedding_bag`."""
    bsz, seq_len, top_j, top_m = tok_ids.shape
    k_flat = top_j * top_m
    n_pos = bsz * seq_len

    b_detached = lm_head_weight.detach()
    idx_2d = tok_ids.reshape(n_pos, k_flat).long()
    w_2d = weights.reshape(n_pos, k_flat).to(dtype=b_detached.dtype)
    out = F.embedding_bag(idx_2d, b_detached, per_sample_weights=w_2d, mode="sum")
    return out.view(bsz, seq_len, -1)


class CountFusionModule(nn.Module):
    """Módulo neural de fusão `COUNT` (`post_prelude` recomendado para a `Khaos-v2`)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        injection: str = "post_prelude",
        rms_norm_eps: float = 1e-5,
        table_dropout: float = 0.15,
        conf_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if injection not in ("layer0", "post_prelude"):
            raise ValueError(f"injection inválido: {injection!r}")
        self.injection = injection
        self.hidden_size = hidden_size
        self.table_dropout = table_dropout
        self.conf_scale = conf_scale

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
        has_hit = (orders.max(dim=-1).values > 0).to(dtype=h.dtype).unsqueeze(-1)
        if self.training and self.table_dropout > 0.0:
            keep = (
                torch.rand((h.size(0), h.size(1), 1), device=h.device) >= self.table_dropout
            ).to(dtype=h.dtype)
            has_hit = has_hit * keep

        f_raw = gather_count_embedding(lm_head_weight, tok_ids, weights).to(dtype=h.dtype)
        f_norm = self.mem_norm(f_raw)
        v = self.val_proj(f_norm)

        conf = (log_cnt.max(dim=-1, keepdim=True).values / self.conf_scale).to(dtype=h.dtype)
        gate_logit = self.conf_weight.to(dtype=h.dtype) * conf + self.conf_bias.to(dtype=h.dtype)

        if self.injection == "post_prelude":
            assert self.key_proj is not None and self.q_norm is not None and self.k_norm is not None
            q = self.q_norm(h)
            k = self.k_norm(self.key_proj(f_norm))
            sim = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate_logit = gate_logit + sim

        alpha = torch.sigmoid(gate_logit) * has_hit
        return h + alpha * v
