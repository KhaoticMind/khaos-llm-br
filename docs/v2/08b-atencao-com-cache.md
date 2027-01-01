# 08b — Atenção Causal com `QK-Norm` e `KV-Cache` (`src/khaos_core/nn/attention.py`)

> **Arquivo documentado:** [`src/khaos_core/nn/attention.py`](../../src/khaos_core/nn/attention.py)  
> **Etapa pai:** [08 — Atenção com `KV-Cache` e `QK-Norm`](08-atencao-e-kv-cache.md)

---

## 1. O que muda em relação ao `LlamaAttention` do `v1`?

Mantemos exatamente o GQA (`q_proj`, `k_proj`, `v_proj`, `o_proj`, todos sem bias), o `RoPE` (`apply_rope`) e o `repeat_kv` do `v1`, adicionando duas capacidades essenciais da `Khaos-v2`: **`QK-Norm`** e **suporte completo ao `StaticKVCache`**.

---

## 2. O que é `QK-Norm` e por que colocamos ANTES do `RoPE`?

No produto escalar da atenção ($\frac{Q \cdot K^\top}{\sqrt{d_h}}$), quando treinamos com taxas de aprendizado altas (`Muon`, `3e-3`–`6e-3`) e `FP8`, a norma dos vetores `Q` e `K` em algumas cabeças pode crescer muito — fazendo o `softmax` saturar em `0` ou `1` (*attention logit explosion*) e travando o aprendizado ou gerando `NaN`.

O **`QK-Norm`** (adotado em `Qwen3`, `Qwen4`, `Gemma 3` e `OLMo 2`) resolve isso aplicando um `RMSNorm(head_dim)` independente por cabeça em `Q` e em `K`:

```python
q = self.q_norm(q)   # [B, num_heads,    T_q, head_dim]
k = self.k_norm(k)   # [B, num_kv_heads, T_q, head_dim]
q, k = apply_rope(q, k, cos, sin)
```

- **Por que antes do `RoPE`?** O `RoPE` é uma rotação ortogonal em pares de coordenadas (não muda a norma do vetor). Normalizar antes garante que cada cabeça entre no `RoPE` com escala controlada e preserva exatamente a geometria de distância relativa.
- **Custo minúsculo:** apenas `2 × head_dim = 128` parâmetros por camada (`2.560` parâmetros no `khaos_v2_150m` — `0,0017%` do modelo!), todos vetores 1D enviados ao grupo `adam_no_decay` (`weight_decay = 0.0`).
- **Configurável:** controlado pela flag `use_qk_norm: bool = True` (se `False`, reduz-se matematicamente ao `LlamaAttention` do `v1` com suporte a cache).

---

## 3. Os 3 Caminhos Exatos do `SDPA` (Treino, *Decode* 1-Token e *Chunked Prefill*)

Com `kv_cache`, o comprimento das queries (`q_len`) pode ser diferente do comprimento das chaves em cache (`k_len = start_pos + q_len`). Por isso `CausalSelfAttention.forward` seleciona automaticamente o caminho ótimo:

1. **Treino ou *prefill* inicial (`kv_cache is None` ou `start_pos == 0` e `q_len == k_len`):** chama `F.scaled_dot_product_attention(..., is_causal=True)` — ativa FlashAttention direto, zero alocação de máscara.
2. ***Decode* token-a-token (`q_len == 1` com cache):** a única query está na posição final `start_pos = k_len - 1`, então pode olhar **todas** as chaves do cache `0..start_pos` → chama `SDPA(..., is_causal=False)` sem alocar nenhuma máscara!
3. ***Chunked prefill* (`q_len > 1` e `start_pos > 0`):** constrói a máscara causal booleana exata `[q_len, k_len]` onde `k_pos <= start_pos + q_idx`.

Os três caminhos são testados com paridade `atol=1e-5` contra o *forward* completo em [`tests/v2/test_kv_attention.py`](../../tests/v2/test_kv_attention.py).
