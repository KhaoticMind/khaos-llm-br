# 08c — Bloco Transformer Reutilizável (`src/khaos_core/nn/block.py`)

> **Arquivo documentado:** [`src/khaos_core/nn/block.py`](../../src/khaos_core/nn/block.py)  
> **Etapa pai:** [08 — Atenção com `KV-Cache` e `QK-Norm`](08-atencao-e-kv-cache.md)

---

## 1. Papel deste arquivo
Monta um bloco Transformer *Pre-Norm* completo combinando a nova atenção com cache ([`CausalSelfAttention`](08b-atencao-com-cache.md)) com as duas primitivas imutáveis já provadas no `Khaos-v1` — **`RMSNorm`** e **`LlamaMLP` (SwiGLU)** — sem duplicar uma linha do código congelado do `v1`.

---

## 2. Estrutura do `TransformerBlock`

```python
x = x + self.self_attn(
    self.input_layernorm(x),
    cos,
    sin,
    kv_cache=kv_cache,
    layer_idx=layer_idx,
    start_pos=start_pos,
)
x = x + self.mlp(self.post_attention_layernorm(x))
```

- **Sem acoplamento a uma classe de config específica:** recebe os hiperparâmetros explícitos (`hidden_size`, `intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `rms_norm_eps`, `use_qk_norm`) para poder ser reutilizado tanto na `Khaos-v2` quanto em futuras versões (`v3+`).
- **Reuso direto do `LlamaMLP` SwiGLU:** passa um `SimpleNamespace(hidden_size=..., intermediate_size=...)` ao `LlamaMLP` do `v1`, mantendo exatamente os nomes `gate_proj`, `up_proj`, `down_proj` (todos elegíveis a `FP8` e `Muon`).
- **Contrato de causalidade testado:** alterar qualquer token futuro `t >= 5` produz diferença `0,0` (até `1e-6`) nas saídas `0..4`, validado em [`tests/v2/test_kv_attention.py`](../../tests/v2/test_kv_attention.py).
