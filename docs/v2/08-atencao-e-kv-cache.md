# 08 — Atenção com `KV-Cache`, `QK-Norm` e Bloco Transformer da `Khaos-v2`

> **Por que este capítulo existe?** No `Khaos-v1` ([`docs/16`](../16-peca-4-attention.md) e [`docs/18`](../18-peca-6-block.md)), o `LlamaAttention` não possuía `KV-cache` porque a inferência rápida era delegada ao `llama.cpp`. Como a **`Khaos-v2` roda no nosso runtime próprio** (por causa do cartucho `COUNT`), precisamos adicionar `KV-cache` estático — aproveitando o momento para incluir também **`QK-Norm`** (estabilidade extra sob `LR` alto do `Muon` + `FP8`), mantendo `RMSNorm`, `RoPE` e `LlamaMLP` SwiGLU 100% reaproveitados do `v1`.

## Subcapítulos desta etapa (`1 arquivo produtivo ↔ 1 .md`)

- **08a:** [`08a-kv-cache.md`](08a-kv-cache.md) → [`src/khaos_core/nn/kv_cache.py`](../../src/khaos_core/nn/kv_cache.py) (`StaticKVCache`)
- **08b:** [`08b-atencao-com-cache.md`](08b-atencao-com-cache.md) → [`src/khaos_core/nn/attention.py`](../../src/khaos_core/nn/attention.py) (`CausalSelfAttention` com `QK-Norm` e 3 caminhos exatos de SDPA)
- **08c:** [`08c-bloco-transformer-v2.md`](08c-bloco-transformer-v2.md) → [`src/khaos_core/nn/block.py`](../../src/khaos_core/nn/block.py) (`TransformerBlock` reutilizando `LlamaMLP` do `v1`)
- **Testes unitários:** [`tests/v2/test_kv_attention.py`](../../tests/v2/test_kv_attention.py) (paridade exata `atol=1e-5` entre *forward* completo, *prefill + decode 1-token* e *chunked prefill*, com `use_qk_norm=True/False` + prova de causalidade).

---

## Como as 3 peças se conectam

```text
  x [B, T_q, d]  +  cos/sin [T_q, head_dim]  +  StaticKVCache (opcional)
         │
         ▼  TransformerBlock (08c)
  ┌──────────────────────────────────────────────────────────┐
  │ 1. RMSNorm (v1) -> CausalSelfAttention (08b)             │
  │      ├─ q/k/v_proj                                       │
  │      ├─ QK-Norm: RMSNorm(head_dim) em Q e K (antes RoPE) │
  │      ├─ RoPE (v1)                                        │
  │      ├─ StaticKVCache.update() (08a)                     │
  │      └─ GQA repeat_kv (v1) -> SDPA -> o_proj             │
  │    + residual                                            │
  │ 2. RMSNorm (v1) -> LlamaMLP SwiGLU (v1) + residual       │
  └──────────────────────────────────────────────────────────┘
```
