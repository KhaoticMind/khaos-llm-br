# 08a — `KV-Cache` Estático (`src/khaos_core/nn/kv_cache.py`)

> **Arquivo documentado:** [`src/khaos_core/nn/kv_cache.py`](../../src/khaos_core/nn/kv_cache.py)  
> **Etapa pai:** [08 — Atenção com `KV-Cache` e `QK-Norm`](08-atencao-e-kv-cache.md)

---

## 1. Por que `KV-Cache` é obrigatório na `Khaos-v2`?

Na geração autoregressiva, quando o modelo já leu `500` tokens e gera o token `501`:
- **Sem `KV-cache`:** para calcular o token `501`, o modelo recalcula `K` e `V` de todos os `500` tokens anteriores de novo (`O(T²)`). Gerar `G = 8` respostas por prompt no GRPO ficaria inviavelmente lento.
- **Com `StaticKVCache`:** cada camada grava os vetores `K` e `V` dos tokens passados em um buffer pré-alocado na VRAM. No passo `501`, calculamos apenas `Q_501`, `K_501` e `V_501` (**1 único token**), gravamos `K_501, V_501` na posição `500` e fazemos atenção contra o histórico salvo (`O(T)` linear!).

---

## 2. Por que *Estático* (pré-alocado) e não `torch.cat` dinâmico?

Fazer `k = torch.cat([k_prev, k_new], dim=2)` a cada token realoca e copia a memória inteira da GPU a cada passo, fragmentando a VRAM e quebrando grafos do `torch.compile`.

O `StaticKVCache` aloca uma única vez por camada `2` tensores fixos:

```text
  _k[layer_idx]: [batch_size, num_kv_heads, max_seq_len, head_dim]
  _v[layer_idx]: [batch_size, num_kv_heads, max_seq_len, head_dim]
```

- **`update(layer_idx, k, v, start_pos)`:** escreve *in-place* na fatia `[:, :, start_pos : start_pos + T_new, :]` e retorna vistas (*zero-copy*) `[:, :, :end_pos, :]`.
- **`advance(n_tokens)`:** avança `_seq_len` uma vez depois que todas as camadas processaram o passo.
- **`reset()`:** zera `_seq_len = 0` para iniciar um novo prompt **sem realocar VRAM**.
- **`memory_mib`:** informa o consumo real do cache em MiB — por exemplo, no `khaos_v2_150m` (`20L`, `4` cabeças KV, `head_dim=64`, `max_seq_len=1.024`, `bf16`, `bs=1`), o cache inteiro ocupa apenas **`20,0 MiB`** (e mesmo em lote `G = 8` no GRPO, apenas `160 MiB`!).
