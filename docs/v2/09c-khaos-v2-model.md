# 09c — Montagem Top-Down do Modelo (`src/khaos_v2/model/model.py`)

> **Arquivo documentado:** [`src/khaos_v2/model/model.py`](../../src/khaos_v2/model/model.py)  
> **Etapa pai:** [09 — Montagem do Modelo `Khaos-v2`](09-modelo-khaos-v2.md)

---

## 1. Papel deste arquivo
É o arquivo principal onde todas as peças independentes da `Khaos-v2` se encontram em ~`170` linhas limpas e legíveis — no mesmo espírito didático de [`docs/19-peca-7-model.md`](../19-peca-7-model.md) do `v1`, mas agora com **`QK-Norm`**, **`StaticKVCache`** e **`CountFusionModule (post_prelude)`** integrados nativamente.

---

## 2. Fluxo exato do `KhaosV2ForCausalLM.forward`

```python
cos = self.rope_cos[start_pos : start_pos + seq_len]
sin = self.rope_sin[start_pos : start_pos + seq_len]
lm_w = self.lm_head.weight

h = self.embed_tokens(input_ids)
for idx, layer in enumerate(self.layers):
    h = layer(h, cos, sin, kv_cache=kv_cache, layer_idx=idx, start_pos=start_pos)
    if self.count_fusion is not None and idx == self.config.count_prelude_layers - 1:
        h = self.count_fusion(h, lm_w, count_pack)   # injeta após Bloco 2!

logits = self.lm_head(self.norm(h))
```

### Detalhes de engenharia importantes
1. **Inicialização calibrada (`_init_weights`):**
   - Projeções de entrada (`embed_tokens`, `q/k/v_proj`, `gate/up_proj`) iniciam com `Normal(0, 0.02)`.
   - Projeções de saída residual (`o_proj`, `down_proj`) recebem escalonamento `0.02 / sqrt(2 * L)`, estabilizando a variância do fluxo residual em `16–28` camadas.
   - `CountFusionModule` **não é sobrescrito** por `_init_weights`, preservando sua inicialização suave (`val_proj std=0.005`, `conf_weight=0.5`, `conf_bias=-1.0`).
   - *Weight tying* (`self.lm_head.weight = self.embed_tokens.weight`) aplicado depois da inicialização.
2. **Um único `forward` para 4 usos:**
   - **Pré-treino:** `kv_cache=None`, `count_pack` vindo do `KFoldCountPrefetcher`, `labels` → `F.cross_entropy`.
   - **SFT:** idêntico, aproveitando `ignore_index=-100` já nativo na loss.
   - **Avaliação / Prefill:** `kv_cache = model.create_kv_cache(bs)`, `start_pos=0`, `count_pack` via `table.lookup_batch(...)`.
   - **Geração / GRPO (1 token por vez):** `start_pos=t`, `count_pack` via `table.lookup_last(...)` — **paridade exata (`atol=1e-4`) validada contra o *forward* completo em [`tests/v2/test_khaos_v2_model.py`](../../tests/v2/test_khaos_v2_model.py)!**
3. **Auditoria integrada (`num_parameters` e `parameter_breakdown`):** permite inspecionar em 1 linha exatamente quantos pesos vivem em embeddings, atenção+`QK-Norm`, MLP SwiGLU, `RMSNorm` e `count_fusion`.
