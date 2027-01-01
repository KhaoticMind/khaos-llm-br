# 09 — Montagem do Modelo Oficial `Khaos-v2` (`src/khaos_v2/model/`)

> **Por que este capítulo existe?** Com todas as primitivas prontas e testadas em `src/khaos_core/` (`CountFusionModule`, `CountTable` C++17, `Tokenizador 32k`, `FP8`, `Muon`, `StaticKVCache`, `CausalSelfAttention` com `QK-Norm` e `TransformerBlock`), chegou a hora de **montar o modelo completo `KhaosV2ForCausalLM`** e congelar a escada oficial de perfis (`pilot_60m`, `khaos_v2_150m`, `khaos_v2_350m`).

## Subcapítulos desta etapa (`1 arquivo produtivo ↔ 1 .md`)

- **09a:** [`09a-configs-models-v2.md`](09a-configs-models-v2.md) → [`configs/v2/models.json`](../../configs/v2/models.json) (perfis oficiais `60M`, `150M`, `350M`)
- **09b:** [`09b-khaos-v2-config.md`](09b-khaos-v2-config.md) → [`src/khaos_v2/model/config.py`](../../src/khaos_v2/model/config.py) (`KhaosV2Config` e validações de contrato)
- **09c:** [`09c-khaos-v2-model.md`](09c-khaos-v2-model.md) → [`src/khaos_v2/model/model.py`](../../src/khaos_v2/model/model.py) (`KhaosV2ForCausalLM` top-down + inicialização + `create_kv_cache`)
- **Testes unitários:** [`tests/v2/test_khaos_v2_model.py`](../../tests/v2/test_khaos_v2_model.py) (contagens exatas dos 3 perfis, paridade exata *forward* vs. *decode* 1-token com `StaticKVCache` + tabela C++ real `CountTable`, causalidade, máscara SFT `-100`, `FP8` e `Muon`).

---

## Raio-X Exato dos 3 Perfis Implementados

| Componente | **`pilot_60m`** (`d=512, 16L`) | **`khaos_v2_150m`** (`d=768, 20L`) | **`khaos_v2_350m`** (`d=1024, 28L`) |
| :--- | ---: | ---: | ---: |
| `embed_tokens` (*weight-tied* c/ `lm_head`) | `16.777.216` (`27,6%`) | `25.165.824` (`16,5%`) | `33.554.432` (`9,6%`) |
| `attention` (GQA + `QK-Norm`) | `10.487.808` (`17,2%`) | `31.459.840` (`20,7%`) | `73.403.904` (`20,9%`) |
| `mlp` (SwiGLU) | `33.030.144` (`54,3%`) | `94.371.840` (`62,0%`) | `242.221.056` (`68,9%`) |
| `RMSNorm` (blocos + final) | `16.896` (`0,03%`) | `31.488` (`0,02%`) | `58.368` (`0,02%`) |
| `count_fusion` (`post_prelude`, após L2) | `525.826` (`0,86%`) | `1.181.954` (`0,78%`) | `2.100.226` (`0,60%`) |
| **Total exato de parâmetros** | **`60.837.890` (`60,84M`)** | **`152.210.946` (`152,21M`)** | **`351.337.986` (`351,34M`)** |
| **Peso em `bf16`** | `~116,0 MiB` | `~290,3 MiB` | `~670,1 MiB` |
| **`KV-cache` (`bf16`, `bs=1`)** | **`8,00 MiB`** (`ctx=1.024`) | **`40,00 MiB`** (`ctx=2.048`) | **`56,00 MiB`** (`ctx=2.048`) |
| **Camadas convertidas p/ `FP8`** | `112` `Linear` (`16 × 7`) | `140` `Linear` (`20 × 7`) | `196` `Linear` (`28 × 7`) |
| **Matrizes 2D no `Muon`** | `114` (`112` + `2` `count`) | `142` (`140` + `2` `count`) | `198` (`196` + `2` `count`) |
