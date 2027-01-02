# Khaos-v2 — Diário Técnico & Mapa de Criação (em ordem)

Este diretório guarda a documentação técnica e didática da geração **Khaos-v2** (mantendo `docs/00..31-*.md` 100% preservados para o **Khaos-v1**).

> **Regra de ouro do repositório (`1 arquivo produtivo ↔ 1 .md`):** nenhum arquivo produtivo entra em `src/khaos_core/`, `src/khaos_v2/`, `configs/v2/` ou `scripts/v2/` sem seu próprio capítulo ou subcapítulo `.md` explicando **o quê**, **por quê** e **onde se encaixa na ordem de criação** (exceto testes e `__init__.py` de re-exportação). Experimentos exploratórios ficam isolados em `experiments/` até serem provados.

- **Especificação principal:** ver [`../../README_v2.md`](../../README_v2.md).
- **Evidências experimentais do Mini-Lab:** [`../../experiments/README.md`](../../experiments/README.md), [`../../experiments/routed_loop/README.md`](../../experiments/routed_loop/README.md), [`../../experiments/count_memory/README.md`](../../experiments/count_memory/README.md) e [`../../experiments/tokenizer_v2/README.md`](../../experiments/tokenizer_v2/README.md).

## Ordem de Criação & Mapa Exato (`1 arquivo ↔ 1 .md`)

| Cap. | Documento | Arquivo produtivo coberto | Status |
| :---: | :--- | :--- | :---: |
| **0** | [`../eval-suite.md`](../eval-suite.md) | Suíte universal de avaliação (`src/khaos_core/eval/*` + `scripts/eval_suite.py`) | ✅ Concluído |
| **1** | [`01-decisao-arquitetura-v2.md`](01-decisao-arquitetura-v2.md) | Visão didática da arquitetura `Khaos-v2` (mudanças `v1 → v2`, ASCII, evidências, escada `60M → 150M → 350M`) | ✅ Concluído |
| **2** | [`02-memoria-condicional-count.md`](02-memoria-condicional-count.md) | `src/khaos_core/nn/count_memory.py` | ✅ Concluído |
| **3** | [`03-dados-abertos-v2.md`](03-dados-abertos-v2.md) | *Visão geral dos dados abertos `v2`* | ✅ Concluído |
| 3a | [`03a-manifesto-dados-v2.md`](03a-manifesto-dados-v2.md) | `configs/v2/datasets_manifest.json` | ✅ Concluído |
| 3b | [`03b-modulo-v2-sources.md`](03b-modulo-v2-sources.md) | `src/khaos_core/data/v2_sources.py` | ✅ Concluído |
| 3c | [`03c-script-download-data.md`](03c-script-download-data.md) | `scripts/v2/download_data.py` | ✅ Concluído |
| **4** | [`04-tokenizador-v2.md`](04-tokenizador-v2.md) | *Visão geral do tokenizador `Regex-BPE 32.768`* | ✅ Concluído |
| 4a | [`04a-modulo-bpe-v2.md`](04a-modulo-bpe-v2.md) | `src/khaos_core/tokenizer/bpe_v2.py` | ✅ Concluído |
| 4b | [`04b-script-train-tokenizer.md`](04b-script-train-tokenizer.md) | `scripts/v2/train_tokenizer.py` | ✅ Concluído |
| **5** | [`05-precisao-fp8.md`](05-precisao-fp8.md) | `src/khaos_core/optim/fp8.py` | ✅ Concluído |
| **6** | [`06-otimizador-muon.md`](06-otimizador-muon.md) | `src/khaos_core/optim/muon.py` | ✅ Concluído |
| **7** | [`07-tabela-hash-count.md`](07-tabela-hash-count.md) | *Visão geral do motor de tabela hash `COUNT`* | ✅ Concluído |
| 7a | [`07a-motor-cpp-count-engine.md`](07a-motor-cpp-count-engine.md) | `src/khaos_core/memory/_count_engine.cpp` | ✅ Concluído |
| 7b | [`07b-wrapper-count-table.md`](07b-wrapper-count-table.md) | `src/khaos_core/memory/table.py` | ✅ Concluído |
| 7c | [`07c-prefetcher-kfold.md`](07c-prefetcher-kfold.md) | `src/khaos_core/memory/prefetcher.py` | ✅ Concluído |
| **8** | [`08-atencao-e-kv-cache.md`](08-atencao-e-kv-cache.md) | *Visão geral de Atenção com `KV-Cache`, `QK-Norm` e Bloco Transformer* | ✅ Concluído |
| 8a | [`08a-kv-cache.md`](08a-kv-cache.md) | `src/khaos_core/nn/kv_cache.py` | ✅ Concluído |
| 8b | [`08b-atencao-com-cache.md`](08b-atencao-com-cache.md) | `src/khaos_core/nn/attention.py` | ✅ Concluído |
| 8c | [`08c-bloco-transformer-v2.md`](08c-bloco-transformer-v2.md) | `src/khaos_core/nn/block.py` | ✅ Concluído |
| **9** | [`09-modelo-khaos-v2.md`](09-modelo-khaos-v2.md) | *Visão geral da montagem do modelo `Khaos-v2` (`60M / 150M / 350M`)* | ✅ Concluído |
| 9a | [`09a-configs-models-v2.md`](09a-configs-models-v2.md) | `configs/v2/models.json` | ✅ Concluído |
| 9b | [`09b-khaos-v2-config.md`](09b-khaos-v2-config.md) | `src/khaos_v2/model/config.py` | ✅ Concluído |
| 9c | [`09c-khaos-v2-model.md`](09c-khaos-v2-model.md) | `src/khaos_v2/model/model.py` | ✅ Concluído |
| **10** | [`10-shards-e-tabela-count-v2.md`](10-shards-e-tabela-count-v2.md) | *Visão geral dos shards `memmap` deduplicados e tabelas `COUNT` 4-fold* | ✅ Concluído |
| 10a | [`10a-modulo-dedup.md`](10a-modulo-dedup.md) | `src/khaos_core/data/dedup.py` | ✅ Concluído |
| 10b | [`10b-modulo-shards-v2.md`](10b-modulo-shards-v2.md) | `src/khaos_core/data/shards_v2.py` | ✅ Concluído |
| 10c | [`10c-script-prepare-shards.md`](10c-script-prepare-shards.md) | `scripts/v2/prepare_shards.py` | ✅ Concluído |
| 10d | [`10d-script-build-count-tables.md`](10d-script-build-count-tables.md) | `scripts/v2/build_count_tables.py` | ✅ Concluído |
| **11** | [`11-pretreino-v2.md`](11-pretreino-v2.md) | *Visão geral do loop de pré-treinamento (`pilot_60m` ✅ → `khaos_v2_150m` ⏳)* | ✅ Piloto 60M concluído |
| 11a | [`11a-pretrain-config-v2.md`](11a-pretrain-config-v2.md) | `src/khaos_v2/train/config.py` | ✅ Concluído |
| 11b | [`11b-trainer-v2.md`](11b-trainer-v2.md) | `src/khaos_v2/train/trainer.py` | ✅ Concluído |
| 11c | [`11c-script-pretrain-v2.md`](11c-script-pretrain-v2.md) | `scripts/v2/pretrain.py` | ✅ Concluído (`pilot_60m` 1,5B) |
| 11d | [`11d-script-generate-v2.md`](11d-script-generate-v2.md) | `scripts/v2/generate.py` | ✅ Concluído |
| 11e | [`11e-script-eval-pilot.md`](11e-script-eval-pilot.md) | `scripts/v2/eval_pilot.py` *(+ `KhaosV2Backend` em `eval_suite.py`)* | ✅ Concluído |
| **12** | [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md) | *Visão geral do pós-treino (SFT multi-turno + `<\|think\|>` + GRPO offline)* | 🔄 Em andamento |
| 12a | [`12a-chat-format-v2.md`](12a-chat-format-v2.md) | `src/khaos_core/sft/chat_format.py` | ✅ Concluído |
| 12b | [`12b-sft-dataset-v2.md`](12b-sft-dataset-v2.md) | `src/khaos_core/sft/dataset.py` | ✅ Concluído |
| 12c | [`12c-sft-trainer-v2.md`](12c-sft-trainer-v2.md) | `src/khaos_v2/train/sft_trainer.py` | ✅ Concluído |
| 12d | [`12d-script-sft-v2.md`](12d-script-sft-v2.md) | `scripts/v2/sft.py` | ✅ Concluído (`pilot_60m_gv`) |
| 12e | [`12e-sintetico-verificado.md`](12e-sintetico-verificado.md) | `scripts/v2/generate_sft_synth.py` | ✅ Concluído (`104` Py / `52` JSON) |
| 12f | [`12f-grpo-rollout.md`](12f-grpo-rollout.md) | `scripts/v2/grpo_rollout.py` | ✅ Concluído |
| 12g | [`12g-grpo-score.md`](12g-grpo-score.md) | `scripts/v2/grpo_score.py` | ✅ Concluído |
| 12h | [`12h-grpo-trainer-v2.md`](12h-grpo-trainer-v2.md) | `src/khaos_v2/train/grpo_trainer.py` | ✅ Concluído |
| 12i | [`12i-script-grpo-train.md`](12i-script-grpo-train.md) | `scripts/v2/grpo_train.py` | ✅ Concluído |
| 12j | [`12j-script-grpo-cycle.md`](12j-script-grpo-cycle.md) | `scripts/v2/run_grpo_cycle.py` | ✅ Concluído |
| 12k | [`12k-gerador-prompts-grpo.md`](12k-gerador-prompts-grpo.md) | `scripts/v2/generate_grpo_prompts.py` | ✅ Concluído |

*(Nota: os `__init__.py` de re-exportação e os `6` módulos da suíte universal de avaliação em `src/khaos_core/eval/{protocol,backends,tasks_pt,tasks_code,tasks_format,runner}.py` — documentados em conjunto em [`../eval-suite.md`](../eval-suite.md) porque servem tanto à `v1` quanto à `v2` — ficam fora da numeração individual `1..N` de `docs/v2/`. Ver [`tests/v2/test_v2_scaffold.py`](../../tests/v2/test_v2_scaffold.py).)*
