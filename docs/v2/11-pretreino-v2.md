# Capítulo 11 — Loop de Pré-Treinamento da `Khaos-v2` (`pilot_60m` → `khaos_v2_150m`)

Este capítulo fecha a infraestrutura de pré-treinamento da **Khaos-v2**, conectando todos os blocos validados nos capítulos anteriores em um loop reproduzível, retomável e totalmente auditável na RTX 5060 Ti (16 GB):
- modelo [`KhaosV2ForCausalLM`](09c-khaos-v2-model.md) (`QK-Norm`, GQA, `CountFusionModule`);
- precisão [`FP8 tensorwise`](05-precisao-fp8.md) + `bf16` + `torch.compile`;
- otimizador híbrido [`Muon + AdamW`](06-otimizador-muon.md) com taxas independentes;
- [`KFoldCountPrefetcher`](07c-prefetcher-kfold.md) sobre os `3,187B` tokens de `data/shards/v2/train.bin` e os `4` folds validados em `outputs/count_tables/v2/`.

> **Pré-requisito (`Khaos-v1`):** presumimos familiaridade com o loop base em `AdamW + bf16` da v1 ([`docs/20-treino-1-config.md`](../20-treino-1-config.md) a [`docs/23-treino-4-loop.md`](../23-treino-4-loop.md)).

---

## 1. O que Muda do Loop da `v1` para a `Khaos-v2`

| Aspecto | `Khaos-v1` (`llama_khaos.train`) | `Khaos-v2` (`khaos_v2.train`) |
| :--- | :--- | :--- |
| **Precisão** | `bf16` puro | **`FP8 tensorwise`** nos blocos (`112/140/196` lineares) + `bf16` em `lm_head` e `count_fusion` |
| **Otimizador** | `AdamW` único (`LR = 6e-4`) | **`Muon + AdamW` híbrido** com `muon_lr` e `adam_lr` independentes |
| **Amostragem** | `MemmapBatchSampler` síncrono | **`KFoldCountPrefetcher`** assíncrono em CPU + validação automática de proveniência (`fingerprint` + faixas `[q_start, q_end)`) |
| **Validação** | Apenas `val.bin` (PT-BR) | **`val.bin`** + **`4` splits por domínio** (`pt_general`, `pt_scielo`, `python`, `en_tech`) + **controles causais `on` / `off` / `shuffled`** + **telemetria do gate `α`** |
| **Amostras qualitativas** | `model.generate()` sem cache | **`StaticKVCache` + `CountTable.lookup_last`** em PT-BR e Python |
| **Portabilidade do checkpoint** | `state_dict` direto | `state_dict` limpo (carrega `strict=True` tanto para retomar treino `FP8` quanto para inferência pura sem `torchao`) |

---

## 2. Ordem Obrigatória de Inicialização (`pretrain_v2`)

A ordem dos quatro primeiros passos dentro do loop **importa** e evita bugs silenciosos descobertos na engenharia da v2:

```text
  [1] Instanciar KhaosV2ForCausalLM(model_cfg).to("cuda")
        │
        ▼
  [2] apply_fp8_training(model, recipe="tensorwise")      ← ANTES dos otimizadores e do compile!
        │  (protege lm_head, count_fusion e preserva weight tying)
        ▼
  [3] build_muon_hybrid_optimizers(model, lr=muon_lr, adam_lr=adam_lr)
        │  (114 matrizes Muon + 1 embedding AdamW + normas no_decay)
        ▼
  [4] Carregar checkpoint (se --resume) -> torch.compile(model)
        │
        ▼
  [5] KFoldCountPrefetcher(train.bin, fold_0..3.npz, verify_provenance=True)
```

---

## 3. Subcapítulos (`1 arquivo produtivo ↔ 1 .md`)

| Subcapítulo | Arquivo produtivo | Papel no pipeline |
| :---: | :--- | :--- |
| **11a** | [`11a-pretrain-config-v2.md`](11a-pretrain-config-v2.md) → [`src/khaos_v2/train/config.py`](../../src/khaos_v2/train/config.py) | `PretrainV2Config`, factory `from_profile()` ligada ao `models.json` e guarda `(mbs * seq_len) % 16 == 0` para FP8. |
| **11b** | [`11b-trainer-v2.md`](11b-trainer-v2.md) → [`src/khaos_v2/train/trainer.py`](../../src/khaos_v2/train/trainer.py) | Loop `pretrain_v2`, avaliação determinística por domínio + controles causais `on/off/shuffled`, telemetria do gate `α`, geração `StaticKVCache + COUNT` e checkpoints portáveis. |
| **11c** | [`11c-script-pretrain-v2.md`](11c-script-pretrain-v2.md) → [`scripts/v2/pretrain.py`](../../scripts/v2/pretrain.py) | CLI executável para smoke test em GPU, piloto `pilot_60m`, `khaos_v2_150m` e retomada via `--resume`. |

---

## 4. Validação Automatizada

Coberta em [`tests/v2/test_pretrain_v2.py`](../../tests/v2/test_pretrain_v2.py):
- coerência dos perfis `pilot_60m` e `khaos_v2_150m` (`65.536` tok/step) e guarda de alinhamento FP8;
- ciclo completo treino 2-fold `COUNT` → avaliação `on/off/shuffled` + domínios + `alpha_mean` → checkpoint → retomada `--resume`;
- portabilidade real em CUDA: checkpoint salvo com `FP8` carregando `strict=True` em um modelo limpo sem `torchao`.
