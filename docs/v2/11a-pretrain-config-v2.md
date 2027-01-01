# Subcapítulo 11a — Configuração de Pré-Treinamento (`config.py`)

- **Arquivo produtivo:** [`src/khaos_v2/train/config.py`](../../src/khaos_v2/train/config.py)
- **Testes unitários:** [`tests/v2/test_pretrain_v2.py`](../../tests/v2/test_pretrain_v2.py)
- **Capítulo pai:** [`11-pretreino-v2.md`](11-pretreino-v2.md)

---

## 1. Papel deste arquivo

Centraliza todos os hiperparâmetros, caminhos e invariantes de segurança do pré-treinamento da `Khaos-v2` na dataclass **`PretrainV2Config`**, evitando números soltos no CLI ou no loop de treino.

---

## 2. Factory `PretrainV2Config.from_profile(...)`

Lê diretamente `configs/v2/models.json` para manter modelo e receita de treino sincronizados em um único lugar:

| Perfil | `seq_len` | `micro_batch_size` | `grad_accum` | **`tokens_per_step`** | `target_tokens` | `max_steps` | `muon_lr` | `adam_lr` | `warmup_steps` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pilot_60m`** | `1.024` | `16` | `4` | **`65.536`** | `1,50B` | `22.888` | `4e-3` | `1,5e-3` | `457` (`2%`) |
| **`khaos_v2_150m`** | `2.048` | `8` | `4` | **`65.536`** | `3,50B` | `53.405` | `3e-3` | `1,0e-3` | `1.000` |
| **`khaos_v2_350m`** | `2.048` | `8` | `4` | **`65.536`** | `10,0B` | `152.587` | `2e-3` | `6,0e-4` | `1.000` |

Note que o lote efetivo é mantido constante em **`65.536` tokens/step** (`16 × 4 × 1024` no piloto `60M` e `8 × 4 × 2048` no `150M`), mantendo comparações limpas com o Mini-Lab e com o `Khaos-v1`.

---

## 3. Invariantes Validados em `__post_init__`

- **`(micro_batch_size * seq_len) % 16 == 0` quando `use_fp8=True`:** exigência do kernel CUDA `torch._scaled_mm` para multiplicação de matrizes FP8. Falhar cedo na criação da config impede erros tarde no meio do treino.
- **`adam_scale = adam_lr / muon_lr`:** mantém a razão entre a taxa do `AdamW` (embeddings/normas) e do `Muon` (matrizes 2D) constante durante todo o *warmup* e *cosine decay*.
- **`to_dict()`:** serializa caminhos como strings + `tokens_per_step` + `total_tokens` dentro de `run_meta.json` e de cada checkpoint `.pt`.
