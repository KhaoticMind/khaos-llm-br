# Subcapítulo 12c — Loop de Treinamento SFT da `Khaos-v2` (`sft_trainer.py`)

- **Arquivo produtivo:** [`src/khaos_v2/train/sft_trainer.py`](../../src/khaos_v2/train/sft_trainer.py)
- **Testes unitários:** [`tests/v2/test_sft_v2.py`](../../tests/v2/test_sft_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Decisões de Engenharia Específicas da `Khaos-v2`

| Escolha | Motivo técnico |
| :--- | :--- |
| **`AdamW` em `bf16` (sem FP8)** | O SFT usa `LR` baixo (`5e-5`) e orçamento curto (`~20M–80M` tokens em `2` épocas). Em `bf16` puro, evitamos ruído de quantização FP8 em atualizações finas e preservamos o conhecimento do pré-treino. |
| **`COUNT=ON` com `full.npz`** | Como `full.npz` foi construído sobre o corpus de pré-treino (e não sobre os exemplos SFT), não há vazamento estatístico; o lookup C++17 leva `< 0,3 ms/batch`. |
| **`count_table_dropout = 0.15`** | Mantém o *gate* `α` calibrado no formato de chat sem criar dependência destrutiva (a validação mede **`val_sft_on`** e **`val_sft_off`** lado a lado). |
| **Checkpoints 100% compatíveis** | `best.pt` e `latest.pt` mantêm o mesmo formato do pré-treino (`model_config`, `model_state_dict`, `step`, `tokens_seen`, `best_val_loss`), rodando direto em `KhaosV2Backend`, `scripts/v2/eval_pilot.py` e `scripts/v2/generate.py`. |
| **Empate em `best_val_loss` (`<=`)** | Em caso de empate numérico exato, favorece o checkpoint mais avançado (lição registrada no piloto `60M`). |
