# Subcapítulo 12h — Loop de Treinamento GRPO Offline (`grpo_trainer.py`)

- **Arquivo produtivo:** [`src/khaos_v2/train/grpo_trainer.py`](../../src/khaos_v2/train/grpo_trainer.py)
- **Testes unitários:** [`tests/v2/test_grpo_v2.py`](../../tests/v2/test_grpo_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Como o GRPO Atualiza em Mini-Batches sem Invalidar o Gradiente *Off-Policy*

Para cada resposta `(prompt_ids, response_ids, old_logprobs, advantage)` de `scored.jsonl`, a função objetivo combina 3 travas sobre os tokens da resposta (`mask = 1`):

1. **Razão de Importância (*Importance Ratio*):**
   $$r_t = \exp(\log \pi_{\text{novo}}(y_t) - \log \pi_{\text{old}}(y_t))$$
   Corrige matematicamente a mudança nos pesos acumulada nos mini-batches anteriores da mesma rodada.
2. **Clipping estilo PPO (`clip_eps = 0.2`):**
   $$\mathcal{L}_{\text{PG}} = -\min\big(r_t A_i,\; \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\, A_i\big)$$
   Zera o gradiente nos tokens em que a política nova se afastou além de $\pm 20\%$ da política que gerou o rollout.
3. **Penalidade KL não-negativa (Schulman `k3`) contra o checkpoint SFT congelado (`kl_beta = 0.04`):**
   $$\text{KL}_{k3} = \exp(\log \pi_{\text{ref}} - \log \pi_{\text{novo}}) - (\log \pi_{\text{ref}} - \log \pi_{\text{novo}}) - 1$$
   Somada a um **freio automático (*early stop*)** que encerra a rodada se `clip_frac > 0.25` ou `kl_mean > 0.25`.
4. **Determinismo de `COUNT` durante GRPO (`count_table_dropout = 0.0`):**
   Durante o pré-treino e o SFT usamos `count_table_dropout = 0.15`, mas no GRPO a política de referência (`ref_model.eval()`) e os `old_logprobs` rodam em modo determinístico (`COUNT` 100% ligado). Por isso, `grpo_train_v2` desliga `count_table_dropout` na instância `policy` durante o loop RL — evitando picos artificiais de `KL` e gradiente causados por quedas aleatórias de `COUNT` apenas na política (bug diagnosticado empiricamente no experimento de 47 prompts).
