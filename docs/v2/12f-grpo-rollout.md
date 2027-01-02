# Subcapítulo 12f — GRPO Fase A: Geração de Rollouts (`grpo_rollout.py`)

- **Arquivo produtivo:** [`scripts/v2/grpo_rollout.py`](../../scripts/v2/grpo_rollout.py)
- **Testes unitários:** [`tests/v2/test_grpo_v2.py`](../../tests/v2/test_grpo_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Papel na Rodada Offline

Na Fase A, **apenas o `Khaos-v2`** ocupa a GPU. Para cada prompt:
1. Gera **`G` respostas distintas** (padrão `G = 6`, `temperature = 0.8`, `top_k = 40`) usando `StaticKVCache + CountTable.lookup_last` e parando no `<|end|>`.
2. Calcula os **`old_logprobs` exatos por token** da resposta (`log p(y_t | prompt, y_{<t})`) em 1 forward completo — indispensáveis para o *importance sampling* e *clipping* da Fase C.
3. Grava incrementalmente em `rollouts.jsonl` (com retomada automática via `prompt_id`), liberando 100% da VRAM ao encerrar.

```bash
.venv/bin/python -u scripts/v2/grpo_rollout.py \
  --checkpoint outputs/sft/pilot_60m_v2_synth/best.pt \
  --from-synth data/sft/v2/synth_verified.jsonl \
  --max-prompts 500 --group-size 6 \
  --output outputs/grpo/pilot_60m/rollouts_r1.jsonl
```
