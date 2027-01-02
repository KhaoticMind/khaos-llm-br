# Subcapítulo 12g — GRPO Fase B: Sandbox + Juiz `G-em-1` (`grpo_score.py`)

- **Arquivo produtivo:** [`scripts/v2/grpo_score.py`](../../scripts/v2/grpo_score.py)
- **Testes unitários:** [`tests/v2/test_grpo_v2.py`](../../tests/v2/test_grpo_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Pontuação Híbrida (`0` a `10`) + Vantagem Relativa

- **Verificadores determinísticos em CPU:**
  - `json`: valida `json.loads`, igualdade exata de chaves e fidelidade dos valores ao texto fonte;
  - `python` (quando há `tests` em `meta`): valida sintaxe + executa `asserts` em subprocesso `-I` isolado (`timeout=2s`);
  - `rag` negativo: premia `10,0` para `"Não consta no texto fornecido."` e `0,0` para alucinação;
  - **Penalidade universal anti-repetição (`repetition_penalty`):** desconta até `4,0` pontos de respostas que entram em loop de 4-gramas ou truncam sem emitir `<|end|>`.
- **Juiz comparativo `G-em-1` (`Muse-Glimmer-1.5-30B`):** para respostas abertas (`rag` positivo, `general`, `python` sem testes), envia todas as `G` respostas juntas em **1 única chamada** (`{"notas": [n1, ..., nG]}`), reduzindo `6×` o número de requisições e mantendo escala consistente dentro do grupo.
- **Normalização por grupo:** calcula $A_i = (r_i - \bar{r}) / (\sigma_r + 10^{-6})$ e descarta grupos sem contraste ($\sigma_r < 10^{-4}$).

```bash
# Subir Muse-Glimmer enxuto (8k ctx, reasoning low, sem visão):
MAX_CONTEXT=8192 REASONING_EFFORT=low ~/start-muse-glimmer.sh --128k --no-vision

# Pontuar rollouts da Rodada 1:
.venv/bin/python -u scripts/v2/grpo_score.py \
  --rollouts outputs/grpo/pilot_60m/rollouts_r1.jsonl \
  --output outputs/grpo/pilot_60m/scored_r1.jsonl \
  --judge-url http://127.0.0.1:8080/v1 --judge-model muse-glimmer-1.5
```
