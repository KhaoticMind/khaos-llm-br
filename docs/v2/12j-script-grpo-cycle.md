# Subcapítulo 12j — Orquestrador do Ciclo GRPO Offline (`run_grpo_cycle.py`)

- **Arquivo produtivo:** [`scripts/v2/run_grpo_cycle.py`](../../scripts/v2/run_grpo_cycle.py)
- **Fases orquestradas:** [`grpo_rollout.py`](12f-grpo-rollout.md) → `~/start-muse-glimmer.sh` + [`grpo_score.py`](12g-grpo-score.md) → [`grpo_train.py`](12i-script-grpo-train.md)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Gerenciamento Automático de GPU (`16 GB` VRAM)

Automatiza `N` rodadas completas de **GRPO Offline Híbrido** sem nunca dividir a VRAM entre o `Khaos-v2` e o juiz `Muse-Glimmer-1.5-30B`:

1. Executa **Fase A** (`grpo_rollout.py`) em subprocesso separado → ao terminar, 100% da VRAM é liberada.
2. Sobe `~/start-muse-glimmer.sh --400k-gpu-kv --no-vision` (`ctx=8192`, `REASONING_EFFORT=low`, `N_CPU_FFN=2`) em *process group* isolado, aguarda `/v1/models` responder HTTP `200`, executa **Fase B** (`grpo_score.py` combinando Sandbox determinístico + Juiz `G-em-1`) e encerra o *process group* no bloco `finally`.
3. Executa **Fase C** (`grpo_train.py`) atualizando a política com `ratio + clip + KL k3` sempre ancorada no checkpoint SFT inicial (`--ref-checkpoint`), gravando `round_{r}/best.pt` para alimentar a rodada seguinte.

```bash
# Piloto rápido de 2 rodadas (12 prompts × G=4 = 48 respostas/rodada)
.venv/bin/python -u scripts/v2/run_grpo_cycle.py \
  --sft-checkpoint outputs/sft/pilot_60m_v2_synthB/best.pt \
  --from-synth data/sft/v2/synth_v2.jsonl \
  --rounds 2 --max-prompts 12 --group-size 4 \
  --output-dir outputs/grpo/pilot_60m_smoke
```

---

## 2. Resultado Empírico — Smoke Test Automatizado (2 Rodadas no `pilot_60m_v2_synthB`)

Execução real ponta a ponta na RTX 5060 Ti (`16 GB` VRAM) em **`172,5s` (`2m 53s`)**, com `~/start-muse-glimmer.sh` subindo e descendo automaticamente entre a Fase A e a Fase C (`0` OOM, `0` erros do juiz):

| Rodada | Fase A (Rollout `12×4`) | Fase B (Sandbox + `Muse 1.5`) | Grupos mantidos (`std > 0`) | Chamadas ao Juiz (`erros`) | Fase C (`grpo_train`) | `KL k3` | `clip_frac` | Early-stop? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `57,7s` | `16,5s` | `8 / 12` (`28` amostras) | `2` (`0`) | `5,1s` (`2` steps) | `0,0034–0,0040` | `2,2–3,0%` | Não |
| **2** | `53,1s` | `24,4s` | `10 / 12` (`38` amostras) | `4` (`0`) | `5,4s` (`3` steps) | `0,0028–0,0038` | `2,0–3,4%` | Não |

### Achados da Inspeção Qualitativa (`scored.jsonl`)
- **Fechamento de `<|/think|>` e JSON (`json_extract`):** candidatos que esqueceram `<|/think|>` receberam `reward=0,0` (`adv=-1,0`), enquanto candidatos que fecharam `<|/think|>` e emitiram o JSON válido com chaves exatas receberam `9,0–9,25` (`adv=+1,0` a `+1,73`).
- **Abstenção em RAG negativo (`rag_neg_sentence_drop`):** alucinações receberam `0,0`, enquanto `"Não consta no texto fornecido."` recebeu `10,0` determinístico.
- **Juiz *listwise* `Muse-Glimmer-1.5-30B` (`rag_pos` e `python_multiturn`):** ranqueou nuances factuais sem erro de JSON (`4,0 > 3,0 = 3,0 > 2,0` em `rag_pos_01729`, punindo invenção de cargo/fato e premiando resposta fiel).
- **Filtro determinístico antes do juiz (`python`):** candidatos com `SyntaxError` recebem `0,0–0,5` localmente em CPU sem gastar chamadas ao `Muse-Glimmer`.
- **Margem de estabilidade:** `KL k3 ≈ 0,003–0,004` (bem abaixo do teto `0,25`) e `clip_frac ≈ 2–3%` (bem abaixo de `25%`), confirmando que `lr=5e-6`, `kl_beta=0,04` e `epochs=1` estão bem calibrados para escalar.

