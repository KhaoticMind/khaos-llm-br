# Subcapítulo 12k — Gerador de Prompts Inéditos para GRPO (`generate_grpo_prompts.py`)

- **Arquivo produtivo:** [`scripts/v2/generate_grpo_prompts.py`](../../scripts/v2/generate_grpo_prompts.py)
- **Consumido por:** [`run_grpo_cycle.py`](12j-script-grpo-cycle.md) (`--prompts`) e [`grpo_rollout.py`](12f-grpo-rollout.md)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Papel na Arquitetura de 3 Papéis (`Qwen4` → `Khaos-v2` → `Sandbox + Muse`)

Para evitar *overfitting* aos prompts já vistos durante o SFT (`synth_v2.jsonl`) e calibrar o GRPO na **zona de dificuldade ideal (*Goldilocks zone*)**, este script usa o **`Qwen4-35B-A3B`** exclusivamente como **gerador de tarefas inéditas e seus verificadores**, com objetivo pedagógico explícito no *system prompt*:

- **50 prompts inéditos** distribuídos em **50 áreas distintas** e **3 níveis de dificuldade** (`facil`, `medio`, `dificil`):
  1. **`python_rlvr` (`14` prompts: `5` fácil, `5` médio, `4` difícil):** funções puras em Python acompanhadas de solução de referência + **4 a 6 `assert` reais executados e validados no sandbox isolado (`python -I`, `timeout=2s`)** na hora da criação. Esses `assert` são executados de verdade sobre o código gerado pelo `Khaos-v2` na Fase B do GRPO.
  2. **`json_extract` (`10` prompts: `3` fácil, `4` médio, `3` difícil):** extração estrita com `0` campos `null` no `facil`, exatamente `1` campo `null` no `medio` e `1–2` campos `null` + números distratores no `dificil` — validados quanto a chaves e *grounding* literal.
  3. **`rag_pos` (`8` prompts: `3` fácil, `3` médio, `2` difícil):** parágrafos inéditos por área avaliados *listwise* pelo `Muse-Glimmer-1.5-30B`.
  4. **`rag_neg` (`8` prompts: `3` fácil, `3` médio, `2` difícil):** remoção exata da frase-evidência (*Sentence-Drop*), garantindo matematicamente que a resposta correta é `"Não consta no texto fornecido."`.
  5. **`constraints` (`10` prompts: `3` fácil, `4` médio, `3` difícil):** todas as 10 famílias determinísticas de formato (`one_word`, `one_number`, `bullet_list`, `numbered_list`, `exact_sentences`, `max_words`, `uppercase`, `lowercase`, `sql_oneliner`, `bash_oneliner`) validadas antes de salvar.
- **Higiene e descontaminação:** bloqueia CJK, deduplica contra `synth_v2.jsonl` / `synth_muse_pilot10.jsonl` e aplica `BenchmarkDecontaminator` (`13-gram`) contra toda a suíte de avaliação pública.

---

## 2. Uso Reprodutível

```bash
# Sobe e encerra ~/start-qwen4.sh automaticamente e gera 50 prompts inéditos verificados
.venv/bin/python -u scripts/v2/generate_grpo_prompts.py \
  --auto-start-qwen --resume --workers 4 \
  --output data/sft/v2/grpo_prompts_50.jsonl
```

---

## 3. Resultado Empírico — Lote Inédito (`47/50`) + Ciclo GRPO de 2 Rodadas (`pilot_60m`)

### 3.1. Geração e Verificação pelo `Qwen4-35B-A3B`
- **Aprovados:** **`47 / 50`** (`10` `constraints`, `10` `json_extract`, `11` `python_rlvr` com `assert` reais executados no sandbox `-I`, `8` `rag_pos`, `8` `rag_neg_sentence_drop`; `17` fácil, `19` médio, `11` difícil; **`0` CJK**; descontaminados contra `1.642.632` 13-gramas e `2.530` prompts de SFT).
- Os `3` slots de `python_rlvr` difícil reprovados (`sandbox:AssertionError`) foram barrados automaticamente pelo sandbox antes de entrar no treino.

### 3.2. Boletim de Evolução `Rodada 1 → Rodada 2` (`47 × G=6 = 282 resp./rodada`, `12m 23s`)

| Métrica / Trilha (`kept=41/47` em ambas) | Rodada 1 (`SFT v2.1`) | Rodada 2 (`round_1/best.pt`) | Delta |
| :--- | :---: | :---: | :---: |
| **Recompensa média global (`0..10`)** | `3,622` | **`3,971`** | **`+0,349` (`+9,6%`)** |
| **Fechamento limpo de `<\|/think\|>`** | `73,2%` (`71/97`) | **`88,1%` (`59/67`)** | **`+14,9 pp`** |
| `json_extract` (média / `>=8`) | `6,53` / `51,7%` | **`7,04` / `57,4%`** | **`+0,51`** |
| `rag_neg_sentence_drop` (média / `>=8`) | `5,00` / `50,0%` | **`5,83` / `58,3%`** | **`+0,83`** |
| `constraints` (média / fácil `>=8`) | `2,34` / `16,7%` | **`2,61` / `50,0%`** | **`+0,27`** |
| `rag_pos` — Juiz `Muse 1.5` (`8` chamadas, `0` erros) | `1,77` | **`2,19`** | **`+0,42`** |
| `python_rlvr` — Sandbox real (`assert`) | `1,25` (`0%` pass) | **`1,74`** (`0%` pass) | **`+0,49`** (sintaxe/fim limpo) |

### 3.3. Avaliação Completa nos 4 Degraus (`--preset full --chat`, GPU, `COUNT=ON`)

Comparação direta **Antes (`SFT v2.1`) vs. Depois (`GRPO 47 inéditos`, apenas `25` steps totais)**:

| Modelo (`COUNT=ON`) | CALAME EM% | CALAME PPL↓ | Python BPB↓ | ARC-PT PMI% | ENEM PMI% | MBPP Syntax% | Format PT% | JSON Válido% | JSON Exato% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot60m_sft_v2_1_on_chat` | 43,11 | **17,88** | 1,0879 | 25,81 | 18,33 | 86,0 | 43,33 | 80,0 | 50,0 |
| **`pilot60m_grpo47_r2_on_chat`** | **43,16** | 18,00 | **1,0867** | **25,98** | **19,33** | **88,0** | **46,67** | **100,0** | **60,0** |

> **Conclusão científica:** Com apenas `2` rodadas (`25` steps) de GRPO sobre `47` prompts inéditos e `COUNT=ON`, o modelo `60M` **zerou o déficit de `COUNT=ON` em JSON** (`80% → 100%` válido, `50% → 60%` exato), subiu `Format PT` (`43,33% → 46,67%`) e `MBPP syntax` (`86% → 88%` em `ON`, `90% → 92%` em `OFF` mantendo `4,0%` `pass@1`) **sem nenhum esquecimento catastrófico** nos Degraus 1 e 2.

