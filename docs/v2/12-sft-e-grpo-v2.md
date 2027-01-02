# Capítulo 12 — Pós-Treino da `Khaos-v2` (SFT Multi-Turno + `<|think|>` + GRPO Offline)

Este capítulo documenta a transformação dos modelos base da **`Khaos-v2`** (`pilot_60m`, `khaos_v2_150m` e futuros) em assistentes técnicos em PT-BR e Python, mantendo mensuração rigorosa a cada estágio nos **4 Degraus da Suíte Universal**.

---

## 1. Estratégia em 3 Estágios Mensuráveis (no `pilot_60m` antes de escalar ao `150M`)

Em vez de misturar todas as variáveis de uma vez, medimos o ganho isolado de cada etapa sobre o mesmo checkpoint base (`outputs/pretrain/pilot_60m/best.pt`):

1. **Estágio 12.1 — SFT PT-BR (`gigaverbo-v2-sft`, `60k` conversas × `2` épocas):**
   - Valida todo o pipeline (`chat_format` multi-turno + máscara `-100` + `COUNT=ON` + `AdamW bf16`) em ~`15–20` min na RTX 5060 Ti e mede o impacto isolado de ensinar formato de chat/instrução sobre `CALAME`, `SciELO`, `MBPP` e `Format PT`.
2. **Estágio 12.2 — SFT Verificado (`Python` + `RAG` + `JSON` + `<|think|>` curto híbrido):**
   - Combina PT-BR curado com conversas multi-turno destiladas localmente (`Qwen4-35B-A3B`) e filtradas por verificadores determinísticos (sandbox `assert`, `json.loads`/schema e checagem de restrições), ativando `<|think|>...<|/think|>` apenas onde raciocínio curto ajuda.
3. **Estágio 12.3 — GRPO Offline em Rodadas (`Khaos-v2` rollouts → `Muse-Glimmer-1.5-30B` + Sandbox → atualização KL):**
   - Executa ciclos discretos (sem nunca dividir os 16 GB de VRAM entre política e juiz) usando vantagem relativa dentro de grupos de `G = 4..8` respostas + *clipping* e penalidade KL contra o checkpoint SFT.

---

## 2. Evolução das Técnicas de SFT e GRPO no `Khaos-v2`

A construção do pós-treino seguiu um ciclo empírico de **hipótese → implementação → auditoria manual → benchmark nos 4 degraus → refinamento**:

| Fase | Técnica aplicada | Problema descoberto na medição | Correção introduzida |
| :---: | :--- | :--- | :--- |
| **12.1 (`GV-only`)** | SFT só com `60k` conversas do `gigaverbo-v2-sft` | Ganho em estilo PT-BR, mas **zero** em extração JSON (`0%`), restrições (`0%`) e queda de sintaxe Python em chat (`MBPP syntax 0%`) | Adicionar trilhas sintéticas verificadas (`python_spec`, `python_multiturn`, `json_extract`, `rag_pos/neg`, `constraints`) |
| **12.2a (Lote A)** | Sintético v1 (`1` template fixo por tarefa + JSON com `null` raro) | Overfitting ao fraseamento único (`JSON 0%` nos prompts do benchmark) e truncamento de JSON em Python longo | Migrar Python para delimitadores `<TAG>` + `reasoning_budget_tokens=512` + **52 fraseamentos distintos por trilha** + `60/40` JSON completo vs. `null` + filtro anti-CJK e anti-vazamento de `<\|think\|>` |
| **12.2b (SFT v2.1)** | Mistura `6k GV` + `2× synth_v2` (`2.484` Qwen4) + `2× synth_muse` (`54` Muse) com split estratificado sem *leakage* | **Salto imediato no `pilot_60m`:** `JSON válido 80–100%`, `JSON exato 50–60%`, `Format PT 43–50%`, `RAG 70–80%`, `MBPP syntax 86–90%` (`pass@1 2–4%`). Erros remanescentes: esquecer `<\|/think\|>`, alucinações pontuais em RAG e loops curtos | Introduzir **GRPO Offline Híbrido** (*on-policy*) atacando diretamente as falhas geradas pelo próprio `Khaos-v2` |
| **12.3 (GRPO Offline)** | 3 papéis separados: **`Qwen4`** gera prompts inéditos graduados (`fácil/médio/difícil`) → **`Khaos`** gera `G` respostas → **Sandbox CPU + `Muse 1.5` *listwise*** pontuam → `grpo_train` (`ratio + clip + KL k3`) | Sem dividir VRAM (`16 GB`) e sem viés de auto-favoritismo (*self-preference bias*); controle de estabilidade via `KL k3` contra o checkpoint SFT congelado | Calibração de dificuldade (*Goldilocks zone*: `20–80%` de acerto para garantir `std > 0` no grupo) e testes Python reais executáveis em sandbox |

---

## 3. Destilação via RL, RLVR e RSI (*Recursive Self-Improvement*)

Uma dúvida recorrente — e central no estado da arte de pós-treino — é **onde termina a destilação e onde começa a auto-melhoria recursiva (RSI)** quando usamos GRPO.

### 3.1. Por que separar 3 papéis (`Qwen4` → `Khaos` → `Sandbox + Muse`)?
- **No SFT (destilação supervisionada pura):** o `Khaos` apenas imita tokens prontos gerados pelo professor (`Qwen4`). Se o `Khaos` de `60M–150M` cometer um erro próprio durante a geração (ex.: esquecer de fechar `<|/think|>` ou começar um loop), ele nunca viu esse erro corrigido durante o SFT (*exposure bias*).
- **No GRPO (*on-policy*):** quem escreve as `G` respostas é o **próprio `Khaos`**. O `Qwen4` apenas cria o **enunciado/desafio inédito** (e, em Python, os testes `assert` validados), enquanto o **Sandbox + `Muse-Glimmer`** dão notas relativas dentro do grupo. Como o criador da tarefa (`Qwen4`) é diferente do avaliador (`Muse`), reduzimos drasticamente o **viés de auto-favoritismo** (*self-preference bias*).

### 3.2. O que estamos fazendo aqui: **Destilação via RL (RLAIF) + RLVR real**
Nosso pipeline combina **duas fontes de sinal** dentro do mesmo loop GRPO (`scripts/v2/grpo_score.py`):

1. **RLVR (*Reinforcement Learning with Verifiable Rewards* — sinal objetivo de casos reais):**
   - **Código Python com testes reais na hora da correção:** **sim, já executamos testes reais em sandbox!** Para toda tarefa Python que traz `meta.tests`, `score_python_deterministic` roda `python -I -c "<código_do_khaos>\n<asserts_reais>"` em processo isolado (`timeout=2s`):
     - `SyntaxError` → `0,0` (ou `0,5` se há `def `);
     - Sintaxe AST válida mas falha nos `assert` → `2,5` (+ `1,0` se encerrou com `<|end|>` = `3,5`);
     - **Passou em todos os `assert` reais em execução** → **`10,0`** (`2,5 + 6,5 + 1,0`, menos eventual penalidade de repetição).
   - **JSON verificável (`json.loads` + chaves exatas + *grounding* no texto-fonte):** `0..10` determinístico.
   - **Abstenção em RAG negativo (`"Não consta no texto fornecido."`):** `10,0` exato vs. `0,0` se alucinar.
   - **Restrições de formato (`constraints`):** verificadores determinísticos de contagem de itens/frases/palavras/prefixos/palavras proibidas.
2. **Destilação via RL / RLAIF (Juiz `Muse-Glimmer-1.5-30B` *listwise* `G-em-1`):**
   - Usado apenas onde não há verdade booleana simples (ex.: `rag_pos` em texto livre ou código aberto sem suite de `assert`), ranqueando as `G` respostas lado a lado com base na referência.

> **Por que combinamos os dois no `Khaos-v2`?**
> Em um modelo de `60M–150M`, usar **apenas** destilação subjetiva de um modelo 500× maior transfere estilo e conhecimento de mundo, mas não corrige com precisão cirúrgica erros executáveis (fechar `<|/think|>`, gerar JSON parseável, produzir Python que realmente passa em `assert`). Somar **RLVR real** garante sinal sem ruído onde existe verdade verificável e protege contra *reward hacking*.

### 3.3. Como o GRPO se encaixa no **RSI (*Recursive Self-Improvement*)**?
Quando um modelo antigo $M_t$ simplesmente gera respostas ou notas subjetivas para treinar $M_{t+1}$ **sem nenhuma âncora externa de verdade**, isso **não é RSI** — é destilação fechada, que converge para o teto de $M_t$ (ou degrada por *model collapse* após vários ciclos).

Para um modelo $M_t$ **superar a si mesmo** ($M_{t+1} > M_t$) usando GRPO, precisa entrar **informação nova** no sistema. Na literatura moderna, isso acontece por **3 mecanismos reais**:

1. **Assimetria Geração vs. Verificação (*Verification is easier than Generation* — AlphaZero / DeepSeek-R1):**
   - Resolver um problema difícil de primeira (`pass@1`) pode ter só `10%` de sucesso em $M_t$.
   - Gastando **mais computação em inferência** (`G = 8..16` rollouts com `<|think|>`), o `pass@16` sobe para `60%`. Um **verificador externo objetivo** (interpretador Python, compilador, provador formal Lean) identifica com `100%` de certeza qual tentativa acertou.
   - O GRPO destila essa busca extra para dentro dos pesos: $M_{t+1}$ passa a ter `pass@1 = 40%` — **objetivamente acima do teto anterior de $M_t$** — e seu novo `pass@16` destrava problemas mais difíceis em $M_{t+2}$.
2. **Auto-jogo *Proposer–Solver* (*Self-Play* — ex.: *Absolute Zero Reasoner / AZR*):**
   - O próprio modelo atua tanto como **Proposer** (inventa desafios executáveis cuja recompensa é máxima na *Goldilocks zone* — onde o **Solver** acerta ~`50%` das `G` tentativas, nem `0%` nem `100%`) quanto como **Solver** (treinado por GRPO no verificador externo).
   - Conforme o Solver domina uma faixa de dificuldade (`100%` de acerto → recompensa `0` ao Proposer), o Proposer é forçado a criar desafios progressivamente mais difíceis.
3. **Lacuna Gerador–Crítico (*Generator–Verifier Gap*):**
   - Mesmo sem sandbox, criticar e ranquear `G` respostas lado a lado é mais fácil do que gerar a melhor resposta do zero. Contudo, sem verificador externo, esse ganho satura rápido (1–3 rodadas) e exige penalidade de **`KL`** rígida para evitar *reward hacking*.

> **Posição honesta do `Khaos-v2`:** como o `Khaos` (`60M–150M`) é pequeno frente aos professores locais (`Qwen4 35B` e `Muse 30B`), nosso ciclo atual é **majoritariamente Destilação via RL (RLAIF) + RLVR real em sandbox** — não RSI autônomo puro. Ainda assim, a infraestrutura matemática (`rollout → sandbox verificável + vantagem relativa por grupo → ratio + clip + KL k3`) é **exatamente a mesma engrenagem** usada em sistemas RLVR/RSI de fronteira.

---

## 4. Subcapítulos (Mapa `1 arquivo produtivo ↔ 1 .md`)

| Subcap. | Documento | Arquivo produtivo | Papel |
| :---: | :--- | :--- | :--- |
| **12a** | [`12a-chat-format-v2.md`](12a-chat-format-v2.md) | `src/khaos_core/sft/chat_format.py` | Template multi-turno + `<\|think\|>` híbrido, máscara `-100` e parser `think/answer` |
| **12b** | [`12b-sft-dataset-v2.md`](12b-sft-dataset-v2.md) | `src/khaos_core/sft/dataset.py` | Loader `.parquet` + `.jsonl`, filtro de qualidade, descontaminação `13-gram` e *length bucketing* |
| **12c** | [`12c-sft-trainer-v2.md`](12c-sft-trainer-v2.md) | `src/khaos_v2/train/sft_trainer.py` | Loop SFT `AdamW bf16` + `COUNT=ON` (`table_dropout=0.15`) e eval `on/off` |
| **12d** | [`12d-script-sft-v2.md`](12d-script-sft-v2.md) | `scripts/v2/sft.py` | CLI reprodutível de SFT (smoke test, multi-arquivo com `--repeat-per-file` sem *leakage* e resultados) |
| **12e** | [`12e-sintetico-verificado.md`](12e-sintetico-verificado.md) | `scripts/v2/generate_sft_synth.py` | Gerador sintético verificado v2.1 (`52` templates/trilha, sandbox Python, anti-CJK e descontaminação) |
| **12f** | [`12f-grpo-rollout.md`](12f-grpo-rollout.md) | `scripts/v2/grpo_rollout.py` | Fase A: amostragem estratificada de `G` respostas + `old_logprobs` exatos (`StaticKVCache + COUNT`) |
| **12g** | [`12g-grpo-score.md`](12g-grpo-score.md) | `scripts/v2/grpo_score.py` | Fase B: Sandbox RLVR determinístico (Python `assert`, JSON, RAG neg, constraints) + Juiz `Muse` *listwise* |
| **12h** | [`12h-grpo-trainer-v2.md`](12h-grpo-trainer-v2.md) | `src/khaos_v2/train/grpo_trainer.py` | Fase C (núcleo): `ratio + PPO clip + KL k3` (Schulman) contra política SFT congelada + *early-stop* |
| **12i** | [`12i-script-grpo-train.md`](12i-script-grpo-train.md) | `scripts/v2/grpo_train.py` | Fase C (CLI): execução isolada de 1 rodada GRPO sobre `scored.jsonl` |
| **12j** | [`12j-script-grpo-cycle.md`](12j-script-grpo-cycle.md) | `scripts/v2/run_grpo_cycle.py` | Orquestrador automático multi-rodada (sobe e encerra `Muse-Glimmer` entre Fase A e Fase C) |
| **12k** | [`12k-gerador-prompts-grpo.md`](12k-gerador-prompts-grpo.md) | `scripts/v2/generate_grpo_prompts.py` | Gerador de prompts inéditos (`Qwen4`) por área e dificuldade (`fácil/médio/difícil`) com validação RLVR |
