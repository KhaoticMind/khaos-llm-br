# Experimento Autoral `routed_loop` — Adaptadores Roteáveis, Sinal Contínuo `(t/k, 1/k, k/4)` e Preditor de Ganho Marginal

> **Resumo em 1 frase:** Investigamos se um *Looped Transformer* (`2 + 6×k + 2`) equipado com **adaptadores SwiGLU roteados** condicionados em `(t/k, 1/k, k/4)` consegue oferecer **elasticidade de profundidade** (`k = 1..8`) e se um **mini-MLP desacoplado (`~50k` params)** consegue prever o **valor marginal de computação adicional** por token sob controle contínuo de orçamento `λ`.

---

## 1. Arquitetura da Fase 1

```text
Entrada ──► [Prelude: 2 camadas]
                 │
                 ▼
      ┌─── Volta t = 1 .. k ───────────────────────────────────────────────┐
      │   step_feat = [t/k, 1/k, k/4] ──► step_proj ──► h = norm(x)+step   │
      │   • Variante B: x = x + Adapter(h)                                 │
      │   • Variante C/D: p = Softmax(Router(h))                           │
      │                   x = x + Σ_{j=1..4} p_j · Adapter_j(h)            │
      │                         │                                          │
      │                         ▼                                          │
      │            [Miolo: 6 camadas Llama compartilhadas]                 │
      │            (opcional --share-kv: K,V calculados só na volta 0!)    │
      └─────────────────────────┼──────────────────────────────────────────┘
                                ▼
                    [Coda: 2 camadas] ──► Saída
```

### Interpretação matemática do sinal contínuo `s_t = [t/k, 1/k, k/4]`
- **`t/k`:** progresso relativo da computação (`0 → 1`);
- **`1/k`:** tamanho relativo de cada passo (analogia conceitual à discretização de sistemas dinâmicos / EDOs);
- **`k/4`:** orçamento computacional global. *(Nota: `(1/k)·(k/4) = 1/4` é matematicamente redundante, mas redes pequenas podem explorar ambas as representações de forma distinta — confirmado na Seção 3.2!)*

---

## 2. Escada Experimental da Fase 1 (**A → B → C → D → E**)

Todos os modelos principais usaram **`Muon + FP8`**, `6.700` steps (`439,1M` tokens de `GigaVerbo v2 edu_high`), mesma família de hiperparâmetros e **régua principal `Llama convencional Muon + FP8` (`3,2115` em treino FP8 / `3,20709` reavaliado em BF16)** *(não o baseline `AdamW` `3,2576`!)*.

> **Nota sobre orçamento computacional:** todos os modelos viram o mesmo número de **tokens (`439,1M`)**, mas consumiram **FLOPs diferentes** (`k=1` = 10 camadas lógicas; `k=2` = 16; `D` com média `k=2,5` = 19 camadas lógicas). Comparações futuras na Fase 2 devem incluir controle **iso-FLOPs** além de **iso-tokens**.

| Variante | Descrição | Parâmetros | Treino (`FP8`) | **Reavaliado BF16 (Orig.)** | **Reavaliado BF16 (Nova)** | Notas de engenharia |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Base** | `muon_fp8` (Llama convencional, `10`L) | `22,03M` | `3,2115` | **`3,20709`** | **`3,30634`** | `183,4k tok/s` \| `3,38 GiB` \| **100% GGUF** |
| **A** | `looped_k2_muon_fp8` (`RMSNorm`/volta, `16`L) | `22,03M` | `3,1846` | **`3,18133`** | **`3,27935`** | `132,7k tok/s` \| `4,32 GiB` \| **100% desenrolável p/ GGUF** |
| **B** | `1` adaptador SwiGLU (`256`) + `s_t`, `k=2` | `22,35M` | `3,1840` | **`3,18029`** | **`3,27712`** | `110,0k tok/s` \| `5,74 GiB` \| `B−A`: `−0,00223` (IC 95% `[−0,0051; +0,0007]`, empate técnico) |
| **C** | `4` adaptadores (`128`) + Router `Softmax`, `k=2` | `22,65M` | `3,1877` | **`3,18338`** | **`3,28199`** | `110,3k tok/s` \| `5,91 GiB` \| mistura densa (executa todos os 4) |
| **D** | `C` + `k ∈ {1,2,3,4}` sorteado + `x0` (`share_kv=False`) | `22,65M` | `3,2005` (`k=2`) | ver tabela abaixo | ver tabela abaixo | `96,6k tok/s` \| `7,97 GiB` \| elasticidade `10–40` camadas! |
| **E** | Mini-MLP preditor de ganho marginal `ΔL_k` (`~50k`) | `+0,05M` | — | ver Seção 3.4 | ver Seção 3.4 | 1 cabeça + slider contínuo `λ` sobre `D` congelado |

### Elasticidade de Profundidade da Variante D (Paridade Estrita em BF16)

Reavaliação limpa em `BF16` puro (`audit.py`) sobre **duas amostras sem sobreposição** (`320` janelas × `1.024` tokens = `327.680` posições cada):

| Profundidade (`k`) | Camadas lógicas | **D — Amostra Original** | **D — Amostra Nova** | Leitura rigorosa |
| :---: | :---: | :---: | :---: | :--- |
| `k = 1` | `10` | `3,22741` | `3,32728` | `+0,020` acima do `Llama Muon` (`3,20709`), mas em modelo elástico |
| `k = 2` | `16` | `3,19642` | `3,29572` | `+0,015` acima do especialista `A` (`3,18133`) — custo de ser multi-`k` |
| **`k = 3`** | **`22`** | **`3,19567`** | **`3,29438`** | Melhor ponto (`D3 − D2 = −0,00134`, IC 95% `[−0,00171; −0,00097]`) |
| `k = 4` | `28` | `3,20083` | `3,29906` | Leve piora (`D4 − D2 = +0,00334`, IC 95% `[+0,00270; +0,00399]`) |
| `k = 6` *(zero-shot)* | `40` | `3,22709` | `3,32432` | **Tolerância/robustez demonstrada** (empata com `k=1`, mas usando `4×` mais voltas — **ainda não** aproveita para raciocinar melhor!) |
| `k = 8` *(zero-shot)* | `52` | `3,30041` | `3,39682` | Estável (vs. `B = 4,31` e `C = 4,50`), mas degrada `+0,10` vs. `k=3` |

---

## 3. Achados da Auditoria Independente (`experiments/routed_loop/audit.py`)

Uma auditoria técnica independente (executada sem retreinar os checkpoints do passo `6.700`, originalmente em `.cache/routed_review/` e agora promovida para [`audit.py`](audit.py)) revelou **4 resultados muito mais profundos** do que nossa leitura inicial:

### 3.1 Especialização real do Router (escondida pelas médias globais!)
Inicialmente concluímos que o Router era "quase uniforme" porque as médias globais ficavam em `~23–28%`. A auditoria mostrou que **médias uniformes escondem especialização por token**:
- Na 1ª volta de `k = 1` da Variante D: **maior probabilidade média por token = `58,83%`** e **entropia média = `0,9917 nat`** (vs. `ln(4) = 1,3863 nat` de uma distribuição uniforme!).
- **Ablação funcional (forçando o Router para `25%` uniforme em D congelado, amostra nova):**

| Profundidade | Router aprendido | Router forçado uniforme (`25%`) | Piora (`Uniforme − Aprendido`) |
| :---: | :---: | :---: | :---: |
| `k = 2` | `3,29572` | `3,32312` | **`+0,02740 nat`** |
| `k = 6` | `3,32432` | `3,36159` | **`+0,03727 nat`** |
| `k = 8` | `3,39682` | `3,44954` | **`+0,05272 nat`** |

> O roteamento aprendido tem impacto funcional real e sua importância **cresce nas profundidades extrapoladas**! *(Ressalva: ainda precisamos comparar D contra 1 adaptador único de capacidade equivalente em treino real para provar causalmente a vantagem dos 4 adaptadores.)*

### 3.2 Dependência surpreendente do sinal global `k/4` na extrapolação
Substituindo individualmente cada coordenada de `s_t = [t/k, 1/k, k/4]` por `0,5` nos pesos congelados de D (amostra nova):

| Intervenção pós-treino em D | Loss `k = 4` | Loss `k = 8` | Δ em `k = 8` |
| :--- | :---: | :---: | :---: |
| **Sinal original `[t/k, 1/k, k/4]`** | **`3,29906`** | **`3,39682`** | `0,00000` |
| Fixar `t/k = 0,5` | `3,30239` | `3,38615` | `-0,01067` |
| Fixar `1/k = 0,5` | `3,29991` | `3,38412` | `-0,01270` *(ligeira melhora!)* |
| **Fixar `k/4 = 0,5`** | `3,31583` | **`3,83859`** | **`+0,44177 nat`!!** |
| Fixar `1/k` e `k/4` | `3,32059` | `3,87313` | `+0,47631 nat` |
| Fixar os três | `3,33503` | `3,96172` | `+0,56490 nat` |

- Zerar apenas o coeficiente `x0_scale` alterou `k = 2, 6, 8` para `3,29720`, `3,32803` e `3,40227` (`+0,005 nat` em `k=8`) — efeito real, mas muito menor que `k/4`.
- *(Ressalva causal: intervenções pós-treino criam combinações fora da distribuição vista no treino; as ablações `F2..F5` da Fase 2 vão isolar o efeito causal retreinando do zero.)*

### 3.3 Variante E — Do Classificador ao Regressor de Ganho Marginal (`train_depth_predictor.py`)
Treinamos uma única cabeça mini-MLP desacoplada (`50.051` params, `RMSNorm → Linear(384→128) → SiLU → Linear(128→3)`) sobre D congelado para prever `ΔL̂_k(h) ≈ L(k) − L(1)` (`k = 2, 3, 4`, via *Huber loss* com alvo truncado em `[-3, 3]`). Na inferência, para **qualquer** orçamento contínuo `λ` (sem retreinar!), escolhe-se:
```text
k̂(h; λ) = argmin_k [ ΔL̂_k(h) + λ · (k − 1) ]
```
- **Por que regressão de ganho marginal vence classificação (`CE`/`KL`):**
  1. Classificadores `CE`/`KL` puros colapsaram em `k=1` (`99–100%`) por desbalanceamento de classe (`k=1` é maioria em `46–69%` do oráculo).
  2. Mesmo balanceados, classificadores aprendem `P(k* = k | h)` e ignoram a **assimetria de magnitude** (ex.: se `80%` das vezes uma volta extra piora `0,01`, mas em `20%` melhora `0,50`, o ganho esperado é `+0,092` e compensa pagar `λ = 0,05` — só a regressão de utilidade captura isso!).
- **Plug B (pós-volta 1) > Plug A (camada 2):** correlação com `ΔL_2` real de `+0,0521` vs. `+0,0313`.

### 3.4 O Achado Crítico da Auditoria: *Gap* entre Avaliação Offline e Execução Mista Real!
Na avaliação original de [`train_depth_predictor.py`](train_depth_predictor.py), rodávamos **4 passadas uniformes independentes** (`k=1, 2, 3, 4` para a sequência inteira) e selecionávamos `L_i(k̂_i)` offline.

Porém, numa **execução adaptativa real por token**, posições vizinhas na mesma sequência passam por profundidades diferentes (`k=1` ao lado de `k=2, 3, 4`), interagindo via atenção causal e Coda — **e a 1ª volta de `k=1` (`[1, 1, 0.25]`) é diferente da 1ª volta de `k=2` (`[0.5, 0.5, 0.5]`)!**

Simulando a execução mista causal real (`audit.py`, `λ = 0,03`, `k̄ ≈ 1,50`, IC 95% via `10.000` reamostragens bootstrap pareado na amostra nova):

| Política (`λ = 0,03`, `k̄ ≈ 1,50`) | Amostra Original | Amostra Nova | Diferença (IC 95% Nova) |
| :--- | :---: | :---: | :--- |
| `k = 1` fixo | `3,22741` | `3,32728` | — |
| `k = 2` fixo | `3,19642` | `3,29572` | — |
| Referência linear por sequência (`1–2`) | `3,21192` | `3,31119` | — |
| **E — Seleção offline (trajetórias uniformes)** | **`3,20716`** | **`3,30708`** | `−0,00410` vs. linear `[−0,00462; −0,00359]` ✅ |
| **E — Execução mista real (por token)** | **`3,22870`** | **`3,32821`** | **`+0,02113` vs. offline `[+0,02024; +0,02204]`** ❌ |
| Mista com escolhas permutadas (mesmo histograma) | `3,23020` | `3,32897` | `E mista − perm = −0,00075` (`λ=0,02`: `−0,00328`) |

**Decomposição do erro (diagnóstico binário `k ∈ {1, 2}`, amostra nova):**
- Seleção offline: `3,30743`
- Misturar estados de trajetórias uniformes **apenas antes da Coda**: `3,31535` (`+0,0079 nat`)
- Misturar **também durante a recorrência** (1ª volta comum de `k=1`): `3,32710` (`+0,0197 nat`)
- Rodar 1ª volta de `k=1` e continuar **todos** os tokens até `k=2`: `3,30255` (vs. `k=2` nativo `3,29572`, `+0,0068 nat` só pela troca do sinal inicial!)

> **Por que isso é ouro científico:** isolamos exatamente as **duas causas** do colapso em execução mista: (1) a 1ª volta de `D` não era universal (dependia do `k` futuro), e (2) `D` foi treinado com `k` uniforme na sequência e `share_kv=False`, nunca vendo mistura de profundidades na atenção nem na Coda! **Resolver esse *gap* é o objetivo central da Fase 2A.**

### 3.5 Revisão da Estatística de *Overthinking* (`k = 4` vs. `k = 2`)
- **Erro corrigido:** reportar `P(L_4 > min(L_1..L_4)) = 64,73%` como "taxa de *latent overthinking*" é estatisticamente enganoso (4 previsões idênticas com ruído aleatório já dariam `75%`!).
- **Métricas rigorosas medidas pelo `audit.py`:**
  - **Assimetria `k = 4` vs. `k = 2`:** piorou `> 0,1 nat` em **`21,16%`** (orig.) / **`21,19%`** (nova) vs. melhorou `> 0,1 nat` em **`19,57%`** (orig.) / **`19,99%`** (nova) — assimetria real, porém modesta!
  - **Flips reais de top-1 (`k = 2 → k = 4`, medidos em [`audit_summary.json`](../routed_loop_E_depth_predictor/audit_summary.json)):**
    - Amostra original: `top-1` cai de `39,30%` (`k=2`) → `39,22%` (`k=4`) — **`1,11%`** viraram erro (`ok→err`) vs. **`1,03%`** viraram acerto (`err→ok`);
    - Amostra nova: `top-1` cai de `37,82%` → `37,75%` — **`1,12%`** `ok→err` vs. **`1,04%`** `err→ok`.
    *(Ou seja, o fenômeno existe, mas é um deslocamento líquido sutil de `~0,08 p.p.`, muito longe dos `64,73%` originais!)*
  - **Nota sobre o Oráculo (`3,080`):** o oráculo conhece o próximo token verdadeiro antecipadamente; parte dessa vantagem é intrinsecamente imprevisível dado o contexto causal.

---

## 4. Onde Erramos, Correções Aplicadas e Limitações Honestas

Para manter rigor científico público total, registramos explicitamente todos os erros identificados na Fase 1 e o status de cada correção:

| # | Problema identificado na revisão | Correção aplicada / Status |
| :-: | :--- | :--- |
| 1 | **Avaliação offline de E** mascarou degradação de `+0,021 nat` em execução mista real | ✅ Promovido simulador misto + IC 95% para [`audit.py`](audit.py); Fase 2A dedicada a resolver o *gap* |
| 2 | **Estatística `64,73%` de overthinking** inflada por `min` sobre 4 amostras ruidosas | ✅ Substituída em [`train_depth_predictor.py`](train_depth_predictor.py) e [`audit.py`](audit.py) por assimetria `k=4 vs k=2` + *flips* top-1 |
| 3 | **Média do Router (`~25%`)** interpretada erroneamente como falta de especialização | ✅ [`run.py`](run.py) agora registra **entropia e `max_prob` por token**; resultado corrigido na Seção 3.1 |
| 4 | **Comparação de `D` contra `AdamW` (`3,2576`)** favorecia artificialmente `D` | ✅ Régua principal corrigida para **`Llama Muon FP8` (`3,2115` FP8 / `3,20709` BF16)** |
| 5 | **Paridade de precisão pós-treino:** `C`/`D` avaliados com camadas `FP8` vs. `B` em `BF16` | ✅ [`run.py`](run.py) agora recarrega `best.pt` em modelo **`BF16` puro** antes de `evaluate_multi_k` |
| 6 | **Seed global fixada após `model = ...`** em `common.py` | ✅ Criado `seed_everything()` em [`common.py`](../common.py) e chamado **antes** de instanciar o modelo em [`run.py`](run.py) |
| 7 | **Comando de D no README** mostrava `--share-kv`, mas D treinou com `share_kv=False` | ✅ Corrigido na Seção 7 + adicionado comando de reprodução da Variante E e do `audit.py` |
| 8 | **Imprecisões teóricas no README:** "Bayes-ótimo" com Huber+clamp e "GRPO" para KL de custos | ✅ Corrigido em [`train_depth_predictor.py`](train_depth_predictor.py) e Seção 3.3 (*aproximação robusta* / *cost-distribution distillation*) |
| 9 | **Extrapolação `k=6,8` ≠ raciocínio melhor:** apenas tolerância/robustez demonstrada | ✅ Linguagem corrigida; tarefas reais de raciocínio adicionadas na Fase 2C |
| 10 | **Latência real, geração incremental e GGUF:** ainda não há aceleração real nem suporte `llama.cpp` | ⏳ Documentado como limitação aberta; compatibilidade GGUF direta segue na Variante A (`looped_k2`) |

---

## 5. Revisão Atualizada da Literatura (2025–2026)

| Trabalho | Relação direta com `routed_loop` |
| :--- | :--- |
| ***Huginn*** (*Scaling up Test-Time Compute with Latent Reasoning*, 2025) | Miolo recorrente, reinjeção da entrada (`x0`) e treino com profundidade aleatória |
| ***Mixture-of-Recursions (MoR)*** (`arXiv:2507.10524`, 2025) | Roteamento de profundidade por token (*Token-Choice* vs. *Expert-Choice*) e *First-Loop KV Sharing* |
| ***Think-at-Hard (TaH)*** (`arXiv:2511.08577`, ICML 2026) | Decider neural separado em 2 estágios treinado por oráculo e estudo de *latent overthinking* |
| ***LoopFormer*** | Condicionamento explícito em tempo normalizado (`t/k`) e tamanho do passo (`1/k`) com consistência de trajetórias |
| ***TaH2*** | Supervisão da decisão de continuar usando diretamente a melhoria observada na loss |
| ***Adaptive Depth in Looped Transformers*** | Separação entre formação das trajetórias recorrentes e aprendizado da decisão de parada |
| ***Per-Token Fixed-Point Convergence*** | Profundidade adaptativa em modelo `135M` comparando roteadores aprendidos vs. critérios de convergência |

### Onde permanece espaço real para contribuição original
A combinação específica de: (1) adaptadores SwiGLU roteados continuamente na entrada da recorrência, (2) condicionamento triplo `[t/k, 1/k, k/4]` com dependência mensurada em `k/4`, (3) regressão desacoplada de um vetor de ganhos marginais multi-`k` com slider contínuo `λ` pós-treino, e **especialmente (4) a caracterização e solução do *gap* entre utilidade prevista offline e execução adaptativa mista real** — direção central de um eventual artigo: ***Predicting the Value of Computation in Looped Language Models***.

---

## 6. Roadmap da Fase 2 (Antes de Escalar para `100M`)

### Fase 2A — ✅ CONCLUÍDA: Resolução do *Gap* Misto (**Variante `D2` + `E2`**)!

Implementamos e treinamos a **`Variante D2`** (`22,67M` params, `6.700` steps, `81,8 min` a `90,2k tok/s`, `8,06 GiB` VRAM, mesmo `LR = 1e-3` de `D`) combinando as 4 mudanças cirúrgicas:
1. **1ª volta universal (`step_feat = [0, 0, 0]`):** elimina a quebra de trajetória ao decidir após a volta 1;
2. **Treino com profundidades mistas *por token*** (`65%` Dirichlet misto `k_i ∈ {1..k_max}` + `35%` uniforme);
3. **`--share-kv` desde o treino** (*First-Loop KV Sharing* `1×` fixo — isola tokens parados dos ativos dentro do miolo!);
4. **`DepthOutputNorm` (`+25,8k` params, init identidade `γ=0, β=0`)** antes da Coda.

#### Resultado Principal (`audit.py --variant D2`, bootstrap pareado `10.000×`, `327.680` tokens/split):

| Métrica (amostra **Nova / inédita**) | **`D + E` (Fase 1)** | **`D2 + E2` (Fase 2A)** | Impacto |
| :--- | :---: | :---: | :--- |
| **`k = 1` / `k = 2` / `k = 8`** *(BF16 puro)* | `3,3273 / 3,2957 / 3,3968` | **`3,3105 / 3,2831 / 3,3639`** | **`−0,017 / −0,013 / −0,033` nat** com `1×` KV-Cache! |
| **Correlação `corr(ΔL̂₂, ΔL₂)` (`Plug B`)** | `+0,0521` | **`+0,0763`** | **`+46%` mais previsível** após 1ª volta universal |
| **Especialização do Router (`max_prob` / `H`)** | `58,83%` / `0,9917` | **`64,07%` / `0,8836`** | Ablação uniforme piora **`+0,0370` nat** em `k=2`! |
| **`Mixed − Offline` (`λ = 0,03`, `k̄ = 1,27`)** | **`+0,02113` nat** `[+0,02024; +0,02204]` ❌ | **`+0,00023` nat** `[+0,00007; +0,00039]` ✅ | ***Gap* reduzido em `98,9%`!** *(Na Orig.: `−0,00006` nat!)* |
| **`Mixed − Offline` (`λ = 0,02`, `k̄ = 1,52`)** | — | **`+0,00005` nat** ✅ | ***Gap* praticamente ZERO (`99,8%` eliminado)!** |
| **`Mixed − Linear Ref` (`λ = 0,03`, `k̄ = 1,27`)** | `+0,01702` nat ❌ *(perdia)* | **`−0,00388` nat** `[−0,00444; −0,00333]` 🏆 | **Vence a linha reta na execução mista real!** *(Orig.: `−0,00483`)* |
| **`Mixed − Linear Ref` (`λ = 0,02`, `k̄ = 1,52`)** | — | **`−0,00347` nat** `[−0,00402; −0,00295]` 🏆 | **Vence a linha reta em múltiplos orçamentos `λ`!** |
| **`Mixed − Shuffled` (`λ = 0,03` / `0,02`)** | `−0,00075` / `−0,00328` | **`−0,00395`** / **`−0,00409`** `[−0,00481; −0,00340]` 🏆 | **Prova causal:** ganho vem de escolher os tokens certos! |

> **Veredito da Fase 2A:** Critério de sucesso **atingido com folga em ambas as amostras de validação** (`orig` e `fresh`) e em ambos os orçamentos (`λ = 0,03` e `λ = 0,02`), com ICs 95% fortemente negativos e zero sobreposição com zero! Dados completos em [`../routed_loop_E2_depth_predictor/audit_summary.json`](../routed_loop_E2_depth_predictor/audit_summary.json). *(Nota bônus: em `D2`, fixar `k/4 = 0,5` em `k=8` alterou a loss em apenas `+0,0013` nat vs. `+0,442` nat em `D`, mostrando que `share_kv` + `DepthNorm` estabilizou intrinsecamente a trajetória recorrente.)*

### Fase 2B — 🟡 Em Execução: Ablação Causal *Leave-One-Out* de `D2` + `Muon LR = 6e-3` (`run_phase2b.py`)

Para isolar **causalmente** qual ingrediente de `D2` fechou o *gap* de `+0,021 → +0,00023` nat, validar o Router em regime **iso-parâmetros** (`99,993%` de paridade) e testar o novo ótimo de `Muon` (`LR = 6e-3`), executamos 5 rodadas completas (`6.700` steps + `E2_*` + `audit.py` automático após cada run → `experiments/routed_loop/phase2b_summary.json`):

| # | ID | Mudança exata vs. `D2` | Parâmetros | Pergunta causal |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **`D2_no_dnorm`** | `--no-depth-norm` | `22,65M` | Quanto `DepthOutputNorm` contribui para alinhar a Coda e `k=1..8`? |
| 2 | **`D2_no_mixed`** | `--no-mixed-depth` | `22,67M` | O treino misto por token é necessário ou `volta 1 univ + share-kv + DepthNorm` bastam? |
| 3 | **`D2_no_sharekv`** | `--no-share-kv` | `22,67M` | `--share-kv` é indispensável para isolar tokens parados dos ativos? |
| 4 | **`D2_single512`** | `1×512` (sem Router) | `22,67M` | **Teste iso-parâmetros:** 4 adaptadores roteados batem 1 adaptador único equivalente? |
| 5 | **`D2_lr6e3`** | `--lr 6e-3` | `22,67M` | `D2` herda o salto de `−0,048` nat do `Muon LR=6e-3` e supera o `Llama 10L` (`3,1589`)? |

*(Após a bateria `D2` leave-one-out, a escada `F0..F5` de ablação do sinal `[t/k, 1/k, k/4]` + `x0` complementará o estudo antes de escalar para `50M → 100M`.)*

### Fase 2C — Provar Raciocínio Real e Escala (`22M → 50M → 100M`)
- **Tarefas sintéticas com profundidade conhecida:** adição com transporte (*carry*), composição de funções, busca em grafos (saltos = profundidade), recuperação encadeada (*multi-hop*) e expressões aritméticas aninhadas — verificando se `k` previsto acompanha a complexidade real fora da distribuição!
- **Escala controlada (`≥ 3` seeds):** `22M → 50M → 100M`, com comparações **iso-tokens** e **iso-FLOPs**, geração incremental real e medição de latência de parede.

---

## 7. Checklist de Rigor para Publicação Científica *(Handoff & Lições do `Muon-Gate`)*

> **Guia permanente para próximas sessões / revisão por pares:** antes de empacotar um artigo científico (em inglês, repo dedicado tipo `spectral-gated-muon`) sobre **`routed_loop` (`Predicting and Realizing the Value of Computation in Looped Language Models`)**, cumprir os **5 pré-requisitos experimentais** (~`15–20h` totais na RTX 5060 Ti após a Fase 2B) e as **regras de higiene estatística** aprendidas na auditoria [`docs/auditoria-muon-gate.md`](../../docs/auditoria-muon-gate.md):

### 7.1 Pré-requisitos Experimentais Obrigatórios

| # | Bloco | Escopo mínimo | Custo est. (RTX 5060 Ti) | O que comprova |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **Replicação multi-seed do duelo principal** | **`3` seeds pareadas** (ex.: `42, 101, 102`) em `D + E` vs. `D2 + E2` *(ablações secundárias da Fase 2B podem ficar em 1 seed se explicitado)* | `~5h20` (`4` runs novos) | Prova que o fechamento do *gap* misto (`+0,021 → ~0`) e a vitória sobre a linha reta / embaralhado não são efeito de 1 seed. |
| 2 | **Segundo ponto de escala (`50M` ou `100M`)** | `1` seed controlada (`D` vs. `D2 + E2` + `Llama` denso) em **`50M`** (`~3h`) ou **`100M`** (`~8–10h`) | `~3–10h` | Mostra que o ganho adaptativo misto se transfere além da escala exploratória de `22M`. |
| 3 | **Benchmark real de latência de parede (`ms/token`)** | Geração incremental token a token com KV-cache real (`k=1`, `k=2` fixo vs. `E2` com *early exit* real em vários `λ`) | `~10 min` | Prova (ou delimita honestamente) o *speedup* real em GPU e o *overhead* de roteamento/MLP. |
| 4 | **Fase 2C — Raciocínio sintético controlado + OOD** | Gerador Python determinístico (grafos/*multi-hop*, adição com *carry*, expressões aninhadas): treino *in-distribution* + teste OOD em `k=4, 6, 8` | `~30 min` | Isola "raciocínio multi-passo" de "memória de fatos/biblioteca" e testa se `k` alocado acompanha a complexidade real. |
| 5 | **Controle iso-FLOPs (além de iso-tokens)** | Comparar `D2 + E2` (`k̄ ≈ 1,5`) contra `Llama` denso com o **mesmo orçamento total de FLOPs** de treino | `~1–2h` | Elimina o viés de comparar modelos que viram mesmos tokens mas gastaram FLOPs distintos. |

### 7.2 Regras de Higiene Científica (Nunca Repetir Erros da Auditoria!)
1. **Separar `exploratory/` e `confirmatory/` em JSONs distintos** (nunca misturar seed usada para escolher hiperparâmetro na média confirmatória sem declarar).
2. **Declarar explicitamente o corpus completo e exato** (`GigaVerbo v2 edu_high` shards `00000–00002` + `6` shards de Wikipedia pt `20231101`, validação disjunta `edu_high 00004`, BPE `16.384` treinado no shard `00000`), arquitetura, hiperparâmetros e versão exata do PyTorch/CUDA.
3. **Reportar ICs 95%, teste t pareado + teste exato de sinais + nota de multiplicidade (Holm)** e gerar tabelas/figuras **automaticamente** a partir de um único script de análise (sem copiar números à mão!).
4. **Calibrar afirmações causais:** distinguir correlação pós-treino de intervenção causal retreinada, distinguir `val_loss` de calibração formal (ECE/Brier) e substituir qualquer slogan tipo "zero VRAM" por descrição exata de estado persistente vs. tensores temporários.
5. **Se virar repositório/artigo independente:** 100% em inglês, com executores autocontidos (ou commit fixado) e compilação limpa do PDF verificada.

---

## 8. Como Reproduzir

```bash
# Fase 2B — Runner completo das 5 ablações causais de D2 + E2 + auditoria automática
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run_phase2b.py
# Variante B (1 adaptador condicionado, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant B --fp8 --optimizer muon

# Variante C (4 adaptadores + Router, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant C --fp8 --optimizer muon

# Variante D (4 adaptadores + Router + k∈{1..4} + x0, SEM --share-kv — exatamente como treinada!)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant D --fp8 --optimizer muon

# Variante E (Mini-MLP Regressor de Ganho Marginal + Classificador Balanceado sobre D congelado)
.venv/bin/python -u experiments/routed_loop/train_depth_predictor.py \
  --ckpt checkpoints/experiments/routed_loop_D_varK_x0_muon_fp8/best.pt

# Variante D2 (Fase 2A: 1ª volta universal + treino misto + --share-kv + DepthNorm)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant D2 --fp8 --optimizer muon

# Variante E2 + Auditoria Mista Real sobre D2
.venv/bin/python -u experiments/routed_loop/train_depth_predictor.py --variant D2 \
  --ckpt checkpoints/experiments/routed_loop_D2_mixed_univ1_dnorm_sharekv_muon_fp8/best.pt \
  --out-dir experiments/routed_loop_E2_depth_predictor \
  --ckpt-out checkpoints/experiments/routed_loop_E2_depth_predictor/mlps.pt
.venv/bin/python -u experiments/routed_loop/audit.py --variant D2

# Auditoria Independente da Fase 1 (D + E)
.venv/bin/python -u experiments/routed_loop/audit.py
```
