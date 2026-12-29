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

### Fase 2B — ✅ CONCLUÍDA (`5/5`): Ablação Causal *Leave-One-Out* de `D2` + `Muon LR = 6e-3` (`run_phase2b.py`)

Para isolar **causalmente** qual ingrediente de `D2` fechou o *gap* de `+0,021 → +0,00023` nat, validar o Router em regime **iso-parâmetros** (`99,993%` de paridade) e testar o novo ótimo de `Muon` (`LR = 6e-3`), executamos 5 rodadas completas (`6.700` steps + `E2_*` + `audit.py` automático após cada run → `experiments/routed_loop/phase2b_summary.json`):

| # | ID | Mudança exata vs. `D2` | Parâmetros | Pergunta causal | Status |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | **`D2_no_dnorm`** | `--no-depth-norm` | `22,65M` | Quanto `DepthOutputNorm` contribui para alinhar a Coda e `k=1..8`? | ✅ **`84,7 min`:** `fresh k1/k2/k8 = 3,3207 / 3,2945 / 3,4136` *(piora `+0,010..+0,050` nat vs. `D2`!)*; `Mixed−Off = +0,00014` *(gap continua zerado!)*; `Mixed−Lin = −0,00323` (`λ=0,03`) / `−0,00235` (`λ=0,02`) |
| 2 | **`D2_no_mixed`** | `--no-mixed-depth` | `22,67M` | O treino misto por token é necessário ou `volta 1 univ + share-kv + DepthNorm` bastam? | ✅ **`79,0 min` (PROVADO CAUSAL!):** `fresh k1/k2/k3/k8 = 3,3230 / 3,2875 / 3,2859 / 3,3532`; **`Mixed−Off` saltou `9×` (`+0,00023 → +0,00212` nat `[+0,00179; +0,00247]`)** e **`Mixed−Lin` em `λ=0,02` colapsou para `−0,00002` nat** *(zero estatístico vs. `−0,00347` em `D2`!)* |
| 3 | **`D2_no_sharekv`** | `--no-share-kv` | `22,67M` | `--share-kv` é indispensável para isolar tokens parados dos ativos? | ✅ **`90,0 min` (CRÍTICO!):** `fresh k1/k2/k8 = 3,3091 / 3,2935 / 3,3644` *(piora `+0,0104` nat em `k=2`!)*; **`Mixed−Off` triplicou (`+0,00023 → +0,00070` nat)**; **`Mixed−Lin` colapsou `94%` (`−0,00388 → −0,00025`, e na Orig: `−0,00003` = ZERO!)** |
| 4 | **`D2_single512`** | `1×512` (sem Router) | `22,67M` | **Teste iso-parâmetros:** 4 adaptadores roteados batem 1 adaptador único equivalente? | ✅ **`83,8 min` (NUANÇADO!):** `fresh k1/k2/k8 = 3,3136 / 3,2867 / 3,3782` *(piora `+0,0031..+0,0143` nat em todos os `k` e `−41%` em `λ=0,02`: `−0,00205` vs `−0,00347`!)*; **porém** `Mixed−Off = +0,00013` e `Mixed−Lin (λ=0,03) = −0,00387` empatam — provando que o Router melhora a qualidade base/`k=8`/`λ=0,02`, enquanto o fechamento do *gap* misto vem do tripé `volta 1 univ + treino misto + share-kv`! |
| 5 | **`D2_lr6e3`** | `--lr 6e-3` | `22,67M` | `D2` herda o salto de `−0,048` nat do `Muon LR=6e-3` e supera o `Llama 10L` (`3,1589`)? | ✅ **`85,1 min` (RECORDE ABSOLUTO `22M`!):** `val_loss` oficial **`k=1: 3,1577` / `k=2: 3,1347` (`ppl 22,98`)** — **já bate o `Llama 10L` (`3,1589`) em `k=1` e abre `−0,0242` nat em `k=2` com `1×` KV-cache!** `fresh k1/k2/k8 = 3,2600 / 3,2358 / 3,3212` (`−0,0473` nat vs `D2 1e-3`); `Mixed−Off = +0,00037` (Orig: `+0,00006`); `Mixed−Lin = −0,00332` (`λ=0,03`) / `−0,00334` (`λ=0,02`); Router `max_prob = 74,03%`! |

#### Validação Externa em Benchmarks Públicos de Português ([`eval_pt_benchmarks.py`](eval_pt_benchmarks.py) → [`pt_benchmarks_results.json`](pt_benchmarks_results.json))

Avaliamos `0-shot` (sem SFT) os 8 modelos prontos em 4 benchmarks públicos oficiais (`CALAME-PT` `2.076` parágrafos, `ARC-Challenge-PT` `1.170`, `HellaSwag-PT` `1.000`, `ASSIN2-RTE` `2.448`), incluindo execução mista real de `E2` no `CALAME-PT`:

| Modelo (`22M`) | `CALAME` EM | `CALAME` PPL | `CALAME` BPB | `HellaSwag` (PMI) | `ASSIN2` PMI / F1 | `E2 CALAME` (`λ=0,03`): `k̄_ctx → k̄_last` | `E2` `mix−off` / `mix−lin` (`λ=0,03`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base_muon_fp8`** (`10L`) | `36,08%` | `34,4` | `0,9872` | `28,40%` | `58,33%` / `52,74%` | — | — |
| **`A_looped_k2`** (`k=2`) | **`37,33%`** | **`31,3`** | `0,9771` | `28,30%` | `54,58%` / `54,43%` | — | — |
| **`D_fase1`** (`k=2`) | `35,79%` | `33,0` | `0,9801` | **`29,40%`** | `51,02%` / `49,53%` | — | — |
| **`D2_fase2A`** (`k=1 / k=2 / k=4`) | `36,56 / 36,80 / 35,89%` | `34,4 / 32,5 / 33,7` | `0,9873 / 0,9772 / 0,9792` | `28,70 / 28,70 / 29,00%` | `54,0 / 56,9 / 57,8%` (F1 **`57,09%`** 🏆) | `1,170 → 1,214` *(λ=0,02: `1,397 → 1,516`, EM **`36,99%`**)* | **`−0,00029` / `−0,00833`** 🏆 |
| **`D2_no_dnorm`** (`k=2`) | `36,95%` | `33,5` | `0,9789` | **`29,90%`** | `50,00%` / `33,33%` | `1,272 → 1,383` | `+0,00003` / `−0,00686` |
| **`D2_no_mixed`** (`k=2`) | `37,09%` | `31,9` | `0,9772` | `28,80%` | `56,45%` / `51,45%` | `1,312 → 1,399` | **`+0,00259`** ❌ / `−0,00582` *(λ=0,02: `−0,00184`)* |
| **`D2_no_sharekv`** (`k=2`) | `36,75%` | `33,4` | `0,9822` ❌ | `28,80%` | **`59,03%`** / `52,96%` | `1,047 → 1,063` | **`+0,00065`** ❌ / **`−0,00031`** ❌ *(−96%!)* |
| **`D2_single512`** (`k=2`, s/ Router) | `36,27%` | `33,6` | `0,9769` | `28,20%` | `50,00%` / `33,33%` | `1,287 → 1,436` *(+0,149!)* | `−0,00029` / **`−0,00978`** 🏆 |
| **`D2_lr6e3`** (`k=1 / k=2 / k=4`, `Muon 6e-3`) | `36,85 / `**`37,76`**` / 37,33%` 🏆 | `30,2 / `**`29,1`**` / 29,7` 🏆 | `0,9731 / `**`0,9647`**` / 0,9666` 🏆 | **`29,80`**` / 28,50 / 29,00%` | `56,4 / 50,5 / 50,1%` | `1,177 → 1,166` *(λ=0,02: `1,432 → 1,463`, EM `37,24%`)* | `+0,00279` / **`−0,00694`** *(λ=0,02: `−0,00573`)* |

> **Leitura honesta da validação externa:** toda a assinatura causal de `val.bin` se reproduziu 100% no corpus público inédito `CALAME-PT` (`2.076` parágrafos): `D2_no_mixed` reabre o *gap* (`+0,00259 / +0,00313`), `D2_no_sharekv` colapsa o ganho adaptativo em `96%` (`−0,00031`), e tanto `D2_fase2A` (`−0,00833`) quanto `D2_single512` (`−0,00978`) alocam automaticamente mais voltas na palavra-alvo difícil (`+0,118` a `+0,159` voltas) e batem a referência linear e o embaralhado em execução mista real! *(Ressalvas estatísticas: em `22M`, `ARC-PT` fica no acaso `~21–25%`, diferenças de `< 1 pp` em `CALAME EM%` estão dentro da margem `±1,06 pp`, e todos os runs acima ainda são `seed = 42`.)*

*(Após a bateria `D2` leave-one-out, a escada `F0..F5` de ablação do sinal `[t/k, 1/k, k/4]` + `x0` complementará o estudo antes de escalar para `50M → 100M`.)*

### Fase 2C — ✅ CONCLUÍDA (v1 Exploratória no Colab `Tesla T4`): Benchmark Sintético de Raciocínio (`bench_reasoning_2c.py`)

Executamos o benchmark sintético autocontido [`bench_reasoning_2c.py`](bench_reasoning_2c.py) em `Tesla T4` (`fp16` nativo, `4.500` steps × `bs = 128`, `AdamW LR = 1e-3`, `seed = 42`, **sem rascunho/CoT textual**) comparando `llama_10L` (`7,90M`) contra `D2_sharekv` (`8,13M`) e `D2_fullkv` (`8,13M`, `share_kv=False`) em 3 famílias algorítmicas (`graph` `d=1..4` ID / `5..6` OOD; `carry` `c=0..4` ID / `5..6` OOD; `expr` `d=1..4` ID / `5..6` OOD). Resultados brutos em [`reasoning_2c_results.json`](reasoning_2c_results.json):

| Modelo | Tempo (T4) | Média ID (`k=1` → `k=4`) | Média OOD (`k=1` → `k=4`) | `carry` (`c0..c4`) | `expr d1` | `expr d2..d4` | `graph d1..d4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama_10L`** (`7,90M`) | `9,5 min` | `47,72%` | `6,38%` | `88,7% – 98,0%` | `96,1%` | `9,8% – 10,9%` *(~chute `10%`)* | `6,2% – 9,4%` *(~chute `8,3%`)* |
| **`D2_sharekv`** (`8,13M`) | `21,2 min` | **`50,87%` → `50,72%`** | `5,66%` → `5,34%` | **`100,0%`** em todos | **`100,0%`** | `8,6% – 11,3%` *(~chute)* | `5,9% – 9,4%` *(~chute)* |
| **`D2_fullkv`** (`8,13M`) | `22,4 min` | **`51,14%` → `51,14%`** | `6,45%` → `6,64%` | **`100,0%`** em todos | `98,0%` | `9,8% – 16,0%` *(~chute)* | `4,7% – 10,6%` *(~chute)* |

#### Diagnóstico Honesto da Fase 2C (v1)
1. **O que funcionou:** tanto `D2_sharekv` (`+3,15 pp`) quanto `D2_fullkv` (`+3,42 pp`) superaram o `llama_10L` em acurácia exata *in-distribution*, fechando **`100,0%` em toda a faixa `carry c0..c4`** e `98%–100%` em `expr d1`.
2. **O que NÃO funcionou (resultado negativo informativo):**
   - **Desempenho plano de `k=1` a `k=8`** tanto em `D2_sharekv` (`50,87% → 50,75%`) quanto em `D2_fullkv` (`51,14% → 50,99%`), o que também levou o `E2` (`λ = 0,02`) a manter `mean_k ≈ 1,00–1,17` sem diferenciação clara por dificuldade.
   - **Nenhum dos três modelos (nem mesmo `D2_fullkv` recalculando `K,V` em cada volta)** quebrou a barreira do chute aleatório em `graph` (`ans_loss ≈ 1,24 ≈ ln(12)/2`) nem em `expr d2..d4` (`ans_loss ≈ 1,15 ≈ ln(10)/2`) — mostrando que o gargalo **não** era o `share-kv`, e sim **duas propriedades do desenho v1 do benchmark**:
     1. **`k=1` já tem 10 camadas (`2 + 6 + 2`):** profundo demais para `carry c0..c4` e `expr d1`, que já atingem `100%` na 1ª volta (sem incentivo para usar `k > 1`);
     2. **Orçamento/currículo insuficiente para *grokking* em `graph` e `expr d ≥ 2`:** `4.500` steps divididos entre 3 tarefas (`~1.500` steps efetivos por tarefa) não romperam o platô de indução em grafos aleatórios de 12 nós sem currículo.
3. **Diretriz para eventual `Fase 2C-v2`:** usar um miolo **raso por volta** (ex.: `1 + 2·k + 1` = `4` camadas em `k=1`, `6` em `k=2`, `10` em `k=4`) para que `k=1` genuinamente não resolva problemas de 3–4 saltos em 1 passo, e validar primeiro em tarefas/currículo onde `k=4` efetivamente rompe a barreira (`EM > 80%`) antes de avaliar `E2` adaptativo.

#### Fase 2C-v2 — ✅ CONCLUÍDA (Colab `Tesla T4`, miolo raso `1 + 2·k + 1`, [`bench_reasoning_2c_v2.py`](bench_reasoning_2c_v2.py))

Aplicamos os 4 ajustes da v2 (`1 + 2·k + 1`, loss igual por exemplo, currículo progressivo idêntico `d≤2 → d≤3 → d≤4`, `carry` com largura fixa de 6 dígitos em ID e OOD, `6.000` steps × `bs = 256`, `LR = 2e-3`, `fp16` nativo). Resultados brutos em [`reasoning_2c_v2_results.json`](reasoning_2c_v2_results.json):

| Modelo | Params | Tempo (T4) | Média ID (`k=1 → k=2`) | Média OOD (`k=1 → k=2`) | `vars d1` | `carry c4` | **`carry c5` (OOD)** | **`carry c6` (OOD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`llama_4L`** *(iso-params)* | `3,18M` | `6,7 min` | `51,86%` | `36,26%` | `99,6%` | `95,3%` | `88,7%` | `84,0%` |
| **`llama_10L`** *(sub-otim. `LR=2e-3`)* | `7,90M` | `15,2 min` | `43,48%` | `28,78%` | `23,8%` | `91,8%` | `77,3%` | `47,3%` |
| **`D2_sharekv`** (`1+2k+1`) | `3,41M` | `15,5 min` | **`53,43% → 53,73%`** 🏆 | **`39,06% → 39,39%`** 🏆 | **`100,0%`** | **`99,6%`** | **`99,6%`** *(+10,9 pp!)* | **`93,0%`** *(+9,0 pp!)* |
| **`D2_fullkv`** (`1+2k+1`) | `3,41M` | `16,1 min` | `48,47% → 49,40%` | `36,52% → 36,85%` | `68,0% → 76,2%` | `90,6% → 91,0%` | `87,1%` | `83,2%` |

**Quatro achados concretos da Fase 2C-v2:**
1. **`D2_sharekv` venceu com folga no duelo iso-parâmetros (`3,41M` vs. `llama_4L` `3,18M`) e no OOD de vai-um:** `carry c5` OOD saltou de `88,7% → 99,6%` (`+10,9 pp`) e `carry c6` OOD de `84,0% → 93,0%` (`+9,0 pp`), com `vars d1 = 100,0%`!
2. **`share_kv` ajudou TANTO na convergência quanto no *gap* misto:** `D2_sharekv` bateu `D2_fullkv` em `+4,3 pp` ID / `+2,5 pp` OOD **e** manteve `Mixed − Offline ≈ +0,0000` (enquanto `D2_fullkv` abriu *gap* de `+0,0056` a `+0,0095` nat em `vars_d1` sob execução mista!).
3. **Prova limpa de `E2` em regime não saturado (`D2_fullkv` em `vars_d1`):** quando `k=1` ainda não saturou (`68,0%`), a 2ª volta (`k=2`) trouxe **`+8,2 pp`** (`76,2%`) — e o **`E2` (`λ = 0,05`) alcançou `76,6%` usando apenas `mean_k = 1,36`** (economizando `64%` das voltas extras!).
4. **Limitações honestas para registro:** (a) em `graph d1..d4` e `vars d2..d4`, nenhum dos 4 modelos rompeu o platô de *grokking* em `6.000` steps multi-tarefa sem CoT (`~10–17%`); (b) `llama_10L` ficou sub-otimizado no mesmo `LR = 2e-3` sem escalonamento residual `1/√(2L)` — reforçando a regra #6 da Seção 7.2.

*(Próxima frente de escala: `22M → 50M → 100M`, com `≥ 3` seeds, comparações **iso-tokens** e **iso-FLOPs**, e benchmark de latência real `ms/token` em geração incremental.)*

---

## 7. Checklist de Rigor para Publicação Científica *(Handoff & Lições do `Muon-Gate`)*

> **Guia permanente para próximas sessões / revisão por pares:** antes de empacotar um artigo científico (em inglês, repo dedicado tipo `spectral-gated-muon`) sobre **`routed_loop` (`Predicting and Realizing the Value of Computation in Looped Language Models`)**, cumprir os **5 pré-requisitos experimentais** (~`15–20h` totais na RTX 5060 Ti após a Fase 2B) e as **regras de higiene estatística** aprendidas na auditoria [`docs/auditoria-muon-gate.md`](../../docs/auditoria-muon-gate.md):

### 7.1 Pré-requisitos Experimentais Obrigatórios & Fila Imediata Pós-`[5/5] D2_lr6e3`

> **Fila ordenada na RTX 5060 Ti (100% paridade `bf16 + FP8`, sem subir para T4):**
> 1. Avaliar `[5/5] D2_lr6e3` no [`eval_pt_benchmarks.py`](eval_pt_benchmarks.py) em GPU (`~15 s`) + fechar a tabela completa da Fase 2B;
> 2. Rodar o **duelo público de referência em pt-BR** no [`eval_pt_benchmarks.py`](eval_pt_benchmarks.py) em GPU (`~3 min`): **`Khaos-v1 100M Base`** vs. **`TeenyTinyLlama-160m`** vs. **`Tucano-160m`** (`CALAME-PT`, `ARC-PT`, `HellaSwag-PT` completo `9.229`, `ASSIN2-RTE`);
> 3. **Benchmark real de latência (`ms/token`, `~10 min`):** geração incremental com KV-cache real (`Llama 10L` vs. `D2 k=2` fixo vs. `D2 + E2` com *early exit*);
> 4. **Controle denso `Llama 16L`** ([`run_dense16l.py`](run_dense16l.py), `~60 min` cada na 5060 Ti em `bf16 + FP8`, `LR = 6e-3` e `1e-3`): iso-profundidade/FLOPs de `D2 k=2` (`31,47M` params, `1,6×` KV-cache);
> 5. **Replicação `3` seeds pareadas (`42, 101, 102`, `~5–7h`):** **`D` vs. `D2` (`4×128` + Router) vs. `D2_single512` (`1×512` sem Router)** — fecha significância entre sementes e decide se o Router permanece ou simplificamos para `1×512`;
> 6. **Segundo ponto de escala (`50M` ou `100M`, local ou Runpod):** validar transferência do ganho adaptativo misto além de `22M` (preparando o `Khaos-v2` com `Muon LR=6e-3` + nova mistura de dados).

| # | Bloco | Escopo mínimo | Custo est. (RTX 5060 Ti) | O que comprova |
| :-: | :--- | :--- | :---: | :--- |
| 1 | **Replicação multi-seed do duelo principal** | **`3` seeds pareadas** (`42, 101, 102`) em `D + E` vs. `D2 + E2` vs. `D2_single512 + E2` *(ablações causais de efeito gigante como `--share-kv` e treino misto podem ficar em 1 seed se explicitado)* | `~5–7h` | Prova entre sementes o fechamento do *gap* misto, a vitória sobre a linha reta / embaralhado e decide `4×128` vs. `1×512`. |
| 2 | **Segundo ponto de escala (`50M` ou `100M`)** | `1` seed controlada (`D` vs. `D2 + E2` + `Llama` denso) em **`50M`** (`~3h`) ou **`100M`** (`~8–10h`) | `~3–10h` | Mostra que o ganho adaptativo misto se transfere além da escala exploratória de `22M`. |
| 3 | **Benchmark real de latência de parede (`ms/token`)** | Geração incremental token a token com KV-cache real (`k=1`, `k=2` fixo vs. `E2` com *early exit* real em vários `λ`) | `~10 min` | Prova (ou delimita honestamente) o *speedup* real em GPU e o *overhead* de roteamento/MLP. |
| 4 | **Benchmarks públicos PT-BR + Raciocínio OOD** | `CALAME-PT` + `HellaSwag-PT` + `ASSIN2` + `ARC-PT` (incluindo `Khaos 100M` vs. `TTL-160m` vs. `Tucano-160m`); e, para raciocínio algorítmico puro, preferir benchmarks públicos da literatura (*Easy-to-Hard Prefix Sums* / *Chomsky Hierarchy* com miolo multi-camada `2·k`) | `~5 min` (PT-BR) / `~30 min` (alg.) | Valida generalização fora do corpus de treino e compara diretamente contra referências públicas em pt-BR. |
| 5 | **Controle denso `Llama 16L` (iso-profundidade/FLOPs de `k=2`) + convergência livre** | Rodar [`run_dense16l.py`](run_dense16l.py) (`Llama 16L`, `31,47M` params, `+42,9%` params, `1,6×` KV-cache, `bf16 + FP8` local em `LR=1e-3` e `6e-3`) e comparar `D2 + E2` contra `Llama 10L` (iso-params) e `Llama 16L` (iso-FLOPs de `k=2`) em **duas réguas**: (a) **mesmo orçamento de FLOPs/tokens** e (b) **LR tunado por arquitetura + convergência livre** | `~1–2h` | Quantifica qual fração do ganho `10L → 16L` o `D2` captura com `0%` de camadas extras e `1,0×` KV-cache, e elimina vieses de LR/horizonte curto. |

### 7.2 Regras de Higiene Científica (Nunca Repetir Erros da Auditoria!)
1. **Separar `exploratory/` e `confirmatory/` em JSONs distintos** (nunca misturar seed usada para escolher hiperparâmetro na média confirmatória sem declarar).
2. **Declarar explicitamente o corpus completo e exato** (`GigaVerbo v2 edu_high` shards `00000–00002` + `6` shards de Wikipedia pt `20231101`, validação disjunta `edu_high 00004`, BPE `16.384` treinado no shard `00000`), arquitetura, hiperparâmetros e versão exata do PyTorch/CUDA.
3. **Reportar ICs 95%, teste t pareado + teste exato de sinais + nota de multiplicidade (Holm)** e gerar tabelas/figuras **automaticamente** a partir de um único script de análise (sem copiar números à mão!).
4. **Calibrar afirmações causais:** distinguir correlação pós-treino de intervenção causal retreinada, distinguir `val_loss` de calibração formal (ECE/Brier) e substituir qualquer slogan tipo "zero VRAM" por descrição exata de estado persistente vs. tensores temporários.
5. **Se virar repositório/artigo independente:** 100% em inglês, com executores autocontidos (ou commit fixado) e compilação limpa do PDF verificada.
6. **Justiça de otimização entre arquiteturas (denso raso vs. denso fundo vs. `D2` recorrente):**
   - **Nunca usar um único LR fixo para profundidades diferentes sem validar** (redes mais fundas como `10L` exigem LR menor e/ou escalonamento residual `1/√(2L)` em `o_proj`/`down_proj`, como observado na `Fase 2C-v2` onde `llama_4L` bateu `llama_10L` em `LR = 2e-3`).
   - **Separar explicitamente as duas réguas no artigo:** (a) **mesmo nº de passos/FLOPs** (eficiência de treino) vs. (b) **treino até convergência no LR ótimo de cada arquitetura** (teto de capacidade / eficiência de parâmetros e inferência adaptativa), lembrando que no `D2` o mesmo nº de passos é dividido entre `k ∈ {1..4}` + combinações mistas, o que pode sub-otimizar `k = 3, 4` em horizontes curtos (especialmente em benchmarks algorítmicos com *grokking*).
   - **Em benchmarks sintéticos OOD:** manter formato/largura idênticos entre ID e OOD (como na correção de `carry` 6 dígitos da `2C-v2`) para isolar profundidade de raciocínio de generalização de comprimento de string.

---

## 8. Como Reproduzir

```bash
# Controle denso Llama 16L (iso-profundidade / iso-FLOPs de D2 k=2, ~31,5M params)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run_dense16l.py --fp8
# (e com o novo ótimo Muon LR=6e-3: adicione `--lr 6e-3`)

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
