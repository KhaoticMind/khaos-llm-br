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

#### Fronteira de Pareto: Velocidade (`ms/tok`) × Memória (KV) × Qualidade ([`bench_latency.py`](bench_latency.py) → [`latency_results.json`](latency_results.json))

Medimos geração autoregressiva real na **RTX 5060 Ti** (`bf16` eager, `bs = 1`, `prompt = 256 → gen = 192` tokens reais de `val.bin`, `2` warmups + `6` prompts medidos), após verificação estrita de paridade numérica em `fp32` (`max_abs_diff = 1,43e-5` vs. forward completo), cruzada diretamente com a qualidade no `val.bin` (`fresh`, `327.680` tokens) e no benchmark público `CALAME-PT` (`2.076` parágrafos):

| Configuração | `k̄` real | Latência (`ms/tok`) | `tok/s` | Speedup vs `k=2` | `val_loss` (`fresh`) | Fração do ganho `k1→k2` | `CALAME` EM / BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama 10L`** *(LR `1e-3`, ref.)* | `1,000` | `6,082` | `164,4` | — | `3,3063` *(LR `6e-3`: `~3,26`)* | — | `36,08%` / `0,9872` |
| **`D2_lr6e3` — `k=1` fixo** | `1,000` | `7,106` | `140,7` | `1,54×` | `3,2600` *(orig `3,1577`)* | `0%` | `36,85%` / `0,9731` |
| **`D2_lr6e3 + E2` (`λ = 0,03`)** 🏆 | **`1,173`** | **`8,226`** | **`121,6`** | **`1,33×` (+33%)** | **`3,2496`** *(orig `3,1473`)* | **`43%`** *(c/ 17% voltas!)* | `36,95%` / `0,9696` |
| **`D2_lr6e3 + E2` (`λ = 0,02`)** 🏆 | **`1,497`** | **`9,206`** | **`108,6`** | **`1,19×` (+19%)** | **`3,2424`** | **`73%`** *(c/ 50% voltas!)* | `37,24%` / `0,9677` |
| **`D2_lr6e3` — `k=2` fixo** | `2,000` | `10,940` | `91,4` | `1,00×` | **`3,2358`** *(orig `3,1347`)* | `100%` | **`37,76%` / `0,9647`** |
| **`D2_lr6e3` — `k=4` fixo** | `4,000` | `19,643` | `50,9` | `0,56×` | `3,2429` *(dominado!)* | `71%` | `37,33%` / `0,9666` |
| **`D2_single512` (`1e-3`) — `k=1`** | `1,000` | `6,985` | `143,2` | `1,44×` | `3,3136` | `0%` | `35,98%` / `0,9863` |
| **`D2_single512` (`1e-3`) + `E2` (`0,03`)** | `1,386` | `8,330` | `120,1` | `1,21×` (+21%) | `3,2993` | **`53%`** *(c/ 39% voltas!)* | `36,46%` / `0,9808` |
| **`D2_single512` (`1e-3`) + `E2` (`0,02`)** | `1,772` | `9,465` | `105,7` | `1,06×` (+6%) | `3,2915` | **`82%`** *(c/ 77% voltas!)* | `35,89%` / `0,9786` |
| **`D2_single512` (`1e-3`) — `k=2`** | `2,000` | **`10,077`** | **`99,2`** | **`+8,6%` vs Router `k=2`!** | `3,2867` | `100%` | `36,27%` / `0,9769` |

*(Todas as configurações acima usam exatamente **`2,21 MB` (`1,0×`) de KV-Cache** em `prompt=256+gen=192`, contra `3,54 MB` (`1,6×`) num `Llama 16L` denso. A versão `D2_single512` em `Muon LR=6e-3` foi concluída na bateria de decisão abaixo e venceu o Router em todas as métricas!)*

> **Leitura direta da Fronteira de Pareto (`D2_lr6e3`):**
> - **`E2 (λ = 0,03)`:** gasta só **`+17%` de voltas extras** (`+33%` mais rápido que `k=2`), mas entrega **`43%` de todo o ganho `k=1 → k=2`** (`3,2600 → 3,2496` no `val.bin`; `0,9731 → 0,9696` BPB no `CALAME-PT`)!
> - **`E2 (λ = 0,02)`:** gasta **`+50%` de voltas extras** (`+19%` mais rápido que `k=2`), mas entrega **`73%` de todo o ganho `k=1 → k=2`** (`3,2600 → 3,2424` no `val.bin`; `64%` do ganho de BPB no `CALAME-PT`) — **e domina estritamente `k=4` fixo** (melhor loss `3,2424` vs `3,2429` sendo **`2,13×` mais rápido**)!
> - **Bônus arquitetural:** remover o Router (`1×512`) acelerou o `k=2` em **`+8,6%`** (`10,94 → 10,08 ms/tok`).

---

### Decisão Final da Arquitetura `Khaos-v2` — ✅ CONCLUÍDA (`3/3` em `Muon LR = 6e-3 + FP8`, [`run_v2_decisions.py`](run_v2_decisions.py))

Para fechar a especificação arquitetural do **`Khaos-v2`** antes de avançar para a próxima linha de pesquisa (`COUNT` / Memória Condicional) e antes de escalar para `100M`, executamos 3 testes de desempate em total paridade (`RTX 5060 Ti`, `bf16 + FP8`, `Muon LR = 6e-3`, `6.700` steps / `439M` tokens, `seed = 42`). Resultados brutos em [`v2_decisions_summary.json`](v2_decisions_summary.json) e [`pt_benchmarks_results.json`](pt_benchmarks_results.json):

| Modelo (`Muon LR=6e-3`, `FP8`) | Params (`KV`) | Treino (`tok/s` / VRAM) | `val_loss` oficial (`k=1 / k=2 / k=4 / k=8`) | `fresh` (`k=1 / k=2 / k=8`) | `E2 fresh` (`λ=0,03 / 0,02`): `mix−off` & `mix−lin` | `CALAME-PT` (`k=2` ou fixo): EM / PPL / BPB | Fração do salto `10L → 16L` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama 10L`** *(ref. denso `dense_10L_lr6e3`)* | `22,03M` (`1,0×`) | **`186,5k`** / **`3,37 GiB`** (`39,6 min`) | `3,1648` (`ppl 23,68`) | — | — | `37,57% / 29,87 / 0,9750` | `0%` *(base)* |
| **`dense_16L_lr6e3`** *([1/3] iso-FLOPs `k=2`)* | `31,47M` (`+42,9%`, **`1,6×` KV**) | **`128,4k`** / **`4,42 GiB`** (`58,0 min`) | **`3,0949`** (`ppl 22,09`) | — | — | **`38,58% / 25,75 / 0,9531`** | **`100%`** *(teto denso)* |
| **`D2_lr6e3`** *(`4×128` + Router, `k∈1..4`)* | `22,67M` (`+2,9%`, `1,0×` KV) | `90,2k` / `8,06 GiB` (`85,1 min`) | `3,1577 / 3,1347 / 3,1440 / 3,2248` | `3,2600 / 3,2358 / 3,3212` | `+0,00037` \| `−0,00332 / −0,00334` | `37,76% / 29,12 / 0,9647` | `43,1%` |
| **`D2_single512_lr6e3`** 🏆 *([2/3] `1×512` s/ Router, `k∈1..4`)* | **`22,67M`** (`+2,9%`, **`1,0×` KV**) | `92,5k` / `7,82 GiB` (`79,4 min`) | **`3,1553 / 3,1320 / 3,1400 / 3,2163`** 🏆 | **`3,2520 / 3,2283 / 3,3100`** 🏆 | **`+0,00011`** *(zero!)* \| **`−0,00280 / −0,00248`** | **`38,01% / 28,07 / 0,9647`** *(E2 λ=0,02: `38,01%`, `mix−lin −0,00746`)* 🏆 | **`46,9%`** *(CALAME BPB: `47,0%`!)* |
| **`D2_k12_lr6e3`** *([3/3] `1×512` s/ Router, `k∈{1,2}`)* | `22,67M` (`+2,9%`, `1,0×` KV) | **`117,9k`** (`+27%`) / **`5,90 GiB`** (`66,2 min`) | **`3,1462`** *(k=1!)* / `3,1376 / 3,1913 / 3,9672` ❌ | **`3,2443`** / `3,2334 / 4,0455` ❌ | `+0,00010` \| `−0,00050 / −0,00125` | `k=1: 38,05% / 28,87` \| `k=2: 37,67% / 28,84` *(E2 λ=0,02: `38,34%`, `k̄=1,135`)* | `38,9%` *(k=1 já captura `26,6%`!)* |

> **Latência real em GPU (`RTX 5060 Ti`, `bf16`, `bs=1`, `256 → 192` tok, [`latency_results.json`](latency_results.json)):** `Llama 10L` = **`5,90 ms/tok` (`169,5 tok/s`, `2,21 MB` KV)** | `Llama 16L` = **`10,06 ms/tok` (`99,4 tok/s`, `3,53 MB` KV)** | **`D2_single512_lr6e3`**: `k=1` = **`6,50 ms/tok` (`153,9 tok/s`)**, **`E2 λ=0,03`** = **`6,97 ms/tok` (`143,5 tok/s`, `1,44×` mais rápido que `16L`!)**, **`E2 λ=0,02`** = **`7,90 ms/tok` (`126,6 tok/s`, `1,27×` mais rápido que `16L`!)**, `k=2` = **`9,80 ms/tok` (`102,0 tok/s`, `1,03×` mais rápido que `16L` com `1,0×` KV!)**.

#### Veredito Arquitetural Preliminar (`Khaos-v2`) & Notas da Auditoria Independente
1. **O Router `4×128` SAI — o adaptador único `1×512` SwiGLU ENTRA (`DECISÃO FECHADA`):** em `Muon LR = 6e-3`, o **`D2_single512_lr6e3`** (sem Router!) superou o **`D2_lr6e3`** (com Router) em `val_loss` (`3,1320` vs `3,1347` em `k=2`), em `fresh` (`−0,0075` a `−0,0112` nat), em `Mixed − Offline = +0,00011` (estatisticamente zero `[−0,00006; +0,00028]`, `−0,00016` na `orig`), em VRAM (`−240 MiB`), em velocidade de treino (`+2,6%`) e em **geração real (`9,80` vs `10,92 ms/tok`, `+11,4%` mais rápido em `k=2`!)**, com código mais simples. *(No `CALAME-PT`, os intervalos pareados entre `1×512` e Router incluem zero em EM/NLL/BPB, reforçando a escolha do mais simples e rápido.)*
2. **Régua uniforme `FP32` (`320` janelas `fresh`, `327.680` tokens, bootstrap pareado `10.000×`):**
   - `Llama 10L = 3,26129` → `D2 1×512 (k=1) = 3,25184` → **`D2 1×512 (k=2) = 3,22818`** (`−0,03311` nat `[−0,03625; −0,03003]`, recuperando **exatamente `48,0%`** da redução `10L → 16L`) → `Llama 16L = 3,19225` (`−0,03593` nat `[−0,03902; −0,03275]` sobre `D2 k=2`).
   - No `CALAME-PT` (`2.076` itens), a *loss* da última palavra confirma a mesma ordem (`16L < D2 k=2 < 10L`), enquanto diferenças de `EM%` (`780`, `789` e `801` acertos → **`+9` sobre `10L` e `−12` atrás de `16L`**) ficam dentro do intervalo de confiança pareado.
3. **Ressalvas metodológicas abertas pela auditoria externa (em validação na bateria de controles `v2_controls`):**
   - **Custo real de treino:** em `k ∈ {1..4}`, a amostragem executa em média `2,825` voltas/lote (`~21` blocos/passo), então `k ∈ {1..4}` vs `k ∈ {1, 2}` (`~13` blocos/passo) confunde regularização iterativa com FLOPs extras de treino.
   - **Controles pendentes antes de congelar a `v2` para `100M`:** (a) **`Llama 16L estreito`** (`ffn=576`, `kv_heads=1` → `22,43M` params e **`0,8×` KV-cache**), (b) **`looped_k2` simples em `LR = 6e-3`** + **`D2 1×512` fixo em `k=2`** (isolando recorrência pura vs. custo da elasticidade), e (c) **benchmark conjunto de Qualidade (`NLL`) + Latência (`ms/tok`) na mesma execução incremental** (mesmo prefill e mesma distribuição de tokens, com controle aleatório).
   - **Overlap parcial de `val.bin`:** `16/320` janelas `fresh` compartilham algum trecho de 32 tokens com `train.bin` (`0` janelas inteiras); no `CALAME-PT`, todos os `1.861` exemplos ≥ 32 tokens passaram `100%` limpos. Deduplicação rigorosa por n-grama será aplicada no corpus da `v2`.
4. **Honestidade de engenharia (`Denso 16L` vs. `Khaos-v2 Looped`):** quando há folga de parâmetros (`+42,9%`) e de KV-cache (`1,6×`), o **`Llama 16L` denso** (`3,0949`, `58,0 min` treino) vence em qualidade bruta e custo de treino. O valor do **`Khaos-v2 Looped`** (`+2,9%` params, `1,0×` KV-cache, `9,80 → 6,97 ms/tok` com `E2`) está no regime limitado por memória/KV-cache e inferência elástica (sem exigir compatibilidade com `llama.cpp` stock). *(Todos os runs acima são `seed = 42`.)*

---

### Bateria de Controles da Auditoria & Avaliação Conjunta — ✅ CONCLUÍDA ([`run_v2_controls.py`](run_v2_controls.py), [`bench_joint_quality_latency.py`](bench_joint_quality_latency.py))

Para fechar as lacunas levantadas na revisão externa (régua uniforme `FP32`, controle denso `16L` estreito iso-parâmetros, separação de recorrência pura vs. custo da elasticidade, e medição simultânea de qualidade + latência na mesma execução incremental), treinamos 3 controles adicionais em **`Muon LR = 6e-3 + FP8`, `seed = 42`, `6.700` steps** e reavaliamos **todos os 8 modelos** na mesma régua. Dados brutos em [`v2_controls_summary.json`](v2_controls_summary.json) e [`joint_eval_results.json`](joint_eval_results.json).

#### 1) Régua Uniforme `FP32` (`320` janelas `fresh` = `327.680` tokens, bootstrap pareado `10.000×`) + `CALAME-PT`

*(Tempos de treino abaixo seguem critério único: tempo puro do treinador `elapsed_seconds / 60`, sem incluir avaliações externas pós-treino.)*

| Modelo (`Muon LR = 6e-3`, `FP8`, `seed = 42`) | Params (`KV`) | Treino puro (`min` / VRAM) | **`fresh` `FP32` ↓** | `Δ vs 10L` *(IC 95%)* | `%` de `10L→16L` | **`CALAME-PT`** EM / PPL / BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dense_16L_lr6e3`** *(teto denso)* | `31,47M` (`1,6×`) | `58,0 min` / `4,42 GiB` | **`3,19225`** | `−0,06904` `[−0,0722; −0,0658]` | `100,0%` | `38,58% / 25,75 / 0,9531` |
| **`D2_single512_k2fixed` (`k=2`)** *(`1×512`, `share-kv`)* | `22,67M` (**`1,0×`**) | `65,0 min` / `5,90 GiB` | **`3,21902`** | `−0,04227` `[−0,0455; −0,0391]` | **`61,2%`** | **`38,87% / 27,24 / 0,9579`** |
| **`looped_k2_lr6e3`** *(recorrência pura, `RMSNorm`/volta)* | `22,03M` (`1,6×`) | `55,8 min` / `4,31 GiB` | `3,22706` | `−0,03424` `[−0,0371; −0,0313]` | `49,6%` | `37,86% / 28,27 / 0,9645` |
| **`D2_single512_lr6e3` (`k=2`)** *(elástico `k∈1..4`)* | `22,67M` (**`1,0×`**) | `79,4 min` / `7,82 GiB` | `3,22818` | `−0,03311` `[−0,0362; −0,0300]` | `48,0%` | `38,01% / 28,07 / 0,9647` |
| **`D2_k12_lr6e3` (`k=2` / `k=1`)** *(elástico `k∈{1,2}`)* | `22,67M` (`1,0×`) | `62,3 min` / `5,90 GiB` | `3,23324` / `3,24414` | `−0,02805` / `−0,01716` | `40,6%` / `24,8%` | `37,67% / 28,84` (`k=1`: `38,05%`) |
| **`D2_lr6e3_router` (`k=2`)** *(`4×128` + Router)* | `22,67M` (`1,0×`) | `81,6 min` / `8,06 GiB` | `3,23571` | `−0,02558` `[−0,0289; −0,0221]` | `37,1%` | `37,76% / 29,12 / 0,9647` |
| **`D2_single512_lr6e3` (`k=1`)** | `22,67M` (`1,0×`) | *(mesmo ckpt)* | `3,25184` | `−0,00946` `[−0,0125; −0,0064]` | `13,7%` | `37,52% / 29,03 / 0,9739` |
| **`dense_10L_lr6e3`** *(base denso)* | `22,03M` (`1,0×`) | `39,6 min` / `3,37 GiB` | `3,26129` | `0,00000` *(base)* | `0,0%` | `37,57% / 29,87 / 0,9750` |
| **`dense_16L_narrow_lr6e3`** *(`ffn=576`, `kv=1`)* | `22,43M` (`0,8×`) | `50,9 min` / `3,88 GiB` | `3,26290` | `+0,00160` `[−0,0015; +0,0048]` | `−2,3%` | `36,37% / 30,42 / 0,9741` |
| **`D2_single512_k2fixed` (`k=1`)** *(preço da especialização)* | `22,67M` (`1,0×`) | *(mesmo ckpt)* | `3,72904` | `+0,46774` `[+0,4602; +0,4754]` | — | `19,94% / 125,8 / 1,1092` |

*(Contrastes diretos pareados em `fresh FP32`, confirmados independentemente em auditoria externa: `D2_k2fixed − looped_k2 = −0,00804 [−0,01103; −0,00503]`; `D2_k2fixed − D2_single512(k=2) = −0,00916 [−0,01232; −0,00602]`; `looped_k2 − D2_single512(k=2) = −0,00112 [−0,00421; +0,00195]` — inclui zero; `16L_narrow − looped_k2 = +0,03584 [+0,03275; +0,03895]`; `16L_narrow − D2_single512(k=2) = +0,03472 [+0,03131; +0,03825]`. Os ICs acima medem variação entre janelas com pesos fixos em `seed = 42`; os `%` de redução são razões pontuais sem IC próprio.)*

#### 2) Qualidade (`NLL`) + Latência (`ms/tok`) na Mesma Execução Incremental (`32` janelas × `192` tok, `prefill_k = 1`, `bf16`, KV em `MiB`)

| Política (`bs = 1`, RTX 5060 Ti) | `ctx=256`: `ms/tok` (`t/s`) \| KV | `ctx=256`: `NLL` (`k̄`, `%` ganho) \| `E2−RAND` \| `E2−LIN` *(IC 95%)* | `ctx=768`: `ms/tok` (`t/s`) \| KV | `ctx=768`: `NLL` (`k̄`, `%` ganho) \| `E2−RAND` \| `E2−LIN` *(IC 95%)* |
| :--- | :---: | :---: | :---: | :---: |
| **`dense_10L_lr6e3`** | `5,82 ms` (`172,0`) \| `2,21 MiB` | `3,30141` (`1,00`) | `5,88 ms` (`170,2`) \| `4,71 MiB` | `3,10241` (`1,00`) |
| **`dense_16L_narrow_lr6e3`** | `9,57 ms` (`104,5`) \| `1,77 MiB` | `3,31278` (`1,00`) | `9,51 ms` (`105,2`) \| `3,77 MiB` | `3,11105` (`1,00`) |
| **`dense_16L_lr6e3`** | `9,19 ms` (`108,8`) \| `3,53 MiB` | `3,24144` (`1,00`) | `9,41 ms` (`106,3`) \| `7,53 MiB` | `3,03105` (`1,00`) |
| **`looped_k2_lr6e3`** | `9,32 ms` (`107,3`) \| `3,53 MiB` | `3,26729` (`2,00`) | `9,61 ms` (`104,1`) \| `7,53 MiB` | `3,06827` (`2,00`) |
| **`D2_single512_k2fixed`** (`pre1 / pre2`) | `9,67 / 9,74 ms` (`103,4 / 102,7`) \| `2,21 MiB` | `3,25330 / 3,24989` (`2,00`) | `9,98 / 10,18 ms` (`100,2 / 98,2`) \| `4,71 MiB` | `3,04734 / 3,04268` (`2,00`) |
| **`D2_single512` — `k=1`** (`pre1`) | `6,45 ms` (`155,0`) \| `2,21 MiB` | `3,29045` (`1,00`) | `6,69 ms` (`149,5`) \| `4,71 MiB` | `3,09775` (`1,00`) |
| **`D2_single512` — `E2 λ=0,03`** (`pre1`) | `7,64 ms` (`131,0`, `1,31×`) \| `2,21 MiB` | `3,28078` (`1,25`, `38,1%`) \| `−0,00221 [−0,0061; +0,0018]` \| `−0,00332 [−0,0063; −0,0004]` | `7,26 ms` (`137,7`, `1,41×`) \| `4,71 MiB` | `3,08987` (`1,22`, `35,0%`) \| `−0,00177 [−0,0051; +0,0017]` \| `−0,00289 [−0,0061; +0,0001]` |
| **`D2_single512` — `E2 λ=0,02`** (`pre1`) | `8,64 ms` (`115,8`, `1,16×`) \| `2,21 MiB` | `3,27175` (`1,56`, `73,7%`) \| **`−0,00690 [−0,0105; −0,0034]`** \| **`−0,00450 [−0,0078; −0,0012]`** | `8,26 ms` (`121,1`, `1,24×`) \| `4,71 MiB` | `3,08304` (`1,53`, `65,3%`) \| **`−0,00670 [−0,0112; −0,0023]`** \| `−0,00273 [−0,0056; +0,0001]` |
| **`D2_single512` — `k=2`** (`pre1`) | `10,02 ms` (`99,8`) \| `2,21 MiB` | `3,26507` (`2,00`) | `10,25 ms` (`97,6`) \| `4,71 MiB` | `3,07525` (`2,00`) |
| **`D2_k12` — `E2 λ=0,02`** (`pre1`) | `7,03 ms` (`142,2`, `1,41×`) \| `2,21 MiB` | `3,27190` (`1,12`, `29,1%`) \| `−0,00323 [−0,0055; −0,0012]` \| `−0,00209 [−0,0040; −0,0002]` | `7,30 ms` (`137,0`, `1,36×`) \| `4,71 MiB` | `3,09789` (`1,12`, `19,3%`) \| `−0,00348 [−0,0072; −0,0001]` \| `−0,00086 [−0,0035; +0,0017]` |

#### Síntese Sóbria dos 4 Achados (alinhada à auditoria independente `gpt-6.2-sol high`, `seed = 42`)
1. **`dense_16L_narrow` (`22,43M`, `0,8×` KV):** perdeu para os recorrentes em `k=2` (`+0,0347` a `+0,0358` nat) e empatou de forma inconclusiva com o `10L` (`+0,00160 [−0,00155; +0,00478]`), sendo mais lento no treino e no decode (`9,51` vs `5,88 ms/tok`). **Limite da conclusão:** como o estreito soma apenas `~16,12M` MACs/token nas projeções principais contra `~25,17M` do `looped_k2`, esse teste demonstra vantagem dos recorrentes sobre *este* denso estreito em **orçamento de parâmetros/KV**, mas não separa recorrência de FLOPs por token.
2. **`D2_single512_k2fixed` (`k=2` fixo, `1×512 + share-kv + DepthNorm`) — achado mais forte da bateria:** recuperou **`61,2%`** da redução `10L → 16L` (`3,21902` em `fresh FP32`), superando tanto o `looped_k2` (`−0,00804 [−0,01103; −0,00503]`) quanto o `D2_single512` elástico (`−0,00916 [−0,01232; −0,00602]`), mantendo **`1,0×` KV-cache** e treinando em `65,0 min` (`5,90 GiB`). **Contrapartida e limite:** em `k=1` ele degrada para `3,7290` (`19,94%` EM no `CALAME`); e a diferença `−0,00916` reflete a troca do regime inteiro de treino (`2` voltas fixas vs. `2,825` voltas médias com treino misto), não apenas um "custo causal puro" da elasticidade.
3. **`looped_k2` vs. `D2_single512` elástico (`k=2`) & escolha de `1×512`:** em `fresh FP32`, `looped_k2` e `D2_single512 (k=2)` empatam (`−0,00112 [−0,00421; +0,00195]`, sem teste de equivalência). O ganho concreto do `D2` sobre o `looped_k2` é a redução de **`37,5%` no KV-cache** (`1,6× → 1,0×`) mais a capacidade de variar `k`; a desvantagem é o custo maior de treino (`79,4` vs `55,8 min`) e o overhead de decode em `k=2` fixo. O adaptador único `1×512` é a escolha mais simples e rápida, embora em `ctx_768` (`k=2/pre1`) o Router tenha obtido `3,06837` vs `3,07525` — mantendo a superioridade geral sobre o Router aberta em sub-regimes específicos.
4. **Qualidade + Latência na mesma passada (`E2`):** em **`λ = 0,02`** no `D2_single512`, `E2 − RAND` ficou estritamente negativo nos dois contextos (`−0,00690 [−0,0105; −0,0034]` em `256` e `−0,00670 [−0,0112; −0,0023]` em `768`), preservando `73,7% / 65,3%` do salto `k=1 → k=2` com speedup real de `1,16× / 1,24×` sobre `k=2/pre1` (`+6%` a `+14%` de throughput sobre o `16L`, perdendo `0,030 / 0,052` nat/tok para ele). **Ressalvas:** contra `RAND`, o `E2` custa `+0,15 / +0,18 ms/tok` de overhead de decisão; contra `LIN`, fecha negativo em `256` (`[−0,0078; −0,0012]`) mas fica inconclusivo em `768` (`[−0,0056; +0,0001]`); e em `λ = 0,03`, `E2 − RAND` cruza zero nas 32 janelas.
5. **Próximo passo recomendado (antes de escalar para `100M`):** iniciar a exploração de **`COUNT` (memória condicional offline por hash de n-gramas)** em `22M` usando **`D2_single512_k2fixed`** como controle de qualidade e **`D2_single512` elástico** como controle de adaptação — reservando **3 sementes inéditas pareadas** + split de teste deduplicado intocado para fechar a decisão de escala.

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

### 7.1 Pré-requisitos Experimentais Obrigatórios & Status da Fila Pós-Fase 2B

> **Status da fila na RTX 5060 Ti (`100%` paridade `bf16 + FP8`):**
> 1. ✅ Avaliar `[5/5] D2_lr6e3` no [`eval_pt_benchmarks.py`](eval_pt_benchmarks.py) + fechar Fase 2B;
> 2. ✅ **Benchmark real de latência (`ms/token`):** [`bench_latency.py`](bench_latency.py) → [`latency_results.json`](latency_results.json);
> 3. ✅ **3 testes de decisão do `Khaos-v2`:** [`run_v2_decisions.py`](run_v2_decisions.py) (`dense_16L_lr6e3` + `D2_single512_lr6e3` + `D2_k12_lr6e3`) → [`v2_decisions_summary.json`](v2_decisions_summary.json);
> 4. ⏳ **Próxima linha de pesquisa arquitetural (`#11` em [`../README.md`](../README.md)):** **`COUNT` (tabelas de n-gramas offline em RAM)** + teste *training-free* de cartucho de domínio (`GigaVerbo → SciELO`) + mini-Engram / N-gram PLE — antes de escalar para `100M`;
> 5. ⏳ **Duelo público de referência em pt-BR (`~3 min`):** `Khaos-v1 100M Base` vs. `TeenyTinyLlama-160m` vs. `Tucano-160m` (`CALAME-PT`, `ARC-PT`, `HellaSwag-PT` completo `9.229`, `ASSIN2-RTE`);
> 6. ⏳ **Replicação `3` seeds pareadas (`42, 101, 102`, `~5–7h`)** + **segundo ponto de escala (`50M` ou `100M`)** para publicação científica.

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
# Bateria de decisão final do Khaos-v2 (dense_16L + D2_single512 + D2_k12 em Muon LR=6e-3 + FP8)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run_v2_decisions.py

# Benchmark real de latência de geração (ms/token com KV-cache estático em bf16)
.venv/bin/python -u experiments/routed_loop/bench_latency.py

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
