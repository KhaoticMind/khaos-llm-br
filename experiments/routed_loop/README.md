# Experimento Autoral `routed_loop` — Adaptadores Roteáveis + Sinal Contínuo `(t/k, 1/k, k/4)`

> **Resumo em 1 frase:** em vez de trocar apenas `RMSNorm` em cada volta fixa do *Looped Transformer*, colocamos **adaptadores SwiGLU finos** na entrada do miolo compartilhado de 6 camadas condicionados em `(t/k, 1/k, k/4)` — testando se um **Router (`Softmax`)** misturando 4 adaptadores + treino com `k` variado permite **extrapolar o "esforço de pensamento" até `k = 8`** na inferência (e com opção `--share-kv` de KV-Cache `1×` fixo!).

---

## 1. Arquitetura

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

---

## 2. Plano Experimental Controlado (**A → B → C → D**)

Todos os testes usam **`Muon + FP8`**, `seed = 42` e o mesmo orçamento de `6.700` steps (`439M` tokens):

| Variante | Descrição | Parâmetros | Pergunta científica que responde |
| :---: | :--- | :---: | :--- |
| **A** *(régua)* | `looped_k2_muon_fp8` (`RMSNorm` por volta, já concluído: **`3,1846`**) | `22,03M` | Régua oficial de `k = 2` (16 camadas lógicas) |
| **B** | **1 adaptador SwiGLU** (`384→256→384`) + `(t/k, 1/k, k/4)`, `k = 2`, **sem router** | `22,35M` | O adaptador fino condicionado em `(t/k, 1/k, k/4)` iguala ou bate A? |
| **C** | **4 adaptadores SwiGLU** (`384→128→384`) + **Router (`Softmax`)** + *load-balancing*, `k = 2` | `22,65M` | O Router com 4 adaptadores traz ganho real acima de B (1 adaptador)? |
| **D** | **C + `k` sorteado `∈ {1,2,3,4}`** + reinjeção de `x0` *(+ teste `--share-kv`)* | `22,65M` | Generaliza de verdade ao extrapolar para `k = 6, 8` na inferência? |
| **E** | **MLP Oráculo Custo-Benefício** (`J(k) = L_k + λ(k-1)`) sobre o checkpoint de **D** | `+0,05M` | Um MLP curto aprende a prever o `k*` ótimo por token sem retreinar o LLM? |

---

## 3. Resultados Obtidos

### Variante B (`routed_loop_B_single_k2_muon_fp8`) — Concluída ✅
- **Métricas em treino (`FP8`, `k = 2`):** `best_val_loss = 3,1840` (`ppl = 24,14`, `BPB = 1,083`), `110,0k tok/s`, `5,74 GiB` VRAM, `67,1 min`, **Khaos Score = `99,45`** (vs. Variante A `looped_k2_muon_fp8`: `3,1846`, `132,7k tok/s`, `4,32 GiB`, Score `106,12`).
- **Extrapolação em inferência (`bf16` no `best.pt`, treinado só com `k = 2` fixo):**

| Profundidade (`k`) | Camadas lógicas | `val_loss` | `val_ppl` | `BPB` | Leitura |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `k = 1` | `10` | `3,6897` | `40,03` | `1,2555` | Curto demais (esperava 2 voltas) |
| **`k = 2`** *(treino)* | **`16`** | **`3,1803`** | **`24,05`** | **`1,0821`** | **Ponto ótimo (empatado com A)** |
| `k = 3` | `22` | `3,2932` | `26,93` | `1,1205` | Sobrevive sem explodir, mas piora `+0,113` |
| `k = 4` | `28` | `3,4906` | `32,80` | `1,1877` | Degradação suave e monotônica |
| `k = 6` | `40` | `3,9129` | `50,04` | `1,3314` | Estável (sem `NaN`/divergência), mas fora de distribuição |
| `k = 8` | `52` | `4,3128` | `74,65` | `1,4675` | Estável até `4×` o `k` de treino, confirmando a necessidade de **D** (`k∈{1..4}`) |

> **Conclusão da Variante B:** em `k = 2` fixo, 1 adaptador SwiGLU empata com a troca simples de `RMSNorm` da Variante A (`-0,0006`), com custo extra de velocidade (`-17%`) e VRAM (`+1,42 GiB`). A estabilidade numérica até `k = 8` é um ótimo sinal para a **Variante D**, onde `k ∈ {1, 2, 3, 4}` variado no treino finalmente ensina o modelo a usar `(t/k, 1/k, k/4)` como controle contínuo de profundidade.

### Variante C (`routed_loop_C_router4_k2_muon_fp8`) — Concluída ✅
- **Métricas em treino (`FP8`, `k = 2`):** `best_val_loss = 3,1877` (`ppl = 24,23`, `BPB = 1,085`), `110,3k tok/s`, `5,91 GiB` VRAM, `66,7 min`, **Khaos Score = `98,67`** (`+0,0037` atrás de B com 1 adaptador `256` e `+0,0031` atrás de A).
- **Extrapolação (`k = 1..8`, `bf16`) e uso do Router (`Softmax`, 4 adaptadores):**
  - `k = 1`: `3,7713` (`ppl 43,44`) | Router volta 1: `[22,5%, 28,4%, 23,4%, 25,7%]`
  - **`k = 2`** *(treino)*: **`3,1878`** (`ppl 24,23`) | Volta 1: `[22,5%, 28,3%, 23,3%, 25,9%]` → Volta 2: `[22,6%, 26,4%, 23,3%, 27,6%]`
  - `k = 3`: `3,3279` (`ppl 27,88`) | Volta 3 desloca para Adaptador 3 (`31,2%`)
  - `k = 4`: `3,5685` (`ppl 35,46`) | Volta 4: Adaptador 3 sobe para `33,9%`
  - `k = 6`: `4,0634` (`ppl 58,17`) / `k = 8`: `4,5011` (`ppl 90,12` — Adaptador 3 chega a `36,4%`)
- **Conclusão da Variante C:** em `k = 2` fixo, o Router não encontra especialização forte entre voltas (a *load-balancing loss* manteve os 4 adaptadores quase uniformes `22–28%`) e dividir `1×256` em `4×128` custou `+0,0037` de loss. O verdadeiro teste do Router + sinal contínuo é agora a **Variante D** (`k ∈ {1, 2, 3, 4}` variado no treino + reinjeção `x0`).

### Variante D (`routed_loop_D_varK_x0_muon_fp8`) — Concluída ✅
- **Métricas em treino (`FP8`, `k ∈ {1, 2, 3, 4}` sorteado + `x0`):** `best_val_loss = 3,2005` em `k = 2` (`ppl = 24,54`, `BPB = 1,089`), `96,6k tok/s`, `7,97 GiB` VRAM, `76,2 min`, **Khaos Score = `91,48`**.
- **Comparação direta de extrapolação `k = 1..8` (B vs. C vs. D):**

| Profundidade (`k`) | Camadas lógicas | **B** (`k=2` fixo) | **C** (`k=2` fixo) | **D (`k∈{1..4}` + `x0`)** | Ganho de **D** vs. **B** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 1` | `10` | `3,6897` (`ppl 40,0`) | `3,7713` (`ppl 43,4`) | **`3,2319`** (`ppl 25,33`) | **`-0,4578`** |
| `k = 2` | `16` | **`3,1803`** (`ppl 24,1`) | `3,1878` (`ppl 24,2`) | `3,2004` (`ppl 24,54`) | `+0,0201` *(custo multi-`k`)* |
| **`k = 3`** | **`22`** | `3,2932` (`ppl 26,9`) | `3,3279` (`ppl 27,9`) | **`3,1993`** (`ppl 24,51`) 🏆 | **`-0,0939`** |
| `k = 4` | `28` | `3,4906` (`ppl 32,8`) | `3,5685` (`ppl 35,5`) | **`3,2043`** (`ppl 24,64`) | **`-0,2863`** |
| **`k = 6`** *(zero-shot)* | **`40`** | `3,9129` (`ppl 50,0`) | `4,0634` (`ppl 58,2`) | **`3,2305`** (`ppl 25,29`) | **`-0,6824`** |
| **`k = 8`** *(zero-shot 2×)* | **`52`** | `4,3128` (`ppl 74,7`) | `4,5011` (`ppl 90,1`) | **`3,3044`** (`ppl 27,23`) | **`-1,0084`** |

- **Conclusão da Variante D:**
  1. **Extrapolação tipo *RoPE scaling* funcionou em estabilidade e alcance:** em **`k = 6` (`40` camadas lógicas, zero-shot!)**, a Variante D atingiu **`3,2305` (`ppl 25,29`)** — **melhor que o Baseline Llama 22M (`3,2576`)** e `-0,68` melhor que B! Em **`k = 8` (`52` camadas)**, melhorou **`-1,01`** ponto de loss sobre B!
  2. **Monotonicidade até `k = 3` + *latent overthinking* em `k = 4`:** a loss cai de `k=1` (`3,2319`) → `k=2` (`3,2004`) → `k=3` (`3,1993`), e sobe levemente em `k=4` (`3,2043`), criando o cenário exato para testar se a **Variante E** consegue selecionar o `k` ótimo por token!
  3. **Trade-off honesto:** treinar o mesmo modelo para servir 4 profundidades (`k=1..4`) dilui ~`+0,015` de `val_loss` no ponto `k=2` frente a um modelo especialista treinado exclusivamente em `k=2` (A/B).

### Ablação Planejada de Estratégias de KV-Cache (medir memória vs. `val_loss`)

Para isolar o impacto real do compartilhamento de KV-Cache entre voltas (especialmente quando `k = 4..8`):
1. **Per-Loop KV (padrão):** cada volta `t` calcula e mantém seus próprios `K_t, V_t` (`k×` memória de KV-Cache — teto de qualidade).
2. **First-Loop KV Sharing (`--share-kv`, já implementado!):** calcula `K_0, V_0` uma única vez na volta `0` e reutiliza em todas as voltas `1..k-1` (`1×` memória fixa, 100% consistente entre treino e inferência, mais rápido).
3. **Last-Loop KV (estilo Dory 2 / Huginn — planejado):** cada token grava no cache o `K, V` da **última volta (`k`)** (estado final refinado) para os tokens futuros consultarem (`1×` memória fixa na inferência; comparar qualidade vs. *First-Loop KV*!).

---

## 4. Especificação Completa da Variante E — Mini-Modelo Preditor de `k` (*Oracle Cost-Aware Depth Predictor*)

### 4.1 Contexto da Discussão e Literatura Relacionada (2025–2026)
Esta variante nasce da pergunta central: **como fazer o próprio modelo prever quantas voltas (`k`) cada token precisa** sem cair nos dois problemas clássicos de roteamento discreto (*gradiente não diferenciável* em `if`/`argmax` e *colapso ganancioso* para `k = k_max`, já que pensar mais quase sempre reduz um pouco a loss)?

Antes de chegar ao desenho final da Variante E, mapeamos **3 paradigmas** e os papers mais próximos na literatura:
1. **Parada por Confiança / Convergência (*Confidence Halting* — estilo *Huginn 3.5B*):** sem treino extra; para cedo na inferência quando `||h_t − h_{t−1}|| / ||h_t|| < ε` ou a entropia dos logits fica baixa. Simples, mas não conhece o `k` total antes do loop.
2. **Cabeça de Parada Diferenciável volta a volta (*PonderNet / ACT* — estilo *Ouro / LoopLM*):** uma cabeça `λ_t = σ(W · h_t)` decide em cada volta se para ou continua, treinada com `∑ p(k=t)·L_t + β·KL(p || Prior)`.
3. **Predição Antecipada de `k` (*Ideia 3* — nossa escolha!):**
   - ***Mixture-of-Recursions (MoR)*** (*Google DeepMind / KAIST*, [`arXiv:2507.10524`](https://arxiv.org/abs/2507.10524), jul/2025): a variante *Token-Choice* usa um router na entrada para prever `k` de uma vez só (com *balancing loss*), além de confirmar a viabilidade do *First-Loop KV Sharing* (`--share-kv`). No paper, *Expert-Choice* (volta a volta) venceu *Token-Choice* porque decidir antes da 1ª volta tem pouca informação.
   - ***Think-at-Hard (TaH)*** (2025/2026): documentou o fenômeno de ***latent overthinking*** (voltas extras estragam tokens fáceis que já estavam certos na volta 1!) e propôs um **Decider neural leve após a 1ª passada**, pulando `90–94%` dos tokens fáceis e acionando profundidade extra com adaptadores sensíveis à profundidade apenas nos difíceis.

**Onde a Variante E se diferencia:** em vez de acoplar um router discreto ruidoso (*Gumbel-Softmax* / *balancing loss*) ao treino principal do LLM, usamos um **mini-modelo MLP separado e supervisionado por oráculo de custo-benefício (estilo GRPO)** sobre as perdas reais `L(1), L(2), L(3), L(4)` geradas pelo próprio LLM!

### 4.2 Motivação e Vantagens do Mini-Modelo Separado
Treinar um **mini-MLP curto (`~50k` parâmetros = `0,22%` do modelo)** com entrada desacoplada (`.detach()`) para prever o `k ∈ {1, 2, 3, 4}` ótimo resolve simultaneamente **3 problemas**:
1. **Zero colapso para `k = k_max`:** o termo de "aluguel" `λ · (k - 1)` penaliza voltas extras que não entregam ganho real.
2. **Separação automática entre ruído aleatório e raciocínio:** em tokens imprevisíveis (ex.: nome próprio arbitrário), `L(1) ≈ L(2) ≈ L(3) ≈ L(4)` → o oráculo marca **`k* = 1`** ("não desperdice voltas onde pensar não ajuda"). Só marca `k* = 2, 3, 4` quando pensar mais **realmente derruba a loss**.
3. **Eliminação automática de *latent overthinking*:** se `L(3) > L(2)` (pensar demais piorou a previsão, como no *Think-at-Hard*), o oráculo pune `k = 3` e escolhe `k = 2`.

### 4.3 Formulação Matemática (Custo-Benefício + Alvos Estilo GRPO)
Para cada token `i`, avaliamos o LLM em `k ∈ {1, 2, 3, 4}` para obter as perdas reais `L_i(1), L_i(2), L_i(3), L_i(4)` e definimos a **função de custo-benefício**:

```text
J_i(k) = L_i(k) + λ · (k − 1),    k ∈ {1, 2, 3, 4}
```

**Exemplo concreto (com `λ = 0,05`):**
- `k = 1`: `L = 0,5000` → `J(1) = 0,5000`
- `k = 2`: `L = 0,1000` → `J(2) = 0,1500` 🏆 *(ganho ótimo dado o esforço!)*
- `k = 3`: `L = 0,2000` → `J(3) = 0,3000` *(piorou — overthinking punido automaticamente)*
- `k = 4`: `L = 0,0999` → `J(4) = 0,2499` *(ganho marginal de `0,0001` não paga `+0,10` de esforço)*

A partir de `J_i(k)`, testaremos **dois objetivos de treino** para o mini-MLP `f_φ(h_i) ∈ R^4`:
1. **Oráculo Duro (*Cross-Entropy*):**
   - Alvo: `k_i* = argmin_k J_i(k)`
   - Loss: `CE(f_φ(h_i), k_i*)`
2. **Alvos Suaves / Estilo GRPO (*Group-Relative Advantage + KL*):**
   - Ganho relativo comparado a `k = 1` normalizado no grupo `{1, 2, 3, 4}`:
     `A_i(k) = (J_i(1) − J_i(k)) / (std_k(J_i) + ε)`
   - Distribuição alvo suave: `q_i(k) = softmax(−J_i(k) / τ)` (com temperatura `τ`, ex.: `0,10`)
   - Loss: `KL(q_i || softmax(f_φ(h_i)))` — preserva o *quão* melhor `k = 2` foi frente a `k = 1` e `k = 4`, evitando decisões bruscas em empates técnicos.

### 4.4 Dois Regimes de Treinamento do Mini-Modelo (Comparação)
1. **Regime 1 — Pós-treino Separado (LLM congelado, `torch.no_grad()` — padrão inicial):**
   - Usa o checkpoint já treinado da **Variante D** (que já domina `k ∈ {1, 2, 3, 4}`).
   - Roda apenas ~`500–1.000` batches em `no_grad()` no LLM para coletar `(h_i, L_i(1..4))` e faz backprop **somente nos `~50k` parâmetros do mini-MLP** (**~2–4 min na RTX 5060 Ti**!).
   - **Vantagem:** zero risco de desestabilizar o pré-treino do LLM e permite treinar múltiplos perfis `λ` rapidamente sobre o mesmo modelo base.
2. **Regime 2 — Treino Online / Em Paralelo (Multi-`k` *Deep Supervision* no mesmo batch):**
   - No mesmo batch de pré-treino, os mesmos tokens passam por `k ∈ {1, 2, 3, 4}` (ou um subconjunto sorteado com `k = 1` sempre incluído como referência):
     - O **LLM principal** recebe a média das losses de linguagem (`(L_1 + ... + L_k) / m`), o que funciona como um aprendizado normal (e até fortalece a qualidade em todas as profundidades via *deep supervision*);
     - O **mini-MLP** observa `h_i.detach()` + os valores escalares `L_i(1..4).detach()` já calculados e aprende em paralelo a prever `k*` / `q_i(k)` sem jogar gradiente de volta no LLM!
   - **Trade-off:** custo de treino ~`2,5×` maior por step no pré-treino (se avaliar todos os 4 `k` no mesmo batch), por isso começamos validando no **Regime 1 (pós-treino em 3 min)** antes de investir no Regime 2.

### 4.5 Arquitetura, Ativação e Pontos de Acoplamento (*Plug A* vs. *Plug B*)
- **Arquitetura leve (`~49,7k` params) e escolha da ativação:**
  ```text
  h_i.detach() (384) ──► RMSNorm(384) ──► Linear(384, 128) ──► SiLU ──► Linear(128, 4) ──► logits(k=1..4)
  ```
  - **Por que `SiLU` (ou `GELU`) na camada oculta e `Softmax` na saída?** `SiLU` é suave, não sofre de "neurônios mortos" como `ReLU` nem saturação severa como `tanh`, e mantém a mesma família de ativação do restante do Llama; a saída com 4 logits + `Softmax` modela bem decisões multimodais (ex.: quando `k=1` e `k=4` são bons mas `k=3` sofre *overthinking* — algo que uma regressão escalar única não captura!).
  - *(Alternativa opcional para ablação: cabeça escalar contínua `k̂ = 1 + 3·σ(MLP(h_i))` para extrapolar além de `k = 4`.)*
- **Ablação de posição da leitura (`h_i`):**
  - **Plug A (pré-loop, saída da Camada 2 — estilo *MoR Token-Choice*):** prevê `k ∈ {1, 2, 3, 4}` *antes* de entrar no miolo recorrente. **Vantagem:** o modelo já conhece `k` desde a volta 1, mantendo `[t/k, 1/k, k/4]` exato. **Risco:** decide tendo visto apenas 2 camadas.
  - **Plug B (pós-volta 1 — estilo *Think-at-Hard*):** todo token executa a volta 1 obrigatória (`k ≥ 1`) e o mini-MLP lê o estado após a volta 1 (`8` camadas de contexto!) para decidir se para em `k = 1` ou segue até `k = 2, 3, 4`. **Vantagem:** representação muito mais rica para julgar dificuldade, com zero desperdício computacional.
- **Compatibilidade com KV-Cache (`--share-kv`):** com `k` variável por token na mesma sequência, o **First-Loop KV Sharing (`1×` KV-Cache)** evita "buracos" no cache das voltas profundas — unindo as duas ideias de forma natural!

### 4.6 Perfis de Esforço Trocáveis (sem retreinar o LLM!)
Como o LLM fica **100% congelado** no Regime 1, podemos treinar **3 cabeças minúsculas (`~200 KB` cada)** sobre o mesmo modelo base:
- **Modo Econômico (`λ = 0,10`):** alvo médio `k̄ ≈ 1,3–1,5` (rápido, só ativa profundidade extra em tokens claramente difíceis).
- **Modo Equilibrado (`λ = 0,05`):** alvo médio `k̄ ≈ 1,8–2,2` (meta: bater `k = 2` fixo usando o mesmo ou menos compute!).
- **Modo Profundo (`λ = 0,01`):** alvo médio `k̄ ≈ 2,8–3,5` (meta: aproximar-se de `k = 4` fixo economizando nos tokens triviais).

### 4.7 Protocolo de Avaliação Rigoroso (Curva Pareto *Qualidade × `k̄` médio*)
Para provar cientificamente se o mini-MLP realmente aprende a prever dificuldade (e não é só ruído), mediremos **5 políticas** sobre os mesmos batches fixos de `val.bin`:
1. **`k` fixo (`k = 1, 2, 3, 4`):** régua estática de fronteira.
2. **`k` aleatório com o mesmo `k̄` médio:** controle nulo — se o mini-MLP não vencer `k` aleatório com o mesmo `k̄`, não está escolhendo bem *quais* tokens merecem voltas extras.
3. **Confidence Halting (zero treino):** para cedo quando entropia dos logits `< τ_ent` ou `||h_t − h_{t−1}|| / ||h_t|| < ε`.
4. **Variante E — Mini-MLP Custo-Benefício:** *Plug A* vs. *Plug B*, Oráculo Duro vs. *Soft-GRPO*, para `λ ∈ {0,10; 0,05; 0,01}`.
5. **Oráculo `k*`:** teto teórico (mostra quanto ganho real existe disponível na Variante D!).

**Métricas obrigatórias a registrar:** `val_loss`, `val_ppl`, `k̄` médio efetivo, histograma `%` de escolha (`k = 1 / 2 / 3 / 4`), acurácia de predição vs. `k*`, fração de tokens com *overthinking* evitado (`L(4) > L(k*)`), e latência/throughput efetivo.

### 4.8 Resultados Obtidos da Variante E (`327.680` tokens de validação, `50.051` params/cabeça) — Concluída ✅

1. **Diagnóstico do Oráculo e *Latent Overthinking* na Variante D:**
   - Políticas fixas nos mesmos `327.680` tokens: `k=1` = `3,2274` (`ppl 25,21`), `k=2` = `3,1964` (`ppl 24,44`), `k=3` = **`3,1957` (`ppl 24,43`)**, `k=4` = `3,2008` (`ppl 24,55`).
   - **Taxa de *latent overthinking* em `k = 4` (`L(4) > min_k L(k)`):** **`64,73%`** dos tokens!
   - **Teto do Oráculo `k*`:** `3,1126` (`ppl 22,48`, `k̄ = 1,46`) em `λ=0,10`; `3,0927` (`ppl 22,04`, `k̄ = 1,73`) em `λ=0,05`; **`3,0812` (`ppl 21,78`, `k̄ = 2,15`)** em `λ=0,01`!

2. **Descoberta da Rodada 1 (Classificação pura `CE`/`KL` sem balanceamento):**
   - Como `k = 1` domina `46–69%` do oráculo, classificadores `CE`/`KL` sob `argmax` puro colapsaram prevendo `k = 1` em `99–100%` dos tokens.

3. **Solução Bayes-Ótima da Rodada 2 — Regressor de Ganho Esperado (`ΔL̂_k(h) ≈ E[L(k) − L(1) | h]` via Huber loss):**
   - Uma **única cabeça MLP (`50.051` params)** prevê `ΔL̂_2, ΔL̂_3, ΔL̂_4` e, na inferência, escolhe `k̂(h; λ) = argmin_k (ΔL̂_k(h) + λ · (k − 1))` para **qualquer slider contínuo `λ` sem retreinar o LLM!**
   - **Correlação pura com o ganho real `ΔL_2`:** `plugB` (pós-volta 1, `+0,0521`) teve **`+66%` mais sinal preditivo** que `plugA` (pré-loop, `+0,0313`).
   - **Curva Pareto de `plugB_gain_reg` (venceu controle aleatório e esmagou *Confidence Halting* em 9/9 pontos!):**

| Slider `λ` | `k̄` médio | **Mini-MLP (`plugB`)** | Controle Aleatório (mesmo `k̄`) | Δ vs. Aleatório | *Confidence Halting* (mesmo `k̄`) | Δ vs. Conf. Halting | Distribuição (`k=1/2/3/4`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0,060` | `1,044` | **`3,22456`** | `3,22604` | `-0,00148` | `3,22644` | `-0,00188` | `95,6 / 4,4 / 0,0 / 0,0%` |
| `0,040` | `1,250` | **`3,21554`** | `3,21924` | `-0,00370` | `3,22392` | `-0,00838` | `75,2 / 24,7 / 0,1 / 0,0%` |
| **`0,030`** | **`1,499`** | **`3,20716`** | `3,21228` | **`-0,00512`** 🏆 | `3,22076` | **`-0,01360`** | `51,4 / 47,4 / 1,3 / 0,0%` |
| `0,025` | `1,656` | **`3,20304`** | `3,20808` | `-0,00504` | `3,21879` | `-0,01575` | `37,9 / 58,6 / 3,4 / 0,0%` |
| **`0,020`** | **`1,838`** | **`3,19989`** | `3,20433` | `-0,00444` | `3,21643` | **`-0,01654`** 🏆 | `25,1 / 66,4 / 8,3 / 0,3%` |
| `0,015` | `2,056` | **`3,19784`** | `3,20035` | `-0,00251` | `3,21411` | `-0,01627` | `14,2 / 67,4 / 16,9 / 1,5%` |
| `0,005` | `2,715` | **`3,19670`** | `3,19748` | `-0,00078` | `3,20737` | `-0,01067` | `1,8 / 43,3 / 36,6 / 18,4%` |

- **Conclusão científica da Variante E:**
  - **Prova de conceito validada!** Com apenas `50k` parâmetros sobre o LLM congelado, em **`k̄ = 1,50`** (metade das voltas extras entre `k=1` e `k=2`), o **Mini-MLP (`plugB`) capturou `65,3%` de todo o ganho de `k=1 → k=2`** (contra `50%` do aleatório e só `21%` do *Confidence Halting* por entropia — provando na prática que prever ganho marginal de loss supera olhar entropia bruta em **`-0,0165`**!).
  - **Plug B > Plug A** e **Regressor Bayes-Ótimo > Classificador Balanceado** (`3,1967` vs. `3,2031` no mesmo `k̄ ≈ 2,7`).
  - **Limite honesto em `22M`:** em pré-treino de texto geral, o ruído token-a-token limita `corr(ΔL̂_2, ΔL_2)` a `+0,052`, mantendo o melhor ponto do MLP (`3,1967`) empatado com `k = 2/3` fixos (`3,1964 / 3,1957`). Em modelos maiores (`100M+`) ou tarefas de raciocínio/código com maior separação entre `k=1..4`, a mesma arquitetura tende a amplificar esse ganho!

---

## 5. Como reproduzir

```bash
# Variante B (1 adaptador condicionado, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant B --fp8 --optimizer muon

# Variante C (4 adaptadores + Router, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant C --fp8 --optimizer muon

# Variante D (4 adaptadores + Router + k∈{1..4} + x0 + opcional --share-kv)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant D --fp8 --optimizer muon --share-kv
```
