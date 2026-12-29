# Experimento Autoral `muon_gate` — *Spectral-Gated Muon* (`0` VRAM extra)

> **Resumo em 1 frase:** pré-filtro espectral polinomial `X → (1 − β)·X + β·norm((X Xᵀ)^p X)` aplicado ao momentum normalizado **antes** do Newton-Schulz para atenuar a cauda de menores valores singulares **sem SVD, sem `eigh` e sem 1 byte extra de VRAM**.

---

## 0. Onde Estamos Agora *(Painel Rápido)*

| Frente | Protocolo / Código | Status | Achado principal atual |
| :--- | :---: | :---: | :--- |
| **ViT `CIFAR-100`** (`96` runs, RTX 5060 Ti `bf16`) | `v1` *(exploratório)* | ✅ Concluído | `Muon-Gate (1,00)` teve a menor `test_loss` nos 2 regimes (`2,5278` / `3,4979`); empate estatístico em Top-1. |
| **ViT `Tiny ImageNet`** (`64/64` runs, Colab T4 `fp16`) | `v1` *(exploratório)* | ✅ Concluído | Em `0%` (`5` seeds): **`Muon-Gate (1,00)` venceu `5–0` (`+0,24 pp`, `p=0,0066`)** e `4–1` o `EchoMuon`. Em `20%`: empate/LR `1e-3` subótimo por 1 seed. |
| **ViT `Tiny ImageNet v2`** (`40/40`, `10` seeds `100..109` + M2) | `v2` *(confirmatório)* | ✅ Concluído | **`Muon-Gate (1,00)` NÃO confirmou** (`+0,08 pp`, `p=0,485`); **`Muon norm-matched` (M2) venceu em Top-1** (`+0,19 pp`, `9/10`, `p_sign=0,0215`); **`EchoMuon` venceu em `val_loss`** (`−0,0134`, `9/10`, `p=0,0210`). |
| **ViT `Tiny ImageNet v2` Ablação `2×3`** (`20/20`, seeds `100..104`) | `v2` *(ablação)* | ✅ Concluído *(Colab T4 desligada)* | Hierarquia M1 confirmada na mosca: `const50` empate (`44,52%`), `p2_cos` leve queda (`44,33%`), **`const100` colapsa `−5,83 pp` (`38,72%`)**, **`p2_const100` colapsa `−9,01 pp` (`35,53%`, `p<10⁻⁶`)**. |
| **`Llama-Khaos 22M`** (`LR` sweep `24/24`, RTX 5060 Ti `FP8`) | `v1` *(exploratório — **não misturar com `v2`**)* | ✅ Concluído | `Muon` melhorou **`−0,140` nat** de `1e-3 → 8e-3`; no platô (`6e-3..8e-3`), os 3 empatam em `~0,001` nat (`3,388–3,389`). |
| **`Llama-Khaos 22M v2`** (`13/13` sweep + `9/9` multi-seed `1B`) | `v2` *(alinhado `0.00e+00`)* | ✅ Concluído | Em `6.700` steps (`20 tok/param`, `3` seeds `101..103`, `LR=6e-3`): **empate estatístico completo** entre `muon_g0` (**`3,1589 ± 0,0032`**, `185,5k tok/s`), `muon_gate_g100` (`3,1587 ± 0,0042`, `p=0,753`) e `echomuon` (`3,1594 ± 0,0005`, `p=0,801`). |

> **Regra de higiene científica (NUNCA violar ao escrever o artigo):** resultados **`v1` (exploratórios)** e **`v2` (código alinhado / confirmatórios)** ficam em **arquivos JSON separados** e **nunca são misturados na mesma tabela estatística**.

---

## 1. A Hipótese e o Filtro Espectral

O **Muon padrão** aplica Newton-Schulz para equalizar todos os valores singulares da atualização para `~1`. O **`Muon-Gate`** aplica antes um filtro espectral barato (`1` ou `2` multiplicações de matrizes, `0` bytes extras de estado):

$$X_{\text{in}} \;\leftarrow\; \text{norm}\!\left((1 - \beta)\,X + \beta\,\text{norm}\!\left((X X^\top)^p X\right)\right), \qquad p \in \{1, 2\}, \; \beta \in [0, 1].$$

- **Por que nunca usar `β > 1`:** torna `(1 − β) < 0` e inverte o sinal da cauda de chiado.
- **Teste sintético inicial (`64 × 128`: 5 direções fortes, 15 sutis, 44 ruído, `p = 1`):** em `β = 1,0`, o ruído cai `7×` (`0,719 → 0,105`) mantendo sinais fortes (`1,11`) e sutis (`0,86`) ativos. *(Ressalva da auditoria: o teste sintético prova a matemática do operador, mas ainda precisa de validação em gradientes reais — ver Experimento M1 em `v2`.)*

---

## 2. Resultados Exploratórios (`v1`)

> **Aviso de escopo (`v1`):** em visão (`CIFAR-100` e `Tiny ImageNet`), `Muon` e `Muon-Gate` já compartilham a mesma classe de otimizador (controle limpo), mas a `seed = 42` usada na escolha de `LR` entra na média final (tratamos `p-values` como exploratórios). No **LLM `22M` (`v1`)**, uma auditoria revelou divergência de `2,3%–3,1%` na norma do passo 1 em `bf16` entre `GatedMuonOptimizer` (`buf.mul_(mu).add_(g)`) e `torch.optim.Muon` (`buf.lerp_(g, 1 - mu)` + `addmm`) — por isso o duelo definitivo de LLM rodará em **`v2`** com código alinhado.

### 2.1 `ViT 5,2M` em `CIFAR-100` (`96/96` runs, RTX 5060 Ti `bf16`, `3` seeds `42..44`)
Dados brutos: [`vit_cifar100_5060ti_results.json`](vit_cifar100_5060ti_results.json) + [`vit_cifar100_5060ti_echomuon.json`](vit_cifar100_5060ti_echomuon.json).

| Regime | Otimizador | Melhor LR (acc) | Top-1 Acc (`mean ± std`) | Melhor `test_loss` (`4e-3`) | Tempo/run | VRAM extra |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0%` ruído** | `Muon (0,00)` | `2e-3` | `57,75 ± 0,35%` | `2,5577 ± 0,0147` | `189s` | `0` |
| **`0%` ruído** | `Muon-Gate (0,50)` | `2e-3` | `57,98 ± 0,10%` *(+0,24 pp, `p=0,33`)* | `2,5819 ± 0,0115` | `190s` | `0` |
| **`0%` ruído** | **`Muon-Gate (1,00)`** | `2e-3` | `57,90 ± 0,35%` *(+0,16 pp, `p=0,70`)* | **`2,5278 ± 0,0322`** 🏆 | `189s` | **`0`** |
| **`0%` ruído** | `EchoMuon (1,00)` | `4e-3` | **`58,07 ± 0,13%`** 🏆 *(+0,32 pp, `p=0,13`)* | `2,5494 ± 0,0132` | `203s` | `+100%` (M2) |
| **`20%` ruído** | `Muon (0,00)` | `2e-3` *(`4e-3`: `44,23%`)* | `44,61 ± 0,82%` | `3,5432 ± 0,0217` | `186s` | `0` |
| **`20%` ruído** | `Muon-Gate (0,50)` | `4e-3` | `44,54 ± 0,34%` *(−0,07 pp, `p=0,89`)* | `3,5215 ± 0,0200` *(`p=0,012`)* | `188s` | `0` |
| **`20%` ruído** | **`Muon-Gate (1,00)`** | `4e-3` | `44,72 ± 0,07%` *(+0,10 pp; +0,49 @ `4e-3`)* | **`3,4979 ± 0,0225`** 🏆 | `188s` | **`0`** |
| **`20%` ruído** | `EchoMuon (1,00)` | `4e-3` | **`45,07 ± 0,36%`** 🏆 *(+0,45 pp; +0,84 @ `4e-3`)* | `3,5122 ± 0,0428` | `198s` | `+100%` (M2) |

### 2.2 `ViT 4,8M` em `Tiny ImageNet-200` (`6.000` steps, Colab T4 `fp16`, `5` seeds `42..46`)
Dados brutos: [`tiny_imagenet_t4_results.json`](tiny_imagenet_t4_results.json) (todos os 4 métodos deram `NaN` em `LR = 8e-3` e tiveram ótimo interior unânime em `LR = 2e-3`).

| Regime | Otimizador | Top-1 Acc (`5` seeds) | Δ vs. `Muon` *(exploratório)* | `val_loss` | Tempo/run | VRAM extra |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`0%` ruído** | `Muon` | `44,63 ± 0,25%` | — | `2,4021` | `275s` | `0` |
| **`0%` ruído** | `Muon-Gate (0,50)` | `44,48 ± 0,26%` | `−0,16 pp` (`t=−2,44`, `p=0,071`) | `2,4015` | `302s` | `0` |
| **`0%` ruído** | **`Muon-Gate (1,00)`** | **`44,87 ± 0,29%`** 🏆 | **`+0,24 pp` (`5–0`, `t=+5,19`, `p=0,0066`)** | **`2,3960`** 🏆 | `302s` *(+9,8%)* | **`0`** |
| **`0%` ruído** | `EchoMuon` | `44,70 ± 0,41%` | `+0,07 pp` (`t=+0,60`, `p=0,584`) | `2,3998` | `315s` *(+14,7%)* | `+100%` (M2) |
| **`20%` ruído** | `Muon` *(`2e-3`)* | `38,79 ± 0,26%` | — | **`2,7588`** | `276s` | `0` |
| **`20%` ruído** | `Muon-Gate (0,50)` *(`2e-3`)* | **`38,86 ± 0,56%`** | `+0,07 pp` (`t=+0,45`, `p=0,676`) | `2,7655` | `304s` | `0` |
| **`20%` ruído** | `Muon-Gate (1,00)` *(`1e-3`)* | `38,50 ± 0,53%` | `−0,30 pp` (`t=−1,86`, `p=0,137`) | `2,7842` | `304s` | `0` |
| **`20%` ruído** | `EchoMuon` *(`1e-3`)* | `38,64 ± 0,33%` | `−0,15 pp` (`t=−1,52`, `p=0,202`) | `2,7683` | `315s` | `+100%` (M2) |

- **Auditoria independente confirmada:** mesmo removendo a `seed = 42` em `noise = 0%`, as 4 seeds inéditas (`43..46`) mantêm **`+0,228 pp` (`4–0`)** para `Muon-Gate (1,00)` vs. `Muon` (mas no teste exato de sinais com `n = 5`, `p = 0,0625` → por isso disparamos o confirmatório `v2` com `10` seeds novas!). Em **`noise = 20%`**, a escolha em 1 seed (`42`) puxou `g100` e `EchoMuon` para `LR = 1e-3` (onde `val_loss` foi pior que `2e-3`) — nenhum método bateu `Muon` de forma significativa em `20%` ruído na `v1`. *(Nota prática: em `noise = 20%, LR = 8e-3`, `EchoMuon` chegou a disparar `_LinAlgError` no `torch.linalg.eigh` de matriz mal-condicionada, exigindo guarda `try/except`, enquanto `Muon-Gate` não usa `eigh`.)*

### 2.3 `Llama-Khaos 22M` (`10` camadas puras `FP8`, eval `BF16` — `v1` exploratório, `seed = 42`)
Dados brutos: [`llm_22m_validation.json`](llm_22m_validation.json) (`2.000` steps = `131M` tokens = `6 tok/param`).

| `LR` | `Muon` (`torch.optim.Muon`, `184k tok/s`) | `Muon-Gate (0,50)` (`v1`, `177k tok/s`) | `EchoMuon` (`176k tok/s`, `+80 MB`) |
| :---: | :---: | :---: | :---: |
| `8,0e-4` | `3,58460` | `3,58410` | `3,59107` |
| `1,0e-3` *(padrão antigo)* | `3,52907` | `3,52768` | `3,53093` |
| `1,5e-3` | `3,45931` | `3,45896` | `3,45950` |
| `2,0e-3` | `3,42785` | `3,43163` | `3,42779` |
| `3,0e-3` | **`3,40066`** | `3,40205` | `3,40155` |
| `4,0e-3` | **`3,39229`** | `3,39692` | `3,39428` |
| `6,0e-3` | `3,39053` | `3,38925` *(ótimo `v1` Gate 0,5)* | **`3,38819`** |
| `8,0e-3` | `3,38913` *(ótimo `v1` Muon)* | `3,39726` *(subiu — fim do "U")* | **`3,38802`** *(ppl `29,61`)* |

- **Principal achado prático da `v1` (`24/24` runs fechados) no LLM:** acertar o `LR` do `Muon` (`1,0e-3 → 6,0e-3..8,0e-3`) derrubou **`−0,140` nat** (`3,5291 → 3,3891`). No platô ótimo (`6e-3..8e-3`), os 3 otimizadores ficaram separados por apenas **`~0,001` nat** (`3,3880` vs. `3,3891` vs. `3,3893`) — margem que só faz sentido avaliar com código alinhado (`v2`), incluindo `Muon-Gate (1,00)` e múltiplas seeds inéditas (`101..103`). *(Ver também os testes anteriores da Fase 1/2A no Mini-Lab em `lr = 1,0e-3`, onde `Muon-Gate 0,50` marcou `3,1759` vs. `3,1842` no `looped_k2` e `Muon-Gate 1,00` marcou `3,2171` vs. `3,2287` no `depth_rnn`.)*

---

## 3. Protocolo Corrigido & Confirmatório (`v2` — Pós-Auditoria)

Todas as execuções abaixo são **redefinidas sob código corrigido** e gravadas em **arquivos `v2` separados**, sem reutilizar `seed = 42` nem misturar com `v1`:

### 3.1 Correções de engenharia aplicadas para `v2` (✅ concluídas e validadas em CPU!)
1. **Paridade bit-a-bit (`0.00e+00`) do `MuonGateOptimizer` e `EchoMuonOptimizer` ([`experiments/common.py`](../common.py)):**
   - Alinhados linha por linha com `torch.optim._muon.py` (`buf.lerp_(g, 1 - mu)`, `g.lerp(buf, mu)`, `torch.addmm`, `norm().clamp(min=eps)`), validados em CPU (`64×128` e `384×1024`, `5` passos consecutivos): diferença relativa **`0.00e+00`** em `β = 0` (`pytest`: `46 passed`).
   - [`bench_llm_sweep.py`](bench_llm_sweep.py) atualizado para gravar separadamente em **`llm_22m_v2_validation.json`**, com suporte a `muon_g0`, `torch_muon`, `muon_gate_g50`, `muon_gate_g100`, `muon_norm_matched`, `const50/100`, `p2_cos/const100` e `echomuon`.

### 3.2 Experimento M1 — SNR Real & Fronteira de Pareto (Alinhamento × Rank Efetivo) (✅ concluído no `Khaos 22M`!)
Medido em `70` matrizes 2D reais do `Llama-Khaos 22M` ([`probe_gradient_snr.py`](probe_gradient_snr.py), `8` lotes independentes de `8.192` tokens, JSONs `m1_snr_llm22m_*.json`):

| Estágio do `Khaos 22M` | Acordo Top 10% (`r_i`) | Razão `σ(Top10)/σ(Cauda)` | `Muon` *(Cos / **Rank**)* | `g50` *(Cos / **Rank**)* | **`g100, s³`** *(Cos / **Rank**)* | `g100, s⁵` *(Cos / **Rank**)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`step 0`** *(início)* | **`+0,1302`** | `792,9×` | `0,109` / **`270,6`** | `0,102` / `262,6` | `0,221` / **`40,8`** ⚠️ | `0,250` / **`12,0`** 🔴 |
| **`step 2.000`** *(`Muon`)* | `+0,0068` | `43,4×` | `0,007` / **`299,6`** | `0,007` / `295,6` | `0,020` / **`100,3`** | `0,031` / `21,2` 🔴 |
| **`step 6.700`** *(`Muon`)* | `+0,0087` | `32,1×` | `0,003` / **`300,8`** | `0,003` / `297,0` | **`0,009` / `119,4`** ✅ | `0,022` / `29,3` 🔴 |
| **`step 6.700`** *(`AdamW`)* | `+0,0058` | `30,8×` | `0,006` / **`301,7`** | `0,006` / `298,4` | **`0,013` / `151,5`** ✅ | `0,029` / `50,3` 🔴 |

- **3 achados mecanísticos diretos:** (1) no `step 0`, o sinal é `~15×` mais forte e `β=1` colapsa o rank (`271 → 41`), justificando o *cosine schedule* (`0 → 1`); (2) `β = 0,50` praticamente não altera nem o rank (`301 → 297`) nem o alinhamento (`0,0033 → 0,0032`), explicando por que só `β → 1,0` produz efeito real; (3) `s⁵` (`p = 2`) derruba o rank efetivo para `12–29` (previsão falsificável de risco de colapso de rank a testar na grade `2 × 3`).

### 3.3 Confirmatório Blindado + Controle M2 no `Tiny ImageNet-200` (`v2` — ✅ `40/40` concluído!)
Dados brutos: [`tiny_imagenet_v2_confirmatory.json`](tiny_imagenet_v2_confirmatory.json) (`LR = 2e-3` pré-registrado, `noise = 0%`, **`10` seeds 100% inéditas `100..109`**, pareadas):

| Otimizador | Top-1 Acc (`10` seeds) | Δ Acc vs. `Muon` *(IC 95%)* | `t` / `p` (Acc) | Vitórias / `p_sign` | `val_loss` (`Δ` vs. `Muon`) | `p` (Loss) | Tempo/run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Muon` *(baseline)* | `44,63 ± 0,37%` | — | — | — | `2,4111 ± 0,0149` | — | `271,6s` |
| `Muon-Gate (1,00)` | `44,71 ± 0,31%` | `+0,083 pp` `[−0,175, +0,341]` | `+0,73` / `0,4846` | `6/10` (`0,7539`) | `2,4049` *(−0,0062)* | `0,1661` | `297,6s` |
| **`Muon Norm-Matched` (M2)** | **`44,82 ± 0,31%`** 🏆 | **`+0,190 pp`** `[−0,046, +0,426]` | `+1,82` / `0,1014` | **`9/10` (`0,0215`)** | `2,4044` *(−0,0066, `9/10`)* | **`0,0267`** | `411,3s` |
| **`EchoMuon`** | `44,65 ± 0,33%` | `+0,026 pp` `[−0,269, +0,321]` | `+0,20` / `0,8466` | `6/10` (`0,7539`) | **`2,3976`** *(−0,0134, `9/10`)* 🏆 | **`0,0210`** | `310,9s` |

- **Veredito científico do Confirmatório + M2 (refutação limpa da hipótese direcional `X³`):**
  1. **Não-replicação do `v1`:** o `+0,24 pp` (`5–0`, `p = 0,0066`) da rodada exploratória em `5` seeds **não se sustentou** em `10` seeds inéditas (`+0,083 pp`, `p = 0,4846`).
  2. **O controle M2 (`muon_norm_matched`) explicou o mecanismo:** mantendo as direções puras do `Muon` e copiando apenas a **contração escalar da norma** de `Muon-Gate (1,00)`, o `Muon Norm-Matched` **venceu o `Muon` em `9/10` seeds** tanto em Top-1 (`+0,190 pp`, `p_sign = 0,0215`) quanto em `val_loss` (`−0,0066`, `p = 0,0267`), **e ainda superou o próprio `Muon-Gate (1,00)`** em `+0,107 pp` (`6/10` Acc, `7/10` Loss). Conclusão direta: o pequeno ganho vinha de **redução efetiva do tamanho do passo no final do treino**, enquanto a filtragem espectral direcional `X³` (perda de rank efetivo medida no M1) custava ~`0,11 pp` de qualidade.
  3. **`EchoMuon` brilha em calibração (`val_loss`), não em Top-1:** em Top-1 empatou com `Muon` (`+0,026 pp`, `p = 0,8466`), mas atingiu a **melhor `val_loss` dos 4 métodos (`2,3976`, `−0,0134`, `9/10`, `p = 0,0210`)**, inclusive `−0,0072` abaixo do `Muon-Gate (1,00)` (`8/10`, `p = 0,0565`), confirmando que gating por concordância cross-timescale preserva melhor o rank/log-likelihood do que corte por magnitude `X³`.

### 3.4 Ablação Espectral `2 × 3` no `Tiny ImageNet-200` (`v2` — ✅ `20/20` concluído, Colab T4 desligada!)
Dados brutos: [`tiny_imagenet_v2_ablation.json`](tiny_imagenet_v2_ablation.json) pareado nas mesmas `5` seeds inéditas (`100..104`, `LR = 2e-3`, `noise = 0%`) com [`tiny_imagenet_v2_confirmatory.json`](tiny_imagenet_v2_confirmatory.json):

| Variante (`seeds 100..104`, `LR = 2e-3`) | Top-1 Acc (`5` seeds) | Δ Acc vs. `Muon` (`t` / `p`) | `val_loss` (`Δ` vs. `Muon`) | Leitura mecanística (M1 + M2) |
| :--- | :---: | :---: | :---: | :--- |
| **`Muon Norm-Matched` (M2)** | **`44,86 ± 0,24%`** 🏆 | **`+0,32 pp`** (`5/5`, `p=0,0199`) | `2,4099` *(−0,0022)* | Contração escalar pura sem cortar rank |
| `EchoMuon` | `44,55 ± 0,35%` | `+0,01 pp` (`4/5`, `p=0,9720`) | **`2,4039`** *(−0,0081)* 🏆 | Melhor calibração (`val_loss`), empate Top-1 |
| `Muon` *(baseline)* | `44,54 ± 0,26%` | — | `2,4121` | Rank efetivo cheio (`~300`) |
| `Muon-Gate p=1, const (0,5)` | `44,52 ± 0,30%` | `−0,03 pp` (`3/5`, `p=0,8239`) | `2,4255` *(+0,0134)* | M1 previu: `β=0,5` quase não muda rank (`297`) |
| `Muon-Gate p=1, cos (0→1, s³)` | `44,51 ± 0,24%` | `−0,03 pp` (`2/5`, `p=0,8796`) | `2,4082` *(−0,0038)* | Cosseno evita colapso inicial, mas empata |
| `Muon-Gate p=2, cos (0→1, s⁵)` | `44,33 ± 0,29%` | `−0,21 pp` (`2/5`, `p=0,2245`) | `2,4101` *(−0,0020)* | `s⁵` no fim já começa a podar sinal útil |
| **`Muon-Gate p=1, const (1,0, s³)`** | **`38,72 ± 0,38%`** 🔴 | **`−5,83 pp`** (`0/5`, `t=−31,5`, `p<10⁻⁵`) | `2,6003` *(+0,1883)* | **Colapso de rank inicial** (M1: `271 → 41`) |
| **`Muon-Gate p=2, const (1,0, s⁵)`** | **`35,53 ± 0,50%`** 🔴 | **`−9,01 pp`** (`0/5`, `t=−61,2`, `p<10⁻⁶`) | `2,7506` *(+0,3385)* | **Colapso catastrófico** (M1: `271 → 12`) |

- **Veredito da matriz `2 × 3`:** acelerar a atenuação (`const100` ou `p = 2`) **piora monotonicamente** a performance, seguindo exatamente a ordem de rank efetivo no `step 0` prevista pelo Experimento M1 (`rank ≈ 300 → 44,5%`, `rank = 41 → 38,7%`, `rank = 12 → 35,5%`). O *cosine schedule* salva o modelo do colapso (`+5,8 pp` em `p=1` e `+8,8 pp` em `p=2`), mas não gera vantagem líquida sobre o `Muon` — encerrando a investigação de visão na Colab T4 (sessão `tiny_t4` encerrada).

### 3.5 Validação `v2` no `Llama-Khaos 22M` (`llm_22m_v2_validation.json` — ✅ `13/13` sweep + `9/9` multi-seed concluídos!)

| `LR` (`2.000` steps, `seed = 42`, `BF16` limpo) | `muon_g0` (`3,38 GiB`, `180k tok/s`) | `muon_gate_g100` (`3,38 GiB`, `180k tok/s`) | **`echomuon`** (`3,46 GiB`, `182k tok/s`) |
| :---: | :---: | :---: | :---: |
| `4,0e-3` | `3,39364` | `3,39423` *(+0,00059)* | **`3,39357`** *(−0,00007)* |
| **`6,0e-3`** *(ótimo interior unânime)* | `3,38894` | `3,39002` *(+0,00108)* | **`3,38487`** *(−0,00407 🏆)* |
| `8,0e-3` | `3,39300` | `3,39519` *(+0,00219)* | **`3,38691`** *(−0,00609 🏆)* |

- **Ablação completa `1A` em `LR = 6,0e-3` (`2.000` steps = `6 tok/param`, `seed = 42`, `BF16` limpo):** `echomuon` **`3,38487`** (`−0,00407`) < `muon_gate_p2_cos` `3,38856` (`−0,00038`) < `muon_g0` `3,38894` < `muon_norm_matched` `3,38935` (`+0,00041`) < `muon_gate_g100` `3,39002` (`+0,00108`) < `muon_gate_g50` `3,39054` (`+0,00160`) ≪ **`muon_gate_const100` `3,45768` (`+0,06874` 🔴 — confirmando empiricamente o colapso de rank inicial previsto pelo M1!)**.

- **Etapa 2 (`1B` — ✅ `9/9` concluídos em `6.700` steps = `439M` tokens = `20 tok/param`, `LR = 6,0e-3`, `3` seeds inéditas `101..103`):**

| Otimizador (`6.700` steps, `LR = 6e-3`) | `s=101` | `s=102` | `s=103` | Média ± σ (`BF16`) | PPL | Δ vs. `Muon` (`t` / `p`) | Throughput | VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muon` (`muon_g0`)** | `3,15878` | `3,16220` | `3,15583` | **`3,15894 ± 0,00319`** | `23,55` | — | **`185,5k tok/s`** (`39,6m`) | **`3,38 GiB`** |
| **`Muon-Gate (1,00)`** | `3,15844` | `3,16308` | `3,15464` | **`3,15872 ± 0,00423`** | `23,54` | `−0,00022` (`2/3`, `t=−0,36`, `p=0,753`) | `182,4k tok/s` (`40,2m`) | `3,38 GiB` |
| **`EchoMuon`** | `3,15973` | `3,15961` | `3,15889` | **`3,15941 ± 0,00045`** | `23,56` | `+0,00047` (`1/3`, `t=+0,29`, `p=0,801`) | `181,7k tok/s` (`40,3m`) | `3,46 GiB` |

- **Veredito definitivo no LLM `22M` (estudo `Muon-Gate` encerrado!):**
  1. **A vantagem precoce do `EchoMuon` desapareceu no horizonte Chinchilla (`20 tok/param`):** em `6 tok/param` (`2.000` steps), `EchoMuon` liderava por `−0,00407` nat; em `20 tok/param` (`6.700` steps), empatou com o `Muon` (`+0,00047` nat, `p = 0,801`, embora com variância `~7×` menor entre seeds: `±0,00045` vs. `±0,00319`). Esse decaimento com o horizonte replica independentemente em pt-BR o mesmo fenômeno relatado em Mastromichalakis (2026) no FineWeb.
  2. **`Muon-Gate (1,00)` empata com `Muon` (`−0,00022` nat, `p = 0,753`) custando `−1,7%` de throughput** — sem ganho líquido.
  3. **O verdadeiro ganho prático para a `Khaos-v2` veio do tuning de `LR` do `Muon` (`1e-3 → 6e-3`):** derrubou a `val_loss` do `Llama 22M` puro (`10` camadas) de **`3,20709` (`ppl 24,71`) → `3,15894` (`ppl 23,55`, `−0,04815` nat!)** rodando a **`185,5k tok/s`** — superando inclusive o antigo `Looped k=2` (`16` camadas lógicas, `3,1759`)!
  4. **Decisão de engenharia & critério de corte:** encerramos a linha `Muon-Gate` com rigor completo (`250+` runs entre `v1` e `v2`, M1, M2, `2×3` e `LLM 22M` em `20 tok/param`), **não desperdiçamos `20–30h` de GPU em `FineWeb-Edu 124M`**, adotamos **`torch.optim.Muon` tunado (`LR = 6e-3`)** como otimizador padrão do projeto `Khaos`, e liberamos a RTX 5060 Ti para a **Fase 2A do `routed_loop`**.

---

## 4. Posicionamento na Literatura & Plano de Repositório Dedicado

- **Referência direta:** *EchoMuon: Cross-Timescale Gating in Muon, and the Learning-Rate Confound in Gated Optimizers* (Mastromichalakis, 2026) — usa 2º buffer de momentum (`+100%` estado 2D) + `eigh` periódico. Na auditoria oficial (`1.815` runs), o ganho do EchoMuon em LLM (FineWeb) desapareceu em `0,9 tok/param` (`−0,003` nats), concentrando-se em visão (`Tiny ImageNet`). Nosso `Muon-Gate` ataca o mesmo problema espectral com **`0` bytes extras de VRAM**.
- **Repositório independente pós-`v2` (`~/spectral-gated-muon`):** somente após fechar a bateria `v2`, empacotar em repo público dedicado (`src/spectral_muon/`, `benchmarks/`, `results/` com separação explícita `v1_exploratory/` e `v2_confirmatory/`, `scripts/` de tabelas/figuras vetoriais e `paper/main.tex` + `main.pdf`), visando **Preprints.org / arXiv (`cs.LG`)**, **TMLR**, **workshops `OPT` (ICLR/ICML/NeurIPS)** ou **BRACIS/ENIAC**.
