# Experimento Autoral `muon_gate` — *Noise-Gated Muon* com *Cosine Gate Schedule*

> **Resumo em 1 frase:** Nossa hipótese original nascida no Mini-Lab: usar **Muon 100% puro** durante o warmup (`gate = 0`) e, conforme o `lr` entra no *cosine decay*, ativar suavemente um **Noise Gate espectral cúbico** (`X → (1 − β)X + β·norm(X Xᵀ X)`) antes do Newton-Schulz para silenciar a cauda de chiado estatístico dos mini-lotes sem precisar de SVD nem memória extra!

---

## 1. A Hipótese *(Analogia do Equalizador + Noise Gate)*

- O **Muon padrão** equaliza **todas** as direções singulares da matriz de correção (`384 × 1.024`) para o mesmo volume (`1`). Isso acelera muito o aprendizado das direções sutis, mas também amplifica o **chiado puro de amostragem** (menores valores singulares da cauda do espectro) até volume `1` — especialmente na reta final do treino, quando a `loss` já está baixa e o gradiente é mais ruidoso.
- **Nossa proposta (`Muon-Gate`):**
  1. **Fase de Warmup (`steps 0..200`, enquanto o `lr` sobe):** `gate_beta = 0,0` → **Muon 100% puro** (matematicamente idêntico ao `torch.optim.Muon`!), explorando todas as direções no máximo.
  2. **Fase de *Cosine Decay* (`steps 200..6.700`, enquanto o `lr` desce):** `gate_beta` sobe suavemente em curva cosseno de **`0,0 → 1,0`**, misturando o momentum normalizado `X` com o seu termo cúbico re-normalizado `norm((X Xᵀ) X)` (que transforma cada valor singular $s \mapsto s^3$, suprimindo a cauda de chiado antes de entrar nos 5 passos de Newton-Schulz!).

### Validação espectral (SVD sintético `64 × 128`: 5 fortes, 15 sutis, 44 chiado)

Medimos na prática o efeito de `beta` nos valores singulares de saída do Newton-Schulz (e provamos paridade `max_diff = 2.65e-05` entre `beta = 0.0` e `torch.optim.Muon`!):

| `gate_beta` | Sinal forte (`top 5`) | Sinal sutil (`6..20`) | Chiado (`últimos 20`) | Efeito |
| :---: | :---: | :---: | :---: | :--- |
| `0,00` *(Muon puro)* | `1,072` | `0,777` | `0,719` | Chiado quase igual ao sinal |
| `0,90` | `1,117` | `0,792` | `0,337` | Chiado cai pela metade |
| `0,95` | `1,114` | `0,775` | `0,197` | Chiado `4×` menor que o sinal |
| **`1,00`** | **`1,112`** | **`0,855`** | **`0,105`** | **Chiado `7×` silenciado, sinal sutil intacto!** |

## 2. Resultados Empíricos no Mini-Lab `22M`

### Fase 1 — Duelo pareado `gate_max = 1,00` vs. `Muon` padrão (`6` arquiteturas, `seed = 42`)

| # | Arquitetura / Precisão | `Muon` padrão | `Muon-Gate (1,00)` | Delta (`Gate − Muon`) | Vencedor |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | `baseline` (`bf16`, 10L) | `3,2035` | **`3,2019`** | `-0,0016` | `Muon-Gate` |
| 2 | `x0_skip` (`FP8`, 10L) | **`3,2087`** | `3,2115` | `+0,0028` | `Muon` |
| 3 | `looped_k2 + x0_skip` (`FP8`, 16L) | **`3,1842`** | `3,1866` | `+0,0025` | `Muon` |
| 4 | `residual_2nd` (`FP8`, 10L) | `3,2113` | **`3,2089`** | `-0,0025` | `Muon-Gate` |
| 5 | `depth_rnn` (`FP8`, 10L + GRU) | `3,2287` | **`3,2171`** | **`-0,0117`** | **`Muon-Gate`** |
| 6 | `nvfp4` (4 bits Blackwell, 10L) | **`3,2887`** | `3,2905` | `+0,0019` | `Muon` |

**Diagnóstico de curva da Fase 1:** em `looped_k2 + x0_skip`, o `Muon-Gate` estava **vencendo em todos os checkpoints até o step `4.500`** (`gate_beta <= 0,45`), perdendo apenas quando `gate_beta` subiu de `0,75 → 1,00` (apagando direções sutis úteis nos últimos `1.500` steps).

### Fase 2A — Calibração cirúrgica **`gate_max = 0,50`** *(sempre preserva ≥ 50% de `X`)*

| Arquitetura (`FP8`, `seed = 42`) | `Muon` padrão | `Muon-Gate (1,00)` | **`Muon-Gate (0,50)`** | Delta vs. `Muon` |
| :--- | :---: | :---: | :---: | :---: |
| **`looped_k2 + x0_skip`** (16L) | `3,1842` | `3,1866` | **`3,1759`** 🥇 *(ppl `23,95`)* | **`-0,0083`** ✅ |
| **`x0_skip`** (10L) | `3,2087` | `3,2115` | **`3,2079`** *(melhor 10L FP8)* | `-0,0009` *(empate técnico)* |
| **`depth_rnn`** (10L + GRU) | `3,2287` | **`3,2171`** (`-0,0117`) | `3,2337` | `+0,0050` *(rede ruidosa pediu `1,00`!)* |

### Fase 2B (Parcial — Colab T4, `33/72` runs concluídos antes do limite de sessão) — `ViT 5,2M` em `CIFAR-100` limpo (`noise = 0,0`)

Rodado em `fp16 + GradScaler` com grade independente de `LR` × `3` seeds pareadas (`42, 43, 44`; JSON salvo e retomável em [`vit_cifar100_partial_33runs.json`](vit_cifar100_partial_33runs.json)):

| Otimizador | `lr = 5e-4` | `lr = 1e-3` | `lr = 2e-3` | `lr = 4e-3` |
| :--- | :---: | :---: | :---: | :---: |
| **`Muon (0,00)`** | `52,56 ± 0,68%` (`3,216`) | `56,24 ± 0,07%` (`2,875`) | `57,74 ± 0,13%` (`2,657`) | `57,79 ± 0,44%` (`2,536`) |
| **`Muon-Gate (0,50)`** | `52,45 ± 0,44%` (`3,199`) | `55,80 ± 0,27%` (`2,900`) | `57,89 ± 0,14%` (`2,646`) | `57,71 ± 0,23%` (`2,567`) |
| **`Muon-Gate (1,00)`** | `52,27 ± 0,38%` (**`3,154`**) | `55,93 ± 0,10%` (**`2,838`**) | **`58,11 ± 0,30%` 🏆 (`2,599`)** | *(pendente: runs `34..72`)* |

- **Leitura honesta:** `Muon-Gate (1,00)` derrubou a `test_loss` em todos os 3 LRs (`-0,062`, `-0,037`, `-0,058`) e superou o `Muon` em `+0,37%` no mesmo `lr=2e-3` (`+0,32%` sobre o melhor `Muon` em `4e-3`, ainda dentro de `~1σ` com `n=3`). Faltam `lr=4e-3` e os `36` runs com **`20%` de ruído** (`34..72`) para teste estatístico definitivo!

---

## 3. Posicionamento na Literatura — Nosso `Muon-Gate` vs. `EchoMuon`

O preprint ***EchoMuon: Cross-Timescale Gating in Muon, and the Learning-Rate Confound in Gated Optimizers*** (Stamatis Mastromichalakis, agosto/2026) ataca exatamente a mesma fraqueza do `Muon` padrão (amplificação uniforme da cauda de ruído singular pelo Newton-Schulz), mas por um mecanismo completamente diferente:

| Dimensão | **EchoMuon** *(Mastromichalakis, 2026)* | **Nosso `Muon-Gate` (Spectral-Gated Muon)** |
| :--- | :---: | :---: |
| **Mecanismo de filtro** | Eco temporal via 2º buffer de momentum mais lento | Pré-filtro espectral cúbico `(1 - β)X + β·norm(X Xᵀ X)` |
| **Onde atua** | **Depois** do Newton-Schulz (contração `0,1..1,0`) | **Antes** do Newton-Schulz (com *cosine schedule* `0 → β_max`) |
| **Memória extra de estado (VRAM)** | +1 buffer de momentum inteiro | **`0 bytes`** ✅ |
| **Overhead de tempo por step** | `+13%` a `+22%` | **`+2%` a `+4,5%`** ✅ |
| **Escala testada no paper** | ViT 6L (CIFAR/TinyImageNet) e LLMs até `162M` (FineWeb) | Mini-Lab Llama `22M` (pt-BR); `100M+` planejado |

### Lição metodológica crítica do EchoMuon (*"The Learning-Rate Confound"*)
O paper mostra que otimizadores com *gating* atuam como contração e **deslocam o `LR` ótimo**:
- Em `LR` `2×` alto demais, o *gated* sofre **`~3,7×` menos** que o Muon padrão;
- Em `LR` `2×` baixo demais, sofre **`~1,6×` mais**;
- Escolher `LR` em 1 única seed pode inverter resultados! Logo, qualquer comparação publicável precisa tunar o `LR` de **cada** otimizador separadamente e avaliar com múltiplas seeds.

---

## 4. Protocolo de Validação para Eventual Publicação

Para saber se o nosso **Spectral-Gated Muon (`Muon-Gate`, `gate_max = 0,50`)** tem ganho estatisticamente sólido e publicável (sem *cherry-picking* e sem *LR confound*):

1. **Estágio 1 — Grade de `LR` × `3` seeds no Mini-Lab `22M` (`pt-BR`):**
   - Arquitetura limpa (`Llama 10L FP8` e/ou `Looped k=2 FP8`);
   - Varrer `LR ∈ {8e-4, 1,0e-3, 1,3e-3, 1,6e-3}` para **`Muon`** e para **`Muon-Gate (0,50)`** independentemente;
   - Comparar **cada otimizador no seu próprio melhor `LR`** em **`3` seeds pareadas (`42, 43, 44`)**, reportando média ± desvio-padrão em *nats* (`val_loss`), tempo de parede (`tok/s`) e teste pareado.
2. **Estágio 2 — Prova de escala (`~100M`–`150M` parâmetros):**
   - Validar em 1–2 seeds no nosso **`llama-khaos-0.1-br` (`100M`, `2B` tokens)** se a vantagem sobrevive (ou cresce, como a teoria de matrizes mais largas sugere!) ao multiplicar os parâmetros por `5×`.
3. **Estágio 3 — Benchmark externo reprodutível (fora do nosso corpus pt-BR):**
   - **LLM padrão da comunidade:** GPT/Llama pequeno em **FineWeb** (ou `modded-nanogpt` / FineWeb-10B) para que qualquer pesquisador consiga reproduzir e comparar direto com `Muon`, `AdamW` e `EchoMuon`;
   - **Domínio ruidoso (visão — super barato!):** ViT compacto em **CIFAR-10 / CIFAR-100** (limpo e com `20%` de ruído de rótulo, ~2 min por run na RTX 5060 Ti!), onde `5–8` seeds pareadas testam diretamente a hipótese de robustez ao ruído!

---

## 5. Como rodar

```bash
# Comparação direta contra `muon` (bf16 puro ou FP8, com gate_max configurável)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/muon_gate/run.py --fp8 --gate-max 0.5
```
