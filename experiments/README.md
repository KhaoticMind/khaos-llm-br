# Mini-Lab `~22M` — Experimentos Arquiteturais Controlados (`experiments/`)

Bancada rápida e cientificamente controlada para testar ideias arquiteturais de 2024–2026 na **RTX 5060 Ti (16 GB)** antes de escalar para uma futura `v2`!

## 1. Contrato de Comparação Justa (`experiments/common.py`)

Todos os experimentos abaixo compartilham **exatamente** as mesmas condições:
- **Base de arquitetura:** `hidden_size = 384`, `intermediate_size = 1.024`, `10` camadas físicas, `6 Q / 2 KV` (`head_dim = 64`), `vocab_size = 16.384`, `max_seq_len = 1.024` → **`22.028.160` parâmetros (`22,03M`)**.
- **Orçamento fixo de dados:** **`6.700` steps** × `65.536` tok/step = **`439,1M` tokens** (~`20×` Chinchilla) sobre os mesmos `train.bin` e `val.bin` da `v1.0.0`.
- **Mesma `seed = 42`**, mesmo otimizador (`AdamW`, `max_lr = 1e-3`, warmup `200`, cosine decay até `1e-4`), e avaliação sempre nos **mesmos lotes fixos** de `val.bin`.
- Cada experimento salva `metrics.jsonl` e `summary.json` dentro de `experiments/<nome>/` (versionados no Git para auditoria), enquanto `best.pt` e `train.log` ficam em `checkpoints/experiments/<nome>/` (fora do Git).

---

## 2. Como calculamos o **Score do Mini-Lab** *(quanto maior, melhor)*

Para resumir **qualidade, velocidade e memória** em um único índice objetivo — onde o **`baseline` vale sempre `100,0`** e **`val_loss` manda no placar** — usamos `compute_khaos_score()` em [`experiments/common.py`](common.py):

```text
Score = 100
      × exp(val_loss_base − val_loss_exp) ^ 1.50    ← Qualidade (razão de perplexidade)
      × (tok_s_exp / tok_s_base)          ^ 0.20    ← Velocidade de treino
      × (vram_base / vram_exp)            ^ 0.10    ← Eficiência de VRAM
```

### Por que esses pesos (`1.50` / `0.20` / `0.10`)?
Em uma fórmula multiplicativa com expoentes, cada número é o **peso proporcional por variação de 1%**:
- **Qualidade (`1,50`):** melhorar `1%` na perplexidade (`≈ -0,01` no `val_loss`) soma **`+1,5%`** no Score — pesa **`7,5×` mais que velocidade** e **`15×` mais que VRAM**!
- **Velocidade (`0,20`):** acelerar `1%` no `tok/s` soma **`+0,2%`** no Score — recompensa otimizações reais (como `FP8`) e penaliza suavemente arquiteturas mais lentas (como `looped_k2`), mas **nunca** deixa um modelo mais rápido vencer se ele piorar muito a qualidade!
- **VRAM (`0,10`):** economizar `1%` de VRAM soma **`+0,1%`** no Score — atua como desempate leve sem punir injustamente arquiteturas que usam bem os 16 GB disponíveis.

---

## 3. Placar Vivo dos Experimentos

| # | Experimento | Pasta | Parâmetros | Camadas lógicas | `best_val_loss` | `val_ppl` | `BPB` | `tok/s` | VRAM | Tempo | **Score** |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Baseline Llama 22M** | [`baseline/`](baseline/run.py) | `22,03M` | `10` | **`3,2576`** | **`25,99`** | **`1,108`** | `164,2k` | `4,01 GiB` | `45,2 min` | **`100,00`** |
| **1** | **Treino `FP8` (`tensorwise`)** | [`train_fp8/`](train_fp8/README.md) | `22,03M` | `10` | `3,2616` | `26,09` | `1,110` | **`190,9k`** | **`3,44 GiB`** | **`39,3 min`** | `104,03` |
| **2** | **Looped `2 + 6×2 + 2` (`bf16`)** | [`looped/`](looped/README.md) | `22,03M` | `16` | `3,2113` | `24,81` | `1,093` | `114,0k` | `5,28 GiB` | `64,8 min` | `96,95` |
| **3** | **Looped `2 + 6×2 + 2` + `FP8`** | [`looped/`](looped/README.md) | `22,03M` | `16` | `3,2209` | `25,05` | `1,096` | `133,4k` | `4,38 GiB` | `56,0 min` | `100,47` |
| **4** | **Baseline + `Muon` (`bf16`)** | [`muon/`](muon/README.md) | `22,03M` | `10` | `3,2035` | `24,62` | `1,090` | `155,1k` | `3,95 GiB` | `47,5 min` | `107,38` |
| **5** | **Baseline + `Muon-Gate`** *(autoral, `bf16`)* | [`muon_gate/`](muon_gate/README.md) | `22,03M` | `10` | `3,2019` | `24,58` | `1,089` | `149,6k` | `3,95 GiB` | `49,3 min` | `106,87` |
| **6** | **Baseline + `Muon` + `FP8`** | [`muon/`](muon/README.md) | `22,03M` | `10` | `3,2115` | `24,82` | `1,093` | `183,4k` | **`3,38 GiB`** | `40,3 min` | **`111,45`** 🏆 |
| **7** | **Looped `k=2` + `Muon` + `FP8`** | [`looped/`](looped/README.md) | `22,03M` | `16` | `3,1846` | `24,16` | `1,084` | `132,7k` | `4,32 GiB` | `55,7 min` | `106,12` |
| **8** | **`x0_skip` + `Muon` + `FP8`** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `10` | `3,2087` | `24,75` | `1,092` | `167,7k` | **`3,38 GiB`** | `44,6 min` | `109,94` |
| **9** | **`x0_skip` + `Muon-Gate` + `FP8`** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `10` | `3,2115` | `24,82` | `1,093` | `168,5k` | **`3,38 GiB`** | `43,8 min` | `109,58` |
| **10** | **Looped `k=2` + `x0_skip` + `Muon` (`FP8`)** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `16` | `3,1842` | `24,15` | `1,083` | `123,8k` | `4,32 GiB` | `60,5 min` | `104,73` |
| **11** | **Looped `k=2` + `x0_skip` + `Muon-Gate` (`FP8`)** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `16` | `3,1866` | `24,21` | `1,084` | `119,9k` | `4,32 GiB` | `61,6 min` | `103,69` |
| **12** | **Residual 2ª ordem + `Muon` (`FP8`)** | [`residual_2nd/`](residual_2nd/README.md) | `22,03M` | `10` | `3,2113` | `24,81` | `1,093` | `176,6k` | `3,57 GiB` | `42,3 min` | `110,04` |
| **13** | **Residual 2ª ordem + `Muon-Gate` (`FP8`)** | [`residual_2nd/`](residual_2nd/README.md) | `22,03M` | `10` | `3,2089` | `24,75` | `1,092` | `169,1k` | `3,57 GiB` | `43,7 min` | `109,48` |
| **14** | **Depth-wise RNN + `Muon` (`FP8`)** | [`depth_rnn/`](depth_rnn/README.md) | `22,91M` | `10` | `3,2287` | `25,25` | `1,099` | `131,0k` | `4,25 GiB` | `57,2 min` | `99,24` |
| **15** | **Depth-wise RNN + `Muon-Gate` (`FP8`)** | [`depth_rnn/`](depth_rnn/README.md) | `22,91M` | `10` | `3,2171` | `24,96` | `1,095` | `126,3k` | `4,24 GiB` | `58,5 min` | `100,28` |
| **16** | **Treino `NVFP4` + `Muon` (4 bits Blackwell)** | [`train_nvfp4/`](train_nvfp4/README.md) | `22,03M` | `10` | `3,2887` | `26,81` | `1,119` | `107,2k` | `4,00 GiB` | `72,7 min` | `87,67` |
| **17** | **Treino `NVFP4` + `Muon-Gate` (4 bits Blackwell)** | [`train_nvfp4/`](train_nvfp4/README.md) | `22,03M` | `10` | `3,2905` | `26,86` | `1,120` | `101,4k` | `4,00 GiB` | `74,1 min` | `86,46` |
| **18** | **Looped `k=2` + `x0_skip` + `Muon-Gate (0,50)` (`FP8`)** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `16` | **`3,1759`** 🥇 | **`23,95`** | **`1,081`** | `118,0k` | `4,32 GiB` | `62,6 min` | **`105,04`** |
| **19** | **`x0_skip` + `Muon-Gate (0,50)` (`FP8`)** | [`x0_skip/`](x0_skip/README.md) | `22,03M` | `10` | `3,2079` | `24,73` | `1,092` | `165,1k` | **`3,38 GiB`** | `44,8 min` | `109,73` |
| **20** | **Depth-wise RNN + `Muon-Gate (0,50)` (`FP8`)** | [`depth_rnn/`](depth_rnn/README.md) | `22,91M` | `10` | `3,2337` | `25,37` | `1,100` | `125,0k` | `4,24 GiB` | `59,1 min` | `97,60` |
| **21** | **`routed_loop` B (1 adaptador, `k=2`, `Muon+FP8`)** | [`routed_loop/`](routed_loop/README.md) | `22,35M` | `16` | `3,1840` | `24,14` | `1,083` | `110,0k` | `5,74 GiB` | `67,1 min` | `99,45` |
| **22** | **`routed_loop` C (4 adapt.+Router, `k=2`, `Muon+FP8`)** | [`routed_loop/`](routed_loop/README.md) | `22,65M` | `16` | `3,1877` | `24,23` | `1,085` | `110,3k` | `5,91 GiB` | `66,7 min` | `98,67` |
| **23** | **`routed_loop` D (4 adapt.+Router+`k∈{1..4}`+`x0`, `Muon+FP8`)** | [`routed_loop/`](routed_loop/README.md) | `22,65M` | `10–28` | `3,2005` *(k=3: `3,1993`)* | `24,54` | `1,089` | `96,6k` | `7,97 GiB` | `76,2 min` | `91,48` |

### Resumo da Fase 1 (`18` experimentos concluídos — `~7,9B` tokens no total)
- 🏆 **Campeão de Eficiência (Score):** `muon_fp8` (**`111,45`** | `3,2115` | `183,4k tok/s` | `3,38 GiB` | `40,3 min` | **100% GGUF padrão**).
- 🥇 **Campeão de Qualidade (`val_loss`):** `looped_k2_x0_skip_muon_fp8` (**`3,1842`**) empatado tecnicamente com **`looped_k2_muon_fp8`** (**`3,1846`** | Score `106,12` | **100% desenrolável para GGUF padrão**).
- **Duelo pareado `Muon` vs. `Muon-Gate` (`gate_max = 1,0`):** fechou **`3 × 3`** (`Muon-Gate` venceu em `baseline`, `residual_2nd` e `depth_rnn` com `-0,0117`; `Muon` venceu em `x0_skip`, `looped+x0` e `nvfp4` por `0,0019–0,0028` e foi ~`3–5%` mais rápido). Diferença média: **`-0,0014`** a favor do `Muon-Gate` — motivando o Bloco 2A (`gate_max = 0,5`).

---

## 4. Fase 2 — Fila Priorizada (`Muon + FP8` como padrão)

Com **`Muon + FP8`** definido como padrão da bancada (1 treino por ideia, sem precisar dobrar):

### Bloco 2A — Calibração cirúrgica do **`Muon-Gate` (`gate_max = 0,50`)** *(~`2h40`)*
Testar se limitar o teto do *Noise Gate* para `0,50` evita apagar direções sutis na reta final (`beta > 0,75`):
1. ~~`looped_k2_x0_skip_muon_gate_g50_fp8`~~ ✅ **`3,1759` 🥇** (*novo recorde absoluto!* `-0,0083` sobre `Muon` padrão e `-0,0108` sobre `gate_max = 1,00`; `ppl = 23,95`, Score `105,04`!)
2. ~~`x0_skip_muon_gate_g50_fp8`~~ ✅ **`3,2079`** (*virou o placar!* `-0,0009` sobre `Muon` padrão e `-0,0036` sobre `gate_max = 1,00` — melhor `val_loss` em 10 camadas `FP8`!)
3. ~~`depth_rnn_muon_gate_g50_fp8`~~ ✅ **`3,2337`** (*redes ruidosas como `depth_rnn` realmente preferiram o filtro forte `gate_max = 1,00` = `3,2171`!*)

### Bloco 2B — Arquitetura para a **`Khaos-v2`** *(100% compatíveis com `llama.cpp` / GGUF!)*
4. **`looped_k3_muon_fp8`** (`2 + 6×3 + 2 = 22` camadas lógicas) e **`looped_k4_muon_fp8`** (`28` camadas lógicas) — encontrar o *sweet spot* do loop ([`looped/run.py`](looped/run.py) já pronto).
5. **`qk_norm`** (`RMSNorm` em `Q` e `K`) + teste de `LR` mais alto (`1,5e-3` / `2e-3`).
6. **`mtp`** (*Multi-Token Prediction*: `t+1` e `t+2`, cabeça auxiliar descartável na exportação GGUF).
7. **`attn_hybrid`** (`3:1` *Sliding Window* + *Full Attention* para contexto longo `2k–4k+`).

### Bloco 2C — Exploração científica *(frentes de pesquisa para a `Khaos-v2`)*
8. **`routed_loop` (`D2 + E2` — Adaptadores + Volta 1 Universal + Treino Misto + `--share-kv` + `DepthOutputNorm` + Preditor de Ganho Marginal):** Fases 2A, 2B (`5/5`), decisão `v2` e controles da auditoria (`16L_narrow`, `looped_k2`, `D2_k2fixed`, avaliação conjunta `ctx=256/768`) concluídos e auditados independentemente em [`routed_loop/`](routed_loop/README.md) — `D2_single512_k2fixed` recuperou `61,2%` do salto `10L → 16L` (`3,21902` em `fresh FP32`, `1,0×` KV) e `D2_single512 + E2 (λ=0,02)` confirmou ganho sobre `RAND` em ambos os contextos (`1,16×–1,24×` speedup real).
9. **`depth_mhc` / Rascunho 2-Pistas Linear (sem `tanh`)** — pista principal `x` intacta + embedding de rascunho `m` (`384` dims) atualizado só com multiplicação + soma (estilo DeepSeek `mHC` / RNN linear moderna).
10. **`v0_skip`** (*Value Residual*, estilo `modded-nanogpt`).
11. **Memória Condicional & Tabelas Hash de N-gramas (`COUNT` + truques do `Engram`) — ✅ CONCLUÍDA, AUDITADA & VALIDADA EM 3 SEEDS em [`count_memory/`](count_memory/README.md):**
    - **Arquitetura vencedora:** tabela hash offline multi-`n` (`n ∈ {1..4}`, chaves **brutas `raw`**, `top-16`, `2M` chaves = `≈ 162,4 MiB` RAM totais incluindo índice, lookup token a token `0,026 ms` + H2D `0,041 ms`) + *Contextualized Gating* pós-`prelude` (`Engram`, `table_dropout=0,15`, 4-fold `EOS=1` sem cruzamento de quadrante).
    - **Validação multi-seed pareada (`3` seeds inéditas `101, 202, 303`, `FP8`/`TF32` e lotes 100% alinhados, tensores `FP32` c/ `TF32`):**
      - **`count_D2_k2fixed`** (`22,97M`, `1,0×` KV, `65,9 min` / `5,99 GiB`) venceu **`D2_k2fixed`**, **`dense_16L`** e `dense_16L + interpolação normalizada` em **3/3 seeds** (embora o `IC t` pareado com `n=3` contra `16L+interp` ainda encoste em zero):
        - `fresh_clean_257`: **`3,19410 ± 0,00054`** vs `D2_k2fixed` `3,23107` (`−0,03698`), `dense_16L` `3,20730` (`−0,01320`) e `16L+interp` `3,20036` (`−0,00627 ± 0,00260`, IC t `[−0,0127; +0,0002]`);
        - `doc_heldout_200` *(200 prefixos de 1.025 tok de docs longos)*: **`3,17581 ± 0,00152`** vs `16L` `3,19245` (`−0,01664`) e `16L+interp` `3,18394` (`−0,00813 ± 0,00340`, IC t `[−0,0166; +0,0003]`);
        - `CALAME-PT` (`2.076` itens, `0,0%` coincidência 32-gramas entre elegíveis vs `train.bin`): **`EM 39,74%`**, **`PPL 25,00`**, **`BPB 0,9458`** vs `dense_16L` `38,73% / 26,39 / 0,9544` (venceu nas 3/3 seeds).
      - **Inferência real token a token (RTX 5060 Ti, `bs=1`, `bf16` eager):** `count_10L_post_prelude` roda a **`155 tok/s`** (`1,40×` mais rápido que `16L`), `count_D2_elastic + E2 (λ=0,02)` a **`118 tok/s`** (`1,07×` sobre `16L`, p95 pior), e `count_D2_k2fixed` lidera em NLL a `96–97 tok/s`.
      - **Controle decisivo `dense_16L + COUNT` (`3` seeds `101, 202, 303`, `31,77M`, `59,9 min`, `4,49 GiB` VRAM — NOVO RECORDE DO MINI-LAB):**
        - `fresh_clean_257`: **`3,15973 ± 0,00280`** (`−0,04757` vs `dense_16L`, `t`-IC `[−0,0585; −0,0367]`; `−0,03437` vs `count_D2_k2fixed`, `t`-IC `[−0,0405; −0,0282]`);
        - `doc_heldout_200`: **`3,13900 ± 0,00151`** (`−0,05346` vs `dense_16L`; `−0,03681` vs `count_D2_k2fixed`);
        - `CALAME-PT`: **`40,45% ± 0,54% EM`**, **`PPL 23,53 ± 0,35`**, **`BPB 0,9374`** (enquanto `dense_16L + interp. norm.` congelado ficou estagnado em `38,76% / 26,44 / 0,9525`);
        - `SciELO_clean (bo)`: **`2,98024 ± 0,01097`** (abaixo de `3,00` nas `3/3` seeds, superando `dense_16L + interp.` `3,00551` e `count_D2_k2fixed` `3,01264`).
      - **Veredito arquitetural:** **`dense + COUNT (post_prelude)`** firma-se como núcleo principal da `Khaos-v2` (melhor qualidade em todos os testes, treino mais rápido e menos VRAM de treino), mantendo `D2_k2fixed + COUNT` como desafiante para cenários com orçamento rígido de KV-cache (`1,0×` vs. `1,6×`). Ressalva mantida: em modo `off`, `count_dense_16L` perde `+0,044` nat sobre `dense_16L` puro (`3,2510` vs. `3,2073`).

**Linha #11b — Personalização com um cartucho `COUNT` por usuário (planejada)**

- **Hipótese.** Com o histórico fora da janela de contexto, um cartucho pessoal melhora a previsão de nomes, siglas e expressões recorrentes em pt-BR. Avaliar separadamente se o modelo consegue seguir preferências expressas em sessões anteriores quando a pergunta muda de formulação.
- **Atualização online.** Manter o checkpoint e o cartucho geral congelados. Interpolar a distribuição final do modelo com a do cartucho pessoal, dando mais peso à memória quando há mais ocorrências do contexto. Sem correspondência, usar a distribuição original. Prever antes de registrar cada token do usuário, incluindo correções, e reiniciar o contexto nas fronteiras entre mensagens. Comparar com variantes que também registram os tokens gerados ou as probabilidades previstas pelo modelo.
- **Histórico e alcance.** Comparar a sessão atual com o histórico acumulado de várias sessões. Variar independentemente o comprimento máximo das chaves pessoais (`4`, `8` e `16` tokens), recorrendo a sufixos menores quando necessário. Usar conversas abertas ou sintéticas reproduzíveis, com perfis e sessões em ordem cronológica.
- **Controles.** Avaliar a mesma sessão futura com o cartucho próprio, o de outro perfil com volume de texto semelhante e o cartucho pessoal desligado. Medir a diferença pareada de NLL por perfil, o acerto em termos recorrentes, o cumprimento de preferências, a repetição indesejada, a latência e a RAM. Buscar ganho do cartucho próprio sobre ambos os controles.
- **Reset.** Testar o desligamento temporário e a exclusão das contagens persistidas. Após apagar o cartucho, reiniciar a conversa e verificar se os logits coincidem com os de uma execução que nunca carregou o histórico, sob as mesmas condições.
- **Referências.** [Adaptação por n-gramas ao histórico de escrita](https://www.isca-archive.org/interspeech_2023/adhikary23_interspeech.pdf) e [memória em conversas de várias sessões](https://aclanthology.org/2022.acl-long.356/).

**Linha #11c — Mistura de cartuchos geral e especializado (concluída em três seeds)**

- **Dispositivos.** A avaliação do SciELO e do português geral rodou na CPU. Python e ENEM rodaram na GPU RTX 5060 Ti. Cada comparação usou o mesmo dispositivo nas três seeds, em FP32 com TF32 desativado na GPU. As repetições para verificar paridade ficaram fora das médias. [Distribuição das execuções e medições](count_memory/README.md#11-execução-da-linha-11c-por-dispositivo).
- **Hipótese.** Mesmo em texto do domínio especializado, combinar os dois cartuchos pode reduzir a NLL em relação ao cartucho especializado isolado. A replicação nas **3 seeds (`101, 202, 303`)** em `count_D2_k2fixed` confirmou redução consistente de `mix50` sobre `SciELO` puro (`3,00868` vs. `3,02280`, **`Δ = −0,01412 ± 0,00213`**, `3/3` seeds com IC 95% abaixo de zero) e vantagem sobre *backoff* por ordem em `3/3` médias (`2/3` ICs excluindo zero).
- **Controle de tamanho.** Com os dois cartuchos de `66,56M` tokens, `mix50` reduziu a NLL no SciELO em média em `0,00518` nat por token nas três seeds. A comparação também altera os filtros da tabela geral, o que impede atribuir a diferença apenas ao volume.
- **Outros domínios.** Em Python, o ganho concentrou-se nos comentários e docstrings. No ENEM, a NLL da alternativa correta caiu, mas os intervalos de confiança da diferença de acerto incluíram zero nas três seeds. [Resultados e paridade CPU/GPU](count_memory/README.md#12-resultados-da-linha-11c-nas-três-seeds).

### Bloco 2D — Fechamento do Mini-Lab `22M`
12. **Super-Combo Campeão (`22M`)** — combinar apenas os vencedores provados para bater o recorde definitivo do laboratório e congelar a ficha técnica da **`Khaos-v2`**.
