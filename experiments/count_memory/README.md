# `count_memory` — Memória Condicional Offline por Hash de N-gramas (`COUNT` + `Engram`)

Exploração científica da **Linha #11** do Mini-Lab `22M` (`Muon LR = 6e-3`, `FP8`, `439,1M` tokens): acoplar uma **tabela estatística offline de n-gramas** em RAM da CPU (`O(1)` lookup, **zero parâmetros treináveis na tabela**) a modelos densos (`Llama 10L`) e recorrentes (`D2_single512_k2fixed` e `D2_single512` elástico), combinando:

1. **`COUNT` (Magnusson et al., out/2026):** em vez de treinar milhões de embeddings novos, cada n-grama recuperado pondera a própria matriz de saída (`lm_head` / $B$) com **`.detach()` (*stop-gradient*)** pelos `top-m` próximos tokens mais prováveis, usando os `J` sufixos mais longos que dão *match* (com *Stupid Backoff*).
2. **Tabela Hash Multi-`n` Flexível:** chave `uint64 = hash(order, c_{i-n+1}, ..., c_i)` para qualquer *lookback* configurável (`n ∈ {1, 2, 3, 4}`), armazenando `tok_ids[m]` (`uint16`), `probs[m]` (`uint8` quantizada) e `total_count` (`uint32` → `log(1 + count)`).
3. **Truques do `Engram` (DeepSeek, jan/2026):**
   - ***Tokenizer Compression* nas chaves:** normalização canônica (`NFKC → minúsculas → colapsar espaço`) para aumentar a densidade de acertos em português sem alterar os alvos `tok_ids[m]` exatos;
   - ***Contextualized Gating* pós-`prelude`:** injeção após as 2 primeiras camadas com gate escalar $\alpha_t = \sigma(\text{RMSNorm}(h_t)^\top \text{RMSNorm}(W_K f_t) / \sqrt{d})$ para filtrar colisões/polissemia e amortecer *distribution shift* na troca de domínio.

## Protocolo Anti-Vazamento & Rigor Científico

- **Separação `4-fold` no treino:** `train.bin` (`2,21B` tokens) é dividido em 4 blocos contíguos (`Q0..Q3`); cada janela amostrada com início no bloco `b` consulta a tabela construída com os outros 3 blocos (`train \ Q_b`). Na `seed=42`, auditoria independente confirmou `0/428.800` janelas cruzando fronteiras de quadrante (para multi-seed, adicionar trava explícita `start + seq_len` no amostrador e separador `EOS=1` nos folds). Na validação/teste, consulta-se a tabela `full_600m`.
- **Table Dropout (`p = 0,15`) durante o treino:** força o modelo a manter qualidade base sem a tabela e prepara o gate para entradas ausentes / troca de cartucho.
- **Régua uniforme `FP32` + split estritamente limpo:** avaliação nas `320` janelas `fresh`, no subconjunto estritamente deduplicado **`fresh_clean_257`** (`257/320` janelas com `0` sobreposição de 32-gramas em todas as 994 posições contra `train.bin`) e no benchmark público **`CALAME-PT`** (`2.076` parágrafos).
- **Controles causais:** cada modelo treinado é avaliado com **(a) tabela ativa (`on`)**, **(b) tabela desligada (`off`)** e **(c) tabela embaralhada (`shuffled`)**, além de comparação direta contra **interpolação normalizada pós-treino** sobre os baselines congelados (`dense_10L`, `D2_k2fixed`, `D2_elastic`, `dense_16L`).

## Fases de Execução

- **Fase 0 (CPU):** diagnóstico offline da tabela (`n ∈ {1..4}`, `m ∈ {4, 8, 16}`, chaves brutas vs. *Tokenizer Compression*, cobertura, *oracle hit@m*, RAM e latência de lookup) em `fresh`, `fresh_dedup`, `CALAME-PT` e `SciELO`.
- **Fase 1 (`Llama 10L` `22M`):** ablação *Camada 0 (`COUNT` puro)* vs. *Pós-Prelude (`Engram-gate`)* contra `dense_10L_lr6e3` (`fresh FP32 = 3,26129`).
- **Fase 2 (Combinação com `Looped`):** aplicar o vencedor da Fase 1 sobre **`D2_single512_k2fixed`** (`3,21902`, controle de qualidade) e **`D2_single512` elástico** (`3,22818`, controle de adaptação).
- **Fase 3 ("Cartucho de Domínio" *training-free*):** avaliar o mesmo checkpoint congelado em `SciELO PT-BR` (split disjunto `80%` cartucho / `20%` teste) trocando a tabela `GigaVerbo` pela tabela `SciELO` (`0` passos de gradiente).

## Fase 0 — ✅ CONCLUÍDA (Diagnóstico Offline em CPU, [`phase0_diag.py`](phase0_diag.py))

Dados brutos em [`phase0_diag_results.json`](phase0_diag_results.json). Verificação unitária de exatidão 100% do motor C++17+OpenMP contra contagem Python pura aprovada; a triagem inicial com `5` sondagens por janela deu `300` janelas (`fresh_dedup`), posteriormente refinada na auditoria exaustiva das 994 posições para **`257` janelas estritamente limpas (`fresh_clean_257`)**. No diagnóstico offline da tabela abaixo, a coluna `CALAME` mede o texto de contexto empacotado (a avaliação final do benchmark usa todos os 2.076 itens com última palavra).

| Config (`n=1..4`, `max_keys=2M` salvo Full `3M`) | Vetores RAM (`MiB`) | Lookup (`16×1024`) | `fresh_dedup`: `hit@1` / `hit@m` | `n=3` / `n=4` hit | `CALAME` `hit@m` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`raw_m8_mc5`** *(chaves brutas, `500M` tok)* 🏆 | `68,7` | `0,74 ms` | **`21,90%` / `49,42%`** | `39,9% / 10,9%` | **`52,39%`** |
| **`canon_m8_mc5`** *(lower c/ acentos, `500M`)* | `68,7` | `0,47 ms` | `21,51%` / `48,38%` | `44,4% / 12,8%` | `51,75%` |
| **`canon_noacc_m8_mc5`** *(sem acentos, `500M`)* | `68,7` | `0,66 ms` | `21,32%` / `48,13%` | `45,4% / 13,1%` | `51,49%` |
| **`canon_m4_mc5`** *(`top-4`, `500M`)* | `45,8` | `0,45 ms` | `21,51%` / `39,45%` | `44,4% / 12,8%` | `42,76%` |
| **`canon_m16_mc5`** *(`top-16`, `500M`)* 🏆 | `114,4` | **`0,48 ms`** | `21,51%` / **`56,36%`** *(+8,0 pp!)* | `44,4% / 12,8%` | **`59,27%`** *(+7,5 pp!)* |
| **`canon_m8_mc10`** *(`min_count=10`, `500M`)* | `68,7` | `0,61 ms` | `21,51%` / `48,38%` | `44,4% / 12,8%` | `51,75%` |
| **`full_2_2b`** *(`canon`, `m=8`, `3M` chaves)* | `103,0` | `6,50 ms`\* | `—` / `50,10%` | — | `53,73%` |
| **Cartucho `SciELO` (`66,4M` tok) no teste `SciELO`** | `51,5` | — | **`26,81%` / `53,19%`** *(vs. GigaVerbo `2,21B`: `20,92% / 48,63%`!)* | — | — |

*\*`3M` chaves força a tabela hash open-addressing a pular de `4M` para `8M` slots (`~96 MiB`), saindo do cache L3 de `32 MiB` do Ryzen 5700X (`0,48 ms → 6,50 ms`). Para `2M` chaves com `m=16`, os vetores ocupam `114,4 MiB` e o índice hash acrescenta `48 MiB` (**`≈ 162,4 MiB`** totais em RAM por tabela).*

**Decisões congeladas pela Fase 0 para as Fases 1–3:**
1. **Chaves brutas (`raw`)** venceram *Tokenizer Compression* em `m=8` (`+1,04 pp` em `hit@8`, `+0,39 pp` em `hit@1`, preservando capitalização/sintaxe e acentos do PT-BR como `coco ≠ cocô`).
2. **`top-16` (`m = 16`) + `max_keys = 2.000.000`** (`≈ 162,4 MiB` totais em RAM; lookup `0,48 ms/batch` medido em `canon_m16_mc5`): ganha `+7,5–8,0 pp` em `hit@m` sem estourar os 4M slots do índice hash.
3. **Sinal de domínio confirmado antes do treino:** no teste disjunto `SciELO`, o cartucho `SciELO` (`66,4M` tok, `33×` menor) superou a tabela `GigaVerbo` (`2,21B` tok) em `+5,89 pp` no `hit@1` e `+4,56 pp` no `hit@8`.
4. **Protocolo `4-fold` sem *count shift*:** cada `fold_q` (`q ∈ {0..3}`) é construído com `600M` tokens (`200M` de cada um dos 3 outros quadrantes); a tabela de validação `full_600m` usa exatamente `600M` tokens (`150M` de cada quadrante) mantendo a mesma escala de contagens do treino.

## Fases 1, 2 e 3 — ✅ CONCLUÍDAS & AUDITADAS ([`clean_audit.py`](clean_audit.py))

Dados completos em [`count_suite_results.json`](count_suite_results.json), [`clean_audit_results.json`](clean_audit_results.json) e vetores NLL por janela/artigo em [`clean_audit_nll_vectors.npz`](clean_audit_nll_vectors.npz) (após duas rodadas de revisão independente pelo Codex `gpt-6.2-sol high`).

### 1. Qualidade em `fresh_clean_257` (`257/320` janelas com 0 sobreposição de 32-gramas em `train.bin`, `FP32`, `seed=42`)

| Modelo | Params | KV-cache | Treino (`tok/s` / VRAM) | `fresh_clean_257` (`on`/base) ↓ | `off` ↓ | `shuffled` ↓ | `Δ` vs. base própria *(IC 95%)* | `Δ` vs. `dense_16L` *(IC 95%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` | `22,03M` | `1,0×` | `39,6 min` (`186,5k` / `3,37 GiB`) | `3,27474` | — | — | — | `+0,06782` |
| `D2_elastic` (`k=1`) | `22,67M` | `1,0×` | `79,4 min` (`92,5k` / `7,82 GiB`) | `3,26460` | — | — | — | `+0,05768` |
| `D2_elastic` (`k=2`) | `22,67M` | `1,0×` | `79,4 min` (`92,5k` / `7,82 GiB`) | `3,24115` | — | — | — | `+0,03423` |
| `D2_k2fixed` (`k=2`) | `22,67M` | `1,0×` | `65,0 min` (`113,3k` / `5,90 GiB`) | `3,23389` | — | — | — | `+0,02696` |
| `dense_16L` | `31,47M` | `1,6×` | `58,0 min` (`128,4k` / `4,42 GiB`) | `3,20692` | — | — | — | `0,00000` |
| `count_10L_layer0` | `22,18M` | `1,0×` | `41,1 min` (`177,9k` / `3,44 GiB`) | `3,22588` | `3,36672` | `3,95257` | `−0,04886 [−0,0527; −0,0450]` | `+0,01896` |
| **`count_10L_post_prelude`** | `22,32M` | `1,0×` | `41,3 min` (`177,4k` / `3,44 GiB`) | `3,21945` | `3,32726` | `4,09123` | `−0,05529 [−0,0589; −0,0516]` | `+0,01253 [+0,0093; +0,0158]` |
| `count_D2_elastic` (`k=1`) | `22,97M` | `1,0×` | `80,5 min` (`90,9k` / `8,01 GiB`) | `3,21766` | `3,31807` | `3,95701` | `−0,04693 [−0,0509; −0,0428]` | `+0,01074` |
| **`count_D2_elastic` (`k=2`)** | `22,97M` | `1,0×` | `80,5 min` (`90,9k` / `8,01 GiB`) | **`3,20192`** | `3,29935` | `3,89933` | `−0,03924 [−0,0430; −0,0353]` | **`−0,00501 [−0,0085; −0,0016]`** |
| **`count_D2_k2fixed` (`k=2`)** | `22,97M` | `1,0×` | `66,7 min` (`109,7k` / `6,04 GiB`) | **`3,19495`** | `3,28721` | `3,79189` | `−0,03894 [−0,0429; −0,0351]` | **`−0,01197 [−0,0154; −0,0084]`** |

*Notas de leitura:*
- **Fase 1 (`layer0` vs. `post_prelude`):** `post_prelude` (*Contextualized Gating* do `Engram` após a camada 2) superou `layer0` em `−0,00643` nat (`IC 95%: [−0,00955; −0,00327]`), recuperou `81,5%` do salto `10L → 16L` com `+4,09%` de tempo (`−4,89%` de vazão), `+70 MiB` de VRAM e `1,0×` KV-cache, além de reduzir em `43%` a penalidade em modo `off` (`+0,0525` vs. `+0,0920` sobre `dense_10L`).
- **Fase 2 (Ganhos parcialmente sobrepostos com `D2`):** `COUNT` entrega `−0,05529` nat no `10L` e `−0,03894` nat no `D2_k2fixed` (interação sub-aditiva de `+0,01636` nat). Ainda assim, ~`70%` do ganho empilha sobre a recorrência: tanto `count_D2_k2fixed` (`3,19495`) quanto `count_D2_elastic (k=2)` (`3,20192`) ficam abaixo do `dense_16L` (`3,20692`) com `27%` menos parâmetros e `37,5%` menos KV-cache. No contraste pareado direto entre finalistas, `count_D2_k2fixed` vence `count_D2_elastic (k=2)` por **`−0,00697 [−0,01030; −0,00361]` nat**.
- **Controle causal (`off` / `shuffled`):** desligar a tabela piora todos os modelos `COUNT` em `+0,053` a `+0,092` nat acima das suas bases sem `COUNT` (`+0,092` a `+0,141` acima do próprio modo `on`), e embaralhar as entradas degrada fortemente (`3,792–4,091`), confirmando dependência real da tabela ativa em inferência.

### 2. Controle Rigoroso: Interpolação Normalizada Pós-Treino nos 4 Baselines Congelados

Como a tabela `top-16` retém massa média $S = \sum_y w_y = 0{,}6208$ em `fresh_clean_257` e $0{,}7313$ ($0{,}7364$ com backoff) em `SciELO_clean`, implementamos e verificamos (`∑_V P_mix = 1,0` com erro `< 1e-4` no vocabulário completo) as 3 formulações válidas — `norm_pcount` (normaliza $P_{\text{COUNT}}$ antes da mistura), `norm_mix` (divide por $Z = 1 - \lambda + \lambda S$) e `resid_to_lm` (devolve a massa faltante $1 - \min(S, 1)$ ao LM) — selecionando `λ*` em **validação separada** (`64` janelas de `orig_w` para in-domain; `76` artigos limpos disjuntos para `SciELO`) e aplicando a **mesma regra de backoff por ordem**:

| Modelo congelado | `fresh_clean_257` (base → melhor interp.) | `Δ` interp. *(IC 95%)* | `COUNT` treinado vs. **este** controle congelado *(IC 95%)* | `SciELO_clean` (base → melhor interp. c/ backoff) | `Δ` interp. *(IC 95%)* | `COUNT` treinado (bo) vs. **este** controle *(IC 95%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` | `3,27474 → 3,26561` *(`resid_to_lm`, `λ=0,08`)* | `−0,00913 [−0,0104; −0,0079]` | `count_10L_pp`: **`−0,04616 [−0,0497; −0,0426]`** | `3,15279 → 3,06573` *(`resid_to_lm`, `λ=0,15`)* | `−0,08706 [−0,0949; −0,0793]` | `count_10L_pp`: **`−0,02141 [−0,0259; −0,0169]`** |
| `D2_k2fixed` | `3,23389 → 3,22506` *(`norm_mix`, `λ=0,05`)* | `−0,00882 [−0,0098; −0,0078]` | `count_D2_k2fixed`: **`−0,03011 [−0,0338; −0,0265]`** | `3,12067 → 3,02914` *(`resid_to_lm`, `λ=0,15`)* | `−0,09153 [−0,0993; −0,0839]` | `count_D2_k2fixed`: **`−0,01527 [−0,0198; −0,0105]`** |
| `D2_elastic (k=2)` | `3,24115 → 3,23323` *(`resid_to_lm`, `λ=0,08`)* | `−0,00792 [−0,0091; −0,0067]` | `count_D2_elastic`: **`−0,03131 [−0,0349; −0,0277]`** | `3,12251 → 3,04036` *(`resid_to_lm`, `λ=0,15`)* | `−0,08215 [−0,0899; −0,0745]` | `count_D2_elastic`: **`−0,02281 [−0,0273; −0,0183]`** |
| `dense_16L` | `3,20692 → 3,20028` *(`resid_to_lm`, `λ=0,05`)* | `−0,00664 [−0,0075; −0,0057]` | `count_D2_k2fixed`: **`−0,00533 [−0,0087; −0,0019]`** | `3,08830 → 3,01150` *(`resid_to_lm`, `λ=0,15`)* | `−0,07680 [−0,0842; −0,0695]` | `count_D2_k2fixed`: `+0,00236 [−0,0024; +0,0070]` *(empate)* |

*Leitura crítica desse controle:*
- **Em domínio geral (`fresh_clean_257`):** a interpolação normalizada pós-treino ajuda de verdade (`−0,0066` a `−0,0091` nat), mas o treino neural com `COUNT` entrega **`4,4×` a `6,1×` mais ganho** (`−0,030` a `−0,046` nat além do controle congelado). Mesmo dando a tabela ao `dense_16L` congelado (`3,20028`), o `count_D2_k2fixed` (`3,19495`, `22,97M`, `1,0×` KV) continua à frente por `−0,00533 [−0,00874; −0,00186]` nat (enquanto `count_D2_elastic k=2` empata em `+0,00163 [−0,00176; +0,00504]`).
- **Em troca de domínio *training-free* (`SciELO_clean`):** a interpolação normalizada (`resid_to_lm`, `λ=0,15`) sobre modelos congelados é surpreendentemente competitiva (`−0,077` a `−0,092` nat sem retreinar e sem penalidade `off`!). Ainda assim, cada modelo `COUNT` treinado mantém vantagem real de **`−0,015` a `−0,023` nat** sobre sua própria base interpolada, e `count_D2_k2fixed` empata estatisticamente com `dense_16L + interp` (`3,01386` vs. `3,01150`, IC inclui zero).

### 3. Benchmark Público Externo — `CALAME-PT` (`2.076` parágrafos completos, `FP32`)

| Modelo | `EM` (`on` / base) ↑ | `Last-Word PPL` (`on` / base) ↓ | `BPB` (`on` / base) ↓ | `EM` (`off`) | `Last-Word PPL` (`off`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` | `37,57%` (`780`) | `29,88` | `0,9750` | — | — |
| `D2_elastic` (`k=1`) | `37,76%` (`784`) | `29,03` | `0,9738` | — | — |
| `D2_elastic` (`k=2`) | `38,20%` (`793`) | `28,09` | `0,9646` | — | — |
| `D2_k2fixed` (`k=2`) | `38,82%` (`806`) | `27,24` | `0,9578` | — | — |
| `dense_16L` | `38,87%` (`807`) | `25,75` | `0,9531` | — | — |
| `count_10L_layer0` | `39,35%` (`817`) | `27,02` | `0,9553` | `36,08%` | `33,78` |
| `count_10L_post_prelude` | `38,49%` (`799`) | `26,75` | `0,9558` | `35,65%` | `32,48` |
| `count_D2_elastic` (`k=1`) | `39,35%` (`817`) | `26,11` | `0,9548` | `35,84%` | `31,98` |
| **`count_D2_k2fixed` (`k=2`)** | `39,07%` (`811`) | **`25,22`** | **`0,9460`** | `37,09%` | `30,09` |
| **`count_D2_elastic` (`k=2`)** | **`40,37%` (`838`)** | `25,26` | `0,9496` | `36,32%` | `30,60` |

### 4. Fase 3 Limpa — Cartucho de Domínio `SciELO PT-BR` *Training-Free* (`0` passos de gradiente)

Protocolo limpo: separador real `EOS = 1` (`<|end_of_text|>`), agrupamento pela primeira linha normalizada (`10.649` grupos únicos, `66.556.105` tokens no cartucho), filtro exaustivo de 32-gramas nos primeiros `1.025` tokens contra cartucho **e** `train.bin` (`200` artigos de teste + `76` artigos disjuntos de validação para `λ*`), e **bootstrap pareado por artigo (`10.000×`)**:

| Modelo | `off` ↓ | Cartucho `GigaVerbo` ↓ | Cartucho `SciELO` ↓ | `SciELO + Backoff (ordem)` ↓ | `Δ` `SciELO − GV` *(IC 95%)* | `Δ` `Backoff − GV` *(IC 95%)* | `Δ` `Backoff − SciELO` *(IC 95%)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` *(ref)* | — | `3,15279` | — | — | — | — | — |
| `dense_16L` *(ref)* | — | `3,08830` | — | — | — | — | — |
| `D2_k2fixed` *(ref)* | — | `3,12067` | — | — | — | — | — |
| `count_10L_layer0` | `3,23626` | `3,10753` | `3,07485` | `3,06518` | `−0,03268 [−0,0408; −0,0245]` | `−0,04235 [−0,0496; −0,0351]` | `−0,00967 [−0,0115; −0,0079]` |
| `count_10L_post_prelude` | `3,19882` | `3,09401` | `3,05519` | `3,04432` | `−0,03882 [−0,0476; −0,0300]` | `−0,04969 [−0,0576; −0,0418]` | `−0,01087 [−0,0129; −0,0090]` |
| `count_D2_elastic` (`k=1`) | `3,18141` | `3,08486` | `3,04260` | `3,03171` | `−0,04226` | `−0,05315` | `−0,01089` |
| `count_D2_elastic` (`k=2`) | `3,16207` | `3,06756` | `3,02810` | `3,01756` | `−0,03946 [−0,0479; −0,0309]` | `−0,05000 [−0,0576; −0,0425]` | `−0,01054 [−0,0125; −0,0087]` |
| **`count_D2_k2fixed` (`k=2`)** | `3,15641` | `3,06401` | `3,02358` | **`3,01386`** | `−0,04043 [−0,0488; −0,0321]` | **`−0,05014 [−0,0577; −0,0428]`** | `−0,00971 [−0,0115; −0,0080]` |

*Notas adicionais:*
- A mudança do protocolo de avaliação do `SciELO` (EOS real, agrupamento por título, amostragem em 200 artigos e filtros de 32-gramas) reduziu o ganho `SciELO − GV` para `−0,039` a `−0,040` nat; o **backoff por ordem** (`GV` quando `order_gv > order_sci`) somou mais `−0,0097` a `−0,0109` nat consistentes em todos os modelos (`−0,050` nat totais).
- No contraste direto no `SciELO` com backoff, `count_D2_k2fixed` fica `−0,00369 [−0,00733; −0,00003]` nat abaixo de `count_D2_elastic (k=2)`.
- Ajustar `log_cnt` por `ln(600M / 66.556.105)` deu ganho marginal (`−0,0010` a `−0,0041` nat), bem menor que o backoff por ordem.

### 5. Etapa A — Benchmark Real de Inferência Token a Token + `COUNT + E2` ([`bench_inference_latency.py`](bench_inference_latency.py))

Dados completos em [`inference_latency_results.json`](inference_latency_results.json) (`bs = 1`, `bf16` eager na RTX 5060 Ti, KV-cache estático, `32` janelas limpas de `fresh_clean_257` × `192` tokens em `ctx = 256` e `ctx = 768`). Paridade bit a bit de `count_lookup_last` e paridade `FP32` do motor incremental vs. forward em lote confirmadas (`max_abs_diff ≤ 1,72e-5`, incluindo `k_per_token` misto).

| Modelo / Política (`ctx = 256` \| `ctx = 768`) | `k̄` (`256` \| `768`) | Decode `mean` (`ms/tok`) | `p50` / `p95` (`ctx=768`, `ms`) | `tok/s` (`256` \| `768`) | Prefill (`ms`, `768`) | KV-cache (`768`, `MiB`) | RAM tabela | `NLL` (`256` \| `768`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` | `1,00 \| 1,00` | `5,69 \| 5,71` | `5,69 / 5,83` | `175,8 \| 175,2` | `6,17` | `4,71 MiB` | `0 MiB` | `3,2721 \| 3,1081` |
| `dense_16L` | `1,00 \| 1,00` | `9,03 \| 9,05` | `8,97 / 9,60` | `110,8 \| 110,5` | `9,67` | `7,53 MiB` | `0 MiB` | `3,2096 \| 3,0327` |
| `D2_k2fixed` (`pre=1`) | `2,00 \| 2,00` | `9,52 \| 9,63` | `9,53 / 10,17` | `105,1 \| 103,9` | `6,87` | `4,71 MiB` | `0 MiB` | `3,2244 \| 3,0496` |
| `D2_elastic + E2 (λ=0,02)` | `1,56 \| 1,53` | `8,28 \| 8,18` | `9,62 / 9,79` | `120,7 \| 122,3` | `6,77` | `4,71 MiB` | `0 MiB` | `3,2396 \| 3,0893` |
| **`count_10L_post_prelude`** | `1,00 \| 1,00` | **`6,45 \| 6,47`** | **`6,41 / 6,84`** | **`155,1 \| 154,6`** | `7,53` | `4,71 MiB` | `162,4 MiB` | `3,2109 \| 3,0533` |
| `count_D2_elastic` (`k=1, pre=1`) | `1,00 \| 1,00` | `7,05 \| 7,10` | `7,00 / 7,50` | `141,9 \| 140,8` | `8,23` | `4,71 MiB` | `162,4 MiB` | `3,2126 \| 3,0572` |
| **`count_D2_elastic + E2 (λ=0,02)`** | `1,36 \| 1,38` | **`8,53 \| 8,47`** | `7,21 / 10,61` | **`117,3 \| 118,1`** | `7,93` | `4,71 MiB` | `162,4 MiB` | `3,2045 \| 3,0434` |
| `count_D2_elastic` (`k=2, pre=1`) | `2,00 \| 2,00` | `10,29 \| 10,41` | `10,27 / 10,96` | `97,2 \| 96,1` | `8,02` | `4,71 MiB` | `162,4 MiB` | `3,1954 \| 3,0357` |
| **`count_D2_k2fixed` (`pre=1`)** | `2,00 \| 2,00` | `10,41 \| 10,31` | `10,25 / 10,50` | `96,1 \| 97,0` | `7,96` | `4,71 MiB` | `162,4 MiB` | **`3,1854 \| 3,0208`** |
| **`count_D2_k2fixed` (`pre=2`)** | `2,00 \| 2,00` | `10,39 \| 10,38` | `10,26 / 11,00` | `96,3 \| 96,3` | `11,46` | `4,71 MiB` | `162,4 MiB` | **`3,1852 \| 3,0188`** |

*Breakdown e leitura prática:*
- **Custo CPU + transferência é mínimo:** o lookup C++ (`count_lookup_last`) leva **`0,026 ms/tok`** (`26 μs`) no caminho real e a cópia H2D (microbenchmark isolado com conversão/alocação) leva **`0,041 ms/tok`**, somando **`0,067 ms/tok`**. O acréscimo restante de `~0,68–0,76 ms/tok` (`count_10L` vs. `10L` e `count_D2` vs. `D2`) combina overhead Python/eager, lançamento de kernels e o `CountFusionModule` em `bs=1` (e a medição de teacher forcing exclui amostragem e retorno CPU do token gerado).
- **Três pontos claros na fronteira Pareto (`1,0×` KV-cache, `162,4 MiB` RAM de tabela):**
  1. **`count_10L_post_prelude` (velocidade):** **`155 tok/s`** (**`1,40×` mais rápido que `dense_16L`**) com qualidade quase igual ao `16L` em `ctx=256` (`3,2109` vs `3,2096`) e `37,5%` menos KV-cache.
  2. **`count_D2_elastic + E2 (λ=0,02)` (equilíbrio adaptativo):** **`117–118 tok/s`** (`1,06–1,07×` sobre `dense_16L`, `1,21–1,23×` sobre `count_D2 k=2`), vencendo `RAND` e `LIN` em `ctx=768` (`−0,00583 [−0,0107; −0,0016]` vs `RAND`, `64,1%` do ganho `k1→k2` preservado; em `ctx=256` o `Δ` vs `RAND` foi `−0,00320 [−0,0067; +0,0002]`, pois o `COUNT` estreitou o gap `k1→k2`).
  3. **`count_D2_k2fixed` (qualidade máxima):** melhor NLL em ambos os contextos (`3,1852 / 3,0188`), `37,5%` menos KV-cache e `27%` menos pesos GPU que `dense_16L`, ao custo de `~14%` mais latência por token em modo eager (`10,3–10,4 ms` vs `9,0 ms`).

### 6. Etapa B — Fechamento do Mini-Lab `22M` com 3 Seeds Pareadas ([`run_multiseed_minilab.py`](run_multiseed_minilab.py))

Bateria controlada de **3 seeds inéditas pareadas (`101`, `202`, `303`)** comparando os 3 finalistas (`dense_16L`, `D2_k2fixed`, `count_D2_k2fixed`) sob **condições 100% idênticas**: separador real `EOS=1` com cache hash-verificado, amostrador estritamente contido em cada quadrante (0 cruzamentos de fronteira), sequência exata de lotes compartilhada dentro de cada seed, `FP8` alinhado inclusive em `loop_entry`, `TF32` ativo e mesma seleção de `best.pt`. Dados completos em [`multiseed_minilab_results.json`](multiseed_minilab_results.json).

- **Auditoria de contaminação do `CALAME-PT` vs. `train.bin` (`2,21B` tokens):** **`0 / 1.861` (`0,0%`)** de coincidência exata de 32-gramas entre os itens elegíveis (`215` itens são menores que 32 tokens); `15 / 2.046` (`0,733%`) em 16-gramas (e `3` itens com 32-gramas presentes em `val.bin`).
- **Novo teste por documento (`doc_heldout_200`):** `200` prefixos de `1.025` tokens extraídos de documentos longos de `val.bin` (delimitados por `EOS=1`), disjuntos de `orig_w`, `fresh_w` e das janelas de validação das 3 seeds, com `0` 32-gramas em `train.bin`.
- **Precisão de avaliação:** tensores `FP32` com `TF32` permitido na GPU (idêntico entre todos os braços pareados).

#### Resultados Agregados nas 3 Seeds Pareadas (`média ± desvio-padrão`, tensores `FP32` c/ `TF32`)

| Métrica / Split | `D2_k2fixed` (`22,67M`, `1,0×` KV) | `dense_16L` (`31,47M`, `1,6×` KV) | `dense_16L + interp.` *(congelado)* | **`count_D2_k2fixed`** (`22,97M`, `1,0×` KV) | `Δ` `COUNT − 16L` *(por seed)* | `Δ` `COUNT − 16L_interp` *(por seed)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fresh_clean_257` ↓** | `3,23107 ± 0,00362` | `3,20730 ± 0,00198` | `3,20036 ± 0,00205` | **`3,19410 ± 0,00054`** | **`−0,01320 ± 0,00252`** *(3/3)* | `−0,00627 ± 0,00260` *(3/3; IC t: `[−0,0127; +0,0002]`)* |
| **`doc_heldout_200` ↓** | `3,21552 ± 0,00170` | `3,19245 ± 0,00287` | `3,18394 ± 0,00276` | **`3,17581 ± 0,00152`** | **`−0,01664 ± 0,00350`** *(3/3)* | `−0,00813 ± 0,00340` *(3/3; IC t: `[−0,0166; +0,0003]`)* |
| **`CALAME-PT` `EM` ↑** | `38,60% ± 0,85%` | `38,73% ± 0,49%` | — | **`39,74% ± 0,67%`** | `+1,01 pp` *(3/3)* | — |
| **`CALAME-PT` `PPL` ↓** | `27,54 ± 0,76` | `26,39 ± 0,62` | — | **`25,00 ± 0,35`** | **`−1,39 PPL`** *(3/3)* | — |
| **`CALAME-PT` `BPB` ↓** | `0,9580 ± 0,0002` | `0,9544 ± 0,0008` | — | **`0,9458 ± 0,0016`** | **`−0,0086 BPB`** *(3/3)* | — |
| **`SciELO_clean` (bo) ↓** | `3,01951 ± 0,00257`\*\* | `3,08298 ± 0,00325`\*\*\* | **`3,00551 ± 0,00133`** | `3,01264 ± 0,00642` | `−0,07034` *(vs 16L puro)* | `+0,00714 ± 0,00729` *(16L+i vence 3/3 médias; 2/3 ICs)* |

*\*`count_D2_k2fixed (off)` = `3,28719 ± 0,00183` em `fresh_clean_257` (`+0,05612` acima de `D2_k2fixed`). \*\*`D2_k2fixed + frozen_interp(bo)`; `count_D2_k2fixed(bo)` vence `D2_k2fixed + interp(bo)` nas 3/3 seeds (`−0,00686 ± 0,00410`). \*\*\*`dense_16L` puro sem cartucho.*

#### Detalhamento por Seed (`fresh_clean_257` / `doc_heldout_200` / `CALAME PPL`)

| Seed | `D2_k2fixed` | `dense_16L` | `dense_16L + interp` | **`count_D2_k2fixed` (`on`)** | `Δ` vs. `D2` (`f257` / `doc200`) | `Δ` vs. `16L_interp` (`f257` / `doc200`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`101`** | `3,22791 / 3,21384 / 27,64` | `3,20921 / 3,19466 / 26,97` | `3,20242 / 3,18607` | **`3,19357 / 3,17430 / 25,05`** | `−0,03434 / −0,03953` | **`−0,00885 / −0,01177`** |
| **`202`** | `3,23503 / 3,21724 / 26,73` | `3,20526 / 3,18920 / 25,74` | `3,19831 / 3,18082` | **`3,19465 / 3,17578 / 24,63`** | `−0,04037 / −0,04145` | **`−0,00365 / −0,00504`** |
| **`303`** | `3,23028 / 3,21550 / 28,25` | `3,20742 / 3,19349 / 26,47` | `3,20036 / 3,18493` | **`3,19406 / 3,17733 / 25,33`** | `−0,03622 / −0,03816` | **`−0,00629 / −0,00760`** |

- **Custo de treino alinhado (`FP8 + TF32`):** `dense_16L` = `56,8 min` (`128,8k tok/s`, `4,42 GiB`); `D2_k2fixed` = `64,4 min` (`113,7k tok/s`, `5,90 GiB`); `count_D2_k2fixed` = **`65,9 min`** (`111,0k tok/s`, `5,99 GiB` — apenas `+2,3%` de tempo e `+90 MiB` de VRAM sobre `D2_k2fixed`).

### 7. Controle Decisivo `dense_16L + COUNT` (3 Seeds Pareadas) & Veredito do Mini-Lab

Para decidir entre **`dense + COUNT`** vs. **`D2_k2fixed + COUNT`** como núcleo da `Khaos-v2` (e fechar o controle que faltava de `dense_16L + interpolação normalizada` no `CALAME-PT`), treinamos [`run_dense16l_count_multiseed.py`](run_dense16l_count_multiseed.py) nas mesmas **3 seeds pareadas (`101`, `202`, `303`)**, com o mesmo orçamento (`439,1M` tokens, `FP8`/`TF32`, `EOS=1`, tabela 4-fold). Resultados completos em [`dense16l_count_multiseed_results.json`](dense16l_count_multiseed_results.json):

| Modelo (média ± dp em 3 seeds `101, 202, 303`) | Params | KV-cache | Treino (min / VRAM) | `fresh_clean_257` ↓ | `doc_heldout_200` ↓ | `CALAME` EM% / PPL ↓ / BPB ↓ | `SciELO_clean` (`bo` / interp.) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_16L` (puro) | `31,47M` | `1,6×` | `56,8m` / `4,42 GiB` | `3,20730 ± 0,00210` | `3,19245 ± 0,00253` | `38,73%` / `26,39` / `0,9544` | `3,05344` *(sem cartucho)* |
| `dense_16L + interp. norm.` *(congelado)* | `31,47M` | `1,6×` | `56,8m` / `4,42 GiB` | `3,20036 ± 0,00209` | `3,18394 ± 0,00247` | `38,76%` / `26,44` / `0,9525` | `3,00551 ± 0,00965` |
| `count_D2_k2fixed` (`post_prelude`, `k=2`) | `22,97M` | **`1,0×`** | `65,9m` / `5,99 GiB` | `3,19410 ± 0,00054` | `3,17581 ± 0,00152` | `39,74%` / `25,00` / `0,9458` | `3,01264 ± 0,00626` |
| **`count_dense_16L` (`post_prelude`)** | `31,77M` | `1,6×` | **`59,9m`** / **`4,49 GiB`** | **`3,15973 ± 0,00280`** | **`3,13900 ± 0,00151`** | **`40,45%`** / **`23,53`** / **`0,9374`** | **`2,98024 ± 0,01097`** |

#### Achados conclusivos (`3/3` seeds com IC `t` 95% estritamente abaixo de zero)

1. **`dense + COUNT` domina em qualidade, velocidade de treino e VRAM de treino:**
   - Em `fresh_clean_257`: `count_dense_16L` reduz **`−0,04757 ± 0,00439`** sobre `dense_16L` (`t`-IC 95% `[−0,0585; −0,0367]`) e **`−0,03437 ± 0,00247`** sobre `count_D2_k2fixed` (`t`-IC 95% `[−0,0405; −0,0282]`).
   - Em `doc_heldout_200`: reduz **`−0,05346 ± 0,00395`** sobre `dense_16L` (`t`-IC 95% `[−0,0633; −0,0437]`) e **`−0,03681 ± 0,00278`** sobre `count_D2_k2fixed` (`t`-IC 95% `[−0,0437; −0,0299]`).
   - Em `SciELO_clean` (cartucho científico *backoff*): quebra `3,00` nas **3/3 seeds** (`2,98024 ± 0,01097`), superando `count_D2_k2fixed` (`−0,03241`, `t`-IC 95% `[−0,0512; −0,0136]`) e também `dense_16L + interp. norm.` (`3,00551`). A troca de cartucho `bo − gv` no próprio `count_dense_16L` entrega `−0,0456` nat/tok (`3/3` seeds).
   - Em treino: **`59,9 min`** (`122,3k tok/s`) e **`4,49 GiB`** de VRAM — `6 min` mais rápido e `1,50 GiB` mais leve que `count_D2_k2fixed`.
2. **Controle decisivo no `CALAME-PT` (`2.076` itens, `0,0%` 32-grams vs `train.bin`):**
   - Dar interpolação normalizada ao `dense_16L` congelado quase não move o `CALAME-PT` (`38,73% → 38,76% EM`, `PPL 26,39 → 26,44`).
   - Já o `COUNT` neural em `count_dense_16L` entrega **`40,45% ± 0,54% EM`**, **`PPL = 23,53 ± 0,35`** (`−2,86` sobre `dense_16L` e `−2,91` sobre `16L + interp.`) e **`BPB = 0,9374 ± 0,0018`** — confirmando que o ganho do `COUNT` integrado às camadas internas não é replicado por interpolação pós-treino.
3. **Latência real token a token (Seed `101`, `bf16` eager, RTX 5060 Ti, `bs=1`):**
   - `ctx=256`: `dense_16L` `10,49 ms` (`95,4 tok/s`, NLL `3,215`) | **`count_dense_16L`** `11,70 ms` (`85,5 tok/s`, **NLL `3,155`**) | `count_D2_k2fixed` `12,29 ms` (`81,4 tok/s`, NLL `3,192`).
   - `ctx=768`: `dense_16L` `10,77 ms` (`92,9 tok/s`, KV `7,53 MiB`) | **`count_dense_16L`** `13,12 ms` (`76,2 tok/s`, KV `7,53 MiB`, **NLL `2,992`**) | `count_D2_k2fixed` `12,58 ms` (`79,5 tok/s`, **KV `4,71 MiB`**, NLL `3,032`).
4. **Veredito para a `Khaos-v2` (e trade-off honesto):**
   - **`dense + COUNT (post_prelude)`** é a arquitetura principal recomendada para a `Khaos-v2` (melhor qualidade em todos os testes, treino mais rápido e menor VRAM de treino).
   - **`D2_k2fixed + COUNT`** permanece como desafiante específico para cenários com restrição severa de **KV-cache (`1,0×` vs. `1,6×`)** ou orçamento estrito de parâmetros (`23M` vs. `32M`).
   - **Ressalva mantida (`off`):** desligar a tabela no `count_dense_16L` eleva `fresh_clean_257` para `3,2510` (`+0,0437` acima do `dense_16L` puro) — confirmando que o modelo depende da tabela ativa (ou de `table_dropout` maior no treino caso se deseje uso autônomo).

### 8. Notas de Design da Tabela & Escalabilidade em Inferência (para a `Khaos-v2`)

- **Cortes atuais da tabela:** `max_keys = 2.000.000` (mantendo os n-gramas de maior `total_count`), `min_count = 10` no GigaVerbo (`600M` tok/tabela) e `min_count = 3` / `max_keys = 1,5M` no cartucho `SciELO` (`66,5M` tok); `top_m = 16` próximos tokens quantizados em `uint8` (`1..255`, piso `1/255 ≈ 0,39%`, `0` = slot vazio).
- **`2M` chaves é sintonia de cache para *batch* de treino — não limite de inferência:** o degrau de `0,48 ms → 6,50 ms` em `3M` chaves ocorreu no L3 (`32 MiB`) do Ryzen 5700X em lotes de `16.384` tokens. Em inferência token a token (`bs = 1`), cada token faz apenas `max_order` buscas aleatórias na DRAM (`< 1 μs` mesmo fora do L3). Como a tabela não possui pesos treinados, **o mesmo checkpoint pode rodar em máquinas com mais RAM usando tabelas muito maiores (`8M–64M+` chaves) sem retreinar** (*inference-time scaling* do `COUNT`).
- **`max_order` não é fixo em `4`:** o motor C++ aceita `max_order` configurável (`1..8`) e o `CountFusionModule` recebe apenas os `top-J` (`J=2`) sufixos mais longos que deram *hit* (agnóstico à ordem). Paramos em `n = 4` porque com `600M` tokens `n = 4` já caía para `10,9%` de cobertura; em corpora maiores (`5B–20B` tok) com tabelas maiores, subir para `n = 5` ou `6` funciona no mesmo modelo.
- **Melhoria planejada para a `v2` (normalização de `conf`):** substituir `log1p(count)` bruto por frequência normalizada pelo tamanho do corpus (`log1p(count / corpus_tokens * 1e9)`), eliminando *count shift* entre treino, cartuchos pequenos (`SciELO`) e tabelas grandes de inferência.
- **Opções para triagem CPU/inferência da `v2` (sem retreinar):**
  - **Curva bidirecional de tamanho & `max_order` na inferência:** usando os checkpoints já treinados, medir tanto *inference-time scaling* (subir para `4M / 8M` chaves e `max_order ∈ {4, 5, 6}` sobre os `2,21B` tokens inteiros) quanto **degradação graciosa para perfis enxutos/edge** (`2M → 1M → 500k → 250k → off`) — além de comparar `top_m ∈ {8, 16, 32}` em cobertura, NLL e latência antes do piloto `50–60M`.
  - **Sobre `t+2` e Speculative Decoding:** evitar misturar `t+2` na entrada `COUNT` (alta entropia e diluição do sinal de `t+1`, salvo sob treino `MTP` em canal separado); em contrapartida, a mesma tabela `COUNT` em RAM pode ser aproveitada em inferência para **Speculative Decoding (*n-gram drafting* gratuito)** de `2–3` tokens por passo.

### 9. Mistura dos cartuchos GigaVerbo e SciELO na inferência

O [teste de mistura](bench_cart_mix.py) usa o checkpoint congelado `ms_count_D2_k2fixed_lr6e3_s101` em CPU, FP32, com quatro threads e duas voltas. Avaliamos os mesmos 200 documentos de `doc_heldout_200` e 200 artigos de `SciELO_clean` em todas as condições, com 1.024 previsões por documento. Os controles isolados e o *backoff* no SciELO reproduziram a auditoria multiseed da seed 101 com diferença inferior a 0,00001 nat.

Cada cartucho mantém sua própria tabela (`full600m` do GigaVerbo e `66.556.105` tokens do SciELO). Para uma fração $p$ de SciELO, o modelo recebe $(1-p) f_{GV} + p f_{Sci}$ antes da normalização na camada de fusão. O *gate* usa a mesma média ponderada dos máximos de `log1p(count)` de cada consulta. Se apenas um cartucho encontra o contexto, ele recebe peso integral. No controle por ordem, escolhemos o cartucho com o sufixo mais longo e damos preferência ao SciELO em caso de empate.

**Reprodução** a partir da raiz do repositório, com os cartuchos e o checkpoint da Etapa B disponíveis.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python experiments/count_memory/bench_cart_mix.py
```

O comando padrão avalia todas as proporções. Os resultados abaixo vieram de duas execuções, com [`--scielo 50` e os controles](cart_mix_s101.json) e [`--scielo 10 25 75 90`](cart_mix_s101_extra.json). A NLL está em nats por token, com valores menores indicando melhor previsão.

| Peso do SciELO | Português geral | SciELO | Δ geral vs. GigaVerbo | Δ SciELO vs. GigaVerbo |
| :--- | ---: | ---: | ---: | ---: |
| 0% | 3,174307 | 3,054212 | 0,000000 | 0,000000 |
| 10% | 3,172991 | 3,035834 | -0,001316 | -0,018378 |
| 25% | 3,175398 | 3,017062 | 0,001091 | -0,037150 |
| 50% | 3,189931 | 3,002464 | 0,015624 | -0,051748 |
| 75% | 3,218579 | 3,002543 | 0,044272 | -0,051669 |
| 90% | 3,245942 | 3,009136 | 0,071635 | -0,045076 |
| 100% | 3,272634 | 3,016969 | 0,098327 | -0,037243 |
| Backoff por ordem | 3,216728 | 3,007138 | 0,042421 | -0,047074 |

A mistura de 50% teve a menor perda observada no SciELO. A diferença para 75% foi de apenas 0,000079 nat. Em relação ao *backoff*, a redução foi de 0,004674 nat (IC 95% de −0,006810 a −0,002554 para a diferença de NLL, bootstrap pareado com 10.000 reamostragens por artigo). No português geral, a menor perda ocorreu com 10% de SciELO. A vantagem de 0,001316 nat sobre o GigaVerbo puro é pequena.

Para estimar a perda em uso misto, ponderamos as duas colunas pela fração $q$ de tokens científicos, calculando $(1-q)\,\mathrm{NLL}_{geral}+q\,\mathrm{NLL}_{SciELO}$. Entre os pesos testados, o menor valor estimado ocorre com 10% de SciELO até $q \approx 11,4\%$, com 25% entre 11,4% e 49,9% e com 50% acima desse ponto. Esses limites dependem dos dois conjuntos e da seed 101.

**Replicação na CPU nas 3 seeds (`101`, `202`, `303`) com GigaVerbo de 600M tokens**

Os arquivos [`cart_mix_s202_10_25_50_75_90.json`](cart_mix_s202_10_25_50_75_90.json) e [`cart_mix_s303_10_25_50_75_90.json`](cart_mix_s303_10_25_50_75_90.json) replicaram integralmente a curva em `count_D2_k2fixed`:

| Seed (`count_D2_k2fixed`) | `SciELO` 100% ↓ | `Backoff` ↓ | `Mix 50/50` ↓ | `Δ (mix50 − SciELO)` [IC 95%] | `Δ (mix50 − backoff)` [IC 95%] | `doc_heldout_200`: `GV` / `mix10` / `mix50` ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `101` | `3,01697` | `3,00714` | **`3,00246`** | **`−0,01451`** `[−0,01769; −0,01140]` | **`−0,00467`** `[−0,00681; −0,00255]` | `3,17431` / `3,17299` / `3,18993` |
| `202` | `3,02987` | `3,01968` | **`3,01383`** | **`−0,01604`** `[−0,01924; −0,01296]` | **`−0,00585`** `[−0,00792; −0,00376]` | `3,17578` / `3,17471` / `3,19230` |
| `303` | `3,02157` | `3,01111` | **`3,00974`** *(mix75: `3,00871`)* | **`−0,01183`** `[−0,01491; −0,00876]` | `−0,00137` `[−0,00352; +0,00075]` | `3,17733` / `3,17660` / `3,19473` |
| **Média 3 seeds** | `3,02280` | `3,01264` | **`3,00868`** | **`−0,01412 ± 0,00213`** (`3/3`) | `−0,00397 ± 0,00232` (`3/3` médias, `2/3` ICs) | `3,17581` / `3,17477` / `3,19232` |

**Controle de tamanho na CPU.** Com ambos os cartuchos em `66.556.105` tokens, o ganho da mistura sobre o SciELO puro persistiu nas três seeds. Entre as 204.800 posições de `SciELO_clean`, apenas o GigaVerbo reduzido incluiu o alvo entre os candidatos em 7.309 posições e apenas o SciELO em 22.743. Essas contagens medem cobertura dos cartuchos. A [seção 12](#12-resultados-da-linha-11c-nas-três-seeds) reúne as diferenças de perda e seus limites de interpretação.

### 10. Hipótese e protocolo de avaliação

**Hipótese da Linha #11c.** Um cartucho geral pode complementar o especializado mesmo quando todo o texto avaliado pertence ao domínio especializado. Uma explicação possível é que o geral oferece mais exemplos de construções comuns, enquanto o especializado cobre melhor termos e padrões locais. No SciELO, a mistura 50/50 superou o cartucho especializado na seed 101. A diferença de tamanho entre os cartuchos também pode explicar parte do ganho.

1. **Replicar o contraste principal.** Comparar 50/50 com 100% especializado nas seeds 202 e 303, mantendo o checkpoint congelado em cada comparação. Repetir a curva da seção 9 e os controles de GigaVerbo puro e *backoff* por ordem. Reportar a diferença pareada de NLL por documento, o IC 95% por reamostragem de documentos e os resultados de cada seed. Medir também a perda em português geral.
2. **Controlar o tamanho.** Construir um cartucho GigaVerbo com o mesmo orçamento de tokens do SciELO, amostrado dos quatro quadrantes de treino. Igualar `min_count`, `max_keys`, `top_m`, ordens e tratamento de EOS. Comparar a mistura com o GigaVerbo de 600M e com o reduzido. Medir cobertura por ordem e acerto do próximo token quando apenas um dos cartuchos contém o alvo entre os candidatos. Usar essa análise para investigar a origem do ganho.
3. **Testar um segundo domínio em Python.** Começar com uma coleção pequena de projetos abertos com licenças permissivas. Registrar fontes, revisões, licenças, filtros e estatísticas. Separar projetos inteiros entre construção do cartucho, validação e teste, agrupando forks e removendo duplicatas. Auditar sobreposição de 32-gramas com `train.bin` e o cartucho. Manter o BPE do checkpoint e medir NLL e bits por byte em código e em comentários/docstrings separadamente. Reservar o [MBPP](../../docs/eval-suite.md) para avaliação independente de código, excluindo suas soluções do cartucho.
4. **Avaliar transferência para o ENEM.** Construir um cartucho educacional com material didático aberto de procedência e licença verificadas. Excluir questões, alternativas, gabaritos e resoluções do [ENEM Challenge](../../docs/30-benchmark-enem.md), inclusive versões repetidas. Manter as 1.431 questões válidas para avaliação e ajustar a mistura em dados independentes. Aplicar o mesmo cartucho nas duas pontuações do `acc_pmi`, com e sem enunciado. Medir a diferença pareada de acerto por questão, além da NLL. Uma redução de perda no texto da prova pode ocorrer sem ganho de acerto.

**Critério de leitura.** O contraste principal é `NLL(50/50) − NLL(especializado)` no domínio especializado. Procurar redução nas três seeds e IC 95% pareado por documento abaixo de zero. A curva de pesos é exploratória. Se outro peso for escolhido, fixá-lo em validação antes de avaliar um conjunto de teste independente. Interpretar o resultado do ENEM separadamente, pela diferença de acerto.

### 11. Execução da Linha #11c por dispositivo

O preparo dos dados, a construção dos cartuchos e as consultas às tabelas `COUNT` em C++ usaram a CPU. A tabela abaixo indica onde o modelo calculou as previsões e a perda. Cada comparação manteve o mesmo dispositivo para todos os cartuchos e as três seeds (`101`, `202`, `303`). A inferência usou FP32 em todas as etapas, com TF32 desativado na GPU. Essa configuração vale para a Linha #11c. A auditoria anterior da Etapa B permitia TF32.

| Avaliação principal | Dispositivo | Amostra por seed | Condições |
| :--- | :--- | :--- | :--- |
| SciELO e português geral, GigaVerbo de 600M | CPU, 4 threads | 200 artigos e 200 documentos | Cartuchos isolados, cinco misturas e *backoff* por ordem |
| SciELO e português geral, cartuchos de mesmo tamanho | CPU, 4 threads | Os mesmos 200 artigos e 200 documentos | Cartuchos isolados e mistura 50/50 |
| Python | GPU RTX 5060 Ti | 244 janelas de 103 arquivos | Cartuchos isolados e mistura 50/50 |
| ENEM | GPU RTX 5060 Ti | 1.431 questões | Cartuchos isolados e mistura 50/50 |

**Verificações de paridade.** As execuções duplicadas da seed 101 serviram para comparar dispositivos e ficaram fora das médias. No SciELO, repetimos na GPU os 200 artigos com os dois tamanhos de GigaVerbo. A diferença absoluta entre os dispositivos no contraste `NLL(50/50) − NLL(SciELO)` ficou abaixo de 0,000001 nat por token nos dois casos. [Comparação SciELO](line11c_scielo_parity_s101.json)

No ENEM, a fila original da CPU salvou 50 questões antes da interrupção. A GPU recomeçou pela primeira questão e completou as três seeds. As 150 escolhas dos três cartuchos nesse trecho coincidiram entre dispositivos. Apenas as execuções completas na GPU entraram no resultado do ENEM.

Os [dados de origem](line11c_sources.json) registram versões, URLs, licenças, hashes SHA-256 e divisões por projeto. O [preparo](line11c_data.py) usa o BPE original e mantém os arquivos e cartuchos em `.cache/count_memory/line11c/`. A [avaliação](line11c_eval.py) compara os cartuchos isolados e a mistura 50/50 em FP32.

- **Controle de tamanho.** O GigaVerbo reduzido contém `66.556.105` tokens, com três separadores de oito EOS entre os quatro quadrantes. Os dois cartuchos usam `min_count=3`, `max_keys=1.500.000`, `top_m=16` e ordens de 1 a 4.
- **Python.** O cartucho tem `5.387.481` tokens de dez projetos. Dois projetos ficaram reservados para validação. Dos seis projetos de teste, 244 janelas de 1.025 tokens em 103 arquivos passaram pela auditoria de 32-gramas contra o cartucho e `train.bin`. A máscara de comentários e docstrings usa `tokenize` e a AST. O IC pareado reamostra arquivos. Cada símbolo do BPE ByteLevel representa um byte para o cálculo de BPB.
- **ENEM.** O cartucho inclui `1.082.476` tokens de 879 páginas de 25 livros do [Wikilivros em português](https://pt.wikibooks.org/wiki/Wikilivros:Sobre). O filtro exclui páginas que mencionam ENEM, vestibular ou gabarito e coincidências exatas de 16 tokens com enunciados, alternativas ou explicações das 1.431 questões válidas. As revisões das páginas ficam em `educational_meta.json` no cache. O teste mede `acc_pmi` e a NLL média da opção correta, com o mesmo cartucho no enunciado e no cálculo do prior. O progresso do ENEM é salvo a cada 25 questões.

**Tempo e precisão na amostra de paridade.** O [teste](line11c_parity.py) mediu os mesmos lotes da seed 101 em ambos os dispositivos. Os tempos excluem carregamento e aquecimento. A CPU processava o controle de tamanho simultaneamente, então os fatores de aceleração dependem dessa carga. [Medições](line11c_parity.json)

| Amostra | CPU | GPU | Aceleração | Diferença absoluta no contraste de NLL |
| :--- | ---: | ---: | ---: | ---: |
| Python, 16 janelas | 17,52 s | 0,59 s | 29,7× | 0,00000024 |
| ENEM, 40 questões | 45,99 s | 2,99 s | 15,4× | 0,00000021 |

As 120 escolhas de alternativa coincidiram na amostra de 40 questões. No Python, o contraste usa a perda por token. No ENEM, usa a perda média na alternativa correta.

Para reproduzir a partir da raiz, com os checkpoints e cartuchos da Etapa B disponíveis, use o ambiente local. O preparo só baixa arquivos ausentes e verifica o hash antes de utilizá-los. O arquivo do Wikilivros em `latest` pode mudar. Nesse caso, use a cópia compatível com o SHA-256 registrado.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
for stage in matched python enem
do
  .venv/bin/python -u experiments/count_memory/line11c_data.py "$stage"
done
for seed in 202 303
do
  .venv/bin/python -u experiments/count_memory/bench_cart_mix.py --seed "$seed"
done
for seed in 101 202 303
do
  .venv/bin/python -u experiments/count_memory/line11c_eval.py matched --seed "$seed"
done
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0
.venv/bin/python -u experiments/count_memory/line11c_parity.py
for stage in python enem
do
  for seed in 101 202 303
  do
    .venv/bin/python -u experiments/count_memory/line11c_eval.py "$stage" --seed "$seed" --device cuda
  done
done
```

Cada avaliação completa grava `line11c_<etapa>_s<seed>.json` em `experiments/count_memory/`. Para um teste rápido, acrescente `--limit 2` ao comando de avaliação. A execução local registra as filas em `.cache/count_memory/line11c/queue.log` e `gpu_queue.log`. O avaliador preserva resultados CUDA concluídos para evitar duplicação pela fila original da CPU.

### 12. Resultados da Linha #11c nas três seeds

| Dispositivo | Domínio | NLL geral | NLL especializada | NLL 50/50 | Δ mistura − especializada |
| :--- | :--- | ---: | ---: | ---: | ---: |
| CPU | SciELO com GigaVerbo reduzido | 3,091564 | 3,022804 | 3,017621 | −0,005183 |
| GPU | Python, todas as janelas | 2,633500 | 2,465598 | 2,426474 | −0,039124 |
| GPU | Python, código | 2,421093 | 2,180367 | 2,177685 | −0,002682 |
| GPU | Python, comentários e docstrings | 2,911942 | 2,839504 | 2,752611 | −0,086893 |

As médias acima atribuem o mesmo peso a cada seed. No SciELO, a mistura superou o cartucho especializado nas três seeds tanto com o GigaVerbo de 600M (Δ médio de −0,014125) quanto com o reduzido (−0,005183). O ganho menor com o cartucho reduzido sugere que o volume de dados contribui. O controle também muda os filtros da tabela geral e, portanto, não isola o efeito do volume.

Em Python, a mistura reduziu a perda nas três seeds no conjunto completo e nos comentários e docstrings. Nos tokens de código, o efeito variou de +0,006946 a −0,014759 nat por token. A evidência de ganho se concentra no texto em linguagem natural.

Resultados por seed para o controle de tamanho ([101](line11c_matched_s101.json), [202](line11c_matched_s202.json), [303](line11c_matched_s303.json)) e Python ([101](line11c_python_s101.json), [202](line11c_python_s202.json), [303](line11c_python_s303.json)).

**ENEM na GPU.** Nas 1.431 questões, a mistura reduziu a NLL média da alternativa correta de 4,332358 para 4,152077 frente ao cartucho educacional puro. O acerto médio por PMI foi de 21,90% com GigaVerbo, 21,92% com Wikilivros e 21,15% com a mistura. A diferença entre a mistura e o especializado foi de −0,77 ponto percentual. Os três ICs pareados por questão incluem zero. A queda na perda da resposta correta pode coexistir com pontuações maiores para outras alternativas.

| Seed | Δ acerto 50/50 − Wikilivros (pp) | IC 95% por questão (pp) |
| :--- | ---: | ---: |
| [101](line11c_enem_s101.json) | −0,42 | [−2,17, +1,33] |
| [202](line11c_enem_s202.json) | −0,84 | [−2,66, +0,98] |
| [303](line11c_enem_s303.json) | −1,05 | [−2,87, +0,70] |

### 13. Validação Multi-Cartucho e Normalização de Confiança no Vencedor `count_dense_16L` (3 seeds)

Para confirmar que os achados da Linha `#11c` se mantêm no candidato principal da `Khaos-v2` (`count_dense_16L`, `31,77M`) e testar a normalização de confiança por tamanho do corpus (`normalized_log_rate` e `mix_cartridge_packs` em [`src/khaos_core/nn/count_memory.py`](../../src/khaos_core/nn/count_memory.py)), executamos [`eval_dense16l_multicart.py`](eval_dense16l_multicart.py) em GPU `FP32` (`TF32=False`) nas 3 seeds ([`dense16l_multicart_results.json`](dense16l_multicart_results.json)):

| Conjunto (média 3 seeds em `count_dense_16L`) | `general` (`GV 600M`) ↓ | `spec_raw` ↓ | `spec_norm` (`600M`) ↓ | `mix50_raw` ↓ | `mix50_norm` ↓ | `dynamic_norm` ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `doc_heldout_200` (PT-BR geral) | **`3,13899`** | `3,24065` | `3,23317` | `3,15617` | `3,15589` | `3,16893` |
| `SciELO_clean` (200 artigos) | `3,02585` | `2,98994` | `2,98891` | **`2,97553`** | `2,97683` | `2,99201` |
| `Python` — todas as janelas (`244`) | `2,60928` | `2,45133` | `2,42525` | **`2,40836`** | `2,41780` | `2,42452` |
| `Python` — código puro (`141,7k` tok) | `2,39774` | `2,17020` | **`2,15392`** | `2,16024` | `2,17257` | `2,17070` |
| `Python` — comentários/docstrings (`108,1k` tok) | `2,88659` | `2,81988` | `2,78093` | **`2,73363`** | `2,73927` | `2,75725` |

- **Normalização de confiança (`spec_norm` vs. `spec_raw`):** no cartucho `Python` (`5,39M` tok, `111×` menor que o `GigaVerbo` de treino), apenas reescalar `log1p(count)` para a escala de `600M` cortou **`−0,02609` nat** no geral (`3/3` seeds) e atingiu o **menor valor absoluto em código puro (`2,15392`, `−0,244` nat abaixo do `GigaVerbo`)**.
- **Mistura `mix50` vs. heurística `dynamic_norm`:** `mix50_raw` bateu o recorde absoluto do Mini-Lab em `SciELO_clean` (**`2,97553`**) e em `Python` geral (**`2,40836`**). Já `dynamic_norm` (`order_bonus=1,5`) virou quase *hard backoff* e perdeu para `mix50` nas `3/3` seeds — registrando objetivamente que a `v2` deve treinar com `normalized_log_rate` nativa desde o início e usar `mix50` em domínios mistos ou cartucho único normalizado em código puro (ver ADR em [`docs/v2/01-decisao-arquitetura-v2.md`](../../docs/v2/01-decisao-arquitetura-v2.md)).
