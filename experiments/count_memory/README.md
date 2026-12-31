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

| Modelo / Política (`ctx = 256` \| `ctx = 768`) | `k̄` (`256` \| `768`) | Decode `mean` (`ms/tok`) | `p50` / `p95` (`ctx=768`, `ms`) | `tok/s` (`256` \| `768`) | Prefill (`ms`, `768`) | KV-cache (`768`) | RAM tabela | `NLL` (`256` \| `768`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_10L` | `1,00 \| 1,00` | `5,69 \| 5,71` | `5,69 / 5,83` | `175,8 \| 175,2` | `6,17` | `4,71 MB` | `0 MB` | `3,2721 \| 3,1081` |
| `dense_16L` | `1,00 \| 1,00` | `9,03 \| 9,05` | `8,97 / 9,60` | `110,8 \| 110,5` | `9,67` | `7,53 MB` | `0 MB` | `3,2096 \| 3,0327` |
| `D2_k2fixed` (`pre=1`) | `2,00 \| 2,00` | `9,52 \| 9,63` | `9,53 / 10,17` | `105,1 \| 103,9` | `6,87` | `4,71 MB` | `0 MB` | `3,2244 \| 3,0496` |
| `D2_elastic + E2 (λ=0,02)` | `1,56 \| 1,53` | `8,28 \| 8,18` | `9,62 / 9,79` | `120,7 \| 122,3` | `6,77` | `4,71 MB` | `0 MB` | `3,2396 \| 3,0893` |
| **`count_10L_post_prelude`** | `1,00 \| 1,00` | **`6,45 \| 6,47`** | **`6,41 / 6,84`** | **`155,1 \| 154,6`** | `7,53` | `4,71 MB` | `162,4 MiB` | `3,2109 \| 3,0533` |
| `count_D2_elastic` (`k=1, pre=1`) | `1,00 \| 1,00` | `7,05 \| 7,10` | `7,00 / 7,50` | `141,9 \| 140,8` | `8,23` | `4,71 MB` | `162,4 MiB` | `3,2126 \| 3,0572` |
| **`count_D2_elastic + E2 (λ=0,02)`** | `1,36 \| 1,38` | **`8,53 \| 8,47`** | `7,21 / 10,61` | **`117,3 \| 118,1`** | `7,93` | `4,71 MB` | `162,4 MiB` | `3,2045 \| 3,0434` |
| `count_D2_elastic` (`k=2, pre=1`) | `2,00 \| 2,00` | `10,29 \| 10,41` | `10,27 / 10,96` | `97,2 \| 96,1` | `8,02` | `4,71 MB` | `162,4 MiB` | `3,1954 \| 3,0357` |
| **`count_D2_k2fixed` (`pre=1`)** | `2,00 \| 2,00` | `10,41 \| 10,31` | `10,25 / 10,50` | `96,1 \| 97,0` | `7,96` | `4,71 MB` | `162,4 MiB` | **`3,1854 \| 3,0208`** |
| **`count_D2_k2fixed` (`pre=2`)** | `2,00 \| 2,00` | `10,39 \| 10,38` | `10,26 / 11,00` | `96,3 \| 96,3` | `11,46` | `4,71 MB` | `162,4 MiB` | **`3,1852 \| 3,0188`** |

*Breakdown e leitura prática:*
- **Custo CPU + transferência é mínimo:** o lookup C++ (`count_lookup_last`) leva **`0,026 ms/tok`** (`26 μs`) e a cópia H2D leva **`0,041 ms/tok`** (`41 μs`), somando **`0,067 ms/tok`**. O restante do overhead de `~0,70–0,80 ms/tok` (`count_10L` vs. `10L` e `count_D2` vs. `D2`) vem do lançamento de kernels Python/eager do `CountFusionModule` (`embedding_bag` + 3 `RMSNorm` + 2 `Linear`) em `bs=1` sem CUDA Graph.
- **Três pontos claros na fronteira Pareto (`1,0×` KV-cache, `162,4 MiB` RAM de tabela):**
  1. **`count_10L_post_prelude` (velocidade):** **`155 tok/s`** (**`1,40×` mais rápido que `dense_16L`**) com qualidade quase igual ao `16L` em `ctx=256` (`3,2109` vs `3,2096`) e `37,5%` menos KV-cache.
  2. **`count_D2_elastic + E2 (λ=0,02)` (equilíbrio adaptativo):** **`117–118 tok/s`** (`1,06–1,07×` sobre `dense_16L`, `1,21–1,23×` sobre `count_D2 k=2`), vencendo `RAND` e `LIN` em `ctx=768` (`−0,00583 [−0,0107; −0,0016]` vs `RAND`, `64,1%` do ganho `k1→k2` preservado; em `ctx=256` o `Δ` vs `RAND` foi `−0,00320 [−0,0067; +0,0002]`, pois o `COUNT` estreitou o gap `k1→k2`).
  3. **`count_D2_k2fixed` (qualidade máxima):** melhor NLL em ambos os contextos (`3,1852 / 3,0188`), `37,5%` menos KV-cache e `27%` menos pesos GPU que `dense_16L`, ao custo de `~14%` mais latência por token em modo eager (`10,3–10,4 ms` vs `9,0 ms`).

### 6. Etapa B — Fechamento do Mini-Lab `22M` com 3 Seeds Pareadas ([`run_multiseed_minilab.py`](run_multiseed_minilab.py))

Bateria controlada de **3 seeds inéditas pareadas (`101`, `202`, `303`)** comparando os 3 finalistas (`dense_16L`, `D2_k2fixed`, `count_D2_k2fixed`) sob **condições 100% idênticas**: separador real `EOS=1` com cache hash-verificado, amostrador estritamente contido em cada quadrante (0 cruzamentos de fronteira), sequência exata de lotes compartilhada dentro de cada seed, `FP8` alinhado inclusive em `loop_entry`, `TF32` ativo e mesma seleção de `best.pt`. Dados completos em [`multiseed_minilab_results.json`](multiseed_minilab_results.json).

- **Auditoria de contaminação do `CALAME-PT` vs. `train.bin` (`2,21B` tokens):** **`0 / 1.861` (`0,0%`)** em 32-gramas; `15 / 2.046` (`0,733%`) em 16-gramas.
- **Novo teste por documento (`doc_heldout_200`):** `200` documentos inteiros de `val.bin` (delimitados por `EOS=1`), disjuntos de `orig_w` e `fresh_w`, com `0` 32-gramas em `train.bin`.

#### Resultados Agregados nas 3 Seeds Pareadas (`média ± desvio-padrão`, `FP32`)

| Métrica / Split | `D2_k2fixed` (`22,67M`, `1,0×` KV) | `dense_16L` (`31,47M`, `1,6×` KV) | `dense_16L + interp.` *(congelado)* | **`count_D2_k2fixed`** (`22,97M`, `1,0×` KV) | `Δ` `COUNT − 16L` *(por seed)* | `Δ` `COUNT − 16L_interp` *(por seed)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fresh_clean_257` ↓** | `3,23107 ± 0,00362` | `3,20730 ± 0,00198` | `3,20036 ± 0,00205` | **`3,19410 ± 0,00054`** | **`−0,01320 ± 0,00252`** *(3/3)* | **`−0,00627 ± 0,00260`** *(3/3)* |
| **`doc_heldout_200` ↓** | `3,21552 ± 0,00170` | `3,19245 ± 0,00287` | `3,18394 ± 0,00276` | **`3,17581 ± 0,00152`** | **`−0,01664 ± 0,00350`** *(3/3)* | **`−0,00813 ± 0,00340`** *(3/3)* |
| **`CALAME-PT` `EM` ↑** | `38,60% ± 0,85%` | `38,73% ± 0,49%` | — | **`39,74% ± 0,67%`** | `+1,01 pp` *(3/3)* | — |
| **`CALAME-PT` `PPL` ↓** | `27,54 ± 0,76` | `26,39 ± 0,62` | — | **`25,00 ± 0,35`** | **`−1,39 PPL`** *(3/3)* | — |
| **`CALAME-PT` `BPB` ↓** | `0,9580 ± 0,0002` | `0,9544 ± 0,0008` | — | **`0,9458 ± 0,0016`** | **`−0,0086 BPB`** *(3/3)* | — |
| **`SciELO_clean` (bo) ↓** | `3,01951 ± 0,00257`\*\* | `3,08298 ± 0,00325`\*\*\* | **`3,00551 ± 0,00133`** | `3,01264 ± 0,00642` | `−0,07034` *(vs 16L puro)* | `+0,00714 ± 0,00729` *(16L+i vence 2/3)* |

*\*`count_D2_k2fixed (off)` = `3,28719 ± 0,00183` em `fresh_clean_257` (`+0,05612` acima de `D2_k2fixed`). \*\*`D2_k2fixed + frozen_interp(bo)`; `count_D2_k2fixed(bo)` vence `D2_k2fixed + interp(bo)` nas 3/3 seeds (`−0,00686 ± 0,00410`). \*\*\*`dense_16L` puro sem cartucho.*

#### Detalhamento por Seed (`fresh_clean_257` / `doc_heldout_200` / `CALAME PPL`)

| Seed | `D2_k2fixed` | `dense_16L` | `dense_16L + interp` | **`count_D2_k2fixed` (`on`)** | `Δ` vs. `D2` (`f257` / `doc200`) | `Δ` vs. `16L_interp` (`f257` / `doc200`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`101`** | `3,22791 / 3,21384 / 27,64` | `3,20921 / 3,19466 / 26,97` | `3,20242 / 3,18607` | **`3,19357 / 3,17430 / 25,05`** | `−0,03434 / −0,03953` | **`−0,00885 / −0,01177`** |
| **`202`** | `3,23503 / 3,21724 / 26,73` | `3,20526 / 3,18920 / 25,74` | `3,19831 / 3,18082` | **`3,19465 / 3,17578 / 24,63`** | `−0,04037 / −0,04145` | **`−0,00365 / −0,00504`** |
| **`303`** | `3,23028 / 3,21550 / 28,25` | `3,20742 / 3,19349 / 26,47` | `3,20036 / 3,18493` | **`3,19406 / 3,17733 / 25,33`** | `−0,03622 / −0,03816` | **`−0,00629 / −0,00760`** |

- **Custo de treino alinhado (`FP8 + TF32`):** `dense_16L` = `56,8 min` (`128,8k tok/s`, `4,42 GiB`); `D2_k2fixed` = `64,4 min` (`113,7k tok/s`, `5,90 GiB`); `count_D2_k2fixed` = **`65,9 min`** (`111,0k tok/s`, `5,99 GiB` — apenas `+2,3%` de tempo e `+90 MiB` de VRAM sobre `D2_k2fixed`).

### 7. Veredito Consolidado do Mini-Lab `22M` & Próximos Passos

1. **Critério decisivo superado em português geral (`3/3` seeds):** com `FP8`/`TF32`, `EOS=1` e amostragem 100% pareados, `count_D2_k2fixed` (`22,97M`, `1,0×` KV) superou `D2_k2fixed`, `dense_16L` **e até `dense_16L + interpolação normalizada`** em **todas as 3 seeds** tanto em `fresh_clean_257` (`−0,00627 ± 0,00260`), quanto no teste inédito por documento `doc_heldout_200` (`−0,00813 ± 0,00340`), e venceu nas 3 métricas do `CALAME-PT` (`EM +1,01 pp`, `PPL −1,39`, `BPB −0,0086`, com `0,0%` de contaminação de 32-gramas).
2. **Leitura honesta de troca de domínio (`SciELO_clean`):** `count_D2_k2fixed` vence `D2_k2fixed + interp` nas 3/3 seeds (`−0,00686 ± 0,00410`), mas quando se dá a mesma interpolação normalizada (`resid_to_lm`, `λ=0,15`) ao `dense_16L` maior (`31,47M`), o `16L + interp` fica ligeiramente à frente na média das 3 seeds (`3,00551` vs `3,01264`, com maior variância entre seeds no `COUNT` fora de domínio).
3. **Fronteira prática para a `Khaos-v2`:** a linha `COUNT (post_prelude, raw m=16)` está validada em `22M` como principal candidata arquitetural (em combinação com `D2_k2fixed` para máxima qualidade/`1,0×` KV, `D2_elastic + E2` para equilíbrio adaptativo a `118 tok/s`, ou `dense + COUNT` para máxima velocidade a `155 tok/s`). Antes de comprometer um treino longo em `100M+`, vale rodar um piloto intermediário de transferência de escala (ex.: `~50–60M`) e testar `table_dropout` maior se o modo `off` sem tabela for requisito de produto.
