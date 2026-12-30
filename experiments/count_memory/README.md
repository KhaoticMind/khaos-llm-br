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

### 5. Ressalvas Metodológicas & Próximos Passos Antes de Escalar (`100M` / `Khaos-v2`)

1. **Semente única (`seed=42`):** os ICs acima medem variação entre janelas/artigos com pesos fixos. Fechar o Mini-Lab `22M` com **3 seeds pareadas** (`D2_k2fixed` com/sem `COUNT` e `dense_16L`) com precisão FP8/TF32 idêntica (`loop_entry` alinhado).
2. **Latência real de inferência token a token:** medir prefill + decode (`lookup CPU → cópia CPU→GPU → embedding_bag + gate`, KV-cache, RAM real `~162 MiB/tabela`, latência p50/p95) e suporte a `k_per_token` (`COUNT + E2`) antes de decidir entre `k2fixed` e `elastic`.
3. **Dependência do cartucho (`off`):** `table_dropout = 0,15` ainda deixa perda de `+0,053` a `+0,058` nat em modo `off`; testar dropout maior ou crescente se o uso sem tabela for requisito.
4. **Higiene técnica para multi-seed / `100M`:** usar `EOS = 1` em [`build_folds.py`](build_folds.py), guardar `start + seq_len` na seleção de quadrante do `KFoldCountPrefetcher`, validar hashes nos caches, checar contaminação do `CALAME-PT` contra `train.bin` e remover o limite fixo de `16.384` IDs em [`_count_engine.cpp`](_count_engine.cpp).
