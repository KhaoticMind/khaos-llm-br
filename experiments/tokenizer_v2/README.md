# Experimento Controlado — Tokenizador v2 (`experiments/tokenizer_v2/`)

Comparação controlada entre o tokenizador congelado do `Khaos-v1` (`16k`, regex GPT-2), **Regex-BPE moderno (`32.768`)** com dígitos `1` vs. `1–3` e **SuperBPE em 2 fases (`32.768`)** — avaliando compressão, fertilidade, indentação Python, integridade JSON/números, eficiência de Rényi e **interação real com o motor C++ `COUNT`**.

---

## 1. Corpus Aberto Estratificado (Zero Scraping)

Preparado por [`prepare_corpus.py`](prepare_corpus.py) (`~160 MB` UTF-8 de treino, todos abertos):
- **PT-BR (`55%`, `86,5 MB`):** `GigaVerbo v2 (edu_high)` shard `0` (`59,1 MB`), `SciELO CC-BY` primeiros `80%` (`16,9 MB`), `Wikipédia PT` (`10,6 MB`).
- **Python (`30%`, `49,1 MB`):** streaming direto de `codeparrot/codeparrot-clean` (Hugging Face Parquet).
- **Inglês técnico (`15%`, `24,3 MB`):** streaming direto de `HuggingFaceFW/fineweb-edu` (`sample-10BT`).

**Conjuntos *held-out* estritamente disjuntos:** `pt_general` (`2.476` docs: `CALAME-PT` + shard `00004` do GigaVerbo), `pt_scielo` (`200` artigos da cauda final de `20%`), `python_mbpp` (`257` funções do `MBPP sanitized`), `python_projects` (`107` arquivos reais de `httpx`, `pydantic`, `networkx`, `beautifulsoup4`, `pluggy`, `more-itertools`), `json_numbers` (`500` exemplos JSON + SQL), `en_tech` (`500` docs disjuntos do `FineWeb-Edu`).

---

## 2. Candidatos Avaliados ([`run_experiment.py`](run_experiment.py))

Todos os candidatos `v2` usam `vocab_size = 32.768`, `ByteLevel(use_regex=False)` (`100%` *round-trip* UTF-8) e `12` tokens especiais (`chat` + `<|think|>`/`<|/think|>` + `FIM`):

1. **`v1_16k`** *(baseline)*: tokenizador congelado do `Khaos-v1` (`16.384`, regex GPT-2, só PT-BR).
2. **`regex_bpe_32k_d1`**: Regex-BPE moderno (padrão Qwen/DeepSeek) — diacríticos `[\p{L}\p{M}]+`, **1 dígito `\p{N}`**, indentação Python ` {2,8}|\t+` preservada, sem grudar aspas/chaves JSON nas palavras.
3. **`regex_bpe_32k_d3`**: Mesmo Regex-BPE moderno, mas dígitos em blocos `\p{N}{1,3}` (estilo Llama 3).
4. **`superbpe_32k_t28k`**: SuperBPE em 2 fases — Fase 1 (`0 → 28.000`) com `REGEX_D1`; Fase 2 (`28.000 → 32.768`, `4.237` *superwords* reais) liberando fusão por espaços simples entre palavras, mantendo paredes rígidas em dígitos, quebras de linha, indentação e pontuação/JSON.
5. **`superbpe_32k_t26k`**: Mesmo SuperBPE com transição mais cedo (`26.000 → 32.768`, `5.840` *superwords*).

---

## 3. Resultados ([`results.json`](results.json))

### 3.1 Compressão (`bytes/token` ↑) e Qualidade Estrutural

| Tokenizador | `PT_gen` ↑ | `SciELO` ↑ | `MBPP` ↑ | `PyProj` ↑ | `JSON` ↑ | `EN` ↑ | `Ind4` / `Ind8` | `2026` (toks) | `Round-trip` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `v1_16k` | `4,715` | `4,495` | `2,174` | `2,150` | `1,977` | `2,869` | `1 / 2` | `2` | `100,0%` |
| **`regex_bpe_32k_d1`** | `4,823` | `4,568` | `3,142` | `3,542` | `2,200` | `4,003` | **`1 / 1`** | **`4`** | **`100,0%`** |
| `regex_bpe_32k_d3` | `4,862` | `4,683` | `3,150` | `3,565` | `2,416` | `4,087` | `1 / 1` | `2` | `100,0%` |
| `superbpe_32k_t28k` | **`4,978`** | **`4,708`** | `3,296` | `3,654` | `2,218` | **`4,129`** | `1 / 1` | `4` | `100,0%` |
| `superbpe_32k_t26k` | `4,971` | `4,697` | **`3,297`** | **`3,712`** | `2,218` | `4,107` | `1 / 1` | `4` | `100,0%` |

### 3.2 Saúde do Vocabulário & Interação Real com o Motor `COUNT` (`400k` chaves, ordens `1..4`)

| Tokenizador | Superwords | Vocab usado (`eval`) ↑ | Eficiência Rényi (`α=2,5`) ↑ | `COUNT SciELO` (`ord34` / `top16`) ↑ | `COUNT Python` (`ord34` / `top16`) ↑ |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `v1_16k` | `2` | `96,47%` | `0,5232` | `23,1%` / `51,4%` | `67,2%` / `77,3%` *(fragmentação alta)* |
| **`regex_bpe_32k_d1`** | `18` | **`88,96%`** | `0,4745` | **`25,1%` / `52,1%`** | **`33,7%` / `55,9%`** |
| `regex_bpe_32k_d3` | `18` | `89,22%` | `0,4738` | `22,9%` / `50,8%` | `32,8%` / `55,7%` |
| `superbpe_32k_t28k` | `4.237` | `84,48%` | `0,4827` | `21,2%` / `49,3%` | `31,8%` / `54,1%` |
| `superbpe_32k_t26k` | `5.840` | `82,17%` | `0,4837` | `21,3%` / `49,2%` | `31,6%` / `54,0%` |

---

## 4. Leitura Honesta e Recomendação

1. **Salto enorme de `v1_16k` para `32k` moderno:** em código Python real (`PyProj`), a compressão salta de `2,15 → 3,54 B/tok` (**`−39%` tokens por linha**: `15,16 → 9,20 tok/linha`), `indent4` e `indent8` passam a ocupar exatamente `1` token (`v1` quebrava `    def` em `['  ', ' ', ' def']`), inglês técnico melhora `+40%` e **PT-BR também melhora** (`4,715 → 4,823 B/tok`).
2. **Por que `SuperBPE` NÃO compensou em `32k` + `COUNT`:**
   - Em `32k` bilíngue (`PT-BR + Python + EN`), o `SuperBPE` entrega apenas **`+3,1%` a `+4,9%`** de compressão extra (longe dos `25%–33%` de vocabulários de `200k` do paper original) e já satura em `t26k` (`PT_gen` piora de `4,978 → 4,971`).
   - Em contrapartida, **derruba a cobertura do nosso `COUNT`** (`SciELO`: `52,1% → 49,3%` no `top-16` e `−3,9 pp` em 3–4 gramas; `Python`: `55,9% → 54,1%`) e aumenta a cauda de tokens pouco usados (`vocab_used`: `89,0% → 84,5%` / `82,2%`), o que prejudica modelos compactos (`150M`).
3. **Por que `regex_bpe_32k_d1` (`\p{N}`) supera `regex_bpe_32k_d3` (`\p{N}{1,3}`):**
   - Mantém **1 dígito por token** (`2026` → `['2','0','2','6']`, aritmética consistente em `150M–500M`, padrão Qwen/DeepSeek) **e** teve melhor taxa de acerto no `COUNT` (`52,1%` vs. `50,8%` no SciELO).

**Recomendação:** promover **`regex_bpe_32k_d1`** (`32.768`, dígitos `\p{N}`, `[\p{L}\p{M}]+`, indentação Python ` {2,8}|\t+`) para o código produtivo em `src/khaos_core/tokenizer/` com documentação completa em `docs/v2/03-tokenizador-v2.md`.
