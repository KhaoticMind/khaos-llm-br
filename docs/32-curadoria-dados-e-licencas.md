# 32. Curadoria de Dados Abertos, Licenças e Limpeza de PDFs (`curation/`)

> **Resumo em 1 frase:** antes de expandir o corpus para a `Khaos-v2` (inclusive com textos longos de `4k–32k` tokens), criamos um módulo dedicado de **curadoria de dados (`curation/`)** que separa cada documento pelo seu **tipo exato de licença aberta** e limpa PDFs acadêmicos com 7 filtros estruturais — indo muito além de um `pymupdf` cru.

---

## 1. Política de Licenças: o que entra e o que fica de fora?

*(Guia prático de engenharia de dados abertos adotado por projetos como OLMo/AllenAI, BigScience e Hugging Face; não constitui aconselhamento jurídico formal.)*

Nosso objetivo é duplo: **treinar o modelo** e **poder publicar o dataset limpo como dado aberto** no GitHub / Hugging Face com transparência total de atribuição. Por isso, o classificador [`curation/licenses.py`](../curation/licenses.py) separa todos os registros em **3 buckets aceitos** (do mais permissivo ao mais restritivo) e **rejeita todo o resto**:

| Bucket (`.parquet` separado) | Licenças aceitas | Treinar modelo? | Redistribuir dataset aberto? | Observação |
| :--- | :--- | :---: | :---: | :--- |
| **`public_domain_cc0`** 🟢 | Domínio Público, PDM, `CC0` | ✅ Sim | ✅ Sim | Sem restrições |
| **`cc_by`** 🟢 | `CC BY` (`2.0`, `3.0`, `4.0`) | ✅ Sim | ✅ Sim *(com atribuição)* | Padrão ouro de dados abertos no Brasil |
| **`cc_by_sa`** 🟡 | `CC BY-SA` (`2.0`, `3.0`, `4.0`) | ✅ Sim | ✅ Sim *(dataset herda `CC BY-SA`)* | Mesmo regime da Wikipedia da `v1.0.0` |
| **Rejeitado (`None`)** 🔴 | `CC BY-NC`, `CC BY-ND`, `CC BY-NC-ND`, `openAccess` genérico sem licença explícita | ❌ Bloqueado | ❌ Bloqueado | Nunca entra nos Parquets! |

### Por que separar os Parquets finais por tipo de licença?
- **Auditoria instantânea:** se um dia quisermos publicar um dataset **100% `CC BY` / `CC0`** (sem *ShareAlike*), basta usar `bdtd_public_domain_cc0.parquet` + `bdtd_cc_by.parquet` sem reprocessar nada.
- **Atribuição preservada:** cada linha dos Parquets guarda `title`, `authors`, `institution`, `year`, `license_url`, `source_url` e `pdf_url`.
- **Regra conservadora + guarda jurídica no texto bruto:** se qualquer campo de direitos mencionar `NC`/`ND`, o registro é rejeitado; **além disso**, escaneamos o texto bruto das primeiras páginas do próprio PDF para bloquear contradições reais de metadado (ex.: repositórios que marcam `CC0` na API mas imprimem *"É expressamente proibida a comercialização deste documento"* na ficha catalográfica!).

---

## 2. Pipeline de Limpeza Nível Produção (`curation/pdf_clean.py`)

Em vez de criar dezenas de regexes frágeis para o template de cada universidade, seguimos heurísticas **estruturais e estatísticas** no padrão de pipelines de produção (*FineWeb* / *Dolma* / *Gopher*):

1. **Guarda jurídica no texto bruto:** bloqueia declarações explícitas de restrição comercial ou *All Rights Reserved* mesmo quando o metadado da API diz `CC0`/`CC BY`.
2. **Geometria de cabeçalhos e rodapés (`pymupdf` blocks):** lê `(x0, y0, x1, y1)` de cada bloco e remove automaticamente linhas repetidas no topo (`y0 < 9%`) ou base (`y1 > 91%`) em `>= 25%` das páginas, além de números isolados de página.
3. **Filtros estatísticos por página (incluindo idioma):**
   - Descarta páginas curtas de ficha catalográfica/sumário pontilhado (`1. Introdução ........ 15`), tabelas estilhaçadas (`alpha < 50%` ou linhas médias `< 18` chars);
   - **Idioma página a página (limiar folgado `pt_stopword_ratio < 0,08`):** preserva livremente páginas em português que contenham termos técnicos, código Python ou citações curtas em inglês, mas remove automaticamente páginas inteiras em outro idioma (ex.: artigos anexados em inglês que desperdiçariam subtokens no nosso BPE pt-BR).
4. **Corte automático de seções pós-textuais:** trunca em cabeçalhos isolados de `REFERÊNCIAS` / `BIBLIOGRAFIA` / `ANEXOS` nos últimos 45% do documento.
5. **Reconstrução limpa de fluxo (dentro e entre páginas):** deshifeniza (`desenvolvi-\nmento` → `desenvolvimento`), une quebras de linha artificiais (mesmo após maiúsculas/siglas como `LightGBM\nserializado`) e emenda frases que atravessam viradas de página sem criar `\n\n` falsos.
6. **Heurísticas Gopher/FineWeb no documento final:** descarta PDFs escaneados (`< 180` chars/página), excesso de `(cid:...)`/`\ufffd`, excesso de linhas duplicadas (`dup_line_ratio > 0,30`), baixa razão alfabética (`< 0,65`) ou idioma fora do português (`pt_stopword_ratio < 0,16`).
7. **Anonimização de PII (`redact_pii`):** substitui e-mails pessoais (`[EMAIL]`), CPF formatado (`[CPF]`) e telefones brasileiros com DDD (`[TELEFONE]`) sem criar falsos positivos em ISSN, DOI, anos ou tabelas científicas.
8. **Deduplicação exata (`SHA-256`):** evita teses depositadas em duplicidade na BDTD.

---

## 3. Fonte 1: BDTD / Ibict (`curation/collect_bdtd.py`)

- **API oficial aberta:** `https://bdtd.ibict.br/vufind/api/v1/search`
- **Idioma:** `language:por`
- **Vantagens sobre os CSVs da CAPES:**
  - Texto em **caixa normal (`mixed case`)** (os CSVs da CAPES vêm 100% em `CAIXA ALTA`);
  - Metadado explícito de licença (`dc.rights.driver.fl_str_mv`);
  - Link direto para o **PDF integral** (`bitstream.url.fl_str_mv`), gerando documentos longos de `10k–60k` tokens ideais para pré-treino acadêmico e extensão de contexto da `Khaos-v2`!

---

## 4. Fonte 2: SciELO Brasil em JATS XML (`curation/collect_scielo.py`)

- **API oficial aberta:** `https://articlemeta.scielo.org/api/v1/article/identifiers/` (`collection=scl`) + XML completo em `?format=xml&lang=pt`.
- **Vantagens estruturais sobre PDF:**
  - Extração semântica direta do **JATS XML** (`curation/jats_clean.py`), sem artefatos de quebra de página, cabeçalhos repetidos ou duas colunas;
  - Preservação fiel de **seções Markdown (`##`)** e **tabelas Markdown reais (`| col |`)** — resolvendo a limitação de PDFs onde tabelas precisam ser descartadas (`3.767` tabelas válidas já nos primeiros `5.000` artigos);
  - Licenciamento limpo e padronizado (nos artigos pós-2018 da SciELO Brasil, quase a totalidade já é **`CC BY 4.0`** explícito no próprio XML).

---

## 5. Taxonomia Oficial, Diagnóstico de Viés e Objetivo de Balanceamento por Área

### 5.1 Categorização 100% oficial do corpus (`curation/categories.py` e `curation/categorize_corpus.py`)

Para evitar que o corpus científico fique implicitamente enviesado para poucas áreas do conhecimento, adotamos as **8 Grandes Áreas oficiais do CNPq / SciELO** gravadas diretamente nas colunas `subject_area` e `subject_subarea` de todos os Parquets:

- **SciELO Brasil:** baixamos uma única vez o catálogo oficial completo dos **`428` periódicos** da coleção `scl` via `articlemeta.scielo.org/api/v1/journal/` (campos `v441` = Grande Área e `v440` = Subárea, em cache local `data/curated/scielo/journals_catalog.json`) e cruzamos pelo **ISSN embutido no `record_id`** (`S<ISSN>...`). Cobertura alcançada: **`5.000 / 5.000` (100,0%)**.
- **BDTD / Ibict:** extraímos diretamente a taxonomia **`CNPQ::...`** presente em `subjects` (com fallback lexical conservador para os ~4% sem tag explícita). Cobertura alcançada: **`361 / 362` (99,7%)**.

### 5.2 Diagnóstico da coleta inicial (sem estratificação)

A primeira coleta cronológica da SciELO (`5.000` artigos) somada à BDTD (`362` teses) revelou um **desequilíbrio severo**: **77,9% de todos os tokens** estavam concentrados em apenas 3 áreas (*Humanas*, *Saúde* e *Sociais Aplicadas*), enquanto as outras 5 áreas juntas representavam só **22,1%**:

| Grande Área (CNPq / SciELO) | Periódicos SciELO | Docs (SciELO + BDTD) | % Docs | Tokens BPE Est. | % Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ciências Humanas** | 95 | 1.239 *(1.133 + 106)* | 23,1% | **16,73M** | **32,5%** |
| **Ciências da Saúde** | 129 | 2.337 *(2.293 + 44)* | 43,6% | **14,31M** | **27,8%** |
| **Ciências Sociais Aplicadas** | 59 | 705 *(659 + 46)* | 13,1% | **9,04M** | **17,6%** |
| **Engenharias** | 26 | 279 *(230 + 49)* | 5,2% | **3,32M** | **6,5%** |
| **Linguística, Letras e Artes** | 20 | 276 *(262 + 14)* | 5,1% | **3,31M** | **6,4%** |
| **Ciências Exatas e da Terra** | 17 | 132 *(62 + 70)* | 2,5% | **2,34M** | **4,6%** |
| **Ciências Agrárias** | 52 | 268 *(263 + 5)* | 5,0% | **1,39M** | **2,7%** |
| **Ciências Biológicas** | 30 | 125 *(98 + 27)* | 2,3% | **0,95M** | **1,9%** |
| Sem classificação *(BDTD)* | — | 1 | 0,0% | 0,02M | 0,0% |
| **TOTAL** | **428** | **5.362** | **100%** | **51,41M** | **100%** |

### 5.3 Decisão arquitetural de dados e objetivo de expansão

1. **Parar a coleta cronológica cega:** paginar a ArticleMeta apenas por data naturalmente super-representa *Ciências da Saúde* (`129` periódicos de alto volume anual) e sub-representa *Exatas*, *Biológicas*, *Agrárias*, *Engenharias* e *Letras/Artes*.
2. **Balancear por volume de TOKENS (não apenas por nº de artigos):** artigos de *Humanas* e *Sociais Aplicadas* têm média de `~9,4k–10,4k` tokens/artigo na SciELO, quase o dobro de *Saúde*, *Agrárias* e *Biológicas* (`~4,7k–5,8k` tokens/artigo). Igualar por **tokens por Grande Área** garante exposição equilibrada durante o pré-treinamento do LLM.
3. **Estratégia técnica de coleta estratificada (validada na API):**
   - Usar o filtro oficial `issn=<ISSN>` em `articlemeta.scielo.org/api/v1/article/identifiers/` para coletar seletivamente em **round-robin** apenas nas Grandes Áreas abaixo da cota (alternando entre os periódicos dentro de cada área, com teto opcional por revista para evitar dominância de um único periódico);
   - **Não coletar novos artigos** de áreas que já atingiram a meta (hoje *Humanas* e *Saúde* já estão próximas ou acima do alvo);
   - Para áreas com menos periódicos ativos em pt-BR na SciELO (especialmente *Ciências Exatas e da Terra* — `17` periódicos, parte deles em inglês — e *Linguística, Letras e Artes* — `20` periódicos), prever recuo automático de `--from-date` (ex.: `2012-01-01`) e/ou complemento direcionado via BDTD.
4. **Resultado da expansão estratificada SciELO Brasil (Opção B — ✅ concluída):**
   - **Comando executado:** `.venv/bin/python -u curation/collect_scielo.py --target-tokens-per-area 15000000 --limit 15000 --delay 0.25` (com pré-filtro de idioma/licença `v350`/`v541` + *water-filling* priorizando sempre a área mais deficitária + fallback até `2010-01-01`).
   - **Resultado final (`11.110` docs | `~94,62M` tokens BPE | `11.007` tabelas Markdown | `139,3 MiB` zstd | `100%` licenças permissivas):**
     - **5 de 8 áreas atingiram 100% da meta (`15,0M+` tokens):** *Humanas* (`16,73M`), *Sociais Aplicadas* (`15,01M`), *Engenharias* (`15,01M`), *Saúde* (`15,00M`) e *Linguística, Letras e Artes* (`15,00M`).
     - **3 áreas atingiram o teto real de artigos pt-BR `CC-BY` da SciELO Brasil (2010–2026):** *Agrárias* (`10,11M`, `7,3×` maior que antes), *Exatas e da Terra* (`5,29M`, `2,3×`) e *Biológicas* (`2,44M`, `2,6×`). Como periódicos brasileiros dessas 3 áreas publicam majoritariamente em inglês, eventuais reforços futuros virão naturalmente de teses/dissertações da **BDTD** (onde a redação em pt-BR predomina).

Veja os comandos de execução em [`curation/README.md`](../curation/README.md).
