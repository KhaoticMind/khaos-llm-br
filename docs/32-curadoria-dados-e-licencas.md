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

Veja os comandos de execução em [`curation/README.md`](../curation/README.md).
