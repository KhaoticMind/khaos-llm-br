# Curadoria de Dados Abertos (`curation/`)

> **Resumo em 1 frase:** pipeline modular, auditável e separado por **bucket de licença** (`Domínio Público/CC0`, `CC BY` e `CC BY-SA`) para coletar, limpar e validar corpora abertos em pt-BR (começando pela **BDTD/Ibict**) prontos para treino e redistribuição pública.

---

## 1. Estrutura da pasta `curation/`

| Arquivo | Papel |
| :--- | :--- |
| [`licenses.py`](licenses.py) | Classificador estrito de licenças (`public_domain_cc0`, `cc_by`, `cc_by_sa` ou rejeitado). Bloqueia automaticamente `NC`, `ND` e `openAccess` genérico sem licença explícita. |
| [`categories.py`](categories.py) | Taxonomia oficial das **8 Grandes Áreas CNPq / SciELO** (mapeamento determinístico de `v441`/`v440` da SciELO e `CNPQ::...` da BDTD). |
| [`categorize_corpus.py`](categorize_corpus.py) | Baixa o catálogo oficial dos `428` periódicos SciELO Brasil, enriquece os Parquets (SciELO + BDTD) com `subject_area`/`subject_subarea` e gera `data/curated/category_report.json`. |
| [`pdf_clean.py`](pdf_clean.py) | Pipeline de extração e limpeza estrutural de PDFs acadêmicos (guarda anti-NC no texto bruto, geometria de blocos, idioma por página, tabelas quebradas, PII e heurísticas Gopher/FineWeb). |
| [`jats_clean.py`](jats_clean.py) | Extrator de **JATS XML (SciELO)** para Markdown limpo preservando seções, tabelas Markdown reais (`\| col \|`) e anonimização de PII. |
| [`collect_bdtd.py`](collect_bdtd.py) | Coletor retomável da API REST aberta da **BDTD/Ibict** (`data/curated/bdtd/`). |
| [`collect_scielo.py`](collect_scielo.py) | Coletor retomável da **SciELO Brasil (`collection=scl`)** via ArticleMeta + JATS XML (`data/curated/scielo/`). |

Para a explicação completa e didática da nossa política de licenças e dos 7 filtros de limpeza de PDF, leia [`docs/32-curadoria-dados-e-licencas.md`](../docs/32-curadoria-dados-e-licencas.md).

---

## 2. Arquivos de saída (separados por licença)

Todos os outputs ficam em `data/curated/<fonte>/` (fora do Git):

```text
data/curated/bdtd/
├── bdtd_public_domain_cc0.parquet   # Domínio Público / CC0 (verde escuro)
├── bdtd_cc_by.parquet               # CC BY 2.0 / 3.0 / 4.0 (verde)
├── bdtd_cc_by_sa.parquet            # CC BY-SA 2.0 / 3.0 / 4.0 (amarelo — ShareAlike)
├── state.jsonl                      # Controle de retomada (evita baixar de novo)
└── manifest.json                    # Estatísticas, contagem de rejeições e auditoria
```

---

## 3. Estatísticas da Base Científica Curada Localmente (`data/curated/`)

| Fonte | Formato | Documentos limpos | Caracteres | Tokens BPE est. | Tabelas MD | Licenças (buckets) | Tamanho zstd |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **BDTD / Ibict** | PDF limpo | `362` | `59,22M` | `~13,97M` | — | `1` CC0, `187` CC BY, `174` CC BY-SA | `19,8 MiB` |
| **SciELO Brasil** | JATS XML | **`10.748`** | **`341,95M`** | **`~80,65M`** | **`11.007`** | `10.748` CC BY 4.0 | `119,5 MiB` |
| **Total científico pt-BR** | — | **`11.110`** | **`401,17M`** | **`~94,62M`** | **`11.007`** | 100% permissivas (zero NC/ND) | **`139,3 MiB`** |

### Distribuição final pós-coleta estratificada (`100,0%` SciELO e `99,7%` BDTD classificados)

| Grande Área (CNPq / SciELO) | Docs | % Docs | Tokens BPE est. | % Tokens | Status vs. meta `15M` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ciências Humanas** | `1.239` | `11,2%` | `16,73M` | `17,7%` | ✅ Meta atingida (`100%`) |
| **Ciências Sociais Aplicadas** | `1.253` | `11,3%` | `15,01M` | `15,9%` | ✅ Meta atingida (`100%`) |
| **Engenharias** | `1.800` | `16,2%` | `15,01M` | `15,9%` | ✅ Meta atingida (`100%`) |
| **Ciências da Saúde** | `2.465` | `22,2%` | `15,00M` | `15,9%` | ✅ Meta atingida (`100%`) |
| **Linguística, Letras e Artes** | `1.536` | `13,8%` | `15,00M` | `15,9%` | ✅ Meta atingida (`100%`) |
| **Ciências Agrárias** | `1.911` | `17,2%` | `10,11M` | `10,7%` | 🟡 Teto pt-BR `CC-BY` da SciELO (`67,4%`) |
| **Ciências Exatas e da Terra** | `584` | `5,3%` | `5,29M` | `5,6%` | 🟡 Teto pt-BR `CC-BY` da SciELO (`35,3%` — reforçar via BDTD) |
| **Ciências Biológicas** | `321` | `2,9%` | `2,44M` | `2,6%` | 🟡 Teto pt-BR `CC-BY` da SciELO (`16,2%` — reforçar via BDTD) |

> **Resultado da coleta estratificada (Opção B concluída):** reduzimos a concentração das 3 maiores áreas de **`77,9% → 49,5%`**, multiplicamos Engenharias (`4,5×`), Letras/Artes (`4,5×`) e Agrárias (`7,3×`), e esgotamos 100% dos periódicos pt-BR `CC-BY` disponíveis na SciELO Brasil (2010–2026) nas 3 áreas com maior publicação em inglês (*Agrárias*, *Exatas* e *Biológicas*). Detalhes completos em [`docs/32-curadoria-dados-e-licencas.md`](../docs/32-curadoria-dados-e-licencas.md).

---

## 4. Como usar

```bash
# 1. Rodar um lote piloto de 10 teses para inspecionar a qualidade da limpeza
.venv/bin/python -u curation/collect_bdtd.py --limit 10

# 2. Continuar coletando mais documentos (retoma exatamente de onde parou!)
.venv/bin/python -u curation/collect_bdtd.py --limit 500 --delay 0.5

# 3. Coletar apenas licenças 100% permissivas (sem ShareAlike)
.venv/bin/python -u curation/collect_bdtd.py --limit 500 --buckets public_domain_cc0 cc_by

# 4. Coletar artigos científicos SciELO Brasil em JATS XML (com tabelas Markdown + CC BY 4.0)
.venv/bin/python -u curation/collect_scielo.py --from-date 2018-01-01 --limit 1000

# 5. Catalogar periódicos oficiais da SciELO e categorizar Parquets (SciELO + BDTD) por área CNPq
.venv/bin/python -u curation/categorize_corpus.py

# 6. Coleta estratificada balanceada (Opção B: 15M tokens/área via water-filling)
.venv/bin/python -u curation/collect_scielo.py --target-tokens-per-area 15000000 --limit 15000 --delay 0.25
```
