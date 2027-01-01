# 03 — Dados Abertos e Download Controlado da `Khaos-v2`

> **Por que este capítulo existe?** No `Khaos-v1` ([`docs/07`](../07-dados-e-streaming.md) e [`docs/08`](../08-dados-abertos.md)), baixamos apenas `GigaVerbo v2` e `Wikipédia PT`. Entre a `v1` e a `v2`, criamos também o pipeline de curadoria científica brasileira (`SciELO` e `BDTD`, documentado em [`docs/32-curadoria-dados-e-licencas.md`](../32-curadoria-dados-e-licencas.md) e [`curation/README.md`](../../curation/README.md)). Antes de treinar o novo tokenizador `Regex-BPE 32.768` (Cap. 04) ou gerar shards de pré-treino, precisamos **reunir todas as 6 fontes em um manifesto único (`55% PT-BR / 30% Python / 15% EN técnico`)** e baixar em streaming apenas o orçamento necessário de **Python aberto** e **Inglês técnico** — sem scraping e sem estourar o disco local.

- **Manifesto versionado:** [`configs/v2/datasets_manifest.json`](../../configs/v2/datasets_manifest.json) → subcapítulo [**`03a-manifesto-dados-v2.md`**](03a-manifesto-dados-v2.md)
- **Módulo produtivo:** [`src/khaos_core/data/v2_sources.py`](../../src/khaos_core/data/v2_sources.py) → subcapítulo [**`03b-modulo-v2-sources.md`**](03b-modulo-v2-sources.md)
- **CLI de download:** [`scripts/v2/download_data.py`](../../scripts/v2/download_data.py) → subcapítulo [**`03c-script-download-data.md`**](03c-script-download-data.md)
- **Testes unitários:** [`tests/v2/test_data_sources.py`](../../tests/v2/test_data_sources.py)

---

## 1. Mistura de Dados da `Khaos-v2` (100% Aberta, Zero Scraping)

O tokenizador `32.768` será permanente para toda a família `Khaos-v2` (`60M`, `150M`, `350M`, shards e cartuchos `COUNT`). Por isso, a amostra de dados crus que o alimenta espelha a mesma proporção planejada para o pré-treino:

| Grupo | Proporção | Fonte | Origem / Acesso | Licença | Papel |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **PT-BR** | **`55%`** | `TucanoBR/GigaVerbo-v2` (`edu_high` shards `0, 1, 2`) | Coletado na `v1` ([`docs/08`](../08-dados-abertos.md), `3,6 GB`) | Mix aberto (v1) | Base geral e educacional em PT-BR |
| **PT-BR** | *(incl.)* | `SciELO Brasil` (`10.748` artigos JATS XML, primeiros `80%`) | Coletado via [`curation/collect_scielo.py`](../../curation/collect_scielo.py) ([`docs/32`](../32-curadoria-dados-e-licencas.md), `119,5 MB`) | `CC-BY-4.0` | Português científico/técnico estratificado (8 áreas CNPq) |
| **PT-BR** | *(incl.)* | `wikimedia/wikipedia` (`pt`, shards `0..4`) | Coletado na `v1` ([`docs/08`](../08-dados-abertos.md), `1,2 GB`) | `CC-BY-SA-4.0` | Conhecimento enciclopédico em PT-BR |
| **PT-BR** | *(incl.)* | `BDTD / Ibict` (`362` teses/dissertações limpas) | Coletado via [`curation/collect_bdtd.py`](../../curation/collect_bdtd.py) ([`docs/32`](../32-curadoria-dados-e-licencas.md), `19,8 MB`) | `CC0 / CC-BY*` | Reforço acadêmico em PT-BR (zero NC/ND) |
| **Python** | **`30%`** | `codeparrot/codeparrot-clean` | HF streaming → `data/raw/v2/python_codeparrot/` | Licenças permissivas originais GitHub | Código Python limpo e deduplicado, sintaxe e indentação |
| **EN técnico** | **`15%`** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | HF streaming → `data/raw/v2/en_fineweb_edu/` | `ODC-By-1.0` | Documentação técnica, *tracebacks* e matemática |

### Regras de Isolamento (Anti-Vazamento desde o Download)
Para que a avaliação da `Khaos-v2` na [suíte de 4 degraus](../eval-suite.md) seja honesta:
- `GigaVerbo v2`: o shard `train-00004-of-00056.parquet` fica fora do manifesto de treino do tokenizador (reservado para *held-out*).
- `SciELO`: usa-se apenas os primeiros `80%` (`max_fraction = 0.8`); a cauda final de `20%` fica reservada para `bpb_scielo`.
- `Wikipédia PT`: o shard `train-00005-of-00006.parquet` fica reservado para validação.
- Todos os benchmarks oficiais (`calame-pt`, `mbpp`, `enem_challenge`, `bluex`, `assin2`, `m_hellaswag`, `m_arc`) estão explicitamente listados em `eval_excluded_benchmarks` e são filtrados por `13`-gramas na etapa de geração de shards ([Cap. 10](10-shards-e-tabela-count-v2.md)).

---

## 2. Como Funciona o Código (`v2_sources.py` + `download_data.py`)

### Dois presets no mesmo manifesto (`configs/v2/datasets_manifest.json`)
Em vez de baixar dezenas de gigabytes sem necessidade (ou ter scripts separados para tokenizador e pré-treino), o manifesto define dois orçamentos explícitos:
1. **`--preset tokenizer`** (`~350 MB` UTF-8 no total): usa o PT-BR já em disco e baixa apenas **`105 MB` brutos de Python** + **`55 MB` brutos de EN técnico** (~`51 MB` em disco após compressão Parquet `zstd`).
2. **`--preset pretrain`** (usado no [Cap. 10](10-shards-e-tabela-count-v2.md)): expande o download das mesmas fontes para `~3,4 GB` brutos de Python + `~2,1 GB` brutos de EN (`~1,68 GB` em disco em Parquet `zstd`), suficiente para o piloto `60M` e o `Khaos-v2.0-150M`.

### Detalhe crítico de higiene em código (`normalize_raw_text`)
Diferente de pipelines de texto corrido que fazem `.strip()` removendo espaços no início do arquivo, **`normalize_raw_text(..., preserve_leading_indent=True)` nunca remove espaços à esquerda em arquivos Python** — preservando integralmente a indentação (o que é essencial tanto para o tokenizador quanto para o pré-treino de código).

### Shards Parquet `zstd` e retomada automática (`stream_texts_to_parquet_shards`)
- Cada fonte remota é gravada em shards `shard-0000.parquet`, `shard-0001.parquet`, ... (`~64 MB` de texto bruto cada, comprimidos com `zstd`) + `download_stats.json`.
- Se o script for rodado de novo com um orçamento já atendido (`raw_bytes >= target_bytes`), ele reutiliza o cache instantaneamente sem abrir conexão de rede.

---

## 3. Reprodução Completa do Zero (Todas as 6 Fontes)

Para reproduzir 100% dos dados crus em uma máquina limpa (sem nenhum arquivo pré-existente):

```bash
# A) PT-BR base da v1 (GigaVerbo v2 + Wikipédia PT — ver docs/08-dados-abertos.md)
.venv/bin/python -u scripts/download_data.py

# B) PT-BR científico curado (SciELO CC-BY + BDTD/Ibict — ver docs/32-curadoria-dados-e-licencas.md e curation/README.md)
.venv/bin/python -u curation/collect_scielo.py --target-tokens-per-area 15000000 --limit 15000 --delay 0.25
.venv/bin/python -u curation/collect_bdtd.py --limit 500 --delay 0.5
.venv/bin/python -u curation/categorize_corpus.py

# C) Fontes novas da v2 (Python + EN técnico em streaming -> Parquet zstd)
# 1) Conferir fontes locais e plano sem baixar nada
.venv/bin/python scripts/v2/download_data.py --preset tokenizer --dry-run

# 2) Baixar o orçamento do tokenizador (Python + EN técnico)
.venv/bin/python -u scripts/v2/download_data.py --preset tokenizer
```

### Resultado observado localmente

| Fonte remota | Documentos | Descartados | Texto bruto UTF-8 | Espaço em disco (`Parquet zstd`) | Shards | Tempo |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `codeparrot/codeparrot-clean` | `11.881` | `17` | `105,0 MB` | **`27,81 MB`** (`3,8×` compressão) | `2` | `5,3 s` |
| `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `12.380` | `1` | `55,0 MB` | **`23,09 MB`** (`2,4×` compressão) | `1` | `6,7 s` |
| **Total novo em `data/raw/v2/`** | **`24.261`** | **`18`** | **`160,0 MB`** | **`50,90 MB`** | **`3`** | **`12,0 s`** |

Com os `~4,99 GB` de PT-BR já verificados em disco (`GigaVerbo`, `SciELO`, `Wikipédia PT`, `BDTD`) e esses `50,9 MB` de Python + EN técnico gravados em `data/raw/v2/`, temos tudo pronto para o **Capítulo 04 — Tokenizador `Regex-BPE 32.768` (`src/khaos_core/tokenizer/`)**.
