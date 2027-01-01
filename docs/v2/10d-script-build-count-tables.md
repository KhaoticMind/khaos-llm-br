# Subcapítulo 10d — Script CLI de Tabelas `COUNT` 4-fold (`build_count_tables.py`)

- **Arquivo produtivo:** [`scripts/v2/build_count_tables.py`](../../scripts/v2/build_count_tables.py)
- **Módulo acionado:** [`src/khaos_core/memory/table.py`](../../src/khaos_core/memory/table.py) (motor C++17 `_count_engine.cpp`)
- **Capítulo pai:** [`10-shards-e-tabela-count-v2.md`](10-shards-e-tabela-count-v2.md)

---

## 1. Responsabilidade

Constrói os **5 cartuchos `.npz` oficiais** da `Khaos-v2` diretamente sobre `data/shards/v2/train.bin` (lido via `np.memmap`, sem copiar os `~7 GB` do shard para a heap do Python):

1. **`fold_0.npz` .. `fold_3.npz` (`K = 4`):** cada tabela é construída com exclusão estrita `[excl_start, excl_end)` sobre um quadrante contíguo de `train.bin`. O `KFoldCountPrefetcher` usa `fold_q.npz` exclusivamente para janelas sorteadas dentro do quadrante `q`, garantindo **zero vazamento *in-fold*** durante o pré-treino tanto do **`pilot_60m`** quanto do **`khaos_v2_150m`**.
2. **`full.npz`:** construída sobre `100%` de `train.bin`, usada **somente** em avaliação e inferência (nunca no treino).
3. **`report.json`:** mede `CountTable.diagnose()` da `full.npz` sobre todos os splits de validação (`val.bin`, `val_pt_general.bin`, `val_pt_scielo.bin`, `val_python.bin`, `val_en_tech.bin`), documentando `hit@1`, `hit@16`, cobertura por ordem `n = 1..4` e consumo exato de RAM.

Todas as tabelas usam:
- **chaves brutas `raw` (`build_identity_map(32768)`)** — vencedor do Mini-Lab (evita colisões de capitalização em Python e acentos em PT-BR);
- **`corpus_tokens` gravado nativamente no `.npz`** — ativa automaticamente `normalized_log_rate` em `lookup_batch` e `lookup_last` (zero *count shift* entre cartuchos de portes distintos).

---

## 2. Proteção de RAM para `train.bin` de `~3,5B` tokens (`_auto_build_params`)

Em uma máquina com `31 GiB` de RAM, construir uma tabela `COUNT` em `3,5B` tokens exige cuidado com dois buffers temporários internos de `_count_engine.cpp`:
- o **Count-Min Sketch** (`2` vetores de `2^cms_log2` bytes);
- o **lote de 4 shards de pares `(key, next_tok)`** na passada exata (`order = 2..4`).

Se mantivéssemos `num_shards = 8` (usado no Mini-Lab de `220M` tokens), cada lote de `4` shards seguraria `50%` dos pares de `order = 2` em RAM simultaneamente — podendo ultrapassar `28 GiB`.

Por isso, `_auto_build_params()` ajusta os defaults automaticamente quando `n_tokens >= 1B`:

| Parâmetro | Corpus `< 1B` tok | Corpus `>= 1B–3,5B` tok | Efeito prático |
| :--- | :---: | :---: | :--- |
| `min_count` | `5` | `10` | Poda a cauda rara no CMS antes da passada exata (sem perda, pois `max_keys = 2M` já retém apenas as chaves mais frequentes). |
| `cms_log2` | `26` (`128 MiB`) | `28` (`512 MiB`) | `4×` menos colisões no Count-Min Sketch em corpora bilionários. |
| `num_shards` | `8` (`4/8 = 50%`/lote) | `32` (`4/32 = 12,5%`/lote) | Reduz em **`4×`** o pico de RAM da passada exata (`< 8 GiB` por lote). |
| `max_keys` | `2.000.000` | `2.000.000` | Mantém cada cartucho em `~115 MiB` payload / `~163 MiB` RAM (cabe com folga no L3/RAM rápida para lookup `< 0,04 ms`). |

---

## 3. Uso e Retomada Segura (`--skip-existing`)

```bash
# Construção oficial (K=4 folds + full.npz + diagnóstico por domínio)
.venv/bin/python -u scripts/v2/build_count_tables.py

# Retomar caso interrompido após alguns folds
.venv/bin/python -u scripts/v2/build_count_tables.py --skip-existing
```

---

## 4. Resultados Reais da Execução Oficial (`outputs/count_tables/v2/report.json`)

Construído sobre `data/shards/v2/train.bin` (`3.186.988.920` tokens, `vocab = 32.768`, `train_fingerprint = 47a2da0a092f7cf3bfbebf1817c119cb`, `K = 4`, `max_order = 4`, `top_m = 16`, `max_keys = 2.000.000`, `min_count = 10`, `cms_log2 = 28`, `num_shards = 32`, `key_mode = raw_identity`):

### Tabelas Geradas (Proveniência Validada)

| Arquivo | Faixa excluída (`train.bin`) | `corpus_tokens` efetivos | Chaves | Disco | RAM total | Tempo (motor paralelo 16t) |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| `fold_0.npz` | `[0, 796.747.230)` | `2.390.241.690` | `2.000.000` | `114,5 MiB` | `162,4 MiB` | *(pré-paralelização: `1.376,5 s`)* |
| `fold_1.npz` | `[796.747.230, 1.593.494.460)` | `2.390.241.690` | `2.000.000` | `114,5 MiB` | `162,4 MiB` | *(pré-paralelização: `1.334,9 s`)* |
| `fold_2.npz` | `[1.593.494.460, 2.390.241.690)` | `2.390.241.690` | `2.000.000` | `114,5 MiB` | `162,4 MiB` | **`271,7 s`** (`5,0×` mais rápido) |
| `fold_3.npz` | `[2.390.241.690, 3.186.988.920)` | `2.390.241.690` | `2.000.000` | `114,5 MiB` | `162,4 MiB` | **`272,3 s`** (`5,0×` mais rápido) |
| `full.npz` | *(nenhuma — 100% `train.bin`)* | `3.186.988.920` | `2.000.000` | `114,5 MiB` | `162,4 MiB` | **`313,7 s`** (`5m14s`) |

- **Smoke test do `KFoldCountPrefetcher` sobre os artefatos reais:** carregamento e validação de proveniência dos `4` folds em **`1,29 s`** (`~650 MiB` RAM total); tempo médio de entrega por micro-lote `(8, 1024)` com lookup OpenMP `COUNT`: **`2,58 ms`**.

### Diagnóstico de Cobertura (`full.npz` em `256` janelas distribuídas uniformemente por split de validação)

| Split de validação | `hit@1` ↑ | `hit@16` ↑ | `n=4` | `n=3` | `n=2` | `n=1` | `n=0` (miss) | `hit@1` dado `n=4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`val.bin`** (`55/30/15`) | **`25,59%`** | **`61,25%`** | `19,15%` | `20,90%` | `42,79%` | `17,16%` | `0,00%` | `44,76%` (`81,19%` top-16) |
| **`val_pt_general.bin`** | `21,74%` | `59,53%` | `11,27%` | `23,31%` | `47,81%` | `17,61%` | `0,00%` | `31,51%` (`72,02%` top-16) |
| **`val_pt_scielo.bin`** | `21,12%` | `59,92%` | `15,77%` | `21,99%` | `44,50%` | `17,74%` | `0,00%` | `25,53%` (`74,92%` top-16) |
| **`val_python.bin`** | **`32,83%`** | **`65,83%`** | **`32,09%`** | `20,11%` | `33,96%` | `13,85%` | `0,00%` | **`51,04%`** (`84,13%` top-16) |
| **`val_en_tech.bin`** | `20,27%` | `55,01%` | `7,35%` | `18,79%` | `49,17%` | `24,69%` | `0,00%` | `26,66%` (`65,84%` top-16) |
