# 03b — Módulo de Download e Normalização (`src/khaos_core/data/v2_sources.py`)

> **Arquivo documentado:** [`src/khaos_core/data/v2_sources.py`](../../src/khaos_core/data/v2_sources.py)  
> **Etapa pai:** [03 — Dados Abertos da `Khaos-v2`](03-dados-abertos-v2.md)

---

## 1. Papel deste arquivo
Fornece a biblioteca reutilizável (sem CLI) que lê o manifesto, verifica as fontes locais em disco, limpa textos preservando código Python e baixa datasets do Hugging Face em streaming gravando shards `.parquet` comprimidos com `zstd`.

---

## 2. Funções principais (em ordem de leitura no arquivo)

| Função | Responsabilidade | Detalhe técnico importante |
| :--- | :--- | :--- |
| `load_v2_manifest(path)` | Lê e valida `datasets_manifest.json` | Garante presença das chaves obrigatórias e que `mixture_weights` soma `1.0`. |
| `normalize_raw_text(text, ...)` | Padroniza `\r\n → \n` e filtra textos muito curtos/gigantes | Com `preserve_leading_indent=True` (usado em Python), faz apenas `.rstrip()` — **nunca remove espaços à esquerda**, preservando a indentação do código. |
| `verify_local_sources(manifest, root)` | Audita as fontes PT-BR já em disco | Reporta arquivos presentes, faltantes e tamanho real em MB sem abrir os Parquets. |
| `stream_texts_to_parquet_shards(texts, out_dir, ...)` | Consome qualquer iterável de strings e grava `shard-0000.parquet`, `shard-0001.parquet`, ... | Usa `pa.large_string()` + compressão `zstd` (`~64 MB` brutos por shard) e grava `download_stats.json`. Se o cache já atender `target_bytes`, retorna imediatamente sem regravar. |
| `_iter_hf_jsonl_gz(ds_id, col)` | Lê repositórios `.json.gz`/`.jsonl.gz` (como `codeparrot-clean`) linha a linha via `HfFileSystem` + `gzip` | Contorna o limite de `block_size` do parser JSON do `pyarrow` (`CAPACITY: This parser can't support a document that big`) encontrado em arquivos Python gigantes do shard `file-000000000002.json.gz`. |
| `download_hf_source(source_cfg, ...)` | Conecta `_iter_hf_jsonl_gz` (JSONL) ou `datasets.load_dataset(..., streaming=True)` (Parquet) ao gravador | Verifica o cache **antes** de abrir rede e força `del ds; gc.collect()` em `finally:` para encerramento limpo das threads de streaming no Python 3.13. |

---

## 3. Fluxo de dados

```text
HF streaming (row[col]) ──▶ normalize_raw_text() ──▶ buffer (~64 MB brutos)
                                                          │
                                                          ▼
                                     data/raw/v2/<fonte>/shard-0000.parquet (zstd)
                                                       + download_stats.json
```
