# 04b — CLI de Treino e Auditoria do Tokenizador (`scripts/v2/train_tokenizer.py`)

> **Arquivo documentado:** [`scripts/v2/train_tokenizer.py`](../../scripts/v2/train_tokenizer.py)  
> **Etapa pai:** [04 — Tokenizador Oficial `Regex-BPE 32.768`](04-tokenizador-v2.md)

---

## 1. Papel deste arquivo
Script executável que chama `train_v2_tokenizer` e `audit_v2_tokenizer` (de [`bpe_v2.py`](04a-modulo-bpe-v2.md)), gera o tokenizador oficial em `outputs/tokenizers/khaos_v2_32k/` e imprime a comparação lado a lado contra o `Khaos-v1 (16k)`.

---

## 2. Argumentos principais (`parse_args`)

- `--manifest`: manifesto de fontes (padrão `configs/v2/datasets_manifest.json`).
- `--preset`: preset de bytes do manifesto (padrão `tokenizer`).
- `--vocab-size`: tamanho do vocabulário (padrão `32.768`).
- `--out`: pasta de saída (`tokenizer.json`, `metadata.json`, `audit_report.json`; padrão `outputs/tokenizers/khaos_v2_32k`).
- `--audit-dir`: diretório com os splits *held-out* `.jsonl` (padrão `.cache/tokenizer_v2/eval`).
- `--compare-v1`: tokenizador `v1` para tabela comparativa automática (`outputs/tokenizers/gigaverbo_00/tokenizer.json`).

---

## 3. Execução padrão

```bash
.venv/bin/python -u scripts/v2/train_tokenizer.py
```

Tempo observado localmente: **`15,21s`** para treinar sobre `350,11 MB` (`49.222` documentos) e gerar o `audit_report.json` completo.
