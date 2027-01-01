# 03c — CLI de Download (`scripts/v2/download_data.py`)

> **Arquivo documentado:** [`scripts/v2/download_data.py`](../../scripts/v2/download_data.py)  
> **Etapa pai:** [03 — Dados Abertos da `Khaos-v2`](03-dados-abertos-v2.md)

---

## 1. Papel deste arquivo
Ponto de entrada curto na linha de comando que orquestra `load_v2_manifest`, `verify_local_sources` e `download_hf_source` (de [`v2_sources.py`](03b-modulo-v2-sources.md)). Segue a regra de higiene do projeto: scripts em `scripts/` apenas interpretam argumentos, chamam o módulo em `src/` e imprimem um relatório claro.

---

## 2. Argumentos disponíveis (`parse_args`)

- `--manifest`: caminho do manifesto JSON (padrão `configs/v2/datasets_manifest.json`).
- `--preset {tokenizer,pretrain}`: escolhe o orçamento de bytes definido no manifesto.
- `--only {all,python,en_tech}`: permite baixar apenas um dos grupos remotos.
- `--dry-run`: valida o manifesto e as fontes PT-BR locais e exibe os alvos em MB sem baixar nada.

---

## 3. Exemplos de execução

```bash
# Verificação segura sem rede
.venv/bin/python scripts/v2/download_data.py --preset tokenizer --dry-run

# Download oficial para o tokenizador (~51 MB novos em disco, retomável por cache)
.venv/bin/python -u scripts/v2/download_data.py --preset tokenizer

# Expansão futura para pré-treino (piloto 60M + 150M)
.venv/bin/python -u scripts/v2/download_data.py --preset pretrain
```
