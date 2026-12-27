# Curadoria de Dados Abertos (`curation/`)

> **Resumo em 1 frase:** pipeline modular, auditável e separado por **bucket de licença** (`Domínio Público/CC0`, `CC BY` e `CC BY-SA`) para coletar, limpar e validar corpora abertos em pt-BR (começando pela **BDTD/Ibict**) prontos para treino e redistribuição pública.

---

## 1. Estrutura da pasta `curation/`

| Arquivo | Papel |
| :--- | :--- |
| [`licenses.py`](licenses.py) | Classificador estrito de licenças (`public_domain_cc0`, `cc_by`, `cc_by_sa` ou rejeitado). Bloqueia automaticamente `NC`, `ND` e `openAccess` genérico sem licença explícita. |
| [`pdf_clean.py`](pdf_clean.py) | Pipeline de extração e limpeza estrutural de PDFs acadêmicos em 7 estágios usando `pymupdf` (`fitz`) + geometria de blocos. |
| [`collect_bdtd.py`](collect_bdtd.py) | Coletor retomável da API REST aberta da **BDTD/Ibict** que gera um `.parquet` separado por tipo de licença em `data/curated/bdtd/` (fora do Git). |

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

## 3. Como usar

```bash
# 1. Rodar um lote piloto de 10 teses para inspecionar a qualidade da limpeza
.venv/bin/python -u curation/collect_bdtd.py --limit 10

# 2. Continuar coletando mais documentos (retoma exatamente de onde parou!)
.venv/bin/python -u curation/collect_bdtd.py --limit 500 --delay 0.5

# 3. Coletar apenas licenças 100% permissivas (sem ShareAlike)
.venv/bin/python -u curation/collect_bdtd.py --limit 500 --buckets public_domain_cc0 cc_by
```
