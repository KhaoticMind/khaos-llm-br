# Subcapítulo 12e — Gerador Sintético Verificado (`generate_sft_synth.py`)

- **Arquivo produtivo:** [`scripts/v2/generate_sft_synth.py`](../../scripts/v2/generate_sft_synth.py)
- **Testes unitários:** [`tests/v2/test_sft_v2.py`](../../tests/v2/test_sft_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Papel deste script

Constrói a fatia **sintética verificada** do SFT (Estágio 12.2) em formato `.jsonl` multi-turno com `<|think|>` curto híbrido, consultando um servidor OpenAI local (como `Qwen4-35B-A3B` via `~/start-qwen4.sh`) em paralelo (`--workers 4`) e rejeitando automaticamente qualquer exemplo que falhe na verificação determinística.

---

## 2. As 5 Trilhas e suas Travas de Verificação (v2.1 — 52+ fraseamentos)

| Trilha | Catálogo / Escopo | Verificação determinística obrigatória |
| :--- | :--- | :--- |
| **`python_multiturn`** | **`104` tópicos**, 2 turnos conversacionais (`budget=512`) | Subprocesso isolado (`python -I`, `2s`) para Turno 1 e Turno 2; bloqueia `print(`, helpers `test_*`/`levanta_*`, meta-leak no `<\|think\|>` e funções duplicadas |
| **`python_spec`** | **`104` tópicos × `52` fraseamentos** (especificação direta com assinatura `def ...` + exemplo; `50%` direto / `50%` `<\|think\|>` curto) | Subprocesso isolado (`python -I`, `2s`), assinatura real + exemplo de `assert` validado |
| **`rag`** | Parágrafos PT-BR limpos (Wikipédia PT) × **`52` fraseamentos** (`50%` direto / `50%` `<\|think\|>` curto) | Filtro anti-scraping/PT-PT; citação literal única em `Fk`; negativo *Sentence-Drop* garantido |
| **`json`** | **`52` domínios × `52` fraseamentos** (`60%` completos / `40%` com `null`; `50%` direto / `50%` `<\|think\|>` curto) | `json.loads()`, chaves exatas e anti-alucinação literal contra o texto fonte |
| **`constraints`** | **`10` famílias × `52` cenários** (listas numeradas/bullets exatos, 1 palavra, 1 número, CAIXA ALTA/minúsculas, limite de palavras, nº de frases, SQL/Bash 1 linha) | Validador programático específico por família em Python |

Todas as trilhas passam ainda por **trava anti-CJK** e **descontaminação `13-gram`** contra os 7 benchmarks públicos (`BenchmarkDecontaminator`).

---

## 3. Como Executar (com `Qwen4-35B-A3B` enxuto e `reasoning=low`)

```bash
# 1) Subir o professor com contexto enxuto (8k), reasoning low e 4 slots paralelos
MAX_RUNNING=4 CONV_DISK_CACHE_MIB=0 PREFILL=4096 \
  ~/start-qwen4.sh synth --max-context 8192 --reasoning-effort low

# 2) Gerar exemplos verificados v2.1 (retomável incrementalmente)
.venv/bin/python -u scripts/v2/generate_sft_synth.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B \
  --n-python 250 --n-python-spec 250 --n-rag 600 --n-json 600 --n-constraints 400 \
  --workers 4 --reasoning-effort low \
  --python-reasoning-budget-tokens 512 --reasoning-budget-tokens 256 \
  --output data/sft/v2/synth_v2.jsonl
```
