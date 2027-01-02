# Subcapítulo 12e — Gerador Sintético Verificado (`generate_sft_synth.py`)

- **Arquivo produtivo:** [`scripts/v2/generate_sft_synth.py`](../../scripts/v2/generate_sft_synth.py)
- **Testes unitários:** [`tests/v2/test_sft_v2.py`](../../tests/v2/test_sft_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Papel deste script

Constrói a fatia **sintética verificada** do SFT (Estágio 12.2) em formato `.jsonl` multi-turno com `<|think|>` curto híbrido, consultando um servidor OpenAI local (como `Qwen4-35B-A3B` via `~/start-qwen4.sh`) em paralelo (`--workers 4`) e rejeitando automaticamente qualquer exemplo que falhe na verificação determinística.

---

## 2. As 3 Trilhas e suas Travas de Verificação

| Trilha | O que gera | Verificação determinística obrigatória |
| :--- | :--- | :--- |
| **`python`** | Exercício PT-BR + `<\|think\|>` curto + função Python + **2º turno de refinamento/caso de borda** | Execução real em subprocesso Python isolado (`python -I`, `timeout=2s`) para os *asserts* do Turno 1 e do Turno 2 |
| **`rag`** | Parágrafo real (`4–7` frases) da Wikipédia PT / GigaVerbo → **par positivo** + ***Sentence-Drop Hard Negative*** | Citação literal verificada em exatamente `1` frase `Fk`; ao remover `Fk`, só emite o negativo `"Não consta no texto fornecido."` se os termos-chave da resposta desaparecerem do restante do texto |
| **`json`** | Texto PT-BR + schema de `3–5` chaves (com `1` campo `null`) + `<\|think\|>` curto | `json.loads()`, igualdade exata de chaves e checagem de que todos os valores string existem no texto fonte (anti-alucinação) |

Além das travas acima, todo exemplo aceito passa pela descontaminação **`13-gram`** contra os 7 benchmarks públicos (`BenchmarkDecontaminator`).

---

## 3. Como Executar (com `Qwen4-35B-A3B` enxuto)

```bash
# 1) Subir o professor com contexto enxuto (8k) e 4 slots paralelos
MAX_RUNNING=4 CONV_DISK_CACHE_MIB=0 ~/start-qwen4.sh synth --max-context 8192

# 2) Gerar exemplos verificados (retomável incrementalmente se interrompido)
.venv/bin/python -u scripts/v2/generate_sft_synth.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen4-35B-A3B \
  --n-python 1000 --n-rag 800 --n-json 800 \
  --workers 4 --reasoning-effort low \
  --output data/sft/v2/synth_verified.jsonl
```
