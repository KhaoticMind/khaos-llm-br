# Suíte Universal de Avaliação (`scripts/eval_suite.py`)

Esta suíte é **agnóstica ao modelo e à versão** (`Khaos-v1`, Mini-Lab `22M`, futuro `Khaos-v2`,
modelos externos do Hugging Face ou qualquer servidor HTTP padrão OpenAI como `llama-server`,
`vLLM` ou `Ollama`).

O código vive em [`src/khaos_core/eval/`](../src/khaos_core/eval/) e o ponto de entrada universal
fica na raiz de scripts em [`scripts/eval_suite.py`](../scripts/eval_suite.py).

---

## 1. Contrato de 2 Primitivas (Por que não usar apenas HTTP `/chat/completions`?)

Para avaliar modelos de `22M` até `1B+` sem distorções nem efeito-piso, um único protocolo unifica
dois tipos distintos de avaliação:

1. **`score_logprobs(requests) -> list[LogprobResult]`** (probabilidades exatas / log-likelihood):
   - Necessário para **CALAME-PT** (`EM%`, `PPL` da última palavra, `BPB`), **BPB de domínio**
     (`SciELO`, `Python`) e **múltipla escolha padronizada com PMI / length-norm** (`HellaSwag-PT`,
     `ARC-PT`, `ASSIN2`, `ENEM`, `BLUEX`).
   - Em modelos `22M–500M`, pedir "responda A, B, C ou D" via chat aberto sofre ruído massivo de
     formatação; medir log-probabilidades exatas separa modelos com sinal limpo e reprodutível.
2. **`generate(prompt, config) -> str`** (geração determinística, `temperature=0.0`):
   - Necessário para tarefas de utilidade prática com verificação objetiva por código:
     **`MBPP pass@1`** (execução real de `assert`s em subprocesso isolado) e **JSON / RAG curto /
     restrições de formato em PT-BR**.

### Os 3 Backends Plugáveis

| Backend (`--backend`) | Quando usar | `score_logprobs` | `generate` |
| :--- | :--- | :---: | :---: |
| `hf` | `Khaos-v1 base/SFT`, `TeenyTinyLlama`, `Tucano`, `Qwen`, qualquer `AutoModelForCausalLM` | Direto (PyTorch) | Direto (`model.generate`) |
| `lab` | Checkpoints `.pt` locais (`dense_10L`, `dense_16L`, `D2`, `COUNT` com tabela `on`/`off`) | Direto (PyTorch) | Greedy local |
| `openai` | `llama-server` (`llama.cpp`), `vLLM`, `Ollama`, futuro servidor `Khaos-v2` | Via `/v1/completions` com `echo=true, logprobs=1, max_tokens=0` (auto-detectado) | `/v1/completions` ou `/v1/chat/completions` |

Se um servidor OpenAI não expuser prompt logprobs (`echo=true`), o backend detecta automaticamente
no arranque, marca os Degraus 1–2 como `status: "unsupported"` e executa normalmente os Degraus 3–4
(geração verificável).

---

## 2. Os 4 Degraus de Benchmarks (Zona de Sensibilidade `22M–1B`)

Benchmarks de fronteira (`GPQA`, `DeepSWE`, `Terminal-Bench`) sofrem efeito-piso completo em modelos
sub-1B (acurácia ~`0%` ou chute aleatório) e só devem ser usados como teto futuro acima de `1B+`.
A nossa régua oficial cobre 4 degraus complementares:

| Degrau | Tarefas (`task_id`) | Métricas principais | Tipo | O que mede |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `calame_pt`, `bpb_scielo`, `bpb_python` | `EM%`, `last_word_ppl ↓`, `BPB ↓` | Logprob | Compreensão contextual em PT-BR + compressão em ciência (SciELO) e código (Python) |
| **2** | `hellaswag_pt`, `arc_pt`, `assin2_rte`, `enem`, `bluex` | `acc_pmi_pct`, `acc_norm_pct`, `acc_raw_pct` | Logprob | Raciocínio de senso comum, ciência, inferência textual e teto de provas reais brasileiras |
| **3** | `mbpp_pass1` | `pass_at_1_pct`, `syntax_valid_pct` | Geração + Execução | Geração de funções Python (`MBPP sanitized`) verificadas em subprocesso isolado (`timeout=3s`, `RLIMIT_AS=512 MiB`, `env={}`) |
| **4** | `format_constraints_pt` | `overall_pass_pct`, `json_valid_pct`, `json_exact_pct`, `rag_acc_pct`, `constraint_pass_pct` | Geração + Parser | 30 casos determinísticos em PT-BR: 10 JSON+schema, 10 leitura ancorada (RAG curto), 10 restrições de formato / mini-CLI / SQL |

### Por que PMI (`acc_pmi_pct`) no Degrau 2?

Em múltipla escolha por log-probabilidade, opções curtas ou frequentes têm viés de probabilidade
a priori (`P(opção | "")`). O escore PMI subtrai esse viés:

$$\text{PMI}(c \mid x) = \log P(c \mid x) - \log P(c \mid \text{prompt vazio})$$

A suíte registra **sempre** as 3 réguas (`acc_raw_pct`, `acc_norm_pct` normalizada por bytes, e
`acc_pmi_pct`) para total transparência.

---

## 3. Como Executar

### Em CPU (seguro enquanto a GPU treina outro experimento)

Use `CUDA_VISIBLE_DEVICES=""` e `--threads 6` (mantendo folga no Ryzen 7 5700X para não interferir
no pré-carregamento da GPU):

```bash
# Khaos-v1 Base (100M)
CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python -u scripts/eval_suite.py \
  --backend hf \
  --model-path outputs/hf/llama-khaos-0.1-br-base \
  --model-id khaos_v1_base_100m \
  --device cpu --threads 6 \
  --out outputs/eval/benchmarks/khaos_v1_base_100m.json

# Khaos-v1 SFT (100M, com template oficial <|system|>/<|user|>/<|assistant|>)
CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python -u scripts/eval_suite.py \
  --backend hf \
  --model-path outputs/hf/llama-khaos-0.1-br-sft \
  --model-id khaos_v1_sft_100m \
  --chat-format --chat-style khaos_v1 \
  --device cpu --threads 6 \
  --out outputs/eval/benchmarks/khaos_v1_sft_100m.json

# Mini-Lab 22M (COUNT + D2_k2fixed, seed 101)
CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python -u scripts/eval_suite.py \
  --backend lab \
  --arch count_D2_k2fixed \
  --ckpt checkpoints/experiments/ms_count_D2_k2fixed_lr6e3_s101/best.pt \
  --count-table .cache/count_memory/tables/train_full600m_eos1_raw_m16.npz \
  --model-id count_D2_k2fixed_22m_s101 \
  --device cpu --threads 6 \
  --out outputs/eval/benchmarks/count_D2_k2fixed_22m_s101.json
```

### Contra um Servidor Padrão OpenAI (`llama-server` / `vLLM`)

```bash
# Suba o servidor, por exemplo:
# llama-server -m outputs/gguf/llama-khaos-0.1-br-sft-q8_0.gguf --port 8080

.venv/bin/python -u scripts/eval_suite.py \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model-name khaos-v1-sft-q8 \
  --chat-format \
  --out outputs/eval/benchmarks/khaos_v1_sft_gguf.json
```

### Presets de Tarefas e Retomada Automática

- `--tasks all` (padrão): roda todos os 4 degraus (`10` tarefas).
- `--tasks tier1`, `tier2`, `tier3`, `tier4`, `fast`, `gen`, ou nomes individuais separados por vírgula.
- Cada tarefa concluída é salva **imediatamente** no JSON de saída (`--out`). Se o processo for
  interrompido, basta rodar o mesmo comando novamente: tarefas com `status: "ok"` são aproveitadas
  do cache (use `--no-resume` para forçar reexecução).

### Comparando Múltiplos Modelos

```bash
.venv/bin/python scripts/eval_suite.py --compare outputs/eval/benchmarks/*.json
```

---

## 4. Schema Padronizado do Relatório JSON (`schema_version = "1.0"`)

```json
{
  "schema_version": "1.0",
  "timestamp_utc": "2026-12-31T13:30:00+00:00",
  "git_commit": "302c30b",
  "use_chat_format": false,
  "elapsed_s": 142.3,
  "model": {
    "model_id": "khaos_v1_base_100m",
    "backend": "hf",
    "params": 108451584,
    "supports_logprobs": true
  },
  "tasks": {
    "calame_pt": {
      "tier": 1,
      "status": "ok",
      "metrics": { "n": 2076, "em_pct": 42.1, "last_word_ppl": 21.3, "bpb": 0.9123 },
      "details": {},
      "elapsed_s": 48.2
    }
  }
}
```

---

## 5. Resultados de Referência Locais (CPU, `FP32`, `6` threads)

Primeira bateria oficial executada em CPU (`52,4 min` totais para os 4 modelos; `Khaos-v1` com
`~100,7M` params / `2B` tokens; Mini-Lab `22M–31M` com `439M` tokens, seed `101`):

| Modelo | Backend | CALAME EM% | CALAME PPL↓ | CALAME BPB↓ | SciELO BPB↓ | Python BPB↓ | HellaSwag PMI% | ARC-PT PMI% | ASSIN2 PMI% | ENEM PMI% | BLUEX PMI% | MBPP pass@1% | Format PT% | RAG Curto% | JSON Exato% |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `khaos_v1_base_100m` | `hf` | **48.75** | **12.91** | **0.8623** | **0.9163** | 1.9420 | 27.80 | 24.62 | **60.46** | 23.33 | 16.67 | 0.00 | 0.00 | 0.00 | 0.00 |
| `khaos_v1_sft_100m` | `hf` | 47.93 | 14.12 | 0.8922 | 1.0092 | **1.4087** | 29.80 | 23.93 | 50.04 | 25.33 | 21.33 | 0.00 | **26.67** | **70.00** | 0.00 |
| `count_dense_16L_31m_s101` *(GPU FP32)* | `lab` | 40.32 | 23.93 | 0.9358 | 1.0101 | 2.2184 | 30.80 | 24.96 | 50.37 | 23.00 | 22.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| `count_D2_k2fixed_22m_s101` | `lab` | 40.41 | 25.05 | 0.9441 | 1.0198 | 2.2857 | 28.40 | 21.88 | 50.78 | 18.33 | 20.67 | 0.00 | 0.00 | 0.00 | 0.00 |
| `dense_16L_31m_s101` | `lab` | 39.26 | 26.97 | 0.9535 | 1.0297 | 2.2655 | 31.40 | 22.91 | 56.25 | 21.67 | 23.67 | 0.00 | 0.00 | 0.00 | 0.00 |

### Leituras objetivas desta primeira régua

1. **Degrau 1 (`CALAME-PT` e `BPB-SciELO`) separa com clareza escala e arquitetura:** `Khaos-v1 base (100M)` lidera (`48,75% EM`, `PPL 12,91`, `SciELO BPB 0,9163`), enquanto `count_D2_k2fixed (22,97M)` supera `dense_16L (31,47M)` nas 4 métricas (`40,41%` vs. `39,26%`; `SciELO BPB 1,0198` vs. `1,0297`).
2. **Degrau 2 (`HellaSwag`, `ARC-PT`, `ENEM`, `BLUEX`) opera próximo ao piso aleatório (`20%–25%`) entre `22M` e `100M`:** apenas `ASSIN2 RTE` mostra separação clara acima do acaso (`60,46% PMI` / `61,36% raw` no `Khaos-v1 base`). Esses testes servem como teto para futuras escalas (`150M–500M+`).
3. **Degrau 3 (`BPB-Python` e `MBPP pass@1`):** `MBPP pass@1` é `0,0%` em todos os modelos sem pré-treino em código, mas `BPB-Python` já capta sinal fino (`2,27–2,29` nos `22M–31M` PT-BR puros → `1,94` no `v1 base` → `1,41` no `v1 SFT`).
4. **Degrau 4 (`format_constraints_pt`) mede utilidade real pós-SFT:** os modelos `base` pontuam `0,0%`, enquanto o `Khaos-v1 SFT` salta para **`70,0%` (`7/10`) em leitura ancorada (RAG curto)** e `10,0%` em restrições curtas, mantendo **`0,0%` em JSON + schema exato** — diagnóstico direto de onde atuar no SFT e nos dados estruturados da `v2`.

