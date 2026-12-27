# Experimento `train_fp8` — Treinamento em `FP8` Nativo na Blackwell (`sm_120`)

> **Resumo em 1 frase:** Convertemos as **`70` matrizes lineares** dos 10 blocos Transformer para **`Float8Linear`** via `torchao` (mantendo `embed_tokens`, `lm_head`, `RMSNorm`, `RoPE` e estados do `AdamW` em alta precisão), rodando **`+16,3%` mais rápido** (`190,9k` vs. `164,2k tok/s`), gastando **`-14,2%` menos VRAM** (`3,44` vs. `4,01 GiB`) e praticamente **empatando a `val_loss`** (`3,2616` vs. `3,2576` → **`Score = 104,03` 🏆**)!

---

## 1. O que é `FP8` (em português simples)?

Um número decimal no computador ocupa espaço em **bits**. Quanto menos bits você usa para guardar e multiplicar os números nas matrizes da GPU, mais rápido ela faz as contas e menos memória gasta — mas menor é a "precisão" de cada número:

| Formato | Bits / Bytes | Uso típico no nosso projeto |
| :--- | :---: | :--- |
| **`fp32`** | `32 bits` (`4 bytes`) | Cópia mestre dos pesos e estados `m`/`v` do otimizador `AdamW` |
| **`bf16`** | `16 bits` (`2 bytes`) | Padrão da `v1.0.0` e do `baseline` (`22M`) |
| **`FP8`** | **`8 bits` (`1 byte`)** | Multiplicações de matrizes aceleradas nos **Tensor Cores FP8** da RTX 5060 Ti (**Blackwell `sm_120`**)! |

### Como não "perder" os números em só 8 bits? (Escala `tensorwise`)
Em 8 bits cabem apenas `256` valores distintos! Se você só arredondasse direto, números muito pequenos virariam `0` e números grandes estourariam.
- A receita **`tensorwise`** do `torchao` resolve isso calculando um **fator de escala dinâmico** (um multiplicador) para cada tensor antes da multiplicação em `FP8`, e desfazendo a escala logo depois:
  - No *forward* (ativações e pesos), usa **`E4M3`** (mais precisão de casas decimais).
  - No *backward* (gradientes), usa **`E5M2`** (faixa de expoente maior para aguentar gradientes muito pequenos ou grandes).

---

## 2. Quais camadas estão em `FP8` — e quais NÃO estão (e por quê)?

Em [`run.py`](run.py), usamos `convert_to_float8_training()` com filtro `fqn != "lm_head"`:

| Componente | Quantidade | Precisão | Por quê? |
| :--- | :---: | :---: | :--- |
| **Atenção (`q_proj`, `k_proj`, `v_proj`, `o_proj`)** | `40` camadas | **`FP8`** | Multiplicações de matrizes pesadas — alto ganho de velocidade! |
| **MLP SwiGLU (`gate_proj`, `up_proj`, `down_proj`)** | `30` camadas | **`FP8`** | Onde mora ~66% dos parâmetros e da conta de matrizes! |
| **`embed_tokens` e `lm_head` (*weight-tied*)** | `2` (compartilhadas) | **`bf16`** | A camada final de `16.384` logits é super sensível no `softmax` / `cross_entropy`; mantê-la em `bf16` preserva a qualidade e o *weight tying*! |
| **`RMSNorm`, `RoPE` e Atenção `SDPA`** | — | **`bf16` / `fp32`** | Operações leves e sensíveis à escala numérica. |
| **Pesos mestres + `AdamW` (`m`, `v`)** | — | **`fp32`** | Acumulam atualizações minúsculas passo a passo sem perder precisão. |

**Total convertido:** **`70` camadas `Float8Linear`** (`10` blocos × `7` projeções lineares).

---

## 3. Resultado Real no Mini-Lab `22M` (RTX 5060 Ti Blackwell)

Mesma `seed = 42`, mesmos `6.700` steps (`439,1M` tokens), mesma amostra fixa de validação:

| Métrica | `baseline` (`bf16`) | **`train_fp8` (`tensorwise`)** | Diferença |
| :--- | :---: | :---: | :---: |
| **`best_val_loss`** | `3,2576` | **`3,2616`** | `+0,0040` *(empate prático!)* |
| **`val_ppl`** | `25,99` | **`26,09`** | `+0,10` |
| **`BPB`** | `1,108` | **`1,110`** | `+0,002` |
| **Velocidade média (`tok/s`)** | `164.201` | **`190.935`** | **`+16,3%` mais rápido!** |
| **VRAM de pico** | `4,01 GiB` | **`3,44 GiB`** | **`-14,2%` menos VRAM!** |
| **Tempo total** | `45,2 min` | **`39,3 min`** | **`-5,9 min`** |
| **Score do Mini-Lab** | `100,00` | **`104,03`** 🏆 | **`+4,03` pontos!** |

*(Nota de escala: mesmo em matrizes pequenas `384 × 1.024` o `FP8` já deu `+16,3%` de velocidade e `-14,2%` de VRAM; em modelos maiores como `100M–300M`, onde as matrizes dominam ainda mais o tempo de GPU, o ganho tende a ser ainda maior!)*

---

## 4. Como rodar

```bash
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/train_fp8/run.py --recipe tensorwise
```

*(Também aceita `--recipe rowwise` para escala por linha se quiser comparar precisão vs. velocidade!)*
