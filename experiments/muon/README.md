# Experimento `muon` — Otimizador **Muon** (`bf16` e `FP8`)

> **Resumo em 1 frase:** Substituímos o `AdamW` nas **`70` matrizes 2D internas** dos blocos Transformer (Atenção + MLP) pelo otimizador nativo **`torch.optim.Muon`** (com ajuste Moonshot/Kimi `match_rms_adamw`), que "equaliza" todas as direções úteis de cada matriz de correção via Newton-Schulz — acelerando a queda da `val_loss` **sem mudar 1 byte da arquitetura Llama nem da exportação para GGUF**!

---

## 1. Onde o **Muon** entra no treinamento?

Um passo de treino sempre tem 3 etapas:
1. **`model(x, targets=y)` (*forward*):** calcula a `loss` ("o quão errado o modelo estava").
2. **`loss.backward()` (*backpropagation*):** calcula o gradiente (`peso.grad`) de cada um dos `22M` parâmetros. *(Até aqui, `AdamW` e `Muon` são 100% idênticos!)*
3. **`optimizer.step()` (onde o `Muon` atua!):** pega esses gradientes e realmente **corrige os pesos**.

Por isso, o `Muon` **não altera nada no modelo final** — o checkpoint treinado continua sendo 100% `LlamaForCausalLM` padrão, compatível direto com Hugging Face e `llama.cpp`!

---

## 2. O que o **Muon** faz diferente do `AdamW`? *(Analogia do Equalizador)*

- **Como o `AdamW` funciona (peso por peso):**
  Pega uma matriz como `gate_proj` (`384 × 1.024 = 393.216` pesos) e trata cada número como um parafuso solto e independente, guardando **2 estados** (`m` e `v`) em `fp32` por peso.
  - **O gargalo:** numa matriz de gradiente real, **1 ou 2 direções "barulhentas"** (padrões muito frequentes da língua, como `"de"`, `"a"`, `"que"`, pontuação) concentram quase toda a energia, enquanto **centenas de direções mais sutis** (gramática fina, conceitos raros) recebem empurrões minúsculos e demoram muito para aprender.

- **Como o `Muon` funciona (matriz inteira — ortogonalização):**
  O **Muon (*MomentUm Orthogonalized by Newton-Schulz*)** olha para a **matriz inteira de correção (`384 × 1.024`) de uma vez**:
  1. Acumula o momentum guardando **apenas 1 buffer** por peso (metade da memória de otimizador do `AdamW` nessas matrizes!).
  2. Aplica **5 multiplicações rápidas de matriz** (*Newton-Schulz*) que transformam a matriz de correção na **matriz ortogonal mais próxima** — pense num **equalizador de som**:
     - No gradiente bruto, o "bumbo" (as 2 direções mais gritantes) está no volume `100`, e o "violão", o "piano" e a "voz" (as centenas de direções sutis) estão no volume `2`.
     - O **Muon** mantém a direção de cada ajuste, mas **nivela todas as `384` direções independentes para o mesmo volume (`1`)**!
  3. Assim, a cada único passo, a camada inteira aprende tanto o "grosso" quanto os detalhes finos ao mesmo tempo.
  4. Com `adjust_lr_fn="match_rms_adamw"` (fórmula publicada pela Moonshot/Kimi em *"Muon is Scalable for LLM Training"*), o `Muon` calibra automaticamente matrizes retangulares (`384 × 1.024`) e **reutiliza exatamente o mesmo `max_lr = 1e-3` e `weight_decay = 0,1` do `baseline`**!

---

## 3. Quais camadas usam `Muon` e quais ficam no `AdamW`?

Em `build_muon_hybrid_optimizers()` ([`experiments/common.py`](../common.py)):

| Componente | Quantidade / Params | Otimizador | Por quê? |
| :--- | :---: | :---: | :--- |
| **Atenção (`q`, `k`, `v`, `o`)** | `40` matrizes (`4,42M`) | **`Muon`** | Matrizes 2D de transformação linear dentro dos blocos |
| **MLP SwiGLU (`gate`, `up`, `down`)** | `30` matrizes (`11,31M`) | **`Muon`** | Matrizes 2D de transformação linear dentro dos blocos |
| **`embed_tokens` / `lm_head`** | `1` tabela (`6,29M`, *tied*) | **`AdamW`** | É uma tabela de consulta de palavras — não faz sentido ortogonalizar o gradiente de `"café"` junto com `"física"`! |
| **`RMSNorm`** | `21` vetores (`8k`) | **`AdamW`** (`wd=0`) | São vetores **1D**, não matrizes 2D |

**Total:** **`15.728.640`** parâmetros (`70` matrizes) no **`Muon`** + **`6.299.520`** parâmetros no **`AdamW`** = **`22.028.160`** exatos!

---

## 4. Como rodar

```bash
# Degrau 4: baseline + Muon (bf16 puro)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/muon/run.py

# Degrau 5: baseline + Muon + FP8 (tensorwise)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/muon/run.py --fp8
```
