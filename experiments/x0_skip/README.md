# Experimento `x0_skip` — Rodovia Direta da Entrada (`a*x + b*x0`)

> **Resumo em 1 frase:** em vez de obrigar o token original a sobreviver passando por 10 (ou 16) camadas em sequência, damos a **cada camada** dois botões aprendíveis (`a_i` e `b_i`) para misturar o estado atual `x` com uma cópia limpa do embedding inicial `x0` — custando apenas **18 a 30 números extras** e quase zero tempo de GPU.

---

## 1. Qual problema isso resolve?

Num Transformer clássico, o vetor `x` sai do `embed_tokens` (chamamos esse vetor original de **`x0`**) e vai sendo somado e transformado camada por camada:

```text
x0 (embedding puro) ─► Camada 0 ─► Camada 1 ─► ... ─► Camada 9 ─► Predição
```

Duas coisas acontecem nesse caminho:
1. **Telefone sem fio nas camadas fundas:** depois de muitas camadas — e *especialmente* no **Looped Transformer (`k=2`)**, onde o vetor passa 16 vezes por blocos pesados — detalhes "crus" da palavra original (pontuação, acento, número, grafia exata) acabam diluídos.
2. **Gradiente longo:** o erro calculado lá na saída precisa atravessar todas as camadas de volta até chegar no `embed_tokens`.

---

## 2. Como funciona o `x0_skip` ([`run.py`](run.py))

Inspirado no **`modded-nanogpt`** (Keller Jordan) e na injeção de entrada de modelos recorrentes (*Huginn / Recurrent Depth*):

1. Guardamos `x0 = embed_tokens(input_ids)`.
2. Antes de cada camada lógica `i ≥ 1`, fazemos a mistura:
   ```python
   x = resid_lambdas[i - 1] * x + x0_lambdas[i - 1] * x0
   ```
3. **Inicialização neutra (identidade):**
   - `resid_lambdas` começa em **`1.0`**
   - `x0_lambdas` começa em **`0.0`**
   - No passo 0, o modelo é **matematicamente idêntico** ao Llama / Looped Llama padrão! Se o modelo quiser puxar `x0` em alguma camada (por exemplo, na reentrada da volta 2 ou nas camadas finais), o próprio gradiente aprende os valores exatos de `a_i` e `b_i`.
4. **Custo real:**
   - **10 camadas (`--loops 1`):** apenas **`18` parâmetros extras** (`22.028.178` vs `22.028.160`).
   - **16 camadas lógicas (`--loops 2`):** apenas **`30` parâmetros extras** (`22.032.798` vs `22.032.768`).
   - Os vetores `resid_lambdas` e `x0_lambdas` são **1D**, garantindo roteamento automático para `AdamW` sem `weight_decay` (nunca `Muon`).

---

## 3. Como reproduzir

```bash
# Par 1: x0_skip (10 camadas, FP8) — Muon vs Muon-Gate
.venv/bin/python -u experiments/x0_skip/run.py --fp8 --optimizer muon
.venv/bin/python -u experiments/x0_skip/run.py --fp8 --optimizer muon_gate

# Par 2: Looped k=2 + x0_skip (16 camadas lógicas, FP8) — Muon vs Muon-Gate
.venv/bin/python -u experiments/x0_skip/run.py --loops 2 --fp8 --optimizer muon
.venv/bin/python -u experiments/x0_skip/run.py --loops 2 --fp8 --optimizer muon_gate
```

---

## 4. Trade-off de compatibilidade (`llama.cpp` / GGUF)

- Diferente do `Muon`, `FP8` e `Looped` (que são 100% compatíveis com Llama padrão / GGUF ao desenrolar), o atalho `a*x + b*x0` adiciona uma conexão extra fora do grafo padrão do `LlamaForCausalLM`.
- Por isso, no Mini-Lab queremos medir **exatamente quanto ele melhora a `val_loss`** para saber se o ganho justifica (ou não) sair do padrão Llama nativo na futura `v2`!
