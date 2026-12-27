# Experimento `looped` — Looped Transformer (`2 + 6×k + 2`) com `RMSNorm` por Volta

> **Resumo em 1 frase:** Reutilizamos as mesmas **`6` camadas centrais** (`Q/K/V/O` + `MLP`) em `k` voltas fixas (`k = 2, 3, 4`), mas damos a cada volta os **seus próprios `RMSNorm`** (`+4.608` parâmetros por volta extra), ensinando a rede "em qual volta ela está" sem quebrar a compatibilidade para desenrolar (*unroll*) no formato Llama/GGUF!

---

## 1. Desenho da Arquitetura (`2 + 6×k + 2`)

Em vez de passar uma única vez por `10` camadas (`0..9`), dividimos os mesmos **`10` blocos físicos** (`~22,03M` parâmetros) em 3 estágios:

```text
Entrada (tokens)
   │
   ▼
[ Prelude: 2 blocos físicos ]           ──► roda 1× (camadas lógicas 1..2)
   │
   ▼
┌─────────────────────────────────────┐
│ [ Miolo: 6 blocos compartilhados ]  │ ──► roda k×!
│   • Volta 0: usa RMSNorm[0]         │     (k=2 → 12 camadas lógicas)
│   • Volta 1: usa RMSNorm[1]         │     (k=3 → 18 camadas lógicas)
│   • ...                             │     (k=4 → 24 camadas lógicas)
└─────────────────────────────────────┘
   │
   ▼
[ Coda: 2 blocos físicos ]              ──► roda 1× (últimas 2 camadas lógicas)
   │
   ▼
RMSNorm final ──► lm_head (weight-tied)
```

| Configuração | Pesos físicos | Camadas lógicas | Parâmetros extras (`RMSNorm`) |
| :--- | :---: | :---: | :---: |
| `baseline` *(referência)* | `22.028.160` | `10` | `0` |
| **`looped_k2`** (`--loops 2`) | `22.032.768` | **`16`** | `+4.608` (`+0,02%`) |
| **`looped_k3`** (`--loops 3`) | `22.037.376` | **`22`** | `+9.216` (`+0,04%`) |
| **`looped_k4`** (`--loops 4`) | `22.041.984` | **`28`** | `+13.824` (`+0,06%`) |

---

## 2. Como cada camada sabe em qual volta (`loop_idx`) está?

Em [`run.py`](run.py) (`LoopedLlamaBlock`), **as matrizes pesadas (`self_attn` e `mlp`) são compartilhadas** entre todas as voltas, mas os dois `RMSNorm` de cada bloco vivem em listas indexadas por `loop_idx`:

```python
x = x + self.self_attn(self.input_layernorms[loop_idx](x), cos, sin)
x = x + self.mlp(self.post_attention_layernorms[loop_idx](x))
```

### Por que `RMSNorm` exclusivo por volta (em vez de só somar um `loop_emb`)?
1. **Especialização por volta com custo quase zero:** cada volta aprende a amplificar/atenuar canais diferentes dos `384` valores do vetor `x` (ex.: volta `0` foca em sintaxe/estrutura; volta `1` foca em refinamento semântico), custando apenas `6 × 2 × 384 = 4.608` parâmetros por volta extra!
2. **100% desenrolável (*unroll*) para Llama/GGUF padrão:** como não existe nenhuma soma ou camada fora da equação padrão do `LlamaBlock`, na hora de exportar basta copiar os pesos das `6` camadas centrais `k` vezes — cada camada lógica já traz o seu próprio `RMSNorm` — e o `.gguf` roda nativamente no `llama.cpp` oficial sem fork!

---

## 3. Como rodar

```bash
# k = 2 em bf16 puro (isolando o efeito do loop vs. baseline)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/looped/run.py --loops 2

# k = 2 acelerado com FP8 (tensorwise) na Blackwell
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/looped/run.py --loops 2 --fp8

# k = 3 ou k = 4
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/looped/run.py --loops 3 --fp8
```
