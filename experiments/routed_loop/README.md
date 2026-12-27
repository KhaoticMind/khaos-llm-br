# Experimento Autoral `routed_loop` — Adaptadores Roteáveis + Sinal Contínuo `(t/k, 1/k, k/4)`

> **Resumo em 1 frase:** em vez de trocar apenas `RMSNorm` em cada volta fixa do *Looped Transformer*, colocamos **adaptadores SwiGLU finos** na entrada do miolo compartilhado de 6 camadas condicionados em `(t/k, 1/k, k/4)` — testando se um **Router (`Softmax`)** misturando 4 adaptadores + treino com `k` variado permite **extrapolar o "esforço de pensamento" até `k = 8`** na inferência (e com opção `--share-kv` de KV-Cache `1×` fixo!).

---

## 1. Arquitetura

```text
Entrada ──► [Prelude: 2 camadas]
                 │
                 ▼
      ┌─── Volta t = 1 .. k ───────────────────────────────────────────────┐
      │   step_feat = [t/k, 1/k, k/4] ──► step_proj ──► h = norm(x)+step   │
      │   • Variante B: x = x + Adapter(h)                                 │
      │   • Variante C/D: p = Softmax(Router(h))                           │
      │                   x = x + Σ_{j=1..4} p_j · Adapter_j(h)            │
      │                         │                                          │
      │                         ▼                                          │
      │            [Miolo: 6 camadas Llama compartilhadas]                 │
      │            (opcional --share-kv: K,V calculados só na volta 0!)    │
      └─────────────────────────┼──────────────────────────────────────────┘
                                ▼
                    [Coda: 2 camadas] ──► Saída
```

---

## 2. Plano Experimental Controlado (**A → B → C → D**)

Todos os testes usam **`Muon + FP8`**, `seed = 42` e o mesmo orçamento de `6.700` steps (`439M` tokens):

| Variante | Descrição | Parâmetros | Pergunta científica que responde |
| :---: | :--- | :---: | :--- |
| **A** *(régua)* | `looped_k2_muon_fp8` (`RMSNorm` por volta, já concluído: **`3,1846`**) | `22,03M` | Régua oficial de `k = 2` (16 camadas lógicas) |
| **B** | **1 adaptador SwiGLU** (`384→256→384`) + `(t/k, 1/k, k/4)`, `k = 2`, **sem router** | `22,35M` | O adaptador fino condicionado em `(t/k, 1/k, k/4)` iguala ou bate A? |
| **C** | **4 adaptadores SwiGLU** (`384→128→384`) + **Router (`Softmax`)** + *load-balancing*, `k = 2` | `22,65M` | O Router com 4 adaptadores traz ganho real acima de B (1 adaptador)? |
| **D** | **C + `k` sorteado `∈ {1,2,3,4}`** + reinjeção de `x0` *(+ teste `--share-kv`)* | `22,65M` | Generaliza de verdade ao extrapolar para `k = 6, 8` na inferência? |

### Ablação Planejada de Estratégias de KV-Cache (medir memória vs. `val_loss`)

Para isolar o impacto real do compartilhamento de KV-Cache entre voltas (especialmente quando `k = 4..8`):
1. **Per-Loop KV (padrão):** cada volta `t` calcula e mantém seus próprios `K_t, V_t` (`k×` memória de KV-Cache — teto de qualidade).
2. **First-Loop KV Sharing (`--share-kv`, já implementado!):** calcula `K_0, V_0` uma única vez na volta `0` e reutiliza em todas as voltas `1..k-1` (`1×` memória fixa, 100% consistente entre treino e inferência, mais rápido).
3. **Last-Loop KV (estilo Dory 2 / Huginn — planejado):** cada token grava no cache o `K, V` da **última volta (`k`)** (estado final refinado) para os tokens futuros consultarem (`1×` memória fixa na inferência; comparar qualidade vs. *First-Loop KV*!).

---

## 3. Como reproduzir

```bash
# Variante B (1 adaptador condicionado, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant B --fp8 --optimizer muon

# Variante C (4 adaptadores + Router, k=2, Muon + FP8)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant C --fp8 --optimizer muon

# Variante D (4 adaptadores + Router + k∈{1..4} + x0 + opcional --share-kv)
TRITON_CACHE_DIR=.cache/triton TORCHINDUCTOR_CACHE_DIR=.cache/torchinductor \
  .venv/bin/python -u experiments/routed_loop/run.py --variant D --fp8 --optimizer muon --share-kv
```
