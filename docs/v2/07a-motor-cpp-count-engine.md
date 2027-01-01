# 07a — Motor C++17 + OpenMP (`src/khaos_core/memory/_count_engine.cpp`)

> **Arquivo documentado:** [`src/khaos_core/memory/_count_engine.cpp`](../../src/khaos_core/memory/_count_engine.cpp)  
> **Etapa pai:** [07 — Motor de Tabela Hash `COUNT`](07-tabela-hash-count.md)

---

## 1. Papel deste arquivo
Implementa em C++17 puro (com paralelismo OpenMP, zero dependências externas além de `g++`) o núcleo de alta velocidade da tabela hash `COUNT`: construção em 2 passadas sobre centenas de milhões de tokens, tabela hash *open-addressing* compacta em RAM e consultas $O(1)$ tanto em lote quanto token-a-token.

---

## 2. Estruturas e funções C exportadas (`extern "C"`)

| Símbolo C | Papel | Detalhe crítico |
| :--- | :--- | :--- |
| `hash_ngram` / `splitmix64` | Gera chave `uint64_t` determinística para ordens `1..8` | Mistura a ordem na semente do hash (64 bits, colisão desprezível na prática) e evita `0` (sentinela de slot vazio). |
| `CountTableHandle` | Estrutura residente em RAM (`keys`, `counts`, `tok_ids`, `probs`, `ht_keys`, `ht_idx`) | `60 B/chave` de payload (`top_m=16`) + tabela hash *open addressing* com `linear probing` (`2×` slots potência de 2 → `~162,4 MiB` para `2M` chaves). |
| `count_build_table(...)` | Construção em **2 passadas 100% paralelas (OpenMP)** | **Zero-copy em mapa identidade** (economiza `~6,4 GiB` em `3,2B` tok evitando duplicar `raw_tokens`). Passada 1: **Count-Min Sketch paralelo** com incremento atômico saturante até `min_count` (`2` vetores de `2^cms_log2` bytes: `128 MiB` em `log2=26`, `512 MiB` em `log2=28`, zero falsos negativos e zero escrita após saturação). Passada 2: varredura paralela *lock-free* com buffers por thread (`shard_batch <= 8`), concatenação, ordenação paralela, quantização `uint8` (`1..255`), corte determinístico em `max_keys` e exclusão exata de `[excl_start, excl_end)`. |
| `count_load_table` / `count_export_table` / `count_free_table` | Serialização entre `CountTableHandle` e arrays NumPy (`.npz`) e liberação de memória | Permite reconstruir o índice hash em RAM em `< 0,2s` a partir do `.npz`. |
| `count_lookup_batch(...)` | Lookup vetorizado `[B, T]` para treino e avaliação | Paralelizado com `#pragma omp parallel for` por amostra do lote; retorna `top_j` sufixos mais longos com *backoff* geométrico (`alpha=0,4`). |
| `count_lookup_last(...)` | Lookup de **1 única posição** para inferência autoregressiva (`bs=1`) | **Sem OpenMP** (evita overhead de barreira de threads em `bs=1` → **`0,026 ms/tok`**), bit-a-bit idêntico a `count_lookup_batch`. |
| `count_diag_batch(...)` | Diagnóstico rápido de cobertura por ordem (`hit@1`, `hit@m`, prob média no alvo) | Usado para auditar novos cartuchos sem precisar rodar o modelo neural. |

---

## 3. Como é compilado
Não exige passo manual de *build*: [`table.py`](07b-wrapper-count-table.md) detecta se `.cache/khaos_core/libcount_engine.so` está ausente ou desatualizado em relação ao `.cpp` e compila automaticamente com `g++ -O3 -std=c++17 -shared -fPIC -fopenmp`.
