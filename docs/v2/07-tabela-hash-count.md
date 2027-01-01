# 07 — Motor C++17 de Tabela Hash `COUNT` e *Prefetcher* `K-fold` (`src/khaos_core/memory/`)

> **Por que este capítulo existe?** No [Capítulo 02](02-memoria-condicional-count.md) vimos a **metade neural** do `COUNT` (`CountFusionModule`, que recebe `tok_ids`, `weights`, `log_cnt` e `orders` na GPU). Mas de onde vêm esses 4 tensores em menos de `1 ms` sem explodir a RAM nem vazar dados durante o treino? Este capítulo explica a **metade offline/CPU** — o motor C++17 em [`src/khaos_core/memory/`](../../src/khaos_core/memory/__init__.py) que constrói, compacta, salva em `.npz` e consulta os cartuchos `COUNT` em tempo $O(1)$.

- **Motor C++17 + OpenMP:** [`src/khaos_core/memory/_count_engine.cpp`](../../src/khaos_core/memory/_count_engine.cpp) → subcapítulo [**`07a-motor-cpp-count-engine.md`**](07a-motor-cpp-count-engine.md)
- **Wrapper Python & persistência `.npz`:** [`src/khaos_core/memory/table.py`](../../src/khaos_core/memory/table.py) → subcapítulo [**`07b-wrapper-count-table.md`**](07b-wrapper-count-table.md)
- **Prefetcher assíncrono `K-fold`:** [`src/khaos_core/memory/prefetcher.py`](../../src/khaos_core/memory/prefetcher.py) → subcapítulo [**`07c-prefetcher-kfold.md`**](07c-prefetcher-kfold.md)
- **Testes unitários:** [`tests/v2/test_count_engine.py`](../../tests/v2/test_count_engine.py)
- **Origem experimental:** [`experiments/count_memory/README.md`](../../experiments/count_memory/README.md)

---

## 1. Por que C++17 + Tabela Hash Compacta (e não um `dict` em Python)?

Um `dict` em Python armazenando `2.000.000` n-gramas com seus `16` próximos tokens mais prováveis ocuparia **vários gigabytes de RAM** e levaria dezenas de milissegundos por lote.

No `_count_engine.cpp`, cada entrada da tabela ocupa apenas **vetores contíguos em C++**:

| Campo | Tipo | Bytes por chave (`top_m = 16`) | Papel |
| :--- | :---: | :---: | :--- |
| `keys` | `uint64` | `8 B` | Hash `splitmix64` determinístico dos `n` últimos tokens (`n ∈ 1..4`) com a ordem codificada (nunca colide entre `n=1` e `n=2..4`; `0` reservado para slot vazio) |
| `counts` | `uint32` | `4 B` | Contagem total de ocorrências daquele contexto no corpus |
| `tok_ids` | `uint16[16]` | `32 B` | IDs dos `top-16` próximos tokens (suporta qualquer vocabulário até `65.535`, incluindo nosso `32.768`!) |
| `probs` | `uint8[16]` | `16 B` | Probabilidades quantizadas em `1..255` (`p ≈ probs[i] / 255`, piso `~0,39%`, `0` = slot vazio) |
| **Payload bruto** | — | **`60 B / chave`** | Para `2.000.000` chaves = **`114,4 MiB`** em disco/RAM |
| **Índice hash (*open addressing*)** | `uint64 + int32` | `~48 MiB` (`4M` slots) | Busca $O(1)$ com linear probing → **`~162,4 MiB` totais em RAM** |

---

## 2. Como a Tabela é Construída em 2 Passadas (Sem Estourar 31 GiB de RAM)

Contar todos os 1-gramas, 2-gramas, 3-gramas e 4-gramas de `600M–4B` tokens de uma vez produziria centenas de milhões de n-gramas que aparecem só 1 vez (*singletons*). O `count_build_table` resolve isso em **2 passadas**:

```text
  Tokens uint16 do corpus (ex.: 600M–3B tokens, pulando a faixa [excl_start, excl_end))
        │
        ▼  PASSADA 1 — Count-Min Sketch (2 vetores de 2^cms_log2 bytes: 128 MiB em log2=26; 512 MiB em log2=28)
  Descarta instantaneamente >95% dos n-gramas raros (count < min_count)
        │
        ▼  PASSADA 2 — Contagem Exata Sharded (num_shards = 8..32, paralelo em OpenMP)
  Para cada chave sobrevivente: conta exatamente todos os próximos tokens,
  mantém apenas os top-16 mais frequentes, quantiza probs em uint8 e, após
  acumular as ordens elegíveis, retém as `max_keys` chaves de maior `total_count` (ex.: 2.000.000)
        │
        ▼
  Salvo em `.npz`: keys, counts, tok_ids, probs, raw_to_canon,
  meta=[max_order, top_m, corpus_tokens, excl_start, excl_end, source_tokens] + source_fingerprint
```

- **Novidade nativa da `Khaos-v2` no `.npz`:** `CountTable.save()` agora grava **`corpus_tokens`** (o número efetivo de tokens fora da faixa excluída) dentro de `meta`, e `lookup_batch` / `lookup_last` aplicam **`normalized_log_rate`** automaticamente por padrão (`normalize_conf=True`, `ref_tokens=1e9`). Arquivos `.npz` legados do Mini-Lab (com `meta` de 2 elementos) continuam carregando normalmente.
- **Chaves brutas (`build_identity_map`):** no Mini-Lab, chaves brutas (`raw`) superaram a compressão de vocabulário (`canon`) em PT-BR e evitaram colisões de acentos (`coco ≠ cocô`). Mantemos `build_identity_map` como padrão e `build_canonical_map` como utilitário opcional.

---

## 3. Dois Caminhos de Consulta: Treino (`lookup_batch`) vs. Inferência (`lookup_last`)

| Método | Quando usar | Paralelismo | Retorno | Custo medido (Ryzen 7 5700X) |
| :--- | :--- | :---: | :--- | :---: |
| **`lookup_batch(xb_u16)`** | Treino e avaliação em lote `[B, T]` | OpenMP multi-thread | `ids, weights`: `[B, T, J, M]`; `conf, orders`: `[B, T, J]` | `~0,5 ms` / lote (`16k` tok) |
| **`lookup_last(ctx_u16)`** | Geração token-a-token (`bs = 1`) | Single-thread (zero overhead de barreira OpenMP!) | `ids, weights`: `[1, 1, J, M]`; `conf, orders`: `[1, 1, J]` | **`0,026 ms/tok`** (`+0,041 ms` H2D) |

Ambos buscam os sufixos da maior ordem para a menor (`n = 4 → 3 → 2 → 1`), pegam até os **`top_j = 2`** sufixos mais longos que deram *hit* e combinam seus pesos por *backoff* geométrico (`backoff_alpha = 0,4`). A paridade entre `lookup_batch` e `lookup_last` (exata para `ids`/`orders` e `atol=1e-6` em `float32`) é verificada automaticamente em [`tests/v2/test_count_engine.py`](../../tests/v2/test_count_engine.py).

---

## 4. Por que Precisamos de `K-fold` Estrito e *Prefetcher* Assíncrono no Treino?

Se treinássemos o modelo consultando uma tabela `COUNT` construída sobre os **mesmos documentos** que estão no lote de treino:
- A tabela teria *hits* artificiais de ordem 4 com probabilidade quase `100%` (*memorização in-fold*);
- O modelo aprenderia a "escorar" cegamente na tabela e **desabaria em textos inéditos**.

O [`KFoldCountPrefetcher`](../../src/khaos_core/memory/prefetcher.py) resolve os dois problemas de uma vez:

1. **Zero vazamento *in-fold*:** o shard de treino `train.bin` é dividido em `K = 4` quadrantes. Cada tabela `fold_tables[q]` é construída com `excl_start = q_start, excl_end = q_end` (excluindo 100% do quadrante `q`!). Quando o prefetcher sorteia um lote dentro de `[q_start, q_end - seq_len - 1)`, ele consulta **exclusivamente `fold_tables[q]`**.
2. **Zero tempo morto na GPU:** uma *background thread* em CPU faz o `lookup_batch` do lote `t + 1` enquanto a GPU executa o *forward/backward* do lote `t`, deixando os tensores já em `pin_memory()` prontos para transferência assíncrona (`non_blocking=True`).

```python
from khaos_core.memory import CountTable, KFoldCountPrefetcher, build_identity_map

# Construção out-of-fold (ex.: 4 quadrantes) e uso no loop de treino:
with KFoldCountPrefetcher(train_tokens, fold_tables, batch_size=16, seq_len=1024) as pf:
    x, y, count_pack = pf.next_batch("cuda")
```

Também expomos `pack_to_device(raw_pack, device, mode="on" | "off" | "shuffled")` para os controles causais durante validação e auditoria.

---

Com o motor de memória `COUNT` promovido e testado, seguimos para o **Capítulo 08 — Atenção com `KV-Cache`, `QK-Norm` e Bloco Transformer (`src/khaos_core/nn/`)** e depois o **Capítulo 09 — Montagem do Modelo `Khaos-v2`**.
