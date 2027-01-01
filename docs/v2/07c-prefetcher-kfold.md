# 07c — Prefetcher `K-fold` e Transferência CPU → GPU (`src/khaos_core/memory/prefetcher.py`)

> **Arquivo documentado:** [`src/khaos_core/memory/prefetcher.py`](../../src/khaos_core/memory/prefetcher.py)  
> **Etapa pai:** [07 — Motor de Tabela Hash `COUNT`](07-tabela-hash-count.md)

---

## 1. Papel deste arquivo
Conecta as tabelas [`CountTable`](07b-wrapper-count-table.md) em CPU RAM ao loop de treinamento e avaliação em PyTorch na GPU, eliminando dois riscos clássicos: **vazamento *in-fold*** (memorizar a própria tabela no treino) e **espera de CPU** entre micro-lotes.

---

## 2. Peças principais

### `pack_to_device(raw_pack, device, mode="on", shuffle_seed=123)`
Converte a tupla NumPy `(tok_ids, weights, log_cnt, orders)` para tensores PyTorch no dispositivo-alvo (`non_blocking=True` em CUDA) e expõe os 3 modos causais de avaliação:
- `"on"`: uso normal da tabela;
- `"off"`: devolve `None`, desligando o `CountFusionModule`;
- `"shuffled"`: controle causal **sem vazamento de futuro** — quando `B > 1`, permuta pacotes entre sequências distintas do lote (`axis=0`, sem ponto fixo) preservando a mesma posição temporal `t`; quando `B == 1`, desloca estritamente para o passado (zerando o início).

### `KFoldCountPrefetcher`
Amostrador assíncrono em *background thread* com suporte a `with KFoldCountPrefetcher(...) as pf:`:
1. Divide `train_data` em `K` quadrantes disjuntos e **valida automaticamente a proveniência** de cada `fold_tables[q]` (`source_fingerprint`, `excl_start`, `excl_end`), rejeitando imediatamente qualquer inversão acidental de folds ou tabela de outro `train.bin`.
2. A cada micro-lote sorteado em `_sample_one()`:
   - Escolhe um quadrante `q ∈ [0, K)` e garante que todas as janelas `[start, start + seq_len + 1)` fiquem **estritamente contidas** em `[q_start, q_end)`;
   - Consulta exclusivamente `fold_tables[q]` (construída com `excl_start=q_start, excl_end=q_end`);
   - Converte para tensores PyTorch e aplica `.pin_memory()` quando CUDA está disponível.
3. Mantém uma fila limitada (`queue_size=4`) alimentada em paralelo enquanto a GPU treina; em caso de falha na thread trabalhadora, envia sentinela `_ERROR_SENTINEL` e `next_batch(device)` propaga a exceção sem risco de *deadlock*.
