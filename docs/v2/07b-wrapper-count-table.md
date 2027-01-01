# 07b — Wrapper Python & Persistência `.npz` (`src/khaos_core/memory/table.py`)

> **Arquivo documentado:** [`src/khaos_core/memory/table.py`](../../src/khaos_core/memory/table.py)  
> **Etapa pai:** [07 — Motor de Tabela Hash `COUNT`](07-tabela-hash-count.md)

---

## 1. Papel deste arquivo
Faz a ponte segura via `ctypes` entre Python/NumPy e a biblioteca compartilhada [`_count_engine.cpp`](07a-motor-cpp-count-engine.md), gerencia o ciclo de vida de memória (`__del__`), salva/carrega cartuchos `.npz` com `corpus_tokens` embutido e integra a **normalização nativa de confiança (`normalized_log_rate`)**.

---

## 2. Peças principais (em ordem de leitura no arquivo)

- **`_get_lib()`:** compila (se necessário) e faz cache global do `ctypes.CDLL`, tipando rigorosamente todos os `argtypes` e `restype` para evitar corrupção de memória.
- **`build_identity_map(vocab_size)`:** gera `np.arange(vocab_size, dtype=np.uint16)` — chaves brutas (`raw`), padrão vencedor da `Khaos-v2` (preserva acentos em PT-BR como `coco ≠ cocô`).
- **`build_canonical_map(tokenizer_path, strip_accents=False)`:** utilitário opcional de compressão de chaves estilo *Engram* (`NFKC → lower`).
- **`CountTable`:**
  - `CountTable.build(tokens, ..., excl_start, excl_end)`: chama `count_build_table`, calcula `corpus_tokens` efetivo (`len(tokens) - excl_len`) e devolve o objeto pronto em RAM.
  - `save(path)` / `load(path, corpus_tokens_override=None)`: grava/lê `.npz` com `meta = [max_order, top_m, corpus_tokens]` (retrocompatível com arquivos legados de 2 elementos).
  - `payload_mib` e `total_ram_mib`: reportam exatamente o consumo em disco e em RAM (incluindo o índice hash *open-addressing*).
  - `lookup_batch(..., normalize_conf=True, ref_tokens=1e9)`: consulta em lote `[B, T]` e aplica `normalized_log_rate` automaticamente usando `self.corpus_tokens`.
  - `lookup_last(..., buffers=None)`: consulta single-token (`[1, 1, J, M]`) aceitando buffers pré-alocados para zero alocação no loop de geração.
  - `diagnose(xs, ys)`: retorna dicionário com cobertura `n=1..4`, `hit@1` e `hit@m`.
