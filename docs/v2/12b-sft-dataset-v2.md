# Subcapítulo 12b — Dataset SFT Unificado e Descontaminação (`dataset.py`)

- **Arquivo produtivo:** [`src/khaos_core/sft/dataset.py`](../../src/khaos_core/sft/dataset.py)
- **Testes unitários:** [`tests/v2/test_sft_v2.py`](../../tests/v2/test_sft_v2.py)
- **Capítulo pai:** [`12-sft-e-grpo-v2.md`](12-sft-e-grpo-v2.md)

---

## 1. Papel deste módulo

Unifica o carregamento de conversas SFT de **duas origens** no mesmo pipeline agnóstico (`khaos_core`):
- **`.parquet`** (`Polygl0t/gigaverbo-v2-sft`, aplicando `instruct_int_score >= min_instruct_score` e `--max-per-file` para balanceamento exato entre `general`, `summarization`, `rewriting`, `code`);
- **`.jsonl` / `.ndjson`** (formato aberto para conversas multi-turno com campo opcional `thinking` por turno do assistente, usado pelo futuro gerador sintético verificado).

---

## 2. Proteções e Eficiência

- **Anti-contaminação `13-gram`:** integra diretamente o `BenchmarkDecontaminator` ([`10a-modulo-dedup.md`](10a-modulo-dedup.md)) para bloquear qualquer conversa SFT que compartilhe um 13-grama com os 10 benchmarks públicos da suíte.
- **Armazenamento compacto:** `np.uint16` (`input_ids`) + `np.int32` (`targets`, necessário para guardar `-100`), reduzindo ~`10×` o uso de RAM frente a listas Python.
- **Length bucketing + padding dinâmico (`build_length_grouped_order`, `collate_sft_batch`):** agrupa conversas de tamanhos próximos em micro-batches embaralhados e faz padding apenas até o maior exemplo do lote (não até `1.024`/`2.048` fixos).
- **Auditoria completa (`SFTLoadStats`):** registra total lido, descartados por score/contaminação/comprimento, tokens totais vs. tokens supervisionados (`%`), contagem de exemplos multi-turno e com `<|think|>`.
