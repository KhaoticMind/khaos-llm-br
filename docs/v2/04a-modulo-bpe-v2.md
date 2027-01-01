# 04a — Módulo do Tokenizador (`src/khaos_core/tokenizer/bpe_v2.py`)

> **Arquivo documentado:** [`src/khaos_core/tokenizer/bpe_v2.py`](../../src/khaos_core/tokenizer/bpe_v2.py)  
> **Etapa pai:** [04 — Tokenizador Oficial `Regex-BPE 32.768`](04-tokenizador-v2.md)

---

## 1. Papel deste arquivo
Define a especificação imutável do tokenizador da `Khaos-v2` (constantes de vocabulário, tokens especiais e regex moderna), o iterador estratificado sobre o manifesto, o treino BPE em Rust (`tokenizers`) e o auditor de métricas *held-out*.

---

## 2. Constantes e funções (em ordem de leitura no arquivo)

- **`V2_VOCAB_SIZE = 32_768`:** cabe exatamente em `uint16` (`0..65.535`) para shards `memmap` e para o motor `COUNT`.
- **`V2_SPECIAL_TOKENS` (`12` tokens):** os `7` tokens de chat do `v1` + `<|think|>`, `<|/think|>` (raciocínio/GRPO) + `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>` (*Fill-in-the-Middle* em código).
- **`V2_PRETOKENIZER_REGEX`:** regex vencedora do experimento `experiments/tokenizer_v2/` (` ?[\p{L}\p{M}]+`, `\p{N}` 1 dígito por token, ` {2,8}|\t+` indentação Python, aspas JSON isoladas).
- **`build_v2_bpe_tokenizer()`:** monta `models.BPE(byte_fallback=False)` com `Sequence([Split(Regex(V2_PRETOKENIZER_REGEX), "isolated"), ByteLevel(use_regex=False)])` e `decoders.ByteLevel()`.
- **`iter_manifest_corpus(manifest, root, preset, stats_out)`:** lê cada fonte `.parquet` do manifesto em streaming até atingir exatamente `target_bytes`, respeitando `max_fraction` (ex.: `0,8` no SciELO) e preservando indentação em arquivos Python.
- **`train_v2_tokenizer(...)`:** executa `BpeTrainer`, salva `tokenizer.json`, calcula o **SHA-256** do artefato e grava `metadata.json` com as proporções reais em bytes por grupo.
- **`audit_v2_tokenizer(tokenizer, eval_splits)`:** mede `bytes/token`, `tokens/palavra`, `tokens/linha`, `round_trip_pct` (`100%`), `vocab_used_eval_pct`, eficiência de Rényi (`α=2,5`) e probes cirúrgicos de indentação (`4`/`8` espaços), dígitos (`2026`, `1500`), código Python, JSON e PT-BR.

---

## 3. Como é testado
Validado em [`tests/v2/test_tokenizer_v2.py`](../../tests/v2/test_tokenizer_v2.py) verificando cada cláusula da regex, registro dos `12` tokens especiais e `100%` de *round-trip* UTF-8.
