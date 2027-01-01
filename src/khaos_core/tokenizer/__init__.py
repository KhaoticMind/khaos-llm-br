"""Treino e auditoria de tokenizadores BPE (PT-BR + Python + Inglês técnico) para `v2`/`v3`+."""

from khaos_core.tokenizer.bpe_v2 import (
    V2_PRETOKENIZER_REGEX,
    V2_SPECIAL_TOKENS,
    V2_VOCAB_SIZE,
    audit_v2_tokenizer,
    build_v2_bpe_tokenizer,
    iter_manifest_corpus,
    train_v2_tokenizer,
)

__all__ = [
    "V2_PRETOKENIZER_REGEX",
    "V2_SPECIAL_TOKENS",
    "V2_VOCAB_SIZE",
    "audit_v2_tokenizer",
    "build_v2_bpe_tokenizer",
    "iter_manifest_corpus",
    "train_v2_tokenizer",
]
