"""Infraestrutura compartilhada de SFT (`v2`/`v3+`): formato multi-turno + `<|think|>` e dataset."""

from khaos_core.sft.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    encode_chat_v2,
    format_chat_prompt,
    split_think_and_answer,
)
from khaos_core.sft.dataset import (
    SFTExample,
    SFTLoadStats,
    build_length_grouped_order,
    collate_sft_batch,
    load_sft_examples,
    split_train_val,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "IGNORE_INDEX",
    "SFTExample",
    "SFTLoadStats",
    "build_length_grouped_order",
    "collate_sft_batch",
    "encode_chat_v2",
    "format_chat_prompt",
    "load_sft_examples",
    "split_think_and_answer",
    "split_train_val",
]
