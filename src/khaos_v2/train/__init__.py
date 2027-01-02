"""Loops oficiais de pré-treinamento, SFT e GRPO Offline da `Khaos-v2`."""

from khaos_v2.train.config import PretrainV2Config
from khaos_v2.train.grpo_trainer import (
    GRPOSample,
    GRPOV2Config,
    grpo_train_v2,
    load_scored_grpo_samples,
)
from khaos_v2.train.sft_trainer import (
    SFTV2Config,
    evaluate_sft_loss,
    save_sft_checkpoint,
    sft_train_v2,
)
from khaos_v2.train.trainer import (
    evaluate_split_loss,
    pretrain_v2,
    sample_preview_v2,
    save_v2_checkpoint,
)

__all__ = [
    "GRPOSample",
    "GRPOV2Config",
    "PretrainV2Config",
    "SFTV2Config",
    "evaluate_sft_loss",
    "evaluate_split_loss",
    "grpo_train_v2",
    "load_scored_grpo_samples",
    "pretrain_v2",
    "sample_preview_v2",
    "save_sft_checkpoint",
    "save_v2_checkpoint",
    "sft_train_v2",
]
