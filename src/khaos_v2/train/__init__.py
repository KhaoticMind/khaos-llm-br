"""Loop de pré-treinamento oficial da `Khaos-v2` (`FP8 + Muon + AdamW + COUNT K-fold`)."""

from khaos_v2.train.config import PretrainV2Config
from khaos_v2.train.trainer import (
    evaluate_split_loss,
    pretrain_v2,
    sample_preview_v2,
    save_v2_checkpoint,
)

__all__ = [
    "PretrainV2Config",
    "evaluate_split_loss",
    "pretrain_v2",
    "sample_preview_v2",
    "save_v2_checkpoint",
]
