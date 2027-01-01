"""Testes unitários da conversão segura para treinamento `FP8` (`khaos_core.optim.fp8`)."""

from __future__ import annotations

import pytest
import torch.nn as nn

from khaos_core.nn import CountFusionModule
from khaos_core.optim import apply_fp8_training, is_fp8_eligible


class _TinyModelWithCount(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.block_proj = nn.Linear(d, d, bias=False)
        self.unaligned_proj = nn.Linear(d, 10, bias=False)
        self.count_fusion = CountFusionModule(d, injection="post_prelude", table_dropout=0.0)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # weight tying


def test_is_fp8_eligible_respects_blocklist_and_alignment() -> None:
    lin32 = nn.Linear(32, 32, bias=False)
    lin10 = nn.Linear(32, 10, bias=False)

    assert is_fp8_eligible(lin32, "layers.0.attn.q_proj") is True
    assert is_fp8_eligible(lin32, "lm_head") is False
    assert is_fp8_eligible(lin32, "count_fusion.val_proj") is False
    assert is_fp8_eligible(lin32, "count_fusion.key_proj") is False
    assert is_fp8_eligible(lin10, "layers.0.aux") is False


def test_apply_fp8_training_preserves_weight_tying_and_skips_sensitive() -> None:
    model = _TinyModelWithCount()
    report = apply_fp8_training(model, recipe="tensorwise")

    assert report.recipe == "tensorwise"
    assert report.converted_names == ("block_proj",)
    assert "lm_head" in report.skipped_names
    assert "count_fusion.val_proj" in report.skipped_names
    assert "count_fusion.key_proj" in report.skipped_names
    assert "unaligned_proj" in report.skipped_names

    # Weight tying entre lm_head e embed_tokens permanece intacto
    assert model.lm_head.weight is model.embed_tokens.weight
    # Camada elegível foi trocada para Float8Linear
    assert type(model.block_proj).__name__ == "Float8Linear"
    assert type(model.lm_head) is nn.Linear


def test_apply_fp8_training_rejects_invalid_recipe() -> None:
    with pytest.raises(ValueError, match="Receita FP8 inválida"):
        apply_fp8_training(_TinyModelWithCount(), recipe="fp4_fake")
