"""Testes unitários do otimizador híbrido `Muon + AdamW` (`khaos_core.optim.muon`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from khaos_core.nn import CountFusionModule, RMSNorm
from khaos_core.optim import (
    build_muon_hybrid_optimizers,
    set_optimizers_lr,
    split_muon_adam_params,
)


class _TinyHybridModel(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.proj1 = nn.Linear(d, d * 2, bias=False)
        self.proj2 = nn.Linear(d * 2, d, bias=False)
        self.norm = RMSNorm(d)
        self.count_fusion = CountFusionModule(d, injection="post_prelude", table_dropout=0.0)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # weight tying

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(x)
        h = self.proj2(torch.relu(self.proj1(h)))
        return self.lm_head(self.norm(h))


def test_split_muon_adam_params_deduplicates_tied_weights() -> None:
    model = _TinyHybridModel(vocab=64, d=32)
    muon_p, adam_dec, adam_nodec, summary = split_muon_adam_params(model)

    # 2 projeções do bloco + 2 projeções 2D do count_fusion = 4 matrizes no Muon
    assert summary.muon_tensors == 4
    assert all(p.ndim == 2 for p in muon_p)

    # embed_tokens / lm_head tied -> apenas 1 tensor no adam_decay!
    assert summary.adam_decay_tensors == 1
    assert adam_dec[0] is model.embed_tokens.weight

    # RMSNorms (1 do modelo + 3 do count_fusion) + conf_weight + conf_bias = 6 tensores no_decay
    assert summary.adam_no_decay_tensors == 6
    assert all(p.ndim < 2 for p in adam_nodec)

    # Soma bate exatamente com o total de parâmetros únicos do modelo
    unique_total = sum(p.numel() for p in set(model.parameters()))
    assert summary.total_params == unique_total


def test_muon_hybrid_step_updates_weights_and_lr_schedule() -> None:
    torch.manual_seed(0)
    model = _TinyHybridModel(vocab=64, d=32)
    optimizers, _ = build_muon_hybrid_optimizers(model, lr=6e-3, weight_decay=0.1, use_fused=False)
    assert len(optimizers) == 2
    assert isinstance(optimizers[0], torch.optim.Muon)
    assert isinstance(optimizers[1], torch.optim.AdamW)

    w_before = model.proj1.weight.detach().clone()
    e_before = model.embed_tokens.weight.detach().clone()

    x = torch.randint(0, 64, (2, 8))
    logits = model(x)
    loss = logits.pow(2).mean()
    loss.backward()

    for opt in optimizers:
        opt.step()
        opt.zero_grad(set_to_none=True)

    assert not torch.equal(model.proj1.weight, w_before)
    assert not torch.equal(model.embed_tokens.weight, e_before)

    # Atualização conjunta de LR (com escala opcional para AdamW)
    set_optimizers_lr(optimizers, 3e-3, adam_scale=0.5)
    assert optimizers[0].param_groups[0]["lr"] == 3e-3
    assert optimizers[1].param_groups[0]["lr"] == 1.5e-3
