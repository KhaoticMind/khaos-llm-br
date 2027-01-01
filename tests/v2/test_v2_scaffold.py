"""Testes de integridade do esqueleto `khaos_core` / `khaos_v2` (preservando `llama_khaos`)."""

from __future__ import annotations

import khaos_core
import khaos_core.data
import khaos_core.eval
import khaos_core.nn
import khaos_core.optim
import khaos_core.tokenizer
import khaos_v2
import khaos_v2.model
import khaos_v2.train
from llama_khaos.model import LlamaMLP, RMSNorm


def test_packages_versioned() -> None:
    assert khaos_core.__version__.startswith("0.2")
    assert khaos_v2.__version__.startswith("0.2")


def test_khaos_core_reexports_v1_primitives_without_copy() -> None:
    # Garante reuso direto sem duplicar nem alterar o pacote congelado `llama_khaos`
    assert khaos_core.nn.RMSNorm is RMSNorm
    assert khaos_core.nn.LlamaMLP is LlamaMLP
    assert hasattr(khaos_core.optim, "get_cosine_lr")
    assert hasattr(khaos_core.data, "MemmapBatchSampler")
