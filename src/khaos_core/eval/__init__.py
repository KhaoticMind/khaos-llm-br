"""Suíte unificada de avaliação (4 degraus) agnóstica de arquitetura e runtime."""

from khaos_core.eval.backends import (
    HFBackend,
    KhaosV2Backend,
    LabCheckpointBackend,
    OpenAIBackend,
)
from khaos_core.eval.protocol import (
    GenerateConfig,
    LogprobRequest,
    LogprobResult,
    ModelBackend,
    TaskResult,
)
from khaos_core.eval.runner import ALL_TASKS, format_comparison_markdown, run_suite, run_task

__all__ = [
    "ALL_TASKS",
    "GenerateConfig",
    "HFBackend",
    "KhaosV2Backend",
    "LabCheckpointBackend",
    "LogprobRequest",
    "LogprobResult",
    "ModelBackend",
    "OpenAIBackend",
    "TaskResult",
    "format_comparison_markdown",
    "run_suite",
    "run_task",
]
