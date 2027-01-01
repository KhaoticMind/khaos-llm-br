"""Contrato unificado de avaliação (`ModelBackend`) para qualquer modelo ou servidor.

Todos os benchmarks da suíte (PT-BR, código Python, JSON/restrições) consomem apenas duas
operações padronizadas sobre qualquer backend:
1. `score_logprobs(requests)` / `score_texts_nll(texts)` — log-probabilidades exatas (Degraus 1-2);
2. `generate(prompt, config)` — geração determinística de texto (Degraus 3-4).

Isso garante a mesma régua e o mesmo schema JSON para modelos Hugging Face (`Khaos-v1`,
`TeenyTinyLlama`, `Tucano`), checkpoints locais (`Llama`, `D2`, `COUNT`, `Khaos-v2`) e servidores
HTTP padrão OpenAI (`llama-server`, `vLLM`, `Ollama`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class LogprobRequest:
    """Par `(context, continuation)` para pontuação condicional `log P(continuation | context)`."""

    context: str
    continuation: str


@dataclass(frozen=True)
class LogprobResult:
    """Resultado de pontuação condicional de uma continuação."""

    sum_logprob: float
    num_tokens: int
    exact_match: bool
    byte_len: int


@dataclass(frozen=True)
class GenerateConfig:
    """Configuração padronizada de geração para benchmarks generativos (MBPP, JSON, restrições)."""

    max_new_tokens: int = 160
    temperature: float = 0.0
    stop: tuple[str, ...] = ()
    use_chat_format: bool = False


@dataclass
class TaskResult:
    """Resultado padronizado de uma tarefa de benchmark."""

    task_id: str
    tier: int
    status: str  # "ok" | "unsupported" | "skipped" | "error"
    metrics: dict[str, float | int | str | None] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)
    elapsed_s: float = 0.0


class ModelBackend(ABC):
    """Interface agnóstica de arquitetura/runtime para avaliação padronizada."""

    model_id: str
    backend_name: str
    supports_logprobs: bool = True
    max_seq_len: int = 1024

    @abstractmethod
    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        """Calcula `(sum_logprob, num_tokens, exact_match, byte_len)` para cada par."""

    @abstractmethod
    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        """Calcula `(sum_nll_nats, total_utf8_bytes)` sobre textos inteiros para BPB."""

    @abstractmethod
    def generate(self, prompt: str, config: GenerateConfig) -> str:
        """Gera continuação textual a partir de `prompt`."""

    def metadata(self) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "backend": self.backend_name,
            "supports_logprobs": self.supports_logprobs,
            "max_seq_len": self.max_seq_len,
        }
