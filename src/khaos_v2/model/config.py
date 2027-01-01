"""Ficha técnica imutável da arquitetura `Khaos-v2` (`src/khaos_v2/model/config.py`).

Valida todos os invariantes geométricos (divisibilidade de cabeças GQA, limite `uint16` do
vocabulário para shards/`COUNT`, profundidade mínima para `count_prelude_layers`) e carrega
os perfis versionados (`pilot_60m`, `khaos_v2_150m`, `khaos_v2_350m`) de `configs/v2/models.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_MODELS_JSON = Path(__file__).resolve().parents[3] / "configs/v2/models.json"
VALID_COUNT_INJECTIONS: tuple[str, ...] = ("post_prelude", "layer0", "none")


@dataclass(frozen=True)
class KhaosV2Config:
    """Hiperparâmetros explícitos de uma instância `KhaosV2ForCausalLM`."""

    vocab_size: int = 32_768
    hidden_size: int = 512
    intermediate_size: int = 1_344
    num_hidden_layers: int = 16
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 1_024
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    use_qk_norm: bool = True
    tie_word_embeddings: bool = True
    count_injection: str = "post_prelude"
    count_prelude_layers: int = 2
    count_table_dropout: float = 0.15

    def __post_init__(self) -> None:
        if not (1 <= self.vocab_size <= 65_535):
            raise ValueError(
                f"vocab_size={self.vocab_size} deve caber em uint16 (1..65535) para shards/COUNT."
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size deve ser divisível por num_attention_heads.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads deve ser divisível por num_key_value_heads.")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} deve ser par para RoPE.")
        if self.count_injection not in VALID_COUNT_INJECTIONS:
            raise ValueError(
                f"count_injection inválido: {self.count_injection!r}. "
                f"Opções: {VALID_COUNT_INJECTIONS}"
            )
        if self.count_injection == "post_prelude":
            if not (1 <= self.count_prelude_layers < self.num_hidden_layers):
                raise ValueError(
                    f"count_prelude_layers={self.count_prelude_layers} deve estar em "
                    f"[1, {self.num_hidden_layers - 1}]."
                )
        if not (0.0 <= self.count_table_dropout < 1.0):
            raise ValueError("count_table_dropout deve estar em [0.0, 1.0).")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> KhaosV2Config:
        valid_fields = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_profile(
        cls,
        profile_name: str,
        *,
        models_json: Path = DEFAULT_MODELS_JSON,
    ) -> KhaosV2Config:
        """Carrega um perfil nomeado (`pilot_60m`, `khaos_v2_150m`, `khaos_v2_350m`)."""
        raw = json.loads(models_json.read_text(encoding="utf-8"))
        profiles = raw.get("profiles", {})
        if profile_name not in profiles:
            raise KeyError(
                f"Perfil desconhecido: {profile_name!r}. Disponíveis: {sorted(profiles)}"
            )
        return cls.from_dict(profiles[profile_name])
