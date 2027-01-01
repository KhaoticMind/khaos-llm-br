"""Configuração explícita e serializável do loop de pré-treinamento da `Khaos-v2`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from khaos_v2.model.config import DEFAULT_MODELS_JSON, KhaosV2Config


@dataclass
class PretrainV2Config:
    """Hiperparâmetros e caminhos de uma execução de pré-treinamento `Khaos-v2`."""

    # Perfil arquitetural (`pilot_60m`, `khaos_v2_150m`, `khaos_v2_350m`)
    profile: str = "pilot_60m"
    models_json: Path = DEFAULT_MODELS_JSON

    # Artefatos de entrada e saída
    shards_dir: Path = Path("data/shards/v2")
    count_dir: Path = Path("outputs/count_tables/v2")
    tokenizer_path: Path = Path("outputs/tokenizers/khaos_v2_32k/tokenizer.json")
    output_dir: Path = Path("outputs/pretrain/pilot_60m")

    # Orçamento de tokens e lote efetivo (`micro_batch_size * grad_accum_steps * seq_len`)
    seq_len: int = 1024
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    max_steps: int = 22_888  # ~1,5B tokens com 65.536 tok/step

    # Otimização híbrida (`Muon + AdamW` + cosine decay com warmup)
    muon_lr: float = 4e-3
    adam_lr: float = 1.5e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # Precisão e compilação
    use_bf16: bool = True
    use_fp8: bool = True
    fp8_recipe: str = "tensorwise"
    use_compile: bool = True
    compile_mode: str = "default"

    # Memória condicional `COUNT` (`K-fold` no treino, `full.npz` na validação)
    use_count: bool = True
    num_folds: int = 4
    count_top_j: int = 2
    count_backoff_alpha: float = 0.4
    count_ref_tokens: float = 1_000_000_000.0
    prefetch_queue_size: int = 4

    # Avaliação periódica, telemetria e checkpoints
    log_interval: int = 25
    eval_interval: int = 500
    eval_domain_interval: int = 1000
    eval_batch_size: int = 8
    eval_batches: int = 32
    sample_interval: int = 1000
    save_interval: int = 2000

    # Reprodutibilidade e hardware
    seed: int = 42
    device: str = "cuda"

    def __post_init__(self) -> None:
        self.models_json = Path(self.models_json)
        self.shards_dir = Path(self.shards_dir)
        self.count_dir = Path(self.count_dir)
        self.tokenizer_path = Path(self.tokenizer_path)
        self.output_dir = Path(self.output_dir)

        if self.micro_batch_size < 1 or self.grad_accum_steps < 1 or self.seq_len < 8:
            raise ValueError("micro_batch_size, grad_accum_steps e seq_len devem ser positivos.")
        if self.max_steps < 1:
            raise ValueError(f"max_steps deve ser >= 1, obtido {self.max_steps}.")
        if self.muon_lr <= 0.0 or self.adam_lr <= 0.0:
            raise ValueError("muon_lr e adam_lr devem ser positivos.")
        if not (0.0 < self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio deve estar em (0, 1], obtido {self.min_lr_ratio}.")
        if self.use_fp8 and (self.micro_batch_size * self.seq_len) % 16 != 0:
            raise ValueError(
                "FP8 (`torch._scaled_mm`) exige `(micro_batch_size * seq_len) % 16 == 0`; "
                f"obtido {self.micro_batch_size} * {self.seq_len}."
            )

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def total_tokens(self) -> int:
        return self.tokens_per_step * self.max_steps

    @property
    def adam_scale(self) -> float:
        return self.adam_lr / self.muon_lr

    @property
    def min_lr(self) -> float:
        return self.muon_lr * self.min_lr_ratio

    @classmethod
    def from_profile(
        cls,
        profile_name: str,
        *,
        models_json: Path = DEFAULT_MODELS_JSON,
        micro_batch_size: int | None = None,
        grad_accum_steps: int | None = None,
        target_tokens: int | None = None,
        **overrides,
    ) -> PretrainV2Config:
        """Cria uma configuração coerente diretamente a partir de `configs/v2/models.json`."""
        data = json.loads(models_json.read_text(encoding="utf-8"))
        if profile_name not in data["profiles"]:
            avail = ", ".join(sorted(data["profiles"]))
            raise KeyError(
                f"Perfil {profile_name!r} ausente em {models_json}. Disponíveis: {avail}"
            )

        raw = data["profiles"][profile_name]
        rec = raw.get("recommended_training", {})
        model_cfg = KhaosV2Config.from_profile(profile_name, models_json=models_json)

        seq_len = int(overrides.pop("seq_len", model_cfg.max_position_embeddings))
        # Mantém `tokens_per_step = 65.536` por padrão (16×4×1024 no 60M; 8×4×2048 no 150M)
        if micro_batch_size is None:
            micro_batch_size = 16 if seq_len <= 1024 else 8
        if grad_accum_steps is None:
            grad_accum_steps = 4

        tokens_per_step = micro_batch_size * grad_accum_steps * seq_len
        eff_target = int(target_tokens or rec.get("target_tokens", 1_500_000_000))
        max_steps = int(overrides.pop("max_steps", max(1, eff_target // tokens_per_step)))
        warmup = int(overrides.pop("warmup_steps", min(1000, max(50, int(0.02 * max_steps)))))

        return cls(
            profile=profile_name,
            models_json=models_json,
            output_dir=Path(overrides.pop("output_dir", Path("outputs/pretrain") / profile_name)),
            seq_len=seq_len,
            micro_batch_size=micro_batch_size,
            grad_accum_steps=grad_accum_steps,
            max_steps=max_steps,
            muon_lr=float(overrides.pop("muon_lr", rec.get("muon_lr", 4e-3))),
            adam_lr=float(overrides.pop("adam_lr", rec.get("adam_lr", 1.5e-3))),
            warmup_steps=warmup,
            weight_decay=float(overrides.pop("weight_decay", rec.get("weight_decay", 0.1))),
            use_count=bool(overrides.pop("use_count", model_cfg.count_injection != "none")),
            **overrides,
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("models_json", "shards_dir", "count_dir", "tokenizer_path", "output_dir"):
            d[key] = str(d[key])
        d["tokens_per_step"] = self.tokens_per_step
        d["total_tokens"] = self.total_tokens
        return d
