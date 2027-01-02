"""Dataset SFT unificado da `Khaos-v2` (`.parquet` + `.jsonl`, anti-contaminação e bucketing).

Lê tanto os parquets do `Polygl0t/gigaverbo-v2-sft` quanto arquivos `.jsonl` multi-turno
(com ou sem campo `thinking` por turno), aplica filtro de qualidade e descontaminação
`13-gram` contra os benchmarks públicos, armazena em NumPy compacto (`uint16`/`int32`) e
fornece *length bucketing* + *padding dinâmico* por lote.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from khaos_core.data.dedup import BenchmarkDecontaminator
from khaos_core.sft.chat_format import DEFAULT_SYSTEM_PROMPT, IGNORE_INDEX, encode_chat_v2

SFTExample = tuple[np.ndarray, np.ndarray]


@dataclass
class SFTLoadStats:
    """Estatísticas auditáveis do carregamento de dados SFT."""

    total_seen: int = 0
    kept: int = 0
    skipped_score: int = 0
    skipped_contaminated: int = 0
    skipped_length_or_empty: int = 0
    total_tokens: int = 0
    supervised_tokens: int = 0
    multiturn_kept: int = 0
    think_kept: int = 0
    per_file_kept: dict[str, int] | None = None

    @property
    def supervised_ratio_pct(self) -> float:
        return (100.0 * self.supervised_tokens / self.total_tokens) if self.total_tokens else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "total_seen": self.total_seen,
            "kept": self.kept,
            "skipped_score": self.skipped_score,
            "skipped_contaminated": self.skipped_contaminated,
            "skipped_length_or_empty": self.skipped_length_or_empty,
            "total_tokens": self.total_tokens,
            "supervised_tokens": self.supervised_tokens,
            "supervised_ratio_pct": round(self.supervised_ratio_pct, 2),
            "multiturn_kept": self.multiturn_kept,
            "think_kept": self.think_kept,
            "per_file_kept": self.per_file_kept or {},
        }


def _iter_source_records(path: Path) -> Iterator[tuple[list[Mapping[str, object]], int | None]]:
    """Itera `(messages, instruct_score)` de um `.parquet` ou `.jsonl`."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        pf = pq.ParquetFile(path)
        cols = ["messages"]
        has_score = "instruct_int_score" in pf.schema_arrow.names
        if has_score:
            cols.append("instruct_int_score")
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            for row in batch.to_pylist():
                msgs = row.get("messages")
                if not isinstance(msgs, list):
                    continue
                raw_score = row.get("instruct_int_score") if has_score else None
                score = int(raw_score) if raw_score is not None else None
                yield msgs, score
    elif suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                msgs = obj.get("messages")
                if not isinstance(msgs, list):
                    continue
                raw_score = obj.get("instruct_int_score")
                score = int(raw_score) if raw_score is not None else None
                yield msgs, score
    else:
        raise ValueError(f"Formato SFT não suportado: {path.suffix} ({path})")


def _concat_messages_text(messages: Sequence[Mapping[str, object]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))


def load_sft_examples(
    input_paths: Sequence[Path],
    tokenizer: Tokenizer,
    *,
    max_seq_len: int = 1024,
    min_instruct_score: int = 4,
    max_examples: int | None = None,
    max_per_file: Sequence[int] | None = None,
    default_system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    decontaminator: BenchmarkDecontaminator | None = None,
) -> tuple[list[SFTExample], SFTLoadStats]:
    """Carrega conversas SFT (`.parquet` e/ou `.jsonl`), descontamina e compacta em NumPy."""
    if max_per_file is not None and len(max_per_file) != len(input_paths):
        raise ValueError(
            f"max_per_file ({len(max_per_file)}) deve ter o mesmo tamanho de "
            f"input_paths ({len(input_paths)})."
        )

    examples: list[SFTExample] = []
    stats = SFTLoadStats(per_file_kept={})

    for file_idx, path in enumerate(input_paths):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo SFT não encontrado: {path}")
        file_limit = max_per_file[file_idx] if max_per_file is not None else None
        kept_here = 0

        for msgs, score in _iter_source_records(path):
            if file_limit is not None and kept_here >= file_limit:
                break
            stats.total_seen += 1

            if score is not None and score < min_instruct_score:
                stats.skipped_score += 1
                continue

            if decontaminator is not None:
                concat_txt = _concat_messages_text(msgs)
                if decontaminator.is_contaminated(concat_txt):
                    stats.skipped_contaminated += 1
                    continue

            encoded = encode_chat_v2(
                msgs,
                tokenizer,
                max_seq_len=max_seq_len,
                default_system_prompt=default_system_prompt,
            )
            if encoded is None:
                stats.skipped_length_or_empty += 1
                continue

            x_ids, y_ids = encoded
            x_arr = np.asarray(x_ids, dtype=np.uint16)
            y_arr = np.asarray(y_ids, dtype=np.int32)
            examples.append((x_arr, y_arr))

            kept_here += 1
            stats.kept += 1
            stats.total_tokens += int(x_arr.size)
            stats.supervised_tokens += int((y_arr != IGNORE_INDEX).sum())
            if sum(1 for m in msgs if str(m.get("role", "")).lower() == "assistant") >= 2:
                stats.multiturn_kept += 1
            if any(
                bool(str(m.get("thinking", m.get("reasoning", "")) or "").strip())
                or "<|think|>" in str(m.get("content", ""))
                for m in msgs
                if str(m.get("role", "")).lower() == "assistant"
            ):
                stats.think_kept += 1

            if max_examples is not None and len(examples) >= max_examples:
                assert stats.per_file_kept is not None
                stats.per_file_kept[str(path)] = kept_here
                return examples, stats

        assert stats.per_file_kept is not None
        stats.per_file_kept[str(path)] = kept_here

    return examples, stats


def split_train_val(
    examples: list[SFTExample],
    val_ratio: float = 0.02,
    seed: int = 42,
) -> tuple[list[SFTExample], list[SFTExample]]:
    """Embaralha de forma determinística e separa treino vs. validação SFT."""
    if len(examples) < 2:
        raise ValueError("São necessários pelo menos 2 exemplos SFT para separar treino e val.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(examples))
    val_size = max(1, int(len(examples) * val_ratio))
    val_examples = [examples[i] for i in indices[:val_size]]
    train_examples = [examples[i] for i in indices[val_size:]]
    return train_examples, val_examples


def build_length_grouped_order(
    examples: Sequence[SFTExample],
    batch_size: int,
    rng: np.random.Generator,
    bucket_mult: int = 50,
) -> list[int]:
    """Agrupa conversas de tamanhos parecidos (*length bucketing*) preservando aleatoriedade."""
    n = len(examples)
    if n == 0:
        return []
    perm = rng.permutation(n).tolist()
    megabatch_size = max(batch_size, batch_size * bucket_mult)
    micro_batches: list[list[int]] = []
    for start in range(0, n, megabatch_size):
        chunk = perm[start : start + megabatch_size]
        chunk.sort(key=lambda idx: len(examples[idx][0]))
        for b in range(0, len(chunk), batch_size):
            micro_batches.append(chunk[b : b + batch_size])
    batch_order = rng.permutation(len(micro_batches)).tolist()
    return [idx for b_idx in batch_order for idx in micro_batches[b_idx]]


def collate_sft_batch(
    batch: Sequence[SFTExample],
    pad_id: int,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alinha conversas com *padding dinâmico* (`<|pad|>` em `x`, `-100` em `y`)."""
    max_len = max(len(x) for x, _ in batch)
    bsz = len(batch)
    x_tensor = torch.full((bsz, max_len), fill_value=pad_id, dtype=torch.long)
    y_tensor = torch.full((bsz, max_len), fill_value=IGNORE_INDEX, dtype=torch.long)
    for i, (x_ids, y_ids) in enumerate(batch):
        n = len(x_ids)
        x_tensor[i, :n] = torch.as_tensor(x_ids, dtype=torch.long)
        y_tensor[i, :n] = torch.as_tensor(y_ids, dtype=torch.long)
    return x_tensor.to(device), y_tensor.to(device)
