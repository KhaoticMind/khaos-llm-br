r"""Tokenizador oficial `Regex-BPE 32.768` da `Khaos-v2` (`PT-BR + Python + EN técnico`).

Evoluções em relação ao `ByteLevel BPE 16.384` (regex GPT-2) do `Khaos-v1`:
1. Vocabulário dobrado para `32.768` (`uint16` compatível com shards `memmap` e `COUNT`);
2. Regex moderna (`V2_PRETOKENIZER_REGEX`) com:
   - `[\p{L}\p{M}]+` (preserva acentos e marcas combinantes Unicode em PT-BR);
   - espaço opcional à esquerda (` ?`) sem grudar aspas/chaves JSON na palavra;
   - `\p{N}` (1 dígito por token — padrão Qwen/DeepSeek para aritmética limpa em 60M–500M);
   - ` {2,8}|\t+` (indentação Python de 4 ou 8 espaços em 1 único token);
3. `12` tokens especiais reservados (chat + `<|think|>`/`<|/think|>` + `FIM` para código).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from khaos_core.data.v2_sources import load_v2_manifest, normalize_raw_text

V2_VOCAB_SIZE = 32_768

V2_SPECIAL_TOKENS: list[str] = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|think|>",
    "<|/think|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]

# Regex vencedora do experimento controlado `experiments/tokenizer_v2/` (`regex_bpe_32k_d1`)
V2_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"|\s*[\r\n]+"
    r"| {2,8}|\t+"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s+(?!\S)|\s+"
)


def build_v2_bpe_tokenizer() -> Tokenizer:
    """Instancia um Byte-Level BPE vazio com a regex moderna da `Khaos-v2`."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(V2_PRETOKENIZER_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def _resolve_source_parquets(src_cfg: dict, root: Path) -> tuple[list[Path], str]:
    """Resolve a lista de arquivos `.parquet` e o nome da coluna de texto de uma fonte."""
    if src_cfg.get("origin") == "local":
        paths = [root / p for p in src_cfg["local_paths"]]
        col = str(src_cfg["text_column"])
    else:
        out_dir = root / src_cfg["out_dir"]
        paths = sorted(out_dir.glob("shard-*.parquet"))
        # Shards gravados por `v2_sources.py` padronizam a coluna como `"text"`
        col = "text"
    missing = [str(p) for p in paths if not p.exists()]
    if not paths or missing:
        raise FileNotFoundError(
            f"Arquivos ausentes para a fonte {src_cfg.get('hf_dataset')}: {missing or src_cfg}"
        )
    return paths, col


def iter_manifest_corpus(
    manifest: dict,
    root: Path,
    *,
    preset: str = "tokenizer",
    stats_out: dict[str, dict] | None = None,
) -> Iterator[str]:
    """Itera textos em streaming das fontes do manifesto com `target_bytes` e `max_fraction`."""
    targets = manifest["presets"][preset]["target_bytes"]

    for name, target_bytes in targets.items():
        src = manifest["sources"][name]
        paths, col = _resolve_source_parquets(src, root)
        max_frac = float(src.get("max_fraction", 1.0))
        preserve_indent = src.get("group") == "python"
        min_chars = int(src.get("min_chars", 80))

        src_docs = 0
        src_bytes = 0
        cap_bytes = int(target_bytes)

        for path in paths:
            if src_bytes >= cap_bytes:
                break
            pf = pq.ParquetFile(path)
            max_rows = int(pf.metadata.num_rows * max_frac)
            seen_rows = 0
            for batch in pf.iter_batches(batch_size=2048, columns=[col]):
                for raw in batch.column(0).to_pylist():
                    if seen_rows >= max_rows or src_bytes >= cap_bytes:
                        break
                    seen_rows += 1
                    clean = normalize_raw_text(
                        raw,
                        min_chars=min_chars,
                        preserve_leading_indent=preserve_indent,
                    )
                    if clean is None:
                        continue
                    b = len(clean.encode("utf-8"))
                    src_docs += 1
                    src_bytes += b
                    yield clean
                if seen_rows >= max_rows or src_bytes >= cap_bytes:
                    break

        if stats_out is not None:
            stats_out[name] = {
                "group": src["group"],
                "docs": src_docs,
                "bytes": src_bytes,
                "mb": round(src_bytes / (1024 * 1024), 2),
                "target_mb": round(cap_bytes / (1024 * 1024), 2),
            }


def train_v2_tokenizer(
    manifest_path: Path,
    root: Path,
    output_dir: Path,
    *,
    preset: str = "tokenizer",
    vocab_size: int = V2_VOCAB_SIZE,
    min_frequency: int = 2,
) -> tuple[Tokenizer, dict]:
    """Treina o tokenizador oficial da `Khaos-v2` e grava `tokenizer.json` + `metadata.json`."""
    manifest = load_v2_manifest(manifest_path)
    tokenizer = build_v2_bpe_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=V2_SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    corpus_stats: dict[str, dict] = {}
    t0 = time.perf_counter()
    stream = iter_manifest_corpus(manifest, root, preset=preset, stats_out=corpus_stats)
    tokenizer.train_from_iterator(stream, trainer=trainer)
    elapsed = time.perf_counter() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    tok_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))
    sha256 = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    group_bytes: dict[str, int] = {}
    for info in corpus_stats.values():
        g = str(info["group"])
        group_bytes[g] = group_bytes.get(g, 0) + int(info["bytes"])
    total_bytes = max(1, sum(group_bytes.values()))
    group_pct = {g: round(100.0 * b / total_bytes, 2) for g, b in group_bytes.items()}

    meta = {
        "schema_version": "1.0",
        "name": output_dir.name,
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "pretokenizer_regex": V2_PRETOKENIZER_REGEX,
        "special_tokens": V2_SPECIAL_TOKENS,
        "manifest": str(manifest_path.relative_to(root))
        if manifest_path.is_relative_to(root)
        else str(manifest_path),
        "preset": preset,
        "corpus_total_mb": round(total_bytes / (1024 * 1024), 2),
        "group_shares_pct": group_pct,
        "sources": corpus_stats,
        "train_seconds": round(elapsed, 2),
        "tokenizer_sha256": sha256,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return tokenizer, meta


def _renyi_efficiency(counts: Counter[int], vocab_size: int, alpha: float = 2.5) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.fromiter(counts.values(), dtype=np.float64) / float(total)
    h_alpha = (1.0 / (1.0 - alpha)) * math.log(float(np.sum(probs**alpha)))
    return h_alpha / math.log(float(vocab_size))


def audit_v2_tokenizer(tokenizer: Tokenizer, eval_splits: dict[str, list[str]]) -> dict:
    """Audita compressão, fertilidade, indentação Python, dígitos 1:1, JSON e round-trip UTF-8."""
    vsize = tokenizer.get_vocab_size()
    split_metrics: dict[str, dict] = {}
    token_counts: Counter[int] = Counter()
    rt_ok = 0
    rt_total = 0

    for split_name, texts in eval_splits.items():
        encs = tokenizer.encode_batch(texts)
        n_bytes = 0
        n_tokens = 0
        n_words = 0
        n_lines = 0
        for idx, (txt, enc) in enumerate(zip(texts, encs, strict=True)):
            n_bytes += len(txt.encode("utf-8"))
            n_tokens += len(enc.ids)
            n_words += len(txt.split())
            n_lines += txt.count("\n") + 1
            token_counts.update(enc.ids)
            if idx < 200:
                rt_total += 1
                if tokenizer.decode(enc.ids, skip_special_tokens=False) == txt:
                    rt_ok += 1

        split_metrics[split_name] = {
            "docs": len(texts),
            "bytes": n_bytes,
            "tokens": n_tokens,
            "bytes_per_token": round(n_bytes / max(1, n_tokens), 4),
            "tokens_per_word": round(n_tokens / max(1, n_words), 4),
            "tokens_per_line": round(n_tokens / max(1, n_lines), 4),
        }

    py_sample = "    def soma(a: int, b: int) -> int:\n        return a + b\n"
    json_sample = '{"projeto": "Khaos", "ano": 2026, "valor": 120.50}'
    pt_sample = "A inteligência artificial no Brasil cresce a cada ano."

    return {
        "vocab_size": vsize,
        "round_trip_pct": round(100.0 * rt_ok / max(1, rt_total), 4),
        "vocab_used_eval_pct": round(100.0 * len(token_counts) / max(1, vsize), 2),
        "renyi_efficiency_a25": round(_renyi_efficiency(token_counts, vsize, alpha=2.5), 4),
        "splits": split_metrics,
        "probes": {
            "indent4_tokens": len(tokenizer.encode("    ").ids),
            "indent8_tokens": len(tokenizer.encode("        ").ids),
            "digits_2026_tokens": tokenizer.encode("2026").tokens,
            "digits_1500_tokens": tokenizer.encode("1500").tokens,
            "py_probe_len": len(tokenizer.encode(py_sample).ids),
            "py_probe_tokens": tokenizer.encode(py_sample).tokens,
            "json_probe_len": len(tokenizer.encode(json_sample).ids),
            "json_probe_tokens": tokenizer.encode(json_sample).tokens,
            "pt_probe_len": len(tokenizer.encode(pt_sample).ids),
            "pt_probe_tokens": tokenizer.encode(pt_sample).tokens,
        },
    }
