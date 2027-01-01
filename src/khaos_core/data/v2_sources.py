"""Download em streaming e verificação das fontes abertas da `Khaos-v2`.

Mantém 100% de reprodutibilidade e higiene de disco:
- lê o manifesto versionado `configs/v2/datasets_manifest.json`;
- baixa fontes novas (Python + Inglês técnico) via Hugging Face `streaming=True` gravando
  shards `.parquet` compactos (`zstd`, `~64 MB` de texto bruto por shard) sem baixar dumps inteiros;
- preserva integralmente a indentação de código Python (`\r\n -> \n`, sem `.strip()` à esquerda!).
"""

from __future__ import annotations

import gc
import gzip
import json
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def load_v2_manifest(manifest_path: Path) -> dict:
    """Carrega e valida a estrutura mínima de `configs/v2/datasets_manifest.json`."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("mixture_weights", "presets", "sources", "eval_excluded_benchmarks"):
        if key not in data:
            raise ValueError(f"Chave obrigatória ausente no manifesto: {key!r}")
    total_w = sum(float(v) for v in data["mixture_weights"].values())
    if abs(total_w - 1.0) > 1e-6:
        raise ValueError(f"mixture_weights deve somar 1.0, obtido {total_w}")
    return data


def normalize_raw_text(
    text: str,
    *,
    min_chars: int = 80,
    max_chars: int = 200_000,
    preserve_leading_indent: bool = True,
) -> str | None:
    """Normaliza quebras de linha preservando indentação de código Python."""
    if not isinstance(text, str):
        return None
    clean = text.replace("\r\n", "\n").replace("\r", "\n")
    clean = clean.rstrip() if preserve_leading_indent else clean.strip()
    if not clean.strip():
        return None
    if len(clean) < min_chars or len(clean) > max_chars:
        return None
    return clean


def verify_local_sources(manifest: dict, root: Path) -> dict[str, dict]:
    """Verifica a presença e o tamanho em disco das fontes PT-BR já baixadas."""
    report: dict[str, dict] = {}
    for name, src in manifest["sources"].items():
        if src.get("origin") != "local":
            continue
        paths = [root / p for p in src["local_paths"]]
        missing = [str(p) for p in paths if not p.exists()]
        total_bytes = sum(p.stat().st_size for p in paths if p.exists())
        report[name] = {
            "files_expected": len(paths),
            "files_missing": missing,
            "disk_mb": round(total_bytes / (1024 * 1024), 2),
            "max_fraction": src.get("max_fraction", 1.0),
        }
    return report


def stream_texts_to_parquet_shards(
    texts: Iterable[str],
    out_dir: Path,
    *,
    target_bytes: int,
    shard_raw_bytes: int = 64 * 1024 * 1024,
    min_chars: int = 80,
    max_chars: int = 200_000,
    preserve_leading_indent: bool = True,
    source_meta: dict | None = None,
) -> dict:
    """Grava um fluxo de textos em shards `.parquet` (`zstd`) até atingir `target_bytes`.

    Retomável: se `out_dir/download_stats.json` já registrar `raw_bytes >= target_bytes` e
    todos os shards existirem, reutiliza os arquivos em disco sem baixar novamente.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "download_stats.json"

    if stats_path.exists():
        try:
            prev = json.loads(stats_path.read_text(encoding="utf-8"))
            shards_ok = all((out_dir / s).exists() for s in prev.get("shards", []))
            if shards_ok and int(prev.get("raw_bytes", 0)) >= target_bytes:
                prev["reused_cache"] = True
                return prev
        except (OSError, json.JSONDecodeError):
            pass

    # Limpa shards antigos parciais antes de gravar o conjunto consistente
    for old in out_dir.glob("shard-*.parquet"):
        old.unlink()

    t0 = time.perf_counter()
    buf: list[str] = []
    buf_bytes = 0
    total_bytes = 0
    total_docs = 0
    skipped = 0
    shards: list[str] = []

    def _flush_shard() -> None:
        nonlocal buf, buf_bytes
        if not buf:
            return
        shard_name = f"shard-{len(shards):04d}.parquet"
        table = pa.table({"text": pa.array(buf, type=pa.large_string())})
        pq.write_table(table, out_dir / shard_name, compression="zstd")
        shards.append(shard_name)
        buf = []
        buf_bytes = 0

    for raw in texts:
        clean = normalize_raw_text(
            raw,
            min_chars=min_chars,
            max_chars=max_chars,
            preserve_leading_indent=preserve_leading_indent,
        )
        if clean is None:
            skipped += 1
            continue
        b = len(clean.encode("utf-8"))
        buf.append(clean)
        buf_bytes += b
        total_bytes += b
        total_docs += 1
        if buf_bytes >= shard_raw_bytes:
            _flush_shard()
        if total_bytes >= target_bytes:
            break

    _flush_shard()
    disk_bytes = sum((out_dir / s).stat().st_size for s in shards)
    stats = {
        "reused_cache": False,
        "docs": total_docs,
        "skipped": skipped,
        "raw_bytes": total_bytes,
        "raw_mb": round(total_bytes / (1024 * 1024), 2),
        "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        "target_bytes": target_bytes,
        "shards": shards,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "source": source_meta or {},
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def _iter_hf_jsonl_gz(ds_id: str, col: str) -> Iterator[str] | None:
    """Lê arquivos `.json.gz` / `.jsonl.gz` do Hub linha a linha sem limite de `pyarrow`.

    Retorna `None` se o repositório não usar arquivos `.json.gz` (ex.: datasets Parquet
    como `fineweb-edu`, que seguem pelo caminho padrão `datasets.load_dataset`).
    """
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    files = sorted(
        f
        for f in api.list_repo_files(ds_id, repo_type="dataset")
        if f.endswith((".json.gz", ".jsonl.gz"))
    )
    if not files:
        return None

    def _gen() -> Iterator[str]:
        fs = HfFileSystem()
        for fname in files:
            uri = f"datasets/{ds_id}/{fname}"
            with fs.open(uri, "rb") as raw_f, gzip.GzipFile(fileobj=raw_f, mode="rb") as gz:
                for line in gz:
                    try:
                        obj = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    val = obj.get(col)
                    if isinstance(val, str):
                        yield val

    return _gen()


def download_hf_source(
    source_cfg: dict,
    *,
    root: Path,
    target_bytes: int,
) -> dict:
    """Abre um dataset Hugging Face em streaming e grava shards Parquet zstd locais."""
    ds_id = source_cfg["hf_dataset"]
    cfg_name = source_cfg.get("hf_config")
    split = source_cfg.get("hf_split", "train")
    col = source_cfg["text_column"]
    out_dir = root / source_cfg["out_dir"]

    # Verifica cache antes de abrir conexão de rede!
    stats_path = out_dir / "download_stats.json"
    if stats_path.exists():
        try:
            prev = json.loads(stats_path.read_text(encoding="utf-8"))
            shards_ok = all((out_dir / s).exists() for s in prev.get("shards", []))
            if shards_ok and int(prev.get("raw_bytes", 0)) >= target_bytes:
                prev["reused_cache"] = True
                return prev
        except (OSError, json.JSONDecodeError):
            pass

    preserve_indent = source_cfg.get("group") == "python"
    source_meta = {
        "hf_dataset": ds_id,
        "hf_config": cfg_name,
        "hf_split": split,
        "license": source_cfg.get("license", ""),
    }

    # Caminho robusto para repositórios `.json.gz` (evita estouro de `block_size` no pyarrow)
    jsonl_iter = _iter_hf_jsonl_gz(ds_id, col) if cfg_name is None else None
    if jsonl_iter is not None:
        return stream_texts_to_parquet_shards(
            jsonl_iter,
            out_dir,
            target_bytes=target_bytes,
            min_chars=int(source_cfg.get("min_chars", 80)),
            max_chars=int(source_cfg.get("max_chars", 200_000)),
            preserve_leading_indent=preserve_indent,
            source_meta=source_meta,
        )

    from datasets import load_dataset

    ds = load_dataset(ds_id, name=cfg_name, split=split, streaming=True)
    try:
        return stream_texts_to_parquet_shards(
            (row[col] for row in ds if col in row),
            out_dir,
            target_bytes=target_bytes,
            min_chars=int(source_cfg.get("min_chars", 80)),
            max_chars=int(source_cfg.get("max_chars", 200_000)),
            preserve_leading_indent=preserve_indent,
            source_meta=source_meta,
        )
    finally:
        del ds
        gc.collect()
