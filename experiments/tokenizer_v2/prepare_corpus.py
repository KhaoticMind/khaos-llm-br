"""Prepara corpus estratificado e 100% aberto para o experimento de Tokenizador v2.

Fontes (zero scraping, todas abertas e versionáveis):
- PT-BR (55%, ~82 MB): GigaVerbo v2 (`edu_high` shard 0), SciELO (80%), Wikipédia PT;
- Python (30%, ~45 MB): streaming de `codeparrot/codeparrot-clean` (Hugging Face Parquet direto);
- Inglês técnico (15%, ~23 MB): streaming de `HuggingFaceFW/fineweb-edu` (`sample-10BT`).

Salva também conjuntos *held-out* estritamente disjuntos em `.cache/tokenizer_v2/eval/` para
auditoria limpa de compressão, fertilidade, indentação Python, JSON/dígitos e cobertura COUNT.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/tokenizer_v2"
TRAIN_DIR = CACHE / "train"
EVAL_DIR = CACHE / "eval"

GV_TRAIN_PQ = ROOT / "data/raw/gigaverbo-v2/edu_high/train-00000-of-00056.parquet"
GV_EVAL_PQ = ROOT / "data/raw/gigaverbo-v2/edu_high/train-00004-of-00056.parquet"
SCIELO_PQ = ROOT / "data/curated/scielo/scielo_cc_by.parquet"
WIKI_PQ = ROOT / "data/raw/wikipedia-pt/train-00000-of-00006.parquet"
PY_TAR_DIR = ROOT / ".cache/count_memory/line11c"

# ~150 MB UTF-8 estratificados (suficiente e rápido para comparar 32k BPE vs SuperBPE)
TARGET_BYTES = {
    "pt_gigaverbo": 56 * 1024 * 1024,
    "pt_scielo": 16 * 1024 * 1024,
    "pt_wiki": 10 * 1024 * 1024,
    "python_codeparrot": 45 * 1024 * 1024,
    "en_fineweb_edu": 23 * 1024 * 1024,
}


def _write_jsonl_capped(out_path: Path, docs_iter, max_bytes: int) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_docs = 0
    n_bytes = 0
    with out_path.open("w", encoding="utf-8") as f:
        for text in docs_iter:
            if not isinstance(text, str):
                continue
            clean = text.replace("\r\n", "\n").strip()
            if len(clean) < 80:
                continue
            b = len(clean.encode("utf-8"))
            f.write(json.dumps({"text": clean}, ensure_ascii=False) + "\n")
            n_docs += 1
            n_bytes += b
            if n_bytes >= max_bytes:
                break
    return {"docs": n_docs, "bytes": n_bytes, "mb": round(n_bytes / (1024 * 1024), 2)}


def _iter_parquet(path: Path, col: str = "text", max_frac: float = 1.0):
    pf = pq.ParquetFile(path)
    max_rows = int(pf.metadata.num_rows * max_frac)
    seen = 0
    for batch in pf.iter_batches(batch_size=2048, columns=[col]):
        for val in batch.column(0).to_pylist():
            if seen >= max_rows:
                return
            seen += 1
            if isinstance(val, str):
                yield val


def _prepare_train() -> dict:
    stats: dict[str, dict] = {}

    p_gv = TRAIN_DIR / "pt_gigaverbo.jsonl"
    if not p_gv.exists():
        print("-> Preparando PT-BR GigaVerbo v2...", flush=True)
        stats["pt_gigaverbo"] = _write_jsonl_capped(
            p_gv, _iter_parquet(GV_TRAIN_PQ, "text"), TARGET_BYTES["pt_gigaverbo"]
        )
    else:
        stats["pt_gigaverbo"] = {"cached": True, "bytes": p_gv.stat().st_size}

    p_sci = TRAIN_DIR / "pt_scielo.jsonl"
    if not p_sci.exists():
        print("-> Preparando PT-BR SciELO (primeiros 80%)...", flush=True)
        stats["pt_scielo"] = _write_jsonl_capped(
            p_sci, _iter_parquet(SCIELO_PQ, "text", max_frac=0.80), TARGET_BYTES["pt_scielo"]
        )
    else:
        stats["pt_scielo"] = {"cached": True, "bytes": p_sci.stat().st_size}

    p_wiki = TRAIN_DIR / "pt_wiki.jsonl"
    if not p_wiki.exists():
        print("-> Preparando PT-BR Wikipédia...", flush=True)
        stats["pt_wiki"] = _write_jsonl_capped(
            p_wiki, _iter_parquet(WIKI_PQ, "text"), TARGET_BYTES["pt_wiki"]
        )
    else:
        stats["pt_wiki"] = {"cached": True, "bytes": p_wiki.stat().st_size}

    p_py = TRAIN_DIR / "python_codeparrot.jsonl"
    if not p_py.exists():
        print(
            "-> Baixando amostra aberta Python (codeparrot/codeparrot-clean, streaming)...",
            flush=True,
        )
        ds_py = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
        stats["python_codeparrot"] = _write_jsonl_capped(
            p_py, (row["content"] for row in ds_py), TARGET_BYTES["python_codeparrot"]
        )
    else:
        stats["python_codeparrot"] = {"cached": True, "bytes": p_py.stat().st_size}

    p_en = TRAIN_DIR / "en_fineweb_edu.jsonl"
    p_en_eval = EVAL_DIR / "en_tech.jsonl"
    if not p_en.exists() or not p_en_eval.exists():
        print(
            "-> Baixando amostra aberta EN técnico (HuggingFaceFW/fineweb-edu, streaming)...",
            flush=True,
        )
        ds_en = load_dataset(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        it = iter(ds_en)
        stats["en_fineweb_edu"] = _write_jsonl_capped(
            p_en, (row["text"] for row in it), TARGET_BYTES["en_fineweb_edu"]
        )
        # Próximos 500 documentos estritamente disjuntos para held-out EN
        _write_jsonl_capped(
            p_en_eval,
            (row["text"] for _, row in zip(range(500), it, strict=False)),
            3 * 1024 * 1024,
        )
    else:
        stats["en_fineweb_edu"] = {"cached": True, "bytes": p_en.stat().st_size}

    return stats


def _prepare_eval() -> dict:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    eval_stats: dict[str, int] = {}

    # 1. PT-BR geral held-out (shard 00004 != shard 00000 + CALAME-PT)
    p_pt = EVAL_DIR / "pt_general.jsonl"
    if not p_pt.exists():
        docs: list[str] = []
        calame = load_dataset("NOVA-vision-language/calame-pt", "all", split="train")
        for ex in calame:
            docs.append(ex["sentence"].rstrip() + " " + ex["last_word"].strip())
        for i, txt in enumerate(_iter_parquet(GV_EVAL_PQ, "text")):
            if i >= 400:
                break
            if len(txt.strip()) >= 200:
                docs.append(txt.strip()[:4000])
        with p_pt.open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    eval_stats["pt_general"] = sum(1 for _ in p_pt.open(encoding="utf-8"))

    # 2. PT-BR científico held-out (cauda 20% final do SciELO)
    p_sci = EVAL_DIR / "pt_scielo.jsonl"
    if not p_sci.exists():
        tbl = pq.read_table(SCIELO_PQ, columns=["text"])
        all_t = [t for t in tbl["text"].to_pylist() if isinstance(t, str) and len(t) >= 600]
        tail = all_t[int(0.80 * len(all_t)) :]
        step = max(1, len(tail) // 200)
        sample = [t.strip()[:4000] for t in tail[::step][:200]]
        with p_sci.open("w", encoding="utf-8") as f:
            for d in sample:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    eval_stats["pt_scielo"] = sum(1 for _ in p_sci.open(encoding="utf-8"))

    # 3. Python MBPP sanitized (257 funções)
    p_mbpp = EVAL_DIR / "python_mbpp.jsonl"
    if not p_mbpp.exists():
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        with p_mbpp.open("w", encoding="utf-8") as f:
            for ex in ds:
                txt = f"# {ex['prompt'].strip()}\n{ex['code'].strip()}"
                f.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
    eval_stats["python_mbpp"] = sum(1 for _ in p_mbpp.open(encoding="utf-8"))

    # 4. Python projetos reais disjuntos (tarballs de teste da Linha 11c: httpx, pydantic, etc.)
    p_pyproj = EVAL_DIR / "python_projects.jsonl"
    if not p_pyproj.exists():
        test_tars = [
            "httpx-0.27.2.tar.gz",
            "pydantic-2.9.2.tar.gz",
            "networkx-3.4.2.tar.gz",
            "beautifulsoup4-4.12.3.tar.gz",
            "pluggy-1.5.0.tar.gz",
            "more-itertools-10.5.0.tar.gz",
        ]
        py_docs: list[str] = []
        for tname in test_tars:
            tpath = PY_TAR_DIR / tname
            if not tpath.exists():
                continue
            count_proj = 0
            with tarfile.open(tpath) as ar:
                for m in sorted(ar.getmembers(), key=lambda x: x.name):
                    if not m.isfile() or not m.name.endswith(".py") or "test" in m.name.lower():
                        continue
                    raw = ar.extractfile(m).read().decode("utf-8-sig", errors="ignore")
                    clean = raw.replace("\r\n", "\n").strip()
                    if 300 <= len(clean) <= 12000:
                        py_docs.append(clean)
                        count_proj += 1
                        if count_proj >= 35:
                            break
        with p_pyproj.open("w", encoding="utf-8") as f:
            for d in py_docs:
                f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
    eval_stats["python_projects"] = sum(1 for _ in p_pyproj.open(encoding="utf-8"))

    # 5. JSON estruturado + números + SQL/Bash (verificação de granularidade e dígitos)
    p_json = EVAL_DIR / "json_numbers.jsonl"
    if not p_json.exists():
        samples: list[str] = []
        cidades = ["Curitiba", "São Paulo", "Recife", "Manaus", "Belo Horizonte", "Fortaleza"]
        itens = ["livros", "sensores", "servidores", "artigos", "módulos", "pacotes"]
        for idx in range(250):
            obj = {
                "id": 1000 + idx * 7,
                "projeto": f"khaos_v2_{idx % 12}",
                "cidade": cidades[idx % len(cidades)],
                "ano": 2020 + (idx % 8),
                "quantidade": (idx + 1) * 3,
                "valor_brl": round(12.5 + idx * 1.37, 2),
                "item": itens[idx % len(itens)],
                "ativo": (idx % 2 == 0),
                "tags": ["pt-br", "python", f"v{idx % 4}.{idx % 10}"],
            }
            samples.append(json.dumps(obj, ensure_ascii=False, indent=2))
            samples.append(
                f"SELECT id, nome, valor FROM pedidos WHERE ano = {2020 + (idx % 8)} "
                f"AND total >= {100 + idx * 15} ORDER BY id DESC LIMIT {10 + (idx % 20)};"
            )
        with p_json.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    eval_stats["json_numbers"] = sum(1 for _ in p_json.open(encoding="utf-8"))

    p_en = EVAL_DIR / "en_tech.jsonl"
    if p_en.exists():
        eval_stats["en_tech"] = sum(1 for _ in p_en.open(encoding="utf-8"))

    return eval_stats


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    tr = _prepare_train()
    ev = _prepare_eval()
    manifest = {"train": tr, "eval": ev}
    (CACHE / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
