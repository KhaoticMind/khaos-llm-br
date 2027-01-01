"""Fontes e cartuchos locais da Linha 11c. Nenhum código baixado é executado."""

from __future__ import annotations

import argparse
import ast
import bz2
import hashlib
import io
import json
import re
import sys
import tarfile
import tokenize
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_TOKENIZER_PATH, LAB_TRAIN_BIN  # noqa: E402
from count_memory.clean_audit import CACHE_DIR, find_strictly_clean_windows  # noqa: E402
from count_memory.table import CountTable, build_identity_map  # noqa: E402

WORK = CACHE_DIR / "line11c"
MANIFEST = Path(__file__).with_name("line11c_sources.json")
ENEM = Path("data/raw/eval/enem_challenge.parquet")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def source(item: dict) -> Path:
    path = WORK / item["filename"]
    if not path.exists():
        request = urllib.request.Request(item["url"], headers={"User-Agent": "KhaosMiniLab/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"Versão divergente em {item['url']}")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"SHA-256 divergente em {path}")
    return path


def build(name: str, tokens: np.ndarray, tok: Tokenizer) -> None:
    table = CountTable.build(
        tokens,
        raw_to_canon=build_identity_map(tok.get_vocab_size()),
        max_order=4,
        top_m=16,
        min_count=3,
        max_keys=1_500_000,
        cms_log2=24,
        num_shards=4,
    )
    table.save(WORK / f"{name}.npz")
    print(name, len(tokens), table.num_keys, flush=True)


def matched(tok: Tokenizer) -> None:
    train = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    size = len(np.load(CACHE_DIR / "scielo_clean_cart_toks.npy", mmap_mode="r"))
    # Três separadores de 8 EOS, como na tabela full600m.
    count, rem = divmod(size - 24, 4)
    parts = []
    for q in range(4):
        if q:
            parts.append(np.full(8, 1, dtype=np.uint16))
        start = q * (len(train) // 4)
        parts.append(train[start : start + count + int(q < rem)])
    tokens = np.concatenate(parts)
    assert len(tokens) == size
    build("gv_matched", tokens, tok)


def python_mask(text: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Marca tokens que sobrepõem comentários ou docstrings, em coordenadas de caracteres."""
    lines = text.splitlines(keepends=True)
    starts = np.cumsum([0, *map(len, lines)])
    mask = np.zeros(len(text), dtype=bool)
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            start, end = token.start, token.end
            mask[starts[start[0] - 1] + start[1] : starts[end[0] - 1] + end[1]] = True
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if ast.get_docstring(node) is None:
            continue
        doc = node.body[0]
        # A AST informa colunas em bytes UTF-8, enquanto o BPE usa caracteres.
        start = len(lines[doc.lineno - 1].encode()[: doc.col_offset].decode())
        end = len(lines[doc.end_lineno - 1].encode()[: doc.end_col_offset].decode())
        mask[starts[doc.lineno - 1] + start : starts[doc.end_lineno - 1] + end] = True
    return np.array([mask[a:b].any() for a, b in offsets])


def python_data(tok: Tokenizer) -> None:
    projects = json.loads(MANIFEST.read_text())["python"]
    stats = {}
    seen = set()
    cart = []
    candidates = []
    for item in projects:
        name = item["name"]
        split = item["split"]
        stats[name] = {"split": split, "files": 0, "tokens": 0, "duplicates": 0}
        with tarfile.open(source(item)) as archive:
            for entry in sorted(archive.getmembers(), key=lambda m: m.name):
                parts = entry.name.split("/")[1:]
                if not entry.isfile() or not entry.name.endswith(".py"):
                    continue
                if not "/".join(parts).startswith(item["root"] + "/"):
                    continue
                if set(parts) & {"tests", "test", "testing", "vendor", "_vendor", "vendored"}:
                    continue
                if parts[-1].startswith("test_"):
                    continue
                text = archive.extractfile(entry).read().decode("utf-8-sig").replace("\r\n", "\n")
                digest = hashlib.sha256(text.strip().encode()).digest()
                if digest in seen:
                    stats[name]["duplicates"] += 1
                    continue
                seen.add(digest)
                encoded = tok.encode(text, add_special_tokens=False)
                ids = np.asarray(encoded.ids, dtype=np.uint16)
                stats[name]["files"] += 1
                stats[name]["tokens"] += len(ids)
                if split == "cart":
                    cart.extend((ids, np.array([1], dtype=np.uint16)))
                elif split == "test" and len(ids) >= 1025:
                    mask = python_mask(text, encoded.offsets)
                    for start in range(0, len(ids) - 1024, 1025):
                        candidates.append(
                            (
                                name,
                                entry.name,
                                ids[start : start + 1025],
                                mask[start + 1 : start + 1025],
                            )
                        )
    tokens = np.concatenate(cart)
    np.save(WORK / "python_tokens.npy", tokens)
    build("python", tokens, tok)
    rng = np.random.default_rng(20261231)
    # Amostra balanceada por projeto antes da auditoria.
    sample = []
    for name in sorted({row[0] for row in candidates}):
        rows = [row for row in candidates if row[0] == name]
        sample.extend(rows[i] for i in rng.permutation(len(rows))[:50])
    seqs = np.stack([r[2] for r in sample])
    ids = np.arange(len(sample))
    for label, corpus in [
        ("cart", tokens),
        ("train", np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")),
    ]:
        clean = find_strictly_clean_windows(seqs[ids, :-1], seqs[ids, 1:], corpus)
        ids = ids[clean]
        print("Python", label, len(ids), flush=True)
    np.savez(
        WORK / "python_test.npz",
        rows=seqs[ids],
        mask=np.stack([sample[i][3] for i in ids]),
        projects=[sample[i][0] for i in ids],
        files=[sample[i][1] for i in ids],
    )
    write_json(
        WORK / "python_meta.json",
        {
            "projects": stats,
            "cart_tokens": len(tokens),
            "candidates": len(sample),
            "clean": len(ids),
        },
    )


BOOKS = {
    "português",
    "português i",
    "matemática elementar",
    "matemática financeira",
    "matemática geral",
    "introdução à física",
    "física",
    "mecânica newtoniana",
    "história do brasil",
    "história da europa",
    "história da humanidade",
    "geografia do brasil",
    "curso de geografia",
    "introdução à biologia",
    "biologia",
    "biologia celular",
    "ecologia",
    "introdução à química",
    "química orgânica",
    "química inorgânica",
    "bioquímica",
    "probabilidade e estatística",
    "astronomia",
    "filosofia",
    "introdução à filosofia",
    "introdução aos conceitos de filosofia",
    "introdução à sociologia",
    "lógica",
}


def enem_rows() -> list[dict]:
    rows = pq.read_table(ENEM).to_pylist()
    return [row for row in rows if row["answerKey"] in ("A", "B", "C", "D", "E")]


def grams(ids: list[int], n: int):
    for pos in range(len(ids) - n + 1):
        yield tuple(ids[pos : pos + n])


def educational(tok: Tokenizer) -> None:
    wiki = json.loads(MANIFEST.read_text())["wikibooks"]
    questions = enem_rows()
    assert len(questions) == 1431
    forbidden = set()
    for row in questions:
        for text in [row["question"], *row["choices"]["text"], row["explanation"]]:
            if text:
                forbidden.update(grams(tok.encode(text, add_special_tokens=False).ids, 16))
    pages, tokens = [], []
    excluded = 0
    seen = set()
    with bz2.open(source(wiki)) as data:
        for _, page in ET.iterparse(data, events=["end"]):
            if not page.tag.endswith("}page"):
                continue
            title = page.findtext("{*}title")
            book = title.split("/")[0].casefold()
            if page.findtext("{*}ns") != "0" or book not in BOOKS:
                page.clear()
                continue
            text = page.findtext("{*}revision/{*}text") or ""
            revision = page.findtext("{*}revision/{*}id")
            page.clear()
            if re.search(r"enem|vestibular|gabarito|#redirect|#redirecionamento", text, re.I):
                excluded += 1
                continue
            text = re.sub(r"<!--.*?-->|<ref\b[^>]*>.*?</ref>|\{\{[^{}]*\}\}", " ", text, flags=re.S)
            text = re.sub(
                r"\[\[(?:arquivo|imagem|file|categoria):[^\]]*\]\]", " ", text, flags=re.I
            )
            text = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", text)
            text = re.sub(r"<[^>]+>|'{2,}|={2,}", " ", text)
            text = " ".join(text.split())
            if len(text) < 400 or text in seen:
                continue
            seen.add(text)
            ids = tok.encode(text, add_special_tokens=False).ids
            if any(gram in forbidden for gram in grams(ids, 16)):
                excluded += 1
                continue
            pages.append({"title": title, "revision": revision, "tokens": len(ids)})
            tokens.extend(ids)
            tokens.append(1)
    if not pages:
        raise ValueError("Nenhuma página didática elegível")
    write_json(
        WORK / "educational_meta.json",
        {
            "source": wiki,
            "pages": pages,
            "excluded": excluded,
            "tokens": len(tokens),
            "questions": len(questions),
        },
    )
    build("educational", np.asarray(tokens, dtype=np.uint16), tok)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["matched", "python", "enem"])
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    assert tok.token_to_id("<|end_of_text|>") == 1
    if args.stage == "matched":
        matched(tok)
    elif args.stage == "python":
        python_data(tok)
    else:
        educational(tok)


if __name__ == "__main__":
    main()
