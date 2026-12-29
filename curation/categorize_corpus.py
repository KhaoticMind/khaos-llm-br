"""Cataloga os periódicos oficiais da SciELO Brasil e categoriza o corpus curado (SciELO + BDTD).

Passos executados (100% CPU, sem tocar na GPU):
1. Baixa (ou reutiliza cache local) o catálogo oficial dos ~428 periódicos da coleção Brasil
   (`collection=scl`) via API SciELO ArticleMeta (`/api/v1/journal/identifiers/` e
   `/api/v1/journal/`), extraindo ISSN, título, status editorial, Grande Área (`v441`) e subárea.
2. Enriquece os arquivos Parquet já coletados em `data/curated/scielo/` e `data/curated/bdtd/`
   com as colunas padronizadas `subject_area` e `subject_subarea`.
3. Imprime o raio-X completo (documentos, caracteres e tokens BPE estimados por Grande Área)
   e salva um relatório resumido em `data/curated/category_report.json`.

Uso:
    .venv/bin/python -u curation/categorize_corpus.py
    .venv/bin/python -u curation/categorize_corpus.py --refresh-catalog
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from curation.categories import (  # noqa: E402
    ALL_AREAS,
    CANONICAL_AREAS,
    LEGACY_SCIELO_ISSNS,
    classify_bdtd_subjects,
    extract_scielo_issn,
    map_scielo_area,
)

JOURNAL_IDS_URL = "https://articlemeta.scielo.org/api/v1/journal/identifiers/"
JOURNAL_DETAIL_URL = "https://articlemeta.scielo.org/api/v1/journal/"
USER_AGENT = "llama-khaos-curation/0.1 (+https://github.com/KhaoticMind/llama-khaos-0.1-br)"
DEFAULT_CATALOG_PATH = Path("data/curated/scielo/journals_catalog.json")
TOKENS_PER_CHAR_DIVISOR = 4.24


def _extract_isis_values(record: dict, field: str) -> list[str]:
    vals: list[str] = []
    for item in record.get(field) or []:
        if isinstance(item, dict) and item.get("_"):
            val = str(item["_"]).strip()
            if val and val not in vals:
                vals.append(val)
    return vals


def _fetch_one_journal(issn: str, retries: int = 3) -> dict | None:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            r = session.get(
                JOURNAL_DETAIL_URL,
                params={"collection": "scl", "issn": issn},
                timeout=25,
            )
            if r.status_code == 429:
                time.sleep(3 * attempt)
                continue
            r.raise_for_status()
            data = r.json()
            rec = (
                data[0]
                if isinstance(data, list) and data
                else (data if isinstance(data, dict) else {})
            )
            if not rec:
                return None

            raw_areas = _extract_isis_values(rec, "v441")
            mapped_areas: list[str] = []
            for a in raw_areas:
                mapped = map_scielo_area(a)
                if mapped != "Sem classificação" and mapped not in mapped_areas:
                    mapped_areas.append(mapped)

            # Se um periódico pertence a várias áreas oficiais, mantemos a primeira como primária
            # e preservamos a lista completa em `subject_areas` para auditoria e amostragem.
            primary_area = mapped_areas[0] if mapped_areas else "Sem classificação"
            subareas = _extract_isis_values(rec, "v440")
            titles = _extract_isis_values(rec, "v100")
            statuses = _extract_isis_values(rec, "v50")
            languages = [x.lower() for x in _extract_isis_values(rec, "v350")]
            licenses = [x.upper() for x in _extract_isis_values(rec, "v541")]
            all_issns = [str(x).strip().upper() for x in (rec.get("issns") or []) if str(x).strip()]
            code = str(rec.get("code") or issn).strip().upper()
            if code and code not in all_issns:
                all_issns.insert(0, code)

            return {
                "code": code,
                "issns": all_issns,
                "title": titles[0] if titles else "",
                "status": statuses[0] if statuses else "",
                "languages": languages,
                "license": licenses[0] if licenses else "",
                "subject_area": primary_area,
                "subject_areas": mapped_areas,
                "raw_v441": raw_areas,
                "subareas": subareas,
            }
        except requests.RequestException:
            if attempt == retries:
                return None
            time.sleep(1.5 * attempt)
    return None


def build_or_load_scielo_catalog(
    catalog_path: Path,
    refresh: bool = False,
    workers: int = 8,
) -> dict:
    """Baixa (ou carrega do cache) o catálogo oficial dos periódicos da SciELO Brasil."""
    if catalog_path.exists() and not refresh:
        return json.loads(catalog_path.read_text(encoding="utf-8"))

    print("Consultando lista oficial de periódicos da SciELO Brasil (collection=scl)...")
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    issns: list[str] = []
    offset = 0
    limit = 100
    while True:
        r = session.get(
            JOURNAL_IDS_URL,
            params={"collection": "scl", "limit": limit, "offset": offset},
            timeout=30,
        )
        r.raise_for_status()
        payload = r.json()
        objs = payload.get("objects") or []
        for obj in objs:
            code = str(obj.get("code") or "").strip().upper()
            if code:
                issns.append(code)
        total = int((payload.get("meta") or {}).get("total", 0))
        offset += limit
        if not objs or offset >= total:
            break

    print(
        f"  Encontrados {len(issns)} periódicos. "
        f"Baixando metadados (v441/v440) com {workers} threads..."
    )
    journals: list[dict] = []
    failed: list[str] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_issn = {ex.submit(_fetch_one_journal, issn): issn for issn in issns}
        for idx, fut in enumerate(as_completed(fut_to_issn), 1):
            issn = fut_to_issn[fut]
            res = fut.result()
            if res is None:
                failed.append(issn)
            else:
                journals.append(res)
            if idx % 100 == 0 or idx == len(issns):
                elapsed = time.perf_counter() - t0
                print(f"  [{idx:3d}/{len(issns)}] periódicos catalogados ({elapsed:.1f}s)")

    journals.sort(key=lambda j: j["code"])
    by_issn: dict[str, dict] = {}
    for j in journals:
        for code in j["issns"]:
            by_issn[code] = j

    area_counts = Counter(j["subject_area"] for j in journals)
    catalog = {
        "source": "SciELO Brasil ArticleMeta (/api/v1/journal/)",
        "collection": "scl",
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "total_journals": len(journals),
        "failed_issns": failed,
        "journals_by_area": dict(area_counts.most_common()),
        "journals": journals,
    }
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Catálogo salvo em {catalog_path} ({len(journals)} periódicos, {len(failed)} falhas).")
    return catalog


def _index_catalog_by_issn(catalog: dict) -> dict[str, dict]:
    by_issn: dict[str, dict] = {}
    for j in catalog.get("journals") or []:
        for code in j.get("issns") or [j.get("code")]:
            if code:
                by_issn[str(code).upper()] = j
    return by_issn


def _upsert_columns(table: pa.Table, areas: list[str], subareas: list[str]) -> pa.Table:
    """Adiciona ou substitui `subject_area` e `subject_subarea` logo antes de `text`."""
    cols = [c for c in table.column_names if c not in ("subject_area", "subject_subarea")]
    if "text" in cols:
        text_idx = cols.index("text")
        new_order = cols[:text_idx] + ["subject_area", "subject_subarea"] + cols[text_idx:]
    else:
        new_order = cols + ["subject_area", "subject_subarea"]

    arrays: dict[str, pa.Array | pa.ChunkedArray] = {c: table[c] for c in cols}
    arrays["subject_area"] = pa.array(areas, type=pa.string())
    arrays["subject_subarea"] = pa.array(subareas, type=pa.string())
    return pa.table({c: arrays[c] for c in new_order})


def _summarize_table(table: pa.Table) -> dict[str, dict]:
    stats: dict[str, dict] = defaultdict(lambda: {"docs": 0, "chars": 0, "est_tokens": 0})
    areas = table["subject_area"].to_pylist()
    chars = table["clean_chars"].to_pylist()
    for a, c in zip(areas, chars, strict=True):
        stats[a]["docs"] += 1
        stats[a]["chars"] += int(c)
    for st in stats.values():
        st["est_tokens"] = int(st["chars"] / TOKENS_PER_CHAR_DIVISOR)
    return dict(stats)


def _merge_stats(*stat_dicts: dict[str, dict]) -> dict[str, dict]:
    merged: dict[str, dict] = defaultdict(lambda: {"docs": 0, "chars": 0, "est_tokens": 0})
    for d in stat_dicts:
        for area, st in d.items():
            merged[area]["docs"] += st["docs"]
            merged[area]["chars"] += st["chars"]
    for st in merged.values():
        st["est_tokens"] = int(st["chars"] / TOKENS_PER_CHAR_DIVISOR)
    return dict(merged)


def _print_breakdown(title: str, stats: dict[str, dict]) -> None:
    total_docs = sum(v["docs"] for v in stats.values())
    total_toks = sum(v["est_tokens"] for v in stats.values())
    print(f"\n=== {title} ({total_docs:,} docs | ~{total_toks:,} tokens BPE) ===")
    print(
        f"  {'Grande Área':30s} | {'Docs':>6s} | {'% Docs':>6s} | "
        f"{'Tokens Est.':>12s} | {'% Tok':>6s}"
    )
    print(f"  {'-' * 30}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 12}-+-{'-' * 6}")
    ordered = [a for a in ALL_AREAS if a in stats] + [a for a in stats if a not in ALL_AREAS]
    for area in ordered:
        st = stats[area]
        p_docs = 100.0 * st["docs"] / total_docs if total_docs else 0.0
        p_toks = 100.0 * st["est_tokens"] / total_toks if total_toks else 0.0
        print(
            f"  {area:30s} | {st['docs']:6,d} | {p_docs:5.1f}% | "
            f"{st['est_tokens']:12,d} | {p_toks:5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Categoriza corpus curado (SciELO + BDTD) por Grande Área CNPq."
    )
    parser.add_argument("--scielo-dir", type=Path, default=Path("data/curated/scielo"))
    parser.add_argument("--bdtd-dir", type=Path, default=Path("data/curated/bdtd"))
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument("--refresh-catalog", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Não sobrescreve os Parquets.")
    args = parser.parse_args()

    catalog = build_or_load_scielo_catalog(args.catalog, refresh=args.refresh_catalog)
    by_issn = _index_catalog_by_issn(catalog)

    print("\n=== Periódicos disponíveis na SciELO Brasil (catálogo oficial) ===")
    for area in ALL_AREAS:
        js = [j for j in catalog["journals"] if j["subject_area"] == area]
        if js:
            n_pt_open = sum(
                1
                for j in js
                if ("pt" in (j.get("languages") or ["pt"]))
                and ("NC" not in (j.get("license") or "").upper())
                and ("ND" not in (j.get("license") or "").upper())
            )
            print(f"  {area:30s}: {len(js):3d} periódicos ({n_pt_open:3d} pt + licença aberta)")

    scielo_stats_list: list[dict[str, dict]] = []
    missing_issns: Counter[str] = Counter()
    for pq_path in sorted(args.scielo_dir.glob("scielo_*.parquet")):
        table = pq.read_table(pq_path)
        areas: list[str] = []
        subareas: list[str] = []
        for rid in table["record_id"].to_pylist():
            issn = extract_scielo_issn(rid)
            meta = by_issn.get(issn)
            if meta is None and issn in LEGACY_SCIELO_ISSNS:
                leg_area, leg_sub = LEGACY_SCIELO_ISSNS[issn]
                areas.append(leg_area)
                subareas.append(leg_sub)
            elif meta is None:
                missing_issns[issn] += 1
                areas.append("Sem classificação")
                subareas.append("")
            else:
                areas.append(meta["subject_area"])
                subareas.append("; ".join(meta.get("subareas") or []))
        updated = _upsert_columns(table, areas, subareas)
        if not args.dry_run:
            pq.write_table(updated, pq_path, compression="zstd")
        scielo_stats_list.append(_summarize_table(updated))

    bdtd_stats_list: list[dict[str, dict]] = []
    for pq_path in sorted(args.bdtd_dir.glob("bdtd_*.parquet")):
        table = pq.read_table(pq_path)
        areas = []
        subareas = []
        for subj, title in zip(
            table["subjects"].to_pylist(), table["title"].to_pylist(), strict=True
        ):
            a, s = classify_bdtd_subjects(subj or "", title or "")
            areas.append(a)
            subareas.append(s)
        updated = _upsert_columns(table, areas, subareas)
        if not args.dry_run:
            pq.write_table(updated, pq_path, compression="zstd")
        bdtd_stats_list.append(_summarize_table(updated))

    scielo_stats = _merge_stats(*scielo_stats_list)
    bdtd_stats = _merge_stats(*bdtd_stats_list)
    combined_stats = _merge_stats(scielo_stats, bdtd_stats)

    _print_breakdown("SciELO Brasil (artigos JATS XML)", scielo_stats)
    _print_breakdown("BDTD / Ibict (teses e dissertações)", bdtd_stats)
    _print_breakdown("CORPUS CIENTÍFICO COMBINADO (SciELO + BDTD)", combined_stats)

    if missing_issns:
        print(f"\n[aviso] ISSNs da SciELO ausentes no catálogo: {dict(missing_issns)}")

    report = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "canonical_areas": list(CANONICAL_AREAS),
        "scielo_catalog_journals_by_area": catalog.get("journals_by_area", {}),
        "scielo": scielo_stats,
        "bdtd": bdtd_stats,
        "combined": combined_stats,
        "missing_scielo_issns": dict(missing_issns),
    }
    report_path = Path("data/curated/category_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRelatório salvo em {report_path}")


if __name__ == "__main__":
    main()
