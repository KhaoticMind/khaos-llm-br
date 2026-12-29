"""Coletor reprodutível da SciELO Brasil (`collection=scl`) em JATS XML separado por licença.

Suporta dois modos de coleta:
1. **Cronológico padrão (`--limit N`):** pagina a API oficial ArticleMeta a partir de `--from-date`.
2. **Estratificado balanceado por tokens (`--target-tokens-per-area T`):** usa o catálogo oficial
   dos `428` periódicos da SciELO Brasil (`journals_catalog.json`, gerado por
   `curation/categorize_corpus.py`) e aplica *water-filling* (preenche sempre a Grande Área CNPq
   mais deficitária em tokens, alternando entre periódicos dessa área via filtro oficial `issn=`),
   com:
   - contagem inicial combinada (SciELO + BDTD) por Grande Área;
   - salto rápido de periódicos sem artigos em português (`>= 25` `sem_versao_pt` seguidos);
   - recuo automático opcional para `--fallback-from-date` (ex.: `2010-01-01`) quando um periódico
     esgota seu estoque pós-2018;
   - retomada exata por periódico via `stratified_cursors.json` + `state.jsonl`.

Saídas em `data/curated/scielo/` (separadas por licença):
- `scielo_public_domain_cc0.parquet`
- `scielo_cc_by.parquet`
- `scielo_cc_by_sa.parquet`
- `state.jsonl`, `stratified_cursors.json` e `manifest.json`

Uso:
    # Lote piloto rápido (10 artigos cronológicos)
    .venv/bin/python -u curation/collect_scielo.py --limit 10

    # Coleta estratificada balanceando todas as 8 Grandes Áreas CNPq em 15M tokens cada (Opção B)
    .venv/bin/python -u curation/collect_scielo.py \\
        --target-tokens-per-area 15000000 --limit 15000 --delay 0.25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from curation.categories import (  # noqa: E402
    CANONICAL_AREAS,
    LEGACY_SCIELO_ISSNS,
    extract_scielo_issn,
)
from curation.jats_clean import parse_scielo_jats  # noqa: E402
from curation.licenses import ALLOWED_BUCKETS, LicenseBucket  # noqa: E402

ARTICLEMETA_IDS_URL = "https://articlemeta.scielo.org/api/v1/article/identifiers/"
ARTICLEMETA_ART_URL = "https://articlemeta.scielo.org/api/v1/article/"
USER_AGENT = "llama-khaos-curation/0.1 (+https://github.com/KhaoticMind/llama-khaos-0.1-br)"
DEFAULT_OUT_DIR = Path("data/curated/scielo")
DEFAULT_BDTD_DIR = Path("data/curated/bdtd")
DEFAULT_CATALOG_PATH = DEFAULT_OUT_DIR / "journals_catalog.json"
TOKENS_PER_CHAR_DIVISOR = 4.24

PARQUET_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source", pa.string()),
        ("license_bucket", pa.string()),
        ("license_url", pa.string()),
        ("title", pa.string()),
        ("authors", pa.string()),
        ("journal", pa.string()),
        ("year", pa.string()),
        ("doi", pa.string()),
        ("source_url", pa.string()),
        ("xml_url", pa.string()),
        ("text_sha256", pa.string()),
        ("clean_chars", pa.int32()),
        ("pt_stopword_ratio", pa.float32()),
        ("alpha_ratio", pa.float32()),
        ("num_tables", pa.int32()),
        ("pii_redactions", pa.int32()),
        ("subject_area", pa.string()),
        ("subject_subarea", pa.string()),
        ("text", pa.string()),
    ]
)


def _load_state(
    out_dir: Path,
) -> tuple[set[str], set[str], dict[LicenseBucket, list[dict]]]:
    seen_codes: set[str] = set()
    seen_hashes: set[str] = set()
    rows_by_bucket: dict[LicenseBucket, list[dict]] = {b: [] for b in ALLOWED_BUCKETS}

    state_file = out_dir / "state.jsonl"
    if state_file.exists():
        for line in state_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            seen_codes.add(item["code"])

    for bucket in ALLOWED_BUCKETS:
        pq_path = out_dir / f"scielo_{bucket}.parquet"
        if pq_path.exists():
            rows = pq.read_table(pq_path).to_pylist()
            rows_by_bucket[bucket] = rows
            for r in rows:
                r.setdefault("subject_area", "")
                r.setdefault("subject_subarea", "")
                seen_codes.add(r["record_id"])
                seen_hashes.add(r["text_sha256"])

    return seen_codes, seen_hashes, rows_by_bucket


def _write_parquets(rows_by_bucket: dict[LicenseBucket, list[dict]], out_dir: Path) -> dict:
    stats: dict[str, dict] = {}
    for bucket in ALLOWED_BUCKETS:
        rows = rows_by_bucket[bucket]
        pq_path = out_dir / f"scielo_{bucket}.parquet"
        if rows:
            pq.write_table(
                pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA), pq_path, compression="zstd"
            )
            total_chars = sum(r["clean_chars"] for r in rows)
            stats[bucket] = {
                "file": pq_path.name,
                "docs": len(rows),
                "total_chars": total_chars,
                "est_tokens_bpe": int(total_chars / TOKENS_PER_CHAR_DIVISOR),
                "total_tables": sum(r["num_tables"] for r in rows),
                "size_mib": round(pq_path.stat().st_size / (1024**2), 2),
            }
        else:
            stats[bucket] = {"file": pq_path.name, "docs": 0, "total_chars": 0}
    return stats


def _get_json_retry(session: requests.Session, url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", str(10 * attempt)))
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(2.0 * attempt)
    return {}


def _journal_is_eligible(j: dict) -> bool:
    """Pré-filtro rápido no catálogo: exige idioma `pt` e exclui periódicos NC/ND."""
    langs = [x.lower() for x in (j.get("languages") or [])]
    if langs and "pt" not in langs:
        return False
    lic = (j.get("license") or "").upper()
    if "NC" in lic or "ND" in lic:
        return False
    return True


def _load_journal_catalog(catalog_path: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    if not catalog_path.exists():
        raise FileNotFoundError(
            f"Catálogo de periódicos não encontrado em {catalog_path}. "
            "Execute primeiro: .venv/bin/python -u curation/categorize_corpus.py"
        )
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    by_issn: dict[str, dict] = {}
    by_area: dict[str, list[dict]] = defaultdict(list)
    for j in catalog.get("journals") or []:
        area = j.get("subject_area") or "Sem classificação"
        for code in j.get("issns") or [j.get("code")]:
            if code:
                by_issn[str(code).upper()] = j
        if area in CANONICAL_AREAS and _journal_is_eligible(j):
            by_area[area].append(j)
    return by_issn, dict(by_area)


def _resolve_area(record_id: str, by_issn: dict[str, dict]) -> tuple[str, str]:
    issn = extract_scielo_issn(record_id)
    meta = by_issn.get(issn)
    if meta is not None:
        return meta["subject_area"], "; ".join(meta.get("subareas") or [])
    if issn in LEGACY_SCIELO_ISSNS:
        return LEGACY_SCIELO_ISSNS[issn]
    return "", ""


def _compute_baseline_area_chars(
    rows_by_bucket: dict[LicenseBucket, list[dict]],
    bdtd_dir: Path | None,
) -> tuple[Counter[str], Counter[str]]:
    """Soma caracteres atuais por Grande Área (SciELO + BDTD) e docs por ISSN (SciELO)."""
    area_chars: Counter[str] = Counter()
    issn_docs: Counter[str] = Counter()

    for rows in rows_by_bucket.values():
        for r in rows:
            area = r.get("subject_area") or ""
            if area in CANONICAL_AREAS:
                area_chars[area] += int(r.get("clean_chars") or 0)
            issn = extract_scielo_issn(r.get("record_id") or "")
            if issn:
                issn_docs[issn] += 1

    if bdtd_dir and bdtd_dir.exists():
        for pq_path in sorted(bdtd_dir.glob("bdtd_*.parquet")):
            table = pq.read_table(pq_path, columns=["subject_area", "clean_chars"])
            for area, chars in zip(
                table["subject_area"].to_pylist(), table["clean_chars"].to_pylist(), strict=True
            ):
                if area in CANONICAL_AREAS:
                    area_chars[area] += int(chars or 0)

    return area_chars, issn_docs


def _process_candidate_code(
    session: requests.Session,
    code: str,
    args: argparse.Namespace,
    by_issn: dict[str, dict],
    seen_hashes: set[str],
    reject_counts: Counter[str],
    log_state_fn,
) -> tuple[dict | None, str]:
    """Baixa metadados + JATS XML de um PID SciELO, valida licença/qualidade e devolve a linha."""
    try:
        meta = _get_json_retry(session, ARTICLEMETA_ART_URL, {"collection": "scl", "code": code})
    except requests.RequestException as exc:
        reason = f"meta_err:{type(exc).__name__}"
        reject_counts[reason] += 1
        log_state_fn(code, f"rejeitado:{reason}")
        return None, reason

    pt_html = ((meta.get("fulltexts") or {}).get("html") or {}).get("pt")
    if not pt_html:
        reject_counts["sem_versao_pt"] += 1
        log_state_fn(code, "rejeitado:sem_versao_pt")
        return None, "sem_versao_pt"

    if args.delay > 0:
        time.sleep(args.delay)

    # Resolve redirect scielo.php -> /j/<rev>/a/<pid_v3>/ e pede ?format=xml&lang=pt
    try:
        r_head = session.head(pt_html, allow_redirects=True, timeout=20)
        final_url = r_head.url
        if "/j/" not in final_url:
            r_get = session.get(pt_html, allow_redirects=True, timeout=25)
            final_url = r_get.url
        xml_url = final_url.split("?")[0] + "?format=xml&lang=pt"
        r_xml = session.get(xml_url, timeout=30)
        if r_xml.status_code != 200 or "<article" not in r_xml.text[:1_000]:
            reason = f"xml_http_{r_xml.status_code}"
            reject_counts[reason] += 1
            log_state_fn(code, f"rejeitado:{reason}")
            return None, reason
    except requests.RequestException as exc:
        reason = f"xml_err:{type(exc).__name__}"
        reject_counts[reason] += 1
        log_state_fn(code, f"rejeitado:{reason}")
        return None, reason

    parsed = parse_scielo_jats(r_xml.text, min_clean_chars=args.min_chars)
    if parsed.reject_reason is not None or parsed.license_decision.bucket is None:
        reason = parsed.reject_reason or "licenca_rejeitada"
        reject_counts[reason] += 1
        log_state_fn(code, f"rejeitado:{reason}")
        return None, reason

    bucket = parsed.license_decision.bucket
    if bucket not in args.buckets:
        reason = f"bucket_filtrado:{bucket}"
        reject_counts[reason] += 1
        log_state_fn(code, f"rejeitado:{reason}", bucket)
        return None, reason

    text_hash = hashlib.sha256(parsed.text.encode("utf-8")).hexdigest()
    if text_hash in seen_hashes:
        reject_counts["duplicado_sha256"] += 1
        log_state_fn(code, "rejeitado:duplicado_sha256", bucket)
        return None, "duplicado_sha256"
    seen_hashes.add(text_hash)

    subject_area, subject_subarea = _resolve_area(code, by_issn)
    row = {
        "record_id": code,
        "source": "scielo_br_jats",
        "license_bucket": bucket,
        "license_url": parsed.license_decision.matched_value or "",
        "title": parsed.title,
        "authors": parsed.authors,
        "journal": parsed.journal,
        "year": parsed.year or str(meta.get("publication_year") or ""),
        "doi": str(meta.get("doi") or ""),
        "source_url": final_url,
        "xml_url": xml_url,
        "text_sha256": text_hash,
        "clean_chars": parsed.clean_chars,
        "pt_stopword_ratio": parsed.pt_stopword_ratio,
        "alpha_ratio": parsed.alpha_ratio,
        "num_tables": parsed.num_tables,
        "pii_redactions": parsed.pii_redactions,
        "subject_area": subject_area,
        "subject_subarea": subject_subarea,
        "text": parsed.text,
    }
    log_state_fn(code, "aceito", bucket)
    return row, "aceito"


def _print_area_progress(area_chars: Counter[str], target_tokens: int) -> None:
    print(f"\n  --- Progresso por Grande Área (meta: {target_tokens / 1e6:.1f}M tokens/área) ---")
    for area in CANONICAL_AREAS:
        toks = int(area_chars[area] / TOKENS_PER_CHAR_DIVISOR)
        pct = min(100.0, 100.0 * toks / target_tokens) if target_tokens > 0 else 0.0
        mark = "OK" if toks >= target_tokens else ".."
        print(
            f"    [{mark}] {area:28s}: {toks / 1e6:6.2f}M / "
            f"{target_tokens / 1e6:.1f}M ({pct:5.1f}%)"
        )


def _run_stratified(
    session: requests.Session,
    args: argparse.Namespace,
    by_issn: dict[str, dict],
    journals_by_area: dict[str, list[dict]],
    seen_codes: set[str],
    seen_hashes: set[str],
    rows_by_bucket: dict[LicenseBucket, list[dict]],
    reject_counts: Counter[str],
    log_state_fn,
) -> int:
    """Coleta estratificada *water-filling* por Grande Área + rodízio de periódicos."""
    target_tokens = args.target_tokens_per_area
    target_chars = int(target_tokens * TOKENS_PER_CHAR_DIVISOR)
    area_chars, issn_docs = _compute_baseline_area_chars(rows_by_bucket, args.bdtd_dir)

    cursor_file = args.out_dir / "stratified_cursors.json"
    cursors: dict[str, dict] = {}
    if cursor_file.exists():
        cursors = json.loads(cursor_file.read_text(encoding="utf-8"))

    def _get_cursor(issn: str) -> dict:
        if issn not in cursors:
            cursors[issn] = {
                "phase": "primary",
                "offset": 0,
                "exhausted": False,
                "consec_non_pt": 0,
                "consec_no_lic": 0,
                "accepted": 0,
            }
        return cursors[issn]

    def _save_cursors() -> None:
        cursor_file.write_text(json.dumps(cursors, indent=2, ensure_ascii=False), encoding="utf-8")

    # Cache em memória das páginas de IDs por ISSN para evitar bater na API a cada artigo
    id_buffers: dict[str, list[str]] = defaultdict(list)

    def _refill_buffer(issn: str) -> bool:
        cur = _get_cursor(issn)
        if cur["exhausted"]:
            return False

        params: dict[str, str | int] = {
            "collection": "scl",
            "issn": issn,
            "limit": 100,
            "offset": cur["offset"],
        }
        if cur["phase"] == "primary":
            params["from"] = args.from_date
        else:
            params["from"] = args.fallback_from_date
            params["until"] = args.from_date

        try:
            page = _get_json_retry(session, ARTICLEMETA_IDS_URL, params)
        except requests.RequestException as exc:
            reject_counts[f"id_page_err:{type(exc).__name__}"] += 1
            return False

        objs = page.get("objects") or []
        total = int((page.get("meta") or {}).get("total", 0))
        cur["offset"] += 100

        if not objs or cur["offset"] >= total:
            # Transição para janela histórica (fallback) se habilitada e se o periódico aceitou algo
            if (
                cur["phase"] == "primary"
                and args.fallback_from_date
                and args.fallback_from_date < args.from_date
                and cur["consec_non_pt"] < args.max_non_pt_streak
            ):
                cur["phase"] = "fallback"
                cur["offset"] = 0
                cur["consec_no_lic"] = 0
            else:
                cur["exhausted"] = True

        added = 0
        for obj in objs:
            code = str(obj.get("code") or "").strip()
            if code and code not in seen_codes:
                id_buffers[issn].append(code)
                added += 1
        return added > 0 or not cur["exhausted"]

    _print_area_progress(area_chars, target_tokens)

    accepted_now = 0
    # Último uso de periódico para rodízio equilibrado dentro da área
    journal_turns: Counter[str] = Counter()
    save_every = 20

    try:
        while accepted_now < args.limit:
            # Escolhe sempre a Grande Área mais deficitária que ainda tenha periódicos ativos
            candidate_areas = [
                area
                for area in CANONICAL_AREAS
                if area_chars[area] < target_chars
                and any(
                    not _get_cursor(j["code"])["exhausted"] for j in journals_by_area.get(area, [])
                )
            ]
            if not candidate_areas:
                print(
                    "\n[fim] Todas as Grandes Áreas atingiram a meta ou esgotaram periódicos pt-BR."
                )
                break

            area = min(candidate_areas, key=lambda a: area_chars[a])
            active_journals = [
                j for j in journals_by_area[area] if not _get_cursor(j["code"])["exhausted"]
            ]
            # Prioriza periódicos da área com menos artigos já coletados + menos rodadas recentes
            journal = min(
                active_journals,
                key=lambda j: (issn_docs[j["code"]], journal_turns[j["code"]], j["code"]),
            )
            issn = journal["code"]
            cur = _get_cursor(issn)
            journal_turns[issn] += 1

            # Tenta obter 1 artigo aceito deste periódico (até 12 candidatos por turno)
            scans = 0
            max_scans_per_turn = 12
            while scans < max_scans_per_turn and accepted_now < args.limit:
                if not id_buffers[issn]:
                    if not _refill_buffer(issn):
                        break
                    if not id_buffers[issn]:
                        continue

                code = id_buffers[issn].pop(0)
                if code in seen_codes:
                    continue
                seen_codes.add(code)
                scans += 1

                row, status = _process_candidate_code(
                    session, code, args, by_issn, seen_hashes, reject_counts, log_state_fn
                )

                if status == "sem_versao_pt":
                    cur["consec_non_pt"] += 1
                    if cur["consec_non_pt"] >= args.max_non_pt_streak and cur["accepted"] == 0:
                        cur["exhausted"] = True
                        print(
                            f"  [skip periódico en-only] {issn} ({journal['title'][:45]}) "
                            f"após {cur['consec_non_pt']} artigos sem pt"
                        )
                        break
                    continue

                if status.startswith("licenca") or status in ("licenca_rejeitada", "xml_http_404"):
                    cur["consec_no_lic"] += 1
                    limit_no_lic = 6 if cur["accepted"] == 0 else 15
                    if cur["consec_no_lic"] >= limit_no_lic:
                        cur["exhausted"] = True
                        print(
                            f"  [skip periódico licença/xml] {issn} ({journal['title'][:42]}) "
                            f"após {cur['consec_no_lic']} rejeições ({status})"
                        )
                        break
                    continue

                if row is not None:
                    cur["consec_non_pt"] = 0
                    cur["consec_no_lic"] = 0
                    cur["accepted"] += 1
                    bucket = row["license_bucket"]
                    rows_by_bucket[bucket].append(row)
                    accepted_now += 1
                    issn_docs[issn] += 1
                    row_area = row["subject_area"] or area
                    area_chars[row_area] += row["clean_chars"]

                    area_toks = area_chars[row_area] / TOKENS_PER_CHAR_DIVISOR
                    print(
                        f"  [ok {accepted_now:5d}/{args.limit}] [{row_area[:18]:18s} "
                        f"{area_toks / 1e6:5.2f}/{target_tokens / 1e6:.0f}M] "
                        f"{row['clean_chars']:7,} ch | tbl={row['num_tables']} | "
                        f"{row['title'][:52]}"
                    )

                    if accepted_now % save_every == 0:
                        _write_parquets(rows_by_bucket, args.out_dir)
                        _save_cursors()
                    if accepted_now % 100 == 0:
                        _print_area_progress(area_chars, target_tokens)
                    break
    finally:
        _save_cursors()
        _print_area_progress(area_chars, target_tokens)

    return accepted_now


def main() -> None:
    parser = argparse.ArgumentParser(description="Coletor SciELO Brasil (JATS XML) por licença.")
    parser.add_argument(
        "--limit", type=int, default=10, help="Docs aceitos nesta rodada (padrão: 10)."
    )
    parser.add_argument(
        "--from-date",
        type=str,
        default="2018-01-01",
        help="Data inicial de processamento na ArticleMeta (padrão: 2018-01-01).",
    )
    parser.add_argument(
        "--fallback-from-date",
        type=str,
        default="2010-01-01",
        help="Data de fallback no modo estratificado se pós-2018 acabar (padrão: 2010-01-01).",
    )
    parser.add_argument(
        "--target-tokens-per-area",
        type=int,
        default=0,
        help="Se > 0, ativa coleta estratificada water-filling até atingir N tokens BPE/área.",
    )
    parser.add_argument(
        "--max-non-pt-streak",
        type=int,
        default=12,
        help="Pula periódico no modo estratificado após N artigos seguidos sem versão pt.",
    )
    parser.add_argument("--offset", type=int, default=0, help="Offset inicial (modo cronológico).")
    parser.add_argument("--delay", type=float, default=0.3, help="Pausa (s) entre artigos.")
    parser.add_argument("--min-chars", type=int, default=1_500)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--bdtd-dir", type=Path, default=DEFAULT_BDTD_DIR)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_PATH)
    parser.add_argument(
        "--buckets",
        nargs="+",
        choices=list(ALLOWED_BUCKETS),
        default=list(ALLOWED_BUCKETS),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.out_dir / "state.jsonl"
    seen_codes, seen_hashes, rows_by_bucket = _load_state(args.out_dir)

    by_issn: dict[str, dict] = {}
    journals_by_area: dict[str, list[dict]] = {}
    if args.catalog.exists() or args.target_tokens_per_area > 0:
        by_issn, journals_by_area = _load_journal_catalog(args.catalog)

    mode_str = (
        f"ESTRATIFICADO ({args.target_tokens_per_area / 1e6:.1f}M tok/área)"
        if args.target_tokens_per_area > 0
        else "CRONOLÓGICO"
    )
    print(
        f"=== Curadoria SciELO ({mode_str}) | saída: {args.out_dir} | meta: {args.limit} ===\n"
        f"  Já existentes: {sum(len(v) for v in rows_by_bucket.values())} docs "
        f"| {len(seen_codes)} códigos em state.jsonl"
    )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    accepted_now = 0
    reject_counts: Counter[str] = Counter()

    def _log_state(code: str, status: str, bucket: str | None = None) -> None:
        with state_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"code": code, "status": status, "bucket": bucket}) + "\n")

    try:
        if args.target_tokens_per_area > 0:
            accepted_now = _run_stratified(
                session,
                args,
                by_issn,
                journals_by_area,
                seen_codes,
                seen_hashes,
                rows_by_bucket,
                reject_counts,
                _log_state,
            )
        else:
            offset = args.offset
            page_size = 100
            while accepted_now < args.limit:
                id_page = _get_json_retry(
                    session,
                    ARTICLEMETA_IDS_URL,
                    {
                        "collection": "scl",
                        "from": args.from_date,
                        "limit": page_size,
                        "offset": offset,
                    },
                )
                total = int((id_page.get("meta") or {}).get("total", 0))
                objs = id_page.get("objects") or []
                if offset == args.offset:
                    print(f"[scl >= {args.from_date}] {total:,} artigos indexados na ArticleMeta.")
                if not objs:
                    break

                for obj in objs:
                    if accepted_now >= args.limit:
                        break
                    code = str(obj.get("code", "")).strip()
                    if not code or code in seen_codes:
                        continue
                    seen_codes.add(code)

                    row, _ = _process_candidate_code(
                        session, code, args, by_issn, seen_hashes, reject_counts, _log_state
                    )
                    if row is not None:
                        bucket = row["license_bucket"]
                        rows_by_bucket[bucket].append(row)
                        accepted_now += 1
                        print(
                            f"  [ok {accepted_now:4d}/{args.limit}] [{bucket}] "
                            f"{row['clean_chars']:7,} chars | tbl={row['num_tables']} | "
                            f"pt={row['pt_stopword_ratio']:.2f} | {row['title'][:60]}"
                        )
                        if accepted_now % 10 == 0:
                            _write_parquets(rows_by_bucket, args.out_dir)

                offset += page_size
                if offset >= total:
                    break
    finally:
        stats = _write_parquets(rows_by_bucket, args.out_dir)
        manifest = {
            "source": "SciELO Brasil (ArticleMeta + JATS XML)",
            "mode": mode_str,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "from_date": args.from_date,
            "fallback_from_date": args.fallback_from_date,
            "target_tokens_per_area": args.target_tokens_per_area,
            "allowed_buckets": list(args.buckets),
            "buckets": stats,
            "last_run_accepted": accepted_now,
            "last_run_rejections": dict(reject_counts),
        }
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("\n=== Resumo da Curadoria SciELO Brasil ===")
    for b, st in stats.items():
        print(
            f"  {b:20s} -> {st['docs']:5d} docs | "
            f"{st['total_chars']:10,} chars (~{st.get('est_tokens_bpe', 0):,} tokens) "
            f"| {st['file']}"
        )
    if reject_counts:
        print("  Rejeições nesta rodada:", dict(reject_counts))


if __name__ == "__main__":
    main()
