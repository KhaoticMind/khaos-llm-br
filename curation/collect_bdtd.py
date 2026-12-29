"""Coletor reprodutível da BDTD/Ibict separado por tipo de licença aberta (`curation/`).

Consulta a API REST aberta oficial da BDTD (`https://bdtd.ibict.br/vufind/api/v1/search`),
filtra estritamente pela whitelist em `curation/licenses.py` (Domínio Público / CC0, CC BY
e CC BY-SA — excluindo NC, ND e `openAccess` genérico sem licença explícita), baixa os PDFs
integrais com rate-limit respeitoso, aplica a limpeza estrutural em `curation/pdf_clean.py`,
deduplica por SHA-256 e gera **arquivos `.parquet` separados por bucket de licença**:

- `data/curated/bdtd/bdtd_public_domain_cc0.parquet`
- `data/curated/bdtd/bdtd_cc_by.parquet`
- `data/curated/bdtd/bdtd_cc_by_sa.parquet`
- `data/curated/bdtd/manifest.json` (estatísticas e auditoria completa)

Uso:
    # Lote piloto rápido (10 teses) para inspecionar qualidade
    .venv/bin/python -u curation/collect_bdtd.py --limit 10

    # Coleta completa retomável (pula registros já processados em state.jsonl)
    .venv/bin/python -u curation/collect_bdtd.py --limit 500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

# Permite rodar direto via `.venv/bin/python curation/collect_bdtd.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from curation.categories import classify_bdtd_subjects  # noqa: E402
from curation.licenses import ALLOWED_BUCKETS, LicenseBucket, classify_record_licenses  # noqa: E402
from curation.pdf_clean import extract_and_clean_pdf  # noqa: E402

BDTD_API_URL = "https://bdtd.ibict.br/vufind/api/v1/search"
USER_AGENT = "llama-khaos-curation/0.1 (+https://github.com/KhaoticMind/llama-khaos-0.1-br)"
DEFAULT_OUT_DIR = Path("data/curated/bdtd")

# Consultas Solr amplas para buscar candidatos na BDTD; toda filtragem estrita ocorre
# depois via `classify_record_licenses()` (nunca confiamos só no wildcard do Solr!).
BDTD_LICENSE_QUERIES: tuple[tuple[str, str], ...] = (
    ("public_domain_cc0", "dc.rights.driver.fl_str_mv:*publicdomain*"),
    ("cc_by", "dc.rights.driver.fl_str_mv:*licenses/by/*"),
    ("cc_by_sa", "dc.rights.driver.fl_str_mv:*licenses/by-sa/*"),
)

PARQUET_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("source", pa.string()),
        ("license_bucket", pa.string()),
        ("license_url", pa.string()),
        ("title", pa.string()),
        ("authors", pa.string()),
        ("institution", pa.string()),
        ("year", pa.string()),
        ("subjects", pa.string()),
        ("source_url", pa.string()),
        ("pdf_url", pa.string()),
        ("text_sha256", pa.string()),
        ("num_pages", pa.int32()),
        ("kept_pages", pa.int32()),
        ("clean_chars", pa.int32()),
        ("pt_stopword_ratio", pa.float32()),
        ("alpha_ratio", pa.float32()),
        ("dup_line_ratio", pa.float32()),
        ("dropped_non_pt_pages", pa.int32()),
        ("pii_redactions", pa.int32()),
        ("truncated_at_refs", pa.bool_()),
        ("subject_area", pa.string()),
        ("subject_subarea", pa.string()),
        ("text", pa.string()),
    ]
)


def _extract_pdf_urls(raw_data: dict) -> list[str]:
    """Extrai URLs diretas de PDF a partir de `bitstream.url.fl_str_mv`."""
    urls = raw_data.get("bitstream.url.fl_str_mv") or []
    if isinstance(urls, str):
        urls = [urls]
    pdf_urls = [
        u.strip() for u in urls if isinstance(u, str) and u.strip().lower().endswith(".pdf")
    ]
    if pdf_urls:
        return pdf_urls
    return [u.strip() for u in urls if isinstance(u, str) and u.strip().startswith("http")]


def _fetch_bdtd_page(
    session: requests.Session,
    license_filter: str,
    page: int,
    page_size: int = 50,
    max_retries: int = 3,
    api_delay: float = 2.0,
) -> tuple[int, list[dict]]:
    """Consulta uma página da API VuFind da BDTD (com rate-limit respeitoso e retry em 429)."""
    if page > 1 and api_delay > 0:
        time.sleep(api_delay)
    params = [
        ("lookfor", "*:*"),
        ("filter[]", "language:por"),
        ("filter[]", license_filter),
        ("page", str(page)),
        ("limit", str(page_size)),
        ("field[]", "id"),
        ("field[]", "title"),
        ("field[]", "authors"),
        ("field[]", "urls"),
        ("field[]", "subjects"),
        ("field[]", "rawData"),
    ]
    url = f"{BDTD_API_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", str(15 * attempt)))
                if attempt == max_retries:
                    resp.raise_for_status()
                print(f"  [rate-limit] HTTP 429 na API BDTD; aguardando {retry_after}s...")
                time.sleep(retry_after)
                continue
            resp.raise_for_status()
            payload = resp.json()
            return int(payload.get("resultCount", 0)), list(payload.get("records", []))
        except requests.RequestException:
            if attempt == max_retries:
                raise
            time.sleep(5.0 * attempt)
    return 0, []


def _download_pdf_bytes(
    session: requests.Session,
    pdf_url: str,
    *,
    max_mb: int = 50,
    timeout: int = 45,
) -> tuple[bytes | None, str | None]:
    """Baixa PDF em memória com teto de tamanho e verificação de cabeçalho `%PDF`."""
    try:
        with session.get(pdf_url, stream=True, timeout=timeout, allow_redirects=True) as resp:
            if resp.status_code != 200:
                return None, f"http_{resp.status_code}"
            max_bytes = max_mb * 1024 * 1024
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None, "pdf_acima_do_limite_mb"

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65_536):
                if not chunk:
                    continue
                if total == 0 and not chunk.lstrip().startswith(b"%PDF"):
                    return None, "nao_eh_pdf_valido"
                total += len(chunk)
                if total > max_bytes:
                    return None, "pdf_acima_do_limite_mb"
                chunks.append(chunk)
            return b"".join(chunks), None
    except requests.RequestException as exc:
        return None, f"erro_rede:{type(exc).__name__}"


def _format_authors(authors_field: object) -> str:
    if isinstance(authors_field, dict):
        primary = authors_field.get("primary") or {}
        if isinstance(primary, dict):
            return "; ".join(primary.keys())
    if isinstance(authors_field, list):
        return "; ".join(str(a) for a in authors_field)
    return str(authors_field or "")


def _format_subjects(subjects_field: object) -> str:
    if not isinstance(subjects_field, list):
        return ""
    flat: list[str] = []
    for item in subjects_field:
        if isinstance(item, list):
            flat.extend(str(x) for x in item if x)
        elif item:
            flat.append(str(item))
    return "; ".join(dict.fromkeys(flat))[:500]


def _write_bucket_parquets(rows_by_bucket: dict[LicenseBucket, list[dict]], out_dir: Path) -> dict:
    """Salva um `.parquet` separado para cada bucket de licença com dados coletados."""
    bucket_stats: dict[str, dict] = {}
    for bucket in ALLOWED_BUCKETS:
        rows = rows_by_bucket[bucket]
        pq_path = out_dir / f"bdtd_{bucket}.parquet"
        if rows:
            table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
            pq.write_table(table, pq_path, compression="zstd")
            total_chars = sum(r["clean_chars"] for r in rows)
            bucket_stats[bucket] = {
                "file": pq_path.name,
                "docs": len(rows),
                "total_chars": total_chars,
                "est_tokens_bpe": int(total_chars / 4.24),
                "size_mib": round(pq_path.stat().st_size / (1024**2), 2),
            }
        else:
            bucket_stats[bucket] = {"file": pq_path.name, "docs": 0, "total_chars": 0}
    return bucket_stats


def _load_existing_state(
    out_dir: Path,
) -> tuple[set[str], set[str], set[str], dict[LicenseBucket, list[dict]]]:
    """Carrega IDs já tentados, URLs de PDF vistas, hashes e linhas existentes dos Parquets."""
    seen_ids: set[str] = set()
    seen_pdf_urls: set[str] = set()
    seen_hashes: set[str] = set()
    rows_by_bucket: dict[LicenseBucket, list[dict]] = {b: [] for b in ALLOWED_BUCKETS}

    state_file = out_dir / "state.jsonl"
    if state_file.exists():
        for line in state_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("status") == "rejeitado:host_circuit_breaker":
                continue
            seen_ids.add(item["record_id"])
            if item.get("pdf_url"):
                seen_pdf_urls.add(item["pdf_url"])

    for bucket in ALLOWED_BUCKETS:
        pq_path = out_dir / f"bdtd_{bucket}.parquet"
        if pq_path.exists():
            table = pq.read_table(pq_path)
            rows = table.to_pylist()
            rows_by_bucket[bucket] = rows
            for r in rows:
                r.setdefault("subject_area", "")
                r.setdefault("subject_subarea", "")
                seen_ids.add(r["record_id"])
                seen_hashes.add(r["text_sha256"])
                if r.get("pdf_url"):
                    seen_pdf_urls.add(r["pdf_url"])

    return seen_ids, seen_pdf_urls, seen_hashes, rows_by_bucket


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Coleta e limpa teses/dissertações da BDTD separadas por licença aberta."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Número máximo de documentos ACEITOS nesta execução (padrão piloto: 10).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Diretório de saída dos Parquets separados por licença.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Pausa (segundos) entre downloads de PDF por respeito aos repositórios.",
    )
    parser.add_argument(
        "--api-delay",
        type=float,
        default=2.0,
        help="Pausa (segundos) entre páginas da API BDTD (rate-limit, padrão: 2.0).",
    )
    parser.add_argument(
        "--max-pdf-mb",
        type=int,
        default=50,
        help="Tamanho máximo por PDF em MiB (padrão: 50).",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=3_000,
        help="Mínimo de caracteres limpos para aceitar um documento (padrão: 3.000).",
    )
    parser.add_argument(
        "--buckets",
        nargs="+",
        choices=list(ALLOWED_BUCKETS),
        default=list(ALLOWED_BUCKETS),
        help="Quais buckets de licença coletar.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.out_dir / "state.jsonl"

    seen_ids, seen_pdf_urls, seen_hashes, rows_by_bucket = _load_existing_state(args.out_dir)
    print(
        f"=== Curadoria BDTD | saída: {args.out_dir} | meta nesta rodada: {args.limit} docs ===\n"
        f"  Já existentes: {sum(len(v) for v in rows_by_bucket.values())} docs "
        f"| {len(seen_ids)} IDs e {len(seen_pdf_urls)} URLs em state.jsonl"
    )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    accepted_now = 0
    reject_counts: Counter[str] = Counter()
    host_failures: Counter[str] = Counter()
    host_successes: Counter[str] = Counter()
    blocked_hosts: set[str] = set()

    def _log_state(
        rec_id: str,
        status: str,
        bucket: str | None = None,
        pdf_url: str | None = None,
    ) -> None:
        entry = {"record_id": rec_id, "status": status, "bucket": bucket}
        if pdf_url:
            entry["pdf_url"] = pdf_url
        with state_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    try:
        for target_bucket, solr_filter in BDTD_LICENSE_QUERIES:
            if target_bucket not in args.buckets or accepted_now >= args.limit:
                continue

            page = 1
            while accepted_now < args.limit:
                total, records = _fetch_bdtd_page(
                    session, solr_filter, page=page, page_size=50, api_delay=args.api_delay
                )
                if page == 1:
                    print(f"\n[{target_bucket}] {total:,} candidatos com PDF na API BDTD.")
                if not records:
                    break

                for rec in records:
                    if accepted_now >= args.limit:
                        break
                    rec_id = str(rec.get("id", ""))
                    if not rec_id or rec_id in seen_ids:
                        continue
                    seen_ids.add(rec_id)

                    raw_data = rec.get("rawData") or {}
                    rights = raw_data.get("dc.rights.driver.fl_str_mv") or []
                    if isinstance(rights, str):
                        rights = [rights]

                    decision = classify_record_licenses(rights)
                    if decision.bucket is None or decision.bucket not in args.buckets:
                        reject_counts[f"licenca:{decision.reason}"] += 1
                        _log_state(rec_id, f"rejeitado:{decision.reason}")
                        continue

                    pdf_urls = _extract_pdf_urls(raw_data)
                    if not pdf_urls:
                        reject_counts["sem_url_pdf"] += 1
                        _log_state(rec_id, "rejeitado:sem_url_pdf", decision.bucket)
                        continue

                    pdf_url = pdf_urls[0]
                    if pdf_url in seen_pdf_urls:
                        reject_counts["duplicado_pdf_url"] += 1
                        _log_state(rec_id, "rejeitado:duplicado_pdf_url", decision.bucket, pdf_url)
                        continue
                    seen_pdf_urls.add(pdf_url)

                    host = urllib.parse.urlparse(pdf_url).netloc.lower()
                    if host in blocked_hosts:
                        reject_counts["host_circuit_breaker"] += 1
                        _log_state(
                            rec_id, "rejeitado:host_circuit_breaker", decision.bucket, pdf_url
                        )
                        continue

                    if args.delay > 0:
                        time.sleep(args.delay)

                    pdf_bytes, dl_err = _download_pdf_bytes(
                        session, pdf_url, max_mb=args.max_pdf_mb
                    )
                    if dl_err or pdf_bytes is None:
                        reject_counts[f"download:{dl_err}"] += 1
                        _log_state(rec_id, f"rejeitado:{dl_err}", decision.bucket, pdf_url)
                        if dl_err and (
                            dl_err.startswith("erro_rede:")
                            or dl_err in ("http_403", "http_429", "http_468", "http_503")
                        ):
                            host_failures[host] += 1
                            limit_fail = (
                                10
                                if host_successes[host] > 0 and dl_err.startswith("erro_rede:")
                                else 5
                            )
                            if host_failures[host] >= limit_fail:
                                blocked_hosts.add(host)
                                print(f"  [skip-host] {host} pausado ({dl_err} × {limit_fail})")
                            elif host_successes[host] > 0:
                                time.sleep(2.0)
                        continue
                    host_failures[host] = 0
                    host_successes[host] += 1

                    cleaned = extract_and_clean_pdf(pdf_bytes, min_clean_chars=args.min_chars)
                    if cleaned.reject_reason is not None:
                        reject_counts[f"limpeza:{cleaned.reject_reason}"] += 1
                        _log_state(
                            rec_id, f"rejeitado:{cleaned.reject_reason}", decision.bucket, pdf_url
                        )
                        continue

                    text_hash = hashlib.sha256(cleaned.text.encode("utf-8")).hexdigest()
                    if text_hash in seen_hashes:
                        reject_counts["duplicado_sha256"] += 1
                        _log_state(rec_id, "rejeitado:duplicado_sha256", decision.bucket, pdf_url)
                        continue
                    seen_hashes.add(text_hash)

                    src_urls = rec.get("urls") or []
                    first_url = src_urls[0] if src_urls and isinstance(src_urls[0], dict) else {}
                    source_url = first_url.get("url", "")
                    inst = raw_data.get("institution") or raw_data.get("instname_str") or ""
                    if isinstance(inst, list):
                        inst = inst[0] if inst else ""
                    pub_date = raw_data.get("publishDate") or []
                    year = (
                        str(pub_date[0])
                        if isinstance(pub_date, list) and pub_date
                        else str(pub_date or "")
                    )

                    subjects_str = _format_subjects(rec.get("subjects"))
                    title_str = str(rec.get("title") or "").strip()
                    subj_area, subj_subarea = classify_bdtd_subjects(subjects_str, title_str)
                    row = {
                        "record_id": rec_id,
                        "source": "bdtd_ibict",
                        "license_bucket": decision.bucket,
                        "license_url": decision.matched_value or "",
                        "title": title_str,
                        "authors": _format_authors(rec.get("authors")),
                        "institution": str(inst).strip(),
                        "year": year.strip(),
                        "subjects": subjects_str,
                        "source_url": source_url,
                        "pdf_url": pdf_url,
                        "text_sha256": text_hash,
                        "num_pages": cleaned.num_pages,
                        "kept_pages": cleaned.kept_pages,
                        "clean_chars": cleaned.clean_chars,
                        "pt_stopword_ratio": cleaned.pt_stopword_ratio,
                        "alpha_ratio": cleaned.alpha_ratio,
                        "dup_line_ratio": cleaned.dup_line_ratio,
                        "dropped_non_pt_pages": cleaned.dropped_non_pt_pages,
                        "pii_redactions": cleaned.pii_redactions,
                        "truncated_at_refs": cleaned.truncated_at_refs,
                        "subject_area": subj_area,
                        "subject_subarea": subj_subarea,
                        "text": cleaned.text,
                    }
                    rows_by_bucket[decision.bucket].append(row)
                    accepted_now += 1
                    _log_state(rec_id, "aceito", decision.bucket, pdf_url)
                    print(
                        f"  [ok {accepted_now:4d}/{args.limit}] [{decision.bucket}] "
                        f"{cleaned.kept_pages:3d}/{cleaned.num_pages:3d} pgs | "
                        f"{cleaned.clean_chars:7,} chars | pt={cleaned.pt_stopword_ratio:.2f} | "
                        f"{row['title'][:65]}"
                    )

                    if accepted_now % 5 == 0:
                        _write_bucket_parquets(rows_by_bucket, args.out_dir)

                page += 1
                if (page - 1) * 50 >= total:
                    break
    finally:
        bucket_stats = _write_bucket_parquets(rows_by_bucket, args.out_dir)
        manifest = {
            "source": "BDTD / Ibict (API REST VuFind)",
            "api_url": BDTD_API_URL,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "allowed_buckets": list(args.buckets),
            "buckets": bucket_stats,
            "blocked_hosts": sorted(blocked_hosts),
            "last_run_accepted": accepted_now,
            "last_run_rejections": dict(reject_counts),
        }
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("\n=== Resumo da Curadoria BDTD ===")
    for b, st in bucket_stats.items():
        print(
            f"  {b:20s} -> {st['docs']:5d} docs | "
            f"{st['total_chars']:10,} chars (~{st.get('est_tokens_bpe', 0):,} tokens) "
            f"| {st['file']}"
        )
    if reject_counts:
        print("  Rejeições nesta rodada:", dict(reject_counts))


if __name__ == "__main__":
    main()
