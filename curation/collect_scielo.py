"""Coletor reprodutível da SciELO Brasil (`collection=scl`) em JATS XML separado por licença.

Fluxo oficial e limpo:
1. Pagina identificadores da coleção Brasil (`scl`, ~`571k` artigos) na API oficial
   `https://articlemeta.scielo.org/api/v1/article/identifiers/`;
2. Consulta metadados do artigo (`articlemeta`) para obter a URL oficial em português
   (`fulltexts.html.pt`) — pulando imediatamente artigos sem versão em português;
3. Resolve o redirecionamento oficial para `/j/<revista>/a/<pid_v3>/` e baixa o **JATS XML
   completo (`?format=xml&lang=pt`)**;
4. Valida a licença estrita (`curation/licenses.py`), extrai seções, parágrafos e tabelas
   Markdown (`curation/jats_clean.py`), anonimiza PII, deduplica por `SHA-256` e salva
   **Parquets separados por bucket de licença** em `data/curated/scielo/`:
   - `scielo_public_domain_cc0.parquet`
   - `scielo_cc_by.parquet`
   - `scielo_cc_by_sa.parquet`
   - `state.jsonl` (retomada) + `manifest.json` (auditoria).

Uso:
    # Lote piloto rápido (10 artigos) para inspecionar qualidade
    .venv/bin/python -u curation/collect_scielo.py --limit 10

    # Coleta maior retomável a partir de 2018 (onde >95% já têm JATS XML + CC BY 4.0)
    .venv/bin/python -u curation/collect_scielo.py --from-date 2018-01-01 --limit 1000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from curation.jats_clean import parse_scielo_jats  # noqa: E402
from curation.licenses import ALLOWED_BUCKETS, LicenseBucket  # noqa: E402

ARTICLEMETA_IDS_URL = "https://articlemeta.scielo.org/api/v1/article/identifiers/"
ARTICLEMETA_ART_URL = "https://articlemeta.scielo.org/api/v1/article/"
USER_AGENT = "llama-khaos-curation/0.1 (+https://github.com/KhaoticMind/llama-khaos-0.1-br)"
DEFAULT_OUT_DIR = Path("data/curated/scielo")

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
                "est_tokens_bpe": int(total_chars / 4.24),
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
    parser.add_argument("--offset", type=int, default=0, help="Offset inicial na paginação.")
    parser.add_argument("--delay", type=float, default=0.3, help="Pausa (s) entre artigos.")
    parser.add_argument("--min-chars", type=int, default=1_500)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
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

    print(
        f"=== Curadoria SciELO Brasil (JATS XML) | saída: {args.out_dir} | meta: {args.limit} ===\n"
        f"  Já existentes: {sum(len(v) for v in rows_by_bucket.values())} docs "
        f"| {len(seen_codes)} códigos em state.jsonl"
    )

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    accepted_now = 0
    reject_counts: Counter[str] = Counter()
    offset = args.offset
    page_size = 100

    def _log_state(code: str, status: str, bucket: str | None = None) -> None:
        with state_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"code": code, "status": status, "bucket": bucket}) + "\n")

    try:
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

                try:
                    meta = _get_json_retry(
                        session, ARTICLEMETA_ART_URL, {"collection": "scl", "code": code}
                    )
                except requests.RequestException as exc:
                    reject_counts[f"meta_err:{type(exc).__name__}"] += 1
                    _log_state(code, f"rejeitado:meta_err:{type(exc).__name__}")
                    continue

                pt_html = ((meta.get("fulltexts") or {}).get("html") or {}).get("pt")
                if not pt_html:
                    reject_counts["sem_versao_pt"] += 1
                    _log_state(code, "rejeitado:sem_versao_pt")
                    continue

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
                        reject_counts[f"xml_http_{r_xml.status_code}"] += 1
                        _log_state(code, f"rejeitado:xml_http_{r_xml.status_code}")
                        continue
                except requests.RequestException as exc:
                    reject_counts[f"xml_err:{type(exc).__name__}"] += 1
                    _log_state(code, f"rejeitado:xml_err:{type(exc).__name__}")
                    continue

                parsed = parse_scielo_jats(r_xml.text, min_clean_chars=args.min_chars)
                if parsed.reject_reason is not None or parsed.license_decision.bucket is None:
                    reason = parsed.reject_reason or "licenca_rejeitada"
                    reject_counts[reason] += 1
                    _log_state(code, f"rejeitado:{reason}")
                    continue

                bucket = parsed.license_decision.bucket
                if bucket not in args.buckets:
                    reject_counts[f"bucket_filtrado:{bucket}"] += 1
                    _log_state(code, f"rejeitado:bucket_filtrado:{bucket}", bucket)
                    continue

                text_hash = hashlib.sha256(parsed.text.encode("utf-8")).hexdigest()
                if text_hash in seen_hashes:
                    reject_counts["duplicado_sha256"] += 1
                    _log_state(code, "rejeitado:duplicado_sha256", bucket)
                    continue
                seen_hashes.add(text_hash)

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
                    "text": parsed.text,
                }
                rows_by_bucket[bucket].append(row)
                accepted_now += 1
                _log_state(code, "aceito", bucket)
                print(
                    f"  [ok {accepted_now:4d}/{args.limit}] [{bucket}] "
                    f"{parsed.clean_chars:7,} chars | tbl={parsed.num_tables} | "
                    f"pt={parsed.pt_stopword_ratio:.2f} | {parsed.title[:60]}"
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
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "from_date": args.from_date,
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
