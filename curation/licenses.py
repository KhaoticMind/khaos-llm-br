"""Classificador estrito de licenças abertas para curadoria de datasets (`curation/`).

Política oficial do projeto (do mais permissivo para o mais restritivo):
- `public_domain_cc0`: Domínio Público, Public Domain Mark (PDM) e CC0 1.0.
- `cc_by`: Creative Commons Attribution (2.0 / 3.0 / 4.0) — SEM cláusulas NC ou ND.
- `cc_by_sa`: Creative Commons Attribution-ShareAlike (2.0 / 3.0 / 4.0) — SEM NC ou ND.
- `None` (rejeitado): `by-nc`, `by-nd`, `by-nc-sa`, `by-nc-nd`, `openAccess` genérico sem
  licença explícita, direitos reservados ou strings desconhecidas/ambíguas.

Cada bucket aceito gera um arquivo `.parquet` separado para facilitar auditoria, atribuição
e composição limpa de datasets abertos futuros.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

LicenseBucket = Literal["public_domain_cc0", "cc_by", "cc_by_sa"]

ALLOWED_BUCKETS: tuple[LicenseBucket, ...] = (
    "public_domain_cc0",
    "cc_by",
    "cc_by_sa",
)

# Qualquer ocorrência destas cláusulas invalida o uso na nossa whitelist aberta comercialmente.
_RESTRICTIVE_RE = re.compile(
    r"(?:"
    r"\bby[-_\s]?nc\b|"
    r"\bby[-_\s]?nd\b|"
    r"\bnc[-_\s]?nd\b|"
    r"\bnc[-_\s]?sa\b|"
    r"non[-_\s]?commercial|"
    r"no[-_\s]?deriv|"
    r"all\s+rights\s+reserved|"
    r"todos\s+os\s+direitos\s+reservados|"
    r"closedaccess|embargoedaccess|restrictedaccess"
    r")",
    re.IGNORECASE,
)

_CC0_PD_RE = re.compile(
    r"(?:"
    r"creativecommons\.org/publicdomain/(?:zero|mark)|"
    r"\bcc0\b|"
    r"\bpublic\s+domain\b|"
    r"\bdom[ií]nio\s+p[uú]blico\b"
    r")",
    re.IGNORECASE,
)

_CC_BY_SA_RE = re.compile(
    r"(?:"
    r"creativecommons\.org/licenses/by-sa(?:/[0-9.]+)?|"
    r"\bcc[\s_-]*by[\s_-]*sa(?:\s*[0-9.]+)?\b"
    r")",
    re.IGNORECASE,
)

_CC_BY_RE = re.compile(
    r"(?:"
    r"creativecommons\.org/licenses/by(?:/[0-9.]+)?(?:/|$|\s)|"
    r"\bcc[\s_-]*by(?:\s*[0-9.]+)?(?:\s|$)"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LicenseDecision:
    """Resultado auditável da classificação de licença de um registro."""

    bucket: LicenseBucket | None
    matched_value: str | None
    reason: str


def classify_license_string(raw: str) -> LicenseDecision:
    """Classifica uma única string/URL de licença. Retorna `bucket=None` se rejeitada."""
    text = (raw or "").strip()
    if not text:
        return LicenseDecision(None, None, "vazio")

    if _RESTRICTIVE_RE.search(text):
        return LicenseDecision(None, text, "clausula_restritiva_nc_ou_nd")

    if _CC0_PD_RE.search(text):
        return LicenseDecision("public_domain_cc0", text, "cc0_ou_dominio_publico")

    if _CC_BY_SA_RE.search(text):
        return LicenseDecision("cc_by_sa", text, "cc_by_sa")

    if _CC_BY_RE.search(text):
        return LicenseDecision("cc_by", text, "cc_by")

    return LicenseDecision(None, text, "nao_whitelist_ou_generica")


def classify_record_licenses(values: list[str] | tuple[str, ...]) -> LicenseDecision:
    """Classifica a lista de strings `rights` de um registro (ex.: `dc.rights.driver`).

    Regra de segurança estrita:
    1. Se QUALQUER campo de direitos contiver cláusula restritiva (`NC`, `ND`, direitos
       reservados), o registro inteiro é imediatamente rejeitado (sem ambiguidade!).
    2. Entre as licenças aceitas presentes, prioriza a mais específica/conservadora se houver
       conflito (`cc_by_sa` > `cc_by` > `public_domain_cc0`), evitando superestimar permissões.
    """
    cleaned = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    if not cleaned:
        return LicenseDecision(None, None, "sem_metadado_de_licenca")

    for v in cleaned:
        if _RESTRICTIVE_RE.search(v):
            return LicenseDecision(None, v, "clausula_restritiva_nc_ou_nd")

    matches: dict[LicenseBucket, str] = {}
    for v in cleaned:
        dec = classify_license_string(v)
        if dec.bucket is not None and dec.bucket not in matches:
            matches[dec.bucket] = v

    # Ordem conservadora: se um registro citar CC BY e CC BY-SA juntos, classificamos em CC BY-SA.
    for bucket in ("cc_by_sa", "cc_by", "public_domain_cc0"):
        if bucket in matches:
            return LicenseDecision(bucket, matches[bucket], f"aceita_{bucket}")

    return LicenseDecision(None, cleaned[0], "apenas_openaccess_generico_ou_desconhecido")
