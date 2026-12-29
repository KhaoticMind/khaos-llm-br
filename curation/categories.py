"""Taxonomia oficial de Grandes Áreas (CNPq / SciELO) para curadoria científica.

Mapeia tanto os metadados oficiais de periódicos da API SciELO ArticleMeta (`v441` / `v440`)
quanto os descritores `CNPQ::...` dos registros da BDTD/Ibict para as 8 Grandes Áreas
oficiais do CNPq (+ `Multidisciplinar` quando o periódico/tese é explicitamente interdisciplinar).
"""

from __future__ import annotations

import re
import unicodedata

# 8 Grandes Áreas oficiais do CNPq / SciELO + Multidisciplinar
CANONICAL_AREAS: tuple[str, ...] = (
    "Ciências Agrárias",
    "Ciências Biológicas",
    "Ciências da Saúde",
    "Ciências Exatas e da Terra",
    "Ciências Humanas",
    "Ciências Sociais Aplicadas",
    "Engenharias",
    "Linguística, Letras e Artes",
)

ALL_AREAS: tuple[str, ...] = (*CANONICAL_AREAS, "Multidisciplinar", "Sem classificação")

_SCIELO_V441_MAP: dict[str, str] = {
    "AGRICULTURAL SCIENCES": "Ciências Agrárias",
    "BIOLOGICAL SCIENCES": "Ciências Biológicas",
    "HEALTH SCIENCES": "Ciências da Saúde",
    "EXACT AND EARTH SCIENCES": "Ciências Exatas e da Terra",
    "HUMAN SCIENCES": "Ciências Humanas",
    "APPLIED SOCIAL SCIENCES": "Ciências Sociais Aplicadas",
    "ENGINEERING": "Engenharias",
    "ENGINEERING AND TECHNOLOGY": "Engenharias",
    "LINGUISTICS, LETTERS AND ARTS": "Linguística, Letras e Artes",
    "LINGUISTIC, LETTERS AND ARTS": "Linguística, Letras e Artes",
    "MULTIDISCIPLINARY": "Multidisciplinar",
}

_CNPQ_MACRO_MAP: dict[str, str] = {
    "CIENCIAS AGRARIAS": "Ciências Agrárias",
    "CIENCIAS BIOLOGICAS": "Ciências Biológicas",
    "CIENCIAS DA SAUDE": "Ciências da Saúde",
    "CIENCIAS EXATAS E DA TERRA": "Ciências Exatas e da Terra",
    "CIENCIAS HUMANAS": "Ciências Humanas",
    "CIENCIAS SOCIAIS APLICADAS": "Ciências Sociais Aplicadas",
    "ENGENHARIAS": "Engenharias",
    "ENGENHARIA": "Engenharias",
    "LINGUISTICA, LETRAS E ARTES": "Linguística, Letras e Artes",
    "LINGUISTICA LETRAS E ARTES": "Linguística, Letras e Artes",
    "MULTIDISCIPLINAR": "Multidisciplinar",
}

_CNPQ_PATTERN = re.compile(
    r"(?:CNPQ::)?("
    r"CIENCIAS AGRARIAS|CIENCIAS BIOLOGICAS|CIENCIAS DA SAUDE|"
    r"CIENCIAS EXATAS E DA TERRA|CIENCIAS HUMANAS|CIENCIAS SOCIAIS APLICADAS|"
    r"ENGENHARIAS?|LINGUISTICA,?\s*LETRAS E ARTES|MULTIDISCIPLINAR"
    r")(?:::([^;]+))?"
)

# Fallback lexical conservador apenas para os ~4% de registros BDTD sem tag `CNPQ::` explícita
_KEYWORD_FALLBACK: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Ciências da Saúde",
        ("MEDICINA", "ENFERMAGEM", "ODONTOLOGIA", "FARMACIA", "SAUDE", "CLINICA", "EPIDEMIOLOG"),
    ),
    (
        "Engenharias",
        (
            "ENGENHARIA",
            "AUTOMACAO",
            "MECANICA",
            "ELETRICA",
            "ESTRUTURAS",
            "METALURG",
            "PRODUCAO INDUSTRIAL",
        ),
    ),
    (
        "Ciências Exatas e da Terra",
        (
            "MATEMATICA",
            "FISICA",
            "QUIMICA",
            "COMPUTACAO",
            "ALGORITM",
            "ESTATISTICA",
            "GEOLOGIA",
            "ASTRONOMIA",
        ),
    ),
    (
        "Ciências Biológicas",
        ("BIOLOGIA", "GENETICA", "ECOLOGIA", "BOTANICA", "ZOOLOGIA", "MICROBIOLOG", "BIOQUIMIC"),
    ),
    (
        "Ciências Agrárias",
        ("AGRONOMIA", "VETERINARIA", "ZOOTECNIA", "FLORESTAL", "SOLOS", "AGRICULTUR"),
    ),
    (
        "Ciências Sociais Aplicadas",
        (
            "DIREITO",
            "ECONOMIA",
            "ADMINISTRACAO",
            "CONTABIL",
            "COMUNICACAO",
            "JORNALISMO",
            "ARQUITETURA",
            "URBANISMO",
            "SERVICO SOCIAL",
            "TURISMO",
        ),
    ),
    (
        "Linguística, Letras e Artes",
        (
            "LINGUISTICA",
            "LITERATURA",
            "LETRAS",
            "ARTES",
            "MUSICA",
            "TEATRO",
            "CINEMA",
            "TRADUCAO",
            "DISCURSO",
        ),
    ),
    (
        "Ciências Humanas",
        (
            "EDUCACAO",
            "HISTORIA",
            "FILOSOFIA",
            "SOCIOLOGIA",
            "PSICOLOGIA",
            "ANTROPOLOGIA",
            "GEOGRAFIA",
            "CIENCIA POLITICA",
            "TEOLOGIA",
            "PEDAGOG",
        ),
    ),
)


# Periódicos descontinuados/desindexados da lista ativa `scl` cujo ISSN ainda aparece
# em artigos históricos de 2018+ (mapeamento oficial por escopo editorial do periódico).
LEGACY_SCIELO_ISSNS: dict[str, tuple[str, str]] = {
    "2237-2660": ("Linguística, Letras e Artes", "ARTES CENICAS"),
    "0073-4721": ("Ciências Biológicas", "ZOOLOGIA"),
}


def normalize_ascii_upper(text: str) -> str:
    """Remove acentos e normaliza espaços em maiúsculas para casamento determinístico."""
    clean = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", clean).strip().upper()


def map_scielo_area(raw_v441: str) -> str:
    """Mapeia um valor `v441` da ArticleMeta para a Grande Área oficial em pt-BR."""
    key = normalize_ascii_upper(raw_v441)
    if key in _SCIELO_V441_MAP:
        return _SCIELO_V441_MAP[key]
    if key in _CNPQ_MACRO_MAP:
        return _CNPQ_MACRO_MAP[key]
    return "Sem classificação"


def extract_scielo_issn(record_id: str) -> str:
    """Extrai o ISSN (formato `XXXX-XXXX`) do PID SciELO `S0100-40422018...`."""
    rid = (record_id or "").strip()
    if len(rid) >= 10 and rid[0].upper() == "S" and rid[5] == "-":
        return rid[1:10]
    m = re.search(r"(\d{4}-\d{3}[\dXx])", rid)
    return m.group(1).upper() if m else ""


def classify_bdtd_subjects(subjects: str, title: str = "") -> tuple[str, str]:
    """Extrai `(subject_area, subject_subarea)` dos descritores `CNPQ::...` da BDTD."""
    norm_subj = normalize_ascii_upper(subjects)
    m = _CNPQ_PATTERN.search(norm_subj)
    if m:
        raw_macro = re.sub(r"\s+", " ", m.group(1)).replace(" ,", ",")
        area = _CNPQ_MACRO_MAP.get(raw_macro, "Sem classificação")
        sub = (m.group(2) or "").strip()
        if "::" in sub:
            sub = sub.split("::", 1)[0].strip()
        return area, sub

    # Fallback conservador por palavras-chave nos descritores/título (apenas se não houver CNPQ::)
    haystack = f"{norm_subj} {normalize_ascii_upper(title)}"
    for area, keywords in _KEYWORD_FALLBACK:
        for kw in keywords:
            if kw in haystack:
                return area, f"FALLBACK:{kw}"
    return "Sem classificação", ""
