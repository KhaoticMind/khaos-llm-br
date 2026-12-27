"""Extrator limpo de JATS XML (SciELO) para texto estruturado + tabelas Markdown (`curation/`).

Vantagem estrutural do JATS XML sobre PDF:
- `<front>` traz título, autores, periódico, ano, `<license>` explícita e `<abstract>` em `pt`;
- `<body>` (e `<sub-article xml:lang="pt">`) contém APENAS o corpo científico limpo, com
  seções `<sec>`, parágrafos `<p>` e tabelas estruturadas `<table-wrap>` — totalmente
  separado de `<back><ref-list>` (referências ABNT já ficam isoladas por design!);
- Converte tabelas limpas `<table>` em **Markdown real (`| col1 | col2 |`)**, permitindo que
  o modelo aprenda tabelas bem estruturadas durante o pré-treino!
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from curation.licenses import LicenseDecision, classify_record_licenses
from curation.pdf_clean import _compute_pt_ratio, redact_pii

_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


@dataclass(frozen=True)
class JatsCleanResult:
    """Artigo extraído e limpo de um JATS XML do SciELO."""

    license_decision: LicenseDecision
    title: str
    authors: str
    journal: str
    year: str
    text: str
    clean_chars: int
    pt_stopword_ratio: float
    alpha_ratio: float
    num_tables: int
    pii_redactions: int
    reject_reason: str | None = None


def _clean_inline(el: ET.Element) -> str:
    """Extrai texto de um elemento XML preservando separação entre tags inline (`<italic>`)."""
    raw = " ".join(part.strip() for part in el.itertext() if part and part.strip())
    txt = re.sub(r"\s+", " ", raw).strip()
    # Remove espaço espúrio antes de pontuação e após abertura de parêntese/aspas
    txt = re.sub(r"\s+([,.;:!?%)\]])", r"\1", txt)
    txt = re.sub(r"([(\[])\s+", r"\1", txt)
    return txt


def _table_to_markdown(table_el: ET.Element) -> str:
    """Converte uma `<table>` JATS em tabela Markdown limpa (se simples e bem-formada)."""
    rows: list[list[str]] = []
    for tr in table_el.iter("tr"):
        cells = [_clean_inline(c).replace("|", "/") for c in list(tr) if c.tag in ("th", "td")]
        if cells:
            rows.append(cells)
    if len(rows) < 2:
        return ""
    ncols = max(len(r) for r in rows)
    if ncols < 2 or ncols > 10 or len(rows) > 40:
        return ""

    norm_rows = [r + [""] * (ncols - len(r)) for r in rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * ncols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def _extract_body_blocks(body_el: ET.Element) -> tuple[list[str], int]:
    """Percorre `<body>` extraindo títulos de seção, parágrafos e tabelas Markdown."""
    blocks: list[str] = []
    num_tables = 0

    def _walk(node: ET.Element, depth: int = 2) -> None:
        nonlocal num_tables
        for child in node:
            tag = child.tag
            if tag == "sec":
                _walk(child, depth=min(depth + 1, 4))
            elif tag == "title":
                t = _clean_inline(child)
                if t:
                    blocks.append(f"{'#' * depth} {t}")
            elif tag == "p":
                p_txt = _clean_inline(child)
                if len(p_txt) >= 20:
                    blocks.append(p_txt)
            elif tag == "table-wrap":
                tbl = child.find(".//table")
                if tbl is not None:
                    md = _table_to_markdown(tbl)
                    if md:
                        cap = child.find("caption")
                        if cap is not None:
                            cap_txt = _clean_inline(cap)
                            if cap_txt:
                                blocks.append(cap_txt)
                        blocks.append(md)
                        num_tables += 1
            elif tag == "list":
                items = [_clean_inline(li) for li in child.iter("list-item")]
                items = [f"- {it}" for it in items if it]
                if items:
                    blocks.append("\n".join(items))
            elif tag in ("disp-quote", "boxed-text"):
                _walk(child, depth=depth)

    _walk(body_el)
    return blocks, num_tables


def _is_portuguese_lang(lang: str | None) -> bool:
    if not lang:
        return False
    low = lang.strip().lower()
    return low == "pt" or low.startswith("pt-") or low.startswith("pt_")


def _extract_licenses(root: ET.Element) -> LicenseDecision:
    values: list[str] = []
    for lic in root.iter("license"):
        href = lic.attrib.get(_XLINK_HREF)
        if href:
            values.append(href)
        for ext in lic.iter("ext-link"):
            ehref = ext.attrib.get(_XLINK_HREF)
            if ehref:
                values.append(ehref)
        txt = _clean_inline(lic)
        if txt:
            values.append(txt)
    return classify_record_licenses(values)


def parse_scielo_jats(xml_text: str, *, min_clean_chars: int = 1_500) -> JatsCleanResult:
    """Extrai versão em português (artigo principal ou `<sub-article xml:lang='pt'>`)."""
    empty_dec = LicenseDecision(None, None, "xml_invalido")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return JatsCleanResult(
            empty_dec, "", "", "", "", "", 0, 0.0, 0.0, 0, 0, f"erro_xml:{type(exc).__name__}"
        )

    lic_dec = _extract_licenses(root)
    if lic_dec.bucket is None:
        return JatsCleanResult(
            lic_dec, "", "", "", "", "", 0, 0.0, 0.0, 0, 0, f"licenca:{lic_dec.reason}"
        )

    # Metadados gerais do periódico / autores / ano
    journal_el = root.find(".//journal-title")
    journal = _clean_inline(journal_el) if journal_el is not None else ""

    year_el = root.find(".//pub-date/year")
    year = _clean_inline(year_el) if year_el is not None else ""

    author_names: list[str] = []
    for contrib in root.findall(".//article-meta/contrib-group/contrib[@contrib-type='author']"):
        surname = contrib.findtext(".//surname") or ""
        given = contrib.findtext(".//given-names") or ""
        full = f"{given} {surname}".strip()
        if full:
            author_names.append(full)
    authors = "; ".join(author_names)

    # Escolhe nó em português: `<article xml:lang="pt">` ou `<sub-article xml:lang="pt">`
    target_node: ET.Element | None = None
    if _is_portuguese_lang(root.attrib.get(_XML_LANG)):
        target_node = root
    else:
        for sub in root.findall("sub-article"):
            if _is_portuguese_lang(sub.attrib.get(_XML_LANG)):
                target_node = sub
                break

    if target_node is None:
        return JatsCleanResult(
            lic_dec, "", authors, journal, year, "", 0, 0.0, 0.0, 0, 0, "sem_versao_portugues"
        )

    # Título em português
    title = ""
    for t_el in target_node.findall(".//title-group/article-title"):
        t = _clean_inline(t_el)
        if t:
            title = t
            break
    if not title:
        for t_el in root.findall(".//title-group/trans-title-group"):
            if _is_portuguese_lang(t_el.attrib.get(_XML_LANG)):
                tt = t_el.find("trans-title")
                if tt is not None and _clean_inline(tt):
                    title = _clean_inline(tt)
                    break

    # Resumo em português (se presente no nó escolhido ou no front-matter)
    abstract = ""
    for ab in target_node.findall(".//abstract"):
        lang = ab.attrib.get(_XML_LANG)
        if lang is None or _is_portuguese_lang(lang):
            ab_txt = _clean_inline(ab)
            if len(ab_txt) >= 100:
                abstract = ab_txt
                break
    if not abstract:
        for tab in root.findall(".//trans-abstract"):
            if _is_portuguese_lang(tab.attrib.get(_XML_LANG)):
                ab_txt = _clean_inline(tab)
                if len(ab_txt) >= 100:
                    abstract = ab_txt
                    break

    body_el = target_node.find("body")
    if body_el is None:
        return JatsCleanResult(
            lic_dec, title, authors, journal, year, "", 0, 0.0, 0.0, 0, 0, "sem_corpo_body"
        )

    body_blocks, num_tables = _extract_body_blocks(body_el)
    parts: list[str] = []
    if title:
        parts.append(f"# {title}")
    if abstract:
        abstract = re.sub(r"^RESUMO\s*:?\s*", "", abstract, flags=re.IGNORECASE).strip()
        parts.append(f"## Resumo\n{abstract}")
    parts.extend(body_blocks)

    full_text = "\n\n".join(parts).strip()
    full_text, pii_redactions = redact_pii(full_text)
    clean_chars = len(full_text)
    if clean_chars < min_clean_chars:
        return JatsCleanResult(
            lic_dec,
            title,
            authors,
            journal,
            year,
            "",
            clean_chars,
            0.0,
            0.0,
            num_tables,
            pii_redactions,
            "texto_curto_apos_limpeza",
        )

    alpha_ratio = sum(1 for c in full_text if c.isalpha()) / max(clean_chars, 1)
    pt_ratio = _compute_pt_ratio(full_text)
    if alpha_ratio < 0.60:
        return JatsCleanResult(
            lic_dec,
            title,
            authors,
            journal,
            year,
            "",
            clean_chars,
            pt_ratio,
            alpha_ratio,
            num_tables,
            pii_redactions,
            "baixa_razao_alfabetica",
        )
    if pt_ratio < 0.16:
        return JatsCleanResult(
            lic_dec,
            title,
            authors,
            journal,
            year,
            "",
            clean_chars,
            pt_ratio,
            alpha_ratio,
            num_tables,
            pii_redactions,
            "idioma_nao_portugues",
        )

    return JatsCleanResult(
        license_decision=lic_dec,
        title=title,
        authors=authors,
        journal=journal,
        year=year,
        text=full_text,
        clean_chars=clean_chars,
        pt_stopword_ratio=round(pt_ratio, 4),
        alpha_ratio=round(alpha_ratio, 4),
        num_tables=num_tables,
        pii_redactions=pii_redactions,
        reject_reason=None,
    )
