"""Extração e limpeza estrutural nível produção de PDFs em pt-BR (`curation/pdf_clean.py`).

Segue princípios gerais inspirados em pipelines de produção (FineWeb / Dolma / Gopher),
sem depender de templates frágeis de uma universidade específica:
1. **Guarda jurídica no texto bruto:** detecta contradições entre metadado aberto e texto
   do PDF (ex.: "proibida a comercialização", "todos os direitos reservados").
2. **Geometria de página (`pymupdf` blocks):** remove cabeçalhos/rodapés repetidos no topo
   (`y0 < 9%`) e base (`y1 > 91%`) em `>= 25%` das páginas, além de números de página.
3. **Filtros estatísticos por página:** descarta páginas com pouco texto alfabético, linhas
   fragmentadas (tabelas/gráficos), sumários pontilhados e páginas inteiramente fora do
   português (`pt_stopword_ratio < 0,08`, mantendo páginas técnicas com código/termos em EN).
4. **Corte de listas pós-textuais:** trunca em `REFERÊNCIAS` / `BIBLIOGRAFIA` nos últimos 45%.
5. **Reconstrução limpa de fluxo:** deshifeniza e une frases quebradas entre linhas (mesmo
   após maiúsculas/números) e **entre viradas de página** sem criar parágrafos artificiais.
6. **Heurísticas Gopher/FineWeb no documento final:** checa corrupção de fonte/encoding,
   excesso de linhas duplicadas (`dup_line_ratio > 0,30`), razão alfabética e idioma pt-BR.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_PT_STOPWORDS = frozenset(
    {
        "de",
        "da",
        "do",
        "das",
        "dos",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "que",
        "para",
        "com",
        "por",
        "uma",
        "um",
        "como",
        "mais",
        "foi",
        "são",
        "não",
        "pelo",
        "pela",
        "entre",
        "sobre",
        "também",
        "este",
        "esta",
        "esse",
        "essa",
        "assim",
        "através",
        "partir",
        "trabalho",
        "pesquisa",
        "estudo",
        "análise",
        "resultados",
    }
)

# Guarda jurídica no texto bruto (primeiras páginas): bloqueia contradições de metadado!
_IN_TEXT_RESTRICTION_RE = re.compile(
    r"(?:"
    r"proibida\s+a\s+comercializa[çc][ãa]o|"
    r"vedada\s+a\s+comercializa[çc][ãa]o|"
    r"proibida\s+a\s+reprodu[çc][ãa]o(?:\s+total\s+ou\s+parcial)?\s+para\s+fins\s+comerciais|"
    r"exclusivamente\s+para\s+fins\s+(?:acad[êe]micos|n[ãa]o\s+comerciais)|"
    r"todos\s+os\s+direitos\s+reservados|"
    r"all\s+rights\s+reserved|"
    r"creative\s+commons[^\n]{0,60}(?:by-nc|by-nd|nc-nd|nc-sa)"
    r")",
    re.IGNORECASE,
)

_TOC_LINE_RE = re.compile(r"[\._·…\s]{4,}\s*\d{1,4}\s*$")
_ONLY_PAGE_NUM_RE = re.compile(r"^\s*(?:p(?:ág\.?|agina)?\s*)?\d{1,4}\s*$", re.IGNORECASE)
_CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")

_POST_TEXT_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s*)?(?:"
    r"REFER[ÊE]NCIAS(?:\s+BIBLIOGR[ÁA]FICAS)?|"
    r"BIBLIOGRAFIA(?:\s+CONSULTADA)?|"
    r"AP[ÊE]NDICES?|"
    r"ANEXOS?"
    r")\s*$",
    re.IGNORECASE,
)

_FRONT_MATTER_MARKERS = (
    "ficha catalográfica",
    "catalogação na publicação",
    "catalogação na fonte",
    "banca examinadora",
    "folha de aprovação",
    "termo de aprovação",
    "lista de figuras",
    "lista de tabelas",
    "lista de quadros",
    "lista de abreviaturas",
    "lista de siglas",
    "lista de símbolos",
    "sumário",
)

# Anonimização conservadora de PII (FineWeb / Dolma): evita falsos positivos em ISSN/DOI/datas
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_BR_PHONE_RE = re.compile(r"(?:\+55\s*)?\(\d{2}\)\s*9?\d{4}-\d{4}\b")

# Legendas órfãs de figuras/tabelas inexistentes no texto e linhas "Fonte: ..."
_CAPTION_LINE_RE = re.compile(
    r"^\s*(?:(?:Figura|Tabela|Quadro|Esquema|Gr[áa]fico|Imagem|Foto)\s+\d+\s*[:–—\-.]|"
    r"Fonte\s*:)",
    re.IGNORECASE,
)

# Artefato de texto justificado em coluna estreita: "F a c u l d a d e"
_SPACED_LETTERS_RE = re.compile(r"(?:(?<=\s)|^)(?:[A-Za-zÀ-ÿ]\s){4,}[A-Za-zÀ-ÿ](?=\s|$)")

# Deshifenização e reconstrução de linha (inclui maiúsculas/números e preposições no fim da linha)
_DEHYPHEN_RE = re.compile(r"([A-Za-zÀ-ÿ])-\n([a-záéíóúâêôãõç])")
_CHEM_HYPHEN_RE = re.compile(r"([0-9A-Za-zÀ-ÿ])-\n([a-záéíóúâêôãõç])")
_MID_SENTENCE_WRAP_RE = re.compile(r"([A-Za-zÀ-ÿ0-9,;:\)\]])\n([a-záéíóúâêôãõç])")
_CONNECTOR_WRAP_RE = re.compile(
    r"(\b(?:de|da|do|das|dos|em|na|no|nas|nos|ao|aos|à|às|a|o|as|os|e|ou|por|para|com|"
    r"que|um|uma|pelo|pela|entre|sobre|como)|[,;\(])\n([A-Za-zÀ-ÿ0-9])",
    re.IGNORECASE,
)
_TERMINAL_PUNCT = (".", "!", "?", ":", '"', "”", "»")


@dataclass(frozen=True)
class PdfCleanResult:
    """Texto limpo e métricas diagnósticas nível produção de um PDF."""

    text: str
    num_pages: int
    kept_pages: int
    raw_chars: int
    clean_chars: int
    pt_stopword_ratio: float
    alpha_ratio: float
    truncated_at_refs: bool
    dup_line_ratio: float = 0.0
    dropped_non_pt_pages: int = 0
    pii_redactions: int = 0
    reject_reason: str | None = None


def redact_pii(text: str) -> tuple[str, int]:
    """Anonimiza PII explícito em português (e-mails, CPF formatado e telefones BR com DDD)."""
    total = 0
    text, n = _EMAIL_RE.subn("[EMAIL]", text)
    total += n
    text, n = _CPF_RE.subn("[CPF]", text)
    total += n
    text, n = _BR_PHONE_RE.subn("[TELEFONE]", text)
    total += n
    return text, total


def _normalize_line_key(line: str) -> str:
    s = re.sub(r"\d+", "#", line.strip().lower())
    return re.sub(r"\s+", " ", s)


def _compute_pt_ratio(text: str) -> float:
    words = re.findall(r"[a-záéíóúâêôãõç]{2,}", text.lower())
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in _PT_STOPWORDS)
    return hits / len(words)


def _is_front_matter_noise_page(page_text: str, page_idx: int, total_pages: int) -> bool:
    if page_idx > max(15, int(total_pages * 0.25)):
        return False
    low = page_text.lower()
    if any(m in low for m in _FRONT_MATTER_MARKERS):
        if "resumo" in low and len(page_text) > 1_000:
            return False
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        toc_hits = sum(1 for ln in lines if _TOC_LINE_RE.search(ln))
        if toc_hits >= 3 or len(page_text) < 2_200:
            return True
    return False


def _is_noisy_page(page_text: str) -> bool:
    stripped = page_text.strip()
    if len(stripped) < 120:
        return True
    alpha = sum(1 for ch in stripped if ch.isalpha())
    if alpha / max(len(stripped), 1) < 0.50:
        return True
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if not lines:
        return True
    avg_line_len = sum(len(ln) for ln in lines) / len(lines)
    if len(lines) >= 12 and avg_line_len < 18.0:
        return True
    return False


def _fix_spaced_letters(line: str) -> str:
    """Corrige artefato de justificação extrema ('F a c u l d a d e' -> 'Faculdade')."""
    if not _SPACED_LETTERS_RE.search(line):
        return line
    # Se quase toda a linha é letras espaçadas, remove espaços simples internos preservando duplos
    tokens = line.split(" ")
    single_alpha = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
    if len(tokens) >= 6 and single_alpha / len(tokens) >= 0.70:
        return re.sub(r"(?<=[A-Za-zÀ-ÿ]) (?=[A-Za-zÀ-ÿ](?: |$))", "", line)
    return line


def _drop_broken_table_runs(lines: list[str]) -> list[str]:
    """Remove blocos de tabelas desmontadas em colunas verticais (>= 6 linhas curtas numéricas)."""
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if len(lines[i]) < 26 and "|" not in lines[i]:
            j = i
            while j < n and len(lines[j]) < 26 and "|" not in lines[j]:
                j += 1
            run = lines[i:j]
            if len(run) >= 6:
                joined = " ".join(run)
                alpha_ratio = sum(1 for c in joined if c.isalpha()) / max(len(joined), 1)
                avg_len = sum(len(x) for x in run) / len(run)
                if alpha_ratio < 0.55 or avg_len <= 11.0:
                    i = j
                    continue
            out.extend(run)
            i = j
        else:
            out.append(lines[i])
            i += 1
    return out


def _join_pages_smoothly(pages: list[str]) -> str:
    """Une páginas preservando parágrafos reais e emendando frases que cruzam quebra de página."""
    if not pages:
        return ""
    out: list[str] = [pages[0].strip()]
    for nxt_raw in pages[1:]:
        nxt = nxt_raw.strip()
        if not nxt:
            continue
        prev = out[-1]
        first_char = nxt[0]
        if prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and first_char.islower():
            out[-1] = prev[:-1] + nxt
        elif not prev.endswith(_TERMINAL_PUNCT) and first_char.islower():
            out[-1] = prev + " " + nxt
        else:
            out.append(nxt)
    return "\n\n".join(out)


def clean_academic_pages(
    pages_blocks: list[list[tuple[float, float, float, float, str]]],
    page_heights: list[float],
    *,
    min_clean_chars: int = 3_000,
    check_in_text_license: bool = True,
) -> PdfCleanResult:
    """Limpa blocos extraídos de páginas PDF (`(x0, y0, x1, y1, text)` por página)."""
    num_pages = len(pages_blocks)
    if num_pages == 0:
        return PdfCleanResult("", 0, 0, 0, 0, 0.0, 0.0, False, reject_reason="pdf_sem_paginas")

    # 1) Guarda jurídica nas primeiras 8 páginas + últimos 2 (onde fichas/copyright costumam viver)
    raw_chars = 0
    edge_counter: Counter[str] = Counter()
    front_scan_chunks: list[str] = []

    for idx, (blocks, h) in enumerate(zip(pages_blocks, page_heights, strict=True)):
        seen_in_page: set[str] = set()
        h_safe = max(h, 1.0)
        for _x0, y0, _x1, y1, txt in blocks:
            raw_chars += len(txt)
            if idx < 8 or idx >= num_pages - 2:
                front_scan_chunks.append(txt)
            if y0 < 0.09 * h_safe or y1 > 0.91 * h_safe:
                for ln in txt.splitlines():
                    key = _normalize_line_key(ln)
                    if key and len(key) <= 120:
                        seen_in_page.add(key)
        for key in seen_in_page:
            edge_counter[key] += 1

    if check_in_text_license:
        license_scan = unicodedata.normalize("NFKC", "\n".join(front_scan_chunks))
        if _IN_TEXT_RESTRICTION_RE.search(license_scan):
            return PdfCleanResult(
                "",
                num_pages,
                0,
                raw_chars,
                0,
                0.0,
                0.0,
                False,
                reject_reason="restricao_comercial_no_texto_pdf",
            )

    if num_pages >= 5 and (raw_chars / num_pages) < 180:
        return PdfCleanResult(
            "", num_pages, 0, raw_chars, 0, 0.0, 0.0, False, reject_reason="pdf_escaneado_sem_texto"
        )

    min_repeat = max(3, int(num_pages * 0.25))
    repeated_edges = {k for k, cnt in edge_counter.items() if cnt >= min_repeat}

    # 2) Filtra blocos e páginas (geometria + qualidade estatística + idioma por página)
    cleaned_pages: list[str] = []
    truncated_at_refs = False
    dropped_non_pt = 0
    refs_cutoff_start = int(num_pages * 0.55)

    for page_idx, (blocks, h) in enumerate(zip(pages_blocks, page_heights, strict=True)):
        h_safe = max(h, 1.0)
        ordered = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

        page_lines: list[str] = []
        hit_refs_here = False
        for _x0, y0, _x1, y1, txt in ordered:
            is_edge = y0 < 0.09 * h_safe or y1 > 0.91 * h_safe
            for raw_ln in txt.splitlines():
                ln = unicodedata.normalize("NFKC", raw_ln).strip()
                if not ln:
                    continue
                if _ONLY_PAGE_NUM_RE.match(ln) or _TOC_LINE_RE.search(ln):
                    continue
                if _CAPTION_LINE_RE.match(ln):
                    continue
                if is_edge and _normalize_line_key(ln) in repeated_edges:
                    continue
                if page_idx >= refs_cutoff_start and _POST_TEXT_HEADING_RE.match(ln):
                    hit_refs_here = True
                    break
                page_lines.append(_fix_spaced_letters(ln))
            if hit_refs_here:
                break

        page_lines = _drop_broken_table_runs(page_lines)
        page_text = "\n".join(page_lines)
        if page_text and not _is_front_matter_noise_page(page_text, page_idx, num_pages):
            if not _is_noisy_page(page_text):
                # Filtro folgado de idioma por página: preserva termos/código EN, corta páginas
                # inteiras em outro idioma (ex.: ABSTRACT longo ou artigo em inglês anexado).
                if len(page_text) >= 400 and _compute_pt_ratio(page_text) < 0.08:
                    dropped_non_pt += 1
                else:
                    cleaned_pages.append(page_text)

        if hit_refs_here:
            truncated_at_refs = True
            break

    # 3) Reconstrução limpa dentro e entre páginas
    full_text = _join_pages_smoothly(cleaned_pages)
    full_text = _DEHYPHEN_RE.sub(r"\1\2", full_text)
    full_text = _CHEM_HYPHEN_RE.sub(r"\1-\2", full_text)
    full_text = _MID_SENTENCE_WRAP_RE.sub(r"\1 \2", full_text)
    full_text = _CONNECTOR_WRAP_RE.sub(r"\1 \2", full_text)
    full_text = re.sub(r"[ \t]{2,}", " ", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip()
    full_text, pii_redactions = redact_pii(full_text)

    clean_chars = len(full_text)
    if clean_chars < min_clean_chars:
        return PdfCleanResult(
            "",
            num_pages,
            len(cleaned_pages),
            raw_chars,
            clean_chars,
            0.0,
            0.0,
            truncated_at_refs,
            dropped_non_pt_pages=dropped_non_pt,
            reject_reason="texto_curto_apos_limpeza",
        )

    # 4) Corrupção de fonte/encoding
    bad_chars = full_text.count("\ufffd") + len(_CID_ARTIFACT_RE.findall(full_text)) * 5
    if bad_chars / max(clean_chars, 1) > 0.005:
        return PdfCleanResult(
            "",
            num_pages,
            len(cleaned_pages),
            raw_chars,
            clean_chars,
            0.0,
            0.0,
            truncated_at_refs,
            dropped_non_pt_pages=dropped_non_pt,
            reject_reason="encoding_ou_fonte_corrompida",
        )

    # 5) Heurísticas Gopher/FineWeb de qualidade do documento
    non_empty_lines = [ln.strip().lower() for ln in full_text.splitlines() if len(ln.strip()) >= 15]
    dup_line_ratio = (
        1.0 - (len(set(non_empty_lines)) / len(non_empty_lines)) if non_empty_lines else 0.0
    )
    alpha_ratio = sum(1 for c in full_text if c.isalpha()) / max(clean_chars, 1)
    pt_ratio = _compute_pt_ratio(full_text)

    if dup_line_ratio > 0.30:
        return PdfCleanResult(
            "",
            num_pages,
            len(cleaned_pages),
            raw_chars,
            clean_chars,
            pt_ratio,
            alpha_ratio,
            truncated_at_refs,
            dup_line_ratio=round(dup_line_ratio, 4),
            dropped_non_pt_pages=dropped_non_pt,
            reject_reason="excesso_linhas_duplicadas",
        )
    if alpha_ratio < 0.65:
        return PdfCleanResult(
            "",
            num_pages,
            len(cleaned_pages),
            raw_chars,
            clean_chars,
            pt_ratio,
            alpha_ratio,
            truncated_at_refs,
            dup_line_ratio=round(dup_line_ratio, 4),
            dropped_non_pt_pages=dropped_non_pt,
            reject_reason="baixa_razao_alfabetica",
        )
    if pt_ratio < 0.16:
        return PdfCleanResult(
            "",
            num_pages,
            len(cleaned_pages),
            raw_chars,
            clean_chars,
            pt_ratio,
            alpha_ratio,
            truncated_at_refs,
            dup_line_ratio=round(dup_line_ratio, 4),
            dropped_non_pt_pages=dropped_non_pt,
            reject_reason="idioma_nao_portugues",
        )

    return PdfCleanResult(
        text=full_text,
        num_pages=num_pages,
        kept_pages=len(cleaned_pages),
        raw_chars=raw_chars,
        clean_chars=clean_chars,
        pt_stopword_ratio=round(pt_ratio, 4),
        alpha_ratio=round(alpha_ratio, 4),
        truncated_at_refs=truncated_at_refs,
        dup_line_ratio=round(dup_line_ratio, 4),
        dropped_non_pt_pages=dropped_non_pt,
        pii_redactions=pii_redactions,
        reject_reason=None,
    )


def extract_and_clean_pdf(pdf_bytes: bytes, *, min_clean_chars: int = 3_000) -> PdfCleanResult:
    """Abre um PDF em memória via `pymupdf` e aplica `clean_academic_pages`."""
    import pymupdf

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return PdfCleanResult(
            "", 0, 0, 0, 0, 0.0, 0.0, False, reject_reason=f"erro_abrir_pdf:{type(exc).__name__}"
        )

    pages_blocks: list[list[tuple[float, float, float, float, str]]] = []
    page_heights: list[float] = []
    try:
        for page in doc:
            page_heights.append(float(page.rect.height))
            blocks: list[tuple[float, float, float, float, str]] = []
            for blk in page.get_text("blocks"):
                # blk = (x0, y0, x1, y1, text, block_no, block_type); block_type == 0 é texto
                if blk[6] == 0 and isinstance(blk[4], str) and blk[4].strip():
                    blocks.append(
                        (float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), blk[4])
                    )
            pages_blocks.append(blocks)
    finally:
        doc.close()

    return clean_academic_pages(pages_blocks, page_heights, min_clean_chars=min_clean_chars)


def extract_and_clean_pdf_file(pdf_path: Path, *, min_clean_chars: int = 3_000) -> PdfCleanResult:
    """Versão conveniência que lê de arquivo em disco."""
    return extract_and_clean_pdf(pdf_path.read_bytes(), min_clean_chars=min_clean_chars)
