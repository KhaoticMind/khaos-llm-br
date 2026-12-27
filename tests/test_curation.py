"""Testes unitários do módulo de curadoria (`curation/licenses.py` e `curation/pdf_clean.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from curation.jats_clean import parse_scielo_jats  # noqa: E402
from curation.licenses import classify_license_string, classify_record_licenses  # noqa: E402
from curation.pdf_clean import clean_academic_pages, redact_pii  # noqa: E402


def test_license_whitelist_accepts_permissive_buckets() -> None:
    assert classify_license_string("https://creativecommons.org/publicdomain/zero/1.0/").bucket == (
        "public_domain_cc0"
    )
    assert classify_license_string("Domínio Público").bucket == "public_domain_cc0"
    assert classify_license_string("https://creativecommons.org/licenses/by/4.0/").bucket == "cc_by"
    assert classify_license_string("CC BY 3.0").bucket == "cc_by"
    assert (
        classify_license_string("https://creativecommons.org/licenses/by-sa/4.0/").bucket
        == "cc_by_sa"
    )


def test_license_rejects_nc_nd_and_generic_open_access() -> None:
    for bad in (
        "https://creativecommons.org/licenses/by-nc/4.0/",
        "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        "https://creativecommons.org/licenses/by-nd/4.0/",
        "info:eu-repo/semantics/openAccess",
        "All rights reserved",
        "",
    ):
        assert classify_license_string(bad).bucket is None, f"Deveria rejeitar: {bad!r}"


def test_record_license_mixed_rules() -> None:
    dec = classify_record_licenses(
        ["info:eu-repo/semantics/openAccess", "https://creativecommons.org/licenses/by/4.0/"]
    )
    assert dec.bucket == "cc_by"

    dec_bad = classify_record_licenses(
        [
            "https://creativecommons.org/licenses/by/4.0/",
            "https://creativecommons.org/licenses/by-nc-nd/4.0/",
        ]
    )
    assert dec_bad.bucket is None

    dec_sa = classify_record_licenses(
        [
            "https://creativecommons.org/licenses/by/4.0/",
            "https://creativecommons.org/licenses/by-sa/4.0/",
        ]
    )
    assert dec_sa.bucket == "cc_by_sa"


def test_clean_academic_pages_removes_headers_toc_english_pages_and_joins_smoothly() -> None:
    english_page = (
        "This scoping review demonstrates that machine learning models exhibit promising "
        "discriminative performance for predicting outcomes across multiple clinical datasets "
        "in international hospitals with external validation and calibration metrics. "
    ) * 4

    pages = [
        # Página 0: sumário (deve ser removida)
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (
                50,
                100,
                500,
                400,
                "SUMÁRIO\n1. Introdução ............. 10\n"
                "2. Método ............... 20\n3. Conclusão ............ 40",
            ),
            (50, 760, 500, 780, "1"),
        ],
        # Página 1: termina no meio de uma frase sem pontuação final + quebra após maiúscula
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (
                50,
                100,
                500,
                650,
                "A presente pesquisa analisa o desenvolvi-\nmento da educação pública no Brasil "
                "usando LightGBM\nserializado e métodos de ensino de Python com base em eventos",
            ),
            (50, 760, 500, 780, "2"),
        ],
        # Página 2: continua a frase da página 1 em minúscula
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (
                50,
                100,
                500,
                650,
                "ou valores computados em tempo de execução para apoiar professores e alunos "
                "nas escolas públicas de diferentes regiões do país com resultados concretos.",
            ),
            (50, 760, 500, 780, "3"),
        ],
        # Página 3: artigo inteiro em inglês (deve ser descartada página a página!)
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (50, 100, 500, 650, english_page),
            (50, 760, 500, 780, "4"),
        ],
        # Página 4: mais corpo em português (variado para não disparar dup_line_ratio)
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (
                50,
                100,
                500,
                650,
                "A análise qualitativa dos dados coletados durante o semestre mostrou melhoria "
                "expressiva na compreensão dos conceitos fundamentais de estatística e lógica "
                "pelos estudantes participantes da oficina prática realizada no laboratório.",
            ),
            (50, 760, 500, 780, "5"),
        ],
        # Página 5: REFERÊNCIAS nos últimos 45% -> trunca!
        [
            (50, 20, 500, 40, "UNIVERSIDADE EXEMPLO - DISSERTAÇÃO"),
            (50, 100, 500, 650, "REFERÊNCIAS BIBLIOGRÁFICAS\nSILVA, J. Livro de teste. 2020."),
            (50, 760, 500, 780, "6"),
        ],
    ]
    heights = [800.0] * len(pages)

    res = clean_academic_pages(pages, heights, min_clean_chars=300)
    assert res.reject_reason is None
    assert res.truncated_at_refs is True
    assert res.dropped_non_pt_pages == 1
    assert "UNIVERSIDADE EXEMPLO" not in res.text
    assert "SUMÁRIO" not in res.text
    assert "SILVA, J." not in res.text
    assert "scoping review" not in res.text
    assert "desenvolvimento" in res.text
    assert "LightGBM serializado" in res.text
    assert "com base em eventos ou valores computados" in res.text


def test_in_text_license_contradiction_guard_rejects_pdf() -> None:
    pages = [
        [
            (
                50,
                100,
                500,
                300,
                "É expressamente proibida a comercialização deste documento, "
                "tanto em versão impressa como eletrônica.",
            )
        ],
        [(50, 100, 500, 600, "Texto longo em português sobre educação no Brasil. " * 30)],
    ]
    res = clean_academic_pages(pages, [800.0, 800.0], min_clean_chars=100)
    assert res.reject_reason == "restricao_comercial_no_texto_pdf"


def test_drops_broken_tables_captions_and_joins_prepositions() -> None:
    broken_table = "\n".join(
        [">100", "N.A.", "76,3 ± 7,6", "1,3", ">100", "23,6 ± 0,1", "0,9", "19,5 ± 1,7"]
    )
    body = (
        "Dissertação apresentada ao Programa da\nUniversidade Federal em rendimentos de\n"
        "80 a 95% com análise de\nRessonância Magnética Nuclear no Brasil.\n"
        "Figura 17 - Menu numérico de navegação\n"
        "Fonte: Captura de tela feita pela autora em 2022.\n"
        f"{broken_table}\n"
        "Os resultados obtidos na pesquisa confirmam que o método proposto funciona bem "
        "para a análise estatística dos dados coletados ao longo do estudo no país."
    )
    res = clean_academic_pages([[(50, 100, 500, 700, body)]], [800.0], min_clean_chars=100)
    assert res.reject_reason is None
    assert "Programa da Universidade" in res.text
    assert "rendimentos de 80 a 95%" in res.text
    assert "análise de Ressonância" in res.text
    assert "Figura 17" not in res.text
    assert "Fonte: Captura" not in res.text
    assert "76,3 ± 7,6" not in res.text


def test_redact_pii_scrubs_contacts_without_touching_issn_or_years() -> None:
    sample = (
        "Contato: pesquisadora@universidade.edu.br, CPF 123.456.789-00, "
        "tel (83) 99876-5432. Publicado em 2024, ISSN 1984-2345, DOI 10.1234/abc."
    )
    cleaned, count = redact_pii(sample)
    assert count == 3
    assert "[EMAIL]" in cleaned and "[CPF]" in cleaned and "[TELEFONE]" in cleaned
    assert "pesquisadora@universidade.edu.br" not in cleaned
    assert "123.456.789-00" not in cleaned
    assert "99876-5432" not in cleaned
    assert "ISSN 1984-2345" in cleaned and "2024" in cleaned


def test_parse_scielo_jats_extracts_pt_subarticle_and_markdown_table() -> None:
    xml = """
    <article xmlns:xlink="http://www.w3.org/1999/xlink" xml:lang="en">
      <front>
        <journal-meta><journal-title>Revista Brasileira de Ciência</journal-title></journal-meta>
        <article-meta>
          <pub-date><year>2024</year></pub-date>
          <permissions>
            <license xlink:href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</license>
          </permissions>
        </article-meta>
      </front>
      <sub-article xml:lang="pt">
        <front-stub>
          <title-group>
            <article-title>Estudo sobre saúde pública no Brasil</article-title>
          </title-group>
        </front-stub>
        <body>
          <sec>
            <title>Resultados</title>
            <p>A pesquisa avaliou o desempenho dos atendimentos na atenção básica em diferentes
            municípios do Brasil ao longo de dois anos, mostrando melhora nos indicadores de saúde
            e redução do tempo de espera para consultas com a equipe multiprofissional.</p>
            <table-wrap>
              <table>
                <tr><th>Região</th><th>Atendimentos</th></tr>
                <tr><td>Nordeste</td><td>1.250</td></tr>
                <tr><td>Sudeste</td><td>2.400</td></tr>
              </table>
            </table-wrap>
          </sec>
        </body>
      </sub-article>
    </article>
    """
    res = parse_scielo_jats(xml, min_clean_chars=150)
    assert res.reject_reason is None
    assert res.license_decision.bucket == "cc_by"
    assert res.num_tables == 1
    assert "| Região | Atendimentos |" in res.text
    assert "| Nordeste | 1.250 |" in res.text
    assert "# Estudo sobre saúde pública no Brasil" in res.text
