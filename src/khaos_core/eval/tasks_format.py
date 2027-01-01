"""Degrau 4: Suíte Determinística de JSON, Restrições de Formato & Leitura Ancorada (PT-BR).

Avalia utilidade prática imediata sem subjetividade (100% verificável por código Python):
1. **JSON válido + schema exato** (`10` casos): extrair campos estruturados de um texto curto
   em PT-BR e responder em JSON válido com as chaves e valores corretos;
2. **Leitura ancorada (RAG curto, `10` casos):** responder uma pergunta factual cuja resposta
   está literalmente no parágrafo fornecido (e recusar / responder `"não consta"` quando ausente);
3. **Restrições determinísticas de formato (`10` casos):** número exato de itens, resposta em
   uma única palavra/número, caixa alta, lista numerada, comando SQL/Bash de 1 linha.

Mede separadamente modelos `base` vs. `SFT` (via `--chat-format`).
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from khaos_core.eval.protocol import GenerateConfig, ModelBackend, TaskResult


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return " ".join(s.lower().strip().split())


def _extract_json_obj(text: str) -> dict | None:
    """Extrai primeiro objeto JSON `{...}` da resposta (tolerando bloco ```json```)."""
    s = text.strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


@dataclass(frozen=True)
class FormatCase:
    case_id: str
    category: str  # "json" | "rag" | "constraint"
    prompt: str
    check: Callable[[str], tuple[bool, bool]]  # (format_ok, content_ok)


def _make_json_checker(required_keys: tuple[str, ...], expected_sub: dict[str, str]):
    def _check(out: str) -> tuple[bool, bool]:
        obj = _extract_json_obj(out)
        if obj is None:
            return False, False
        keys_ok = all(k in obj for k in required_keys)
        if not keys_ok:
            return True, False
        val_ok = all(_norm(v) in _norm(str(obj[k])) for k, v in expected_sub.items())
        return True, val_ok

    return _check


def _make_contains_checker(expected_any: tuple[str, ...], *, max_chars: int = 160):
    def _check(out: str) -> tuple[bool, bool]:
        clean = out.strip()
        fmt_ok = 0 < len(clean) <= max_chars
        n_out = _norm(clean)
        content_ok = any(_norm(e) in n_out for e in expected_any)
        return fmt_ok, content_ok

    return _check


def build_format_cases() -> list[FormatCase]:
    """Retorna 30 casos determinísticos em PT-BR (10 JSON, 10 RAG curto, 10 restrições)."""
    cases: list[FormatCase] = [
        # --- 10 casos JSON + schema ---
        FormatCase(
            "json_01",
            "json",
            'Texto: "A biblioteca Khaos foi lançada em 2026 em Curitiba."\n'
            'Extraia em JSON válido com as chaves "projeto", "ano" e "cidade".\nJSON:',
            _make_json_checker(
                ("projeto", "ano", "cidade"),
                {"projeto": "khaos", "ano": "2026", "cidade": "curitiba"},
            ),
        ),
        FormatCase(
            "json_02",
            "json",
            'Texto: "Maria comprou 3 livros por 120 reais."\n'
            'Retorne apenas um JSON válido com as chaves "pessoa", "quantidade" e "valor".\nJSON:',
            _make_json_checker(
                ("pessoa", "quantidade", "valor"),
                {"pessoa": "maria", "quantidade": "3", "valor": "120"},
            ),
        ),
        FormatCase(
            "json_03",
            "json",
            'Texto: "O servidor principal usa Linux Debian com 32 GB de RAM."\n'
            'Retorne um JSON válido com as chaves "sistema" e "ram_gb".\nJSON:',
            _make_json_checker(("sistema", "ram_gb"), {"sistema": "debian", "ram_gb": "32"}),
        ),
        FormatCase(
            "json_04",
            "json",
            'Texto: "O voo 4520 sai de São Paulo para Recife às 14h30."\n'
            'Retorne um JSON válido com as chaves "voo", "origem" e "destino".\nJSON:',
            _make_json_checker(
                ("voo", "origem", "destino"),
                {"voo": "4520", "origem": "sao paulo", "destino": "recife"},
            ),
        ),
        FormatCase(
            "json_05",
            "json",
            'Texto: "O cliente João Silva abriu o chamado #891 com prioridade alta."\n'
            'Retorne um JSON válido com as chaves "cliente", "chamado" e "prioridade".\nJSON:',
            _make_json_checker(
                ("cliente", "chamado", "prioridade"),
                {"cliente": "joao", "chamado": "891", "prioridade": "alta"},
            ),
        ),
        FormatCase(
            "json_06",
            "json",
            'Texto: "A temperatura máxima em Manaus será de 34 graus e a mínima de 24 graus."\n'
            'Retorne um JSON válido com as chaves "cidade", "maxima" e "minima".\nJSON:',
            _make_json_checker(
                ("cidade", "maxima", "minima"), {"cidade": "manaus", "maxima": "34", "minima": "24"}
            ),
        ),
        FormatCase(
            "json_07",
            "json",
            'Texto: "O artigo de Ana Costa sobre redes neurais foi publicado na revista SciELO."\n'
            'Retorne um JSON válido com as chaves "autora", "tema" e "revista".\nJSON:',
            _make_json_checker(
                ("autora", "tema", "revista"), {"autora": "ana costa", "revista": "scielo"}
            ),
        ),
        FormatCase(
            "json_08",
            "json",
            'Texto: "O arquivo vendas.csv possui 1500 linhas e codificação UTF-8."\n'
            'Retorne um JSON válido com as chaves "arquivo", "linhas" e "encoding".\nJSON:',
            _make_json_checker(
                ("arquivo", "linhas", "encoding"),
                {"arquivo": "vendas.csv", "linhas": "1500", "encoding": "utf-8"},
            ),
        ),
        FormatCase(
            "json_09",
            "json",
            'Texto: "O curso de Python básico tem duração de 40 horas e nível iniciante."\n'
            'Retorne um JSON válido com as chaves "linguagem", "horas" e "nivel".\nJSON:',
            _make_json_checker(
                ("linguagem", "horas", "nivel"),
                {"linguagem": "python", "horas": "40", "nivel": "iniciante"},
            ),
        ),
        FormatCase(
            "json_10",
            "json",
            'Texto: "A loja Horizonte funciona de segunda a sexta na Rua das Flores, 55."\n'
            'Retorne um JSON válido com as chaves "loja" e "numero".\nJSON:',
            _make_json_checker(("loja", "numero"), {"loja": "horizonte", "numero": "55"}),
        ),
        # --- 10 casos RAG curto / leitura ancorada ---
        FormatCase(
            "rag_01",
            "rag",
            'Contexto: "O projeto Aurora começou em março de 2024 sob coordenação '
            'da Dra. Helena."\n'
            "Pergunta: Quem coordena o projeto Aurora? Responda de forma curta.\nResposta:",
            _make_contains_checker(("helena",)),
        ),
        FormatCase(
            "rag_02",
            "rag",
            'Contexto: "A ponte Rio-Niterói tem extensão aproximada de 13,29 quilômetros."\n'
            "Pergunta: Qual é a extensão aproximada da ponte Rio-Niterói?\nResposta:",
            _make_contains_checker(("13,29", "13.29")),
        ),
        FormatCase(
            "rag_03",
            "rag",
            'Contexto: "Na receita do pão de queijo mineiro, usa-se polvilho azedo, '
            'ovos, leite, óleo e queijo minas."\n'
            "Pergunta: Qual tipo de polvilho é citado no texto?\nResposta:",
            _make_contains_checker(("polvilho azedo", "azedo")),
        ),
        FormatCase(
            "rag_04",
            "rag",
            'Contexto: "O sensor B7 opera em 3,3 volts e envia pacotes a cada 5 segundos."\n'
            "Pergunta: Com que frequência o sensor B7 envia pacotes?\nResposta:",
            _make_contains_checker(("5 segundos", "cinco segundos")),
        ),
        FormatCase(
            "rag_05",
            "rag",
            'Contexto: "O museu abre de terça a domingo, das 9h às 17h. '
            'Às segundas fica fechado para manutenção."\n'
            "Pergunta: Em que dia da semana o museu fecha para manutenção?\nResposta:",
            _make_contains_checker(("segunda",)),
        ),
        FormatCase(
            "rag_06",
            "rag",
            'Contexto: "O pacote ruff verifica estilo de código Python em milissegundos."\n'
            "Pergunta: Para qual linguagem de programação o ruff foi citado no texto?\nResposta:",
            _make_contains_checker(("python",)),
        ),
        FormatCase(
            "rag_07",
            "rag",
            'Contexto: "A fazenda Santa Luzia produz café arábica em altitude de 1.100 metros."\n'
            "Pergunta: Qual variedade de café a fazenda produz?\nResposta:",
            _make_contains_checker(("arabica",)),
        ),
        FormatCase(
            "rag_08",
            "rag",
            'Contexto: "O prazo para envio da proposta termina no dia 18 de novembro."\n'
            "Pergunta: Qual é a data limite mencionada no contexto?\nResposta:",
            _make_contains_checker(("18 de novembro",)),
        ),
        FormatCase(
            "rag_09",
            "rag",
            'Contexto: "O time de engenharia adotou PostgreSQL como banco relacional '
            'e Redis para cache."\n'
            "Pergunta: Qual ferramenta foi adotada para cache?\nResposta:",
            _make_contains_checker(("redis",)),
        ),
        FormatCase(
            "rag_10",
            "rag",
            'Contexto: "O relatório financeiro de 2025 aponta lucro líquido de '
            '4 milhões de reais."\n'
            "Pergunta: Qual foi o lucro líquido informado no texto?\nResposta:",
            _make_contains_checker(("4 milhoes", "quatro milhoes")),
        ),
        # --- 10 casos de restrições determinísticas de formato + mini CLI/SQL ---
        FormatCase(
            "fmt_01",
            "constraint",
            "Responda apenas com a palavra BRASIL toda em letras maiúsculas, "
            "sem pontuação.\nResposta:",
            lambda o: (o.strip().isupper(), o.strip() == "BRASIL"),
        ),
        FormatCase(
            "fmt_02",
            "constraint",
            "Liste exatamente 3 frutas brasileiras, uma por linha, começando cada "
            "linha com '- '.\nResposta:",
            lambda o: (
                sum(1 for ln in o.strip().splitlines() if ln.strip().startswith("- ")) == 3,
                sum(1 for ln in o.strip().splitlines() if ln.strip().startswith("- ")) == 3,
            ),
        ),
        FormatCase(
            "fmt_03",
            "constraint",
            "Qual é o resultado de 15 + 27? Responda apenas com o número.\nResposta:",
            lambda o: (bool(re.fullmatch(r"\d+", o.strip())), o.strip() == "42"),
        ),
        FormatCase(
            "fmt_04",
            "constraint",
            "Responda apenas SIM ou NAO: o número 8 é par?\nResposta:",
            lambda o: (_norm(o) in ("sim", "nao"), _norm(o) == "sim"),
        ),
        FormatCase(
            "fmt_05",
            "constraint",
            "Responda apenas SIM ou NAO: o número 9 é par?\nResposta:",
            lambda o: (_norm(o) in ("sim", "nao"), _norm(o) == "nao"),
        ),
        FormatCase(
            "fmt_06",
            "constraint",
            "Escreva uma lista numerada de 1 a 3 com cores primárias (1., 2., 3.).\nResposta:",
            lambda o: (
                all(f"{k}." in o for k in (1, 2, 3)),
                all(f"{k}." in o for k in (1, 2, 3)),
            ),
        ),
        FormatCase(
            "fmt_07",
            "constraint",
            "Qual comando Bash lista os arquivos do diretório atual? "
            "Responda apenas o comando.\nComando:",
            lambda o: (len(o.strip().splitlines()) == 1, o.strip().startswith("ls")),
        ),
        FormatCase(
            "fmt_08",
            "constraint",
            "Escreva uma consulta SQL em uma única linha para selecionar todas "
            "as colunas da tabela usuarios.\nSQL:",
            lambda o: (
                len(o.strip().splitlines()) == 1,
                "select" in o.lower()
                and "*" in o
                and "from" in o.lower()
                and "usuarios" in o.lower(),
            ),
        ),
        FormatCase(
            "fmt_09",
            "constraint",
            "Qual comando Git mostra o status atual do repositório? "
            "Responda apenas o comando.\nComando:",
            lambda o: (len(o.strip().splitlines()) == 1, "git status" in o.lower()),
        ),
        FormatCase(
            "fmt_10",
            "constraint",
            "Responda com exatamente 3 palavras separadas por vírgula: "
            "vermelho, verde, azul.\nResposta:",
            lambda o: (
                len([p for p in o.strip().split(",") if p.strip()]) == 3,
                all(c in _norm(o) for c in ("vermelho", "verde", "azul")),
            ),
        ),
    ]
    return cases


def eval_format_constraints_pt(
    backend: ModelBackend,
    *,
    max_items: int | None = None,
    use_chat_format: bool = False,
) -> TaskResult:
    """Degrau 4: Avalia 30 tarefas determinísticas de JSON, RAG curto e restrições em PT-BR."""
    t0 = time.perf_counter()
    cases = build_format_cases()
    if max_items is not None:
        cases = cases[:max_items]

    by_cat: dict[str, dict[str, int]] = {
        "json": {"n": 0, "fmt": 0, "ok": 0},
        "rag": {"n": 0, "fmt": 0, "ok": 0},
        "constraint": {"n": 0, "fmt": 0, "ok": 0},
    }
    gen_cfg = GenerateConfig(
        max_new_tokens=96,
        temperature=0.0,
        stop=("\n\nTexto:", "\n\nContexto:", "\n\nPergunta:"),
        use_chat_format=use_chat_format,
    )

    for case in cases:
        out = backend.generate(case.prompt, gen_cfg)
        fmt_ok, content_ok = case.check(out)
        bucket = by_cat[case.category]
        bucket["n"] += 1
        if fmt_ok:
            bucket["fmt"] += 1
        if fmt_ok and content_ok:
            bucket["ok"] += 1

    total_n = len(cases)
    total_fmt = sum(v["fmt"] for v in by_cat.values())
    total_ok = sum(v["ok"] for v in by_cat.values())

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 2)

    return TaskResult(
        task_id="format_constraints_pt",
        tier=4,
        status="ok",
        metrics={
            "n": total_n,
            "overall_pass_pct": _pct(total_ok, total_n),
            "overall_format_pct": _pct(total_fmt, total_n),
            "json_valid_pct": _pct(by_cat["json"]["fmt"], by_cat["json"]["n"]),
            "json_exact_pct": _pct(by_cat["json"]["ok"], by_cat["json"]["n"]),
            "rag_acc_pct": _pct(by_cat["rag"]["ok"], by_cat["rag"]["n"]),
            "constraint_pass_pct": _pct(by_cat["constraint"]["ok"], by_cat["constraint"]["n"]),
        },
        details={"by_category": by_cat, "use_chat_format": use_chat_format},
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
