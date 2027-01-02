#!/usr/bin/env python3
"""Gerador sintético verificado v2.1 da `Khaos-v2` (5 trilhas, 50+ fraseamentos, 100% verificado).

Consome servidor HTTP padrão OpenAI local (`Qwen4-35B-A3B` via `start-qwen4.sh` com
`--max-context 8192 --reasoning-effort low` e `MAX_RUNNING=4`) em stdlib puro:

1. **`python` (`python_multiturn`, 104 tópicos, 2 turnos, `budget=512`):**
   Diálogo conversacional em PT-BR + refinamento/caso de borda; ambos os turnos verificados
   em subprocesso Python isolado (`-I`, `2s`), sem meta-leak, `print(` ou duplicatas.
2. **`python_spec` (104 tópicos, especificação direta com assinatura `def ...` + exemplo):**
   Enunciado técnico curto (PT-BR ou misto) com assinatura explícita e exemplo de teste →
   código Python limpo (`50%` direto sem `<|think|>`, `50%` `<|think|>` de 1 frase), verificado
   no sandbox `-I`.
3. **`rag` (`rag_pos` + `rag_neg_sentence_drop`, 52 fraseamentos distintos):**
   Parágrafos PT-BR limpos (priorizando Wikipédia PT), citação literal única em `Fk` +
   negativos *Sentence-Drop* garantidos, alternando `50%` direto / `50%` `<|think|>` curto.
4. **`json` (`json_extract`, 52 domínios × 52 fraseamentos distintos):**
   `60%` textos com todos os campos preenchidos + `40%` com 1 campo ausente (`null`),
   alternando `50%` direto / `50%` `<|think|>` curto; valida `json.loads()`, chaves e fidelidade.
5. **`constraints` (10 famílias de restrições determinísticas em PT-BR × 52 fraseamentos):**
   Lista numerada exata, marcadores exatos, 1 palavra, 1 número, CAIXA ALTA, minúsculas,
   limite de palavras, nº exato de frases, SQL 1 linha e Bash 1 linha — validados em Python.

Todo exemplo aceito passa por trava anti-CJK e descontaminação `13-gram` (7 benchmarks).
"""

# ruff: noqa: E501
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402

from khaos_core.data.dedup import (  # noqa: E402
    _BENCHMARK_SPECS,
    BenchmarkDecontaminator,
    load_excluded_benchmark_texts,
)

# ---------------------------------------------------------------------------
# 1. Cliente OpenAI + parsers + filtros globais
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÀÂÊÔÃÕÇ])")
_DEF_NAME_RE = re.compile(r"^\s*def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.MULTILINE)
_GLUED_WORD_RE = re.compile(r"[a-zà-ÿ][A-ZÀ-Ý]|[a-zà-ÿ][0-9]{2,}|[0-9]{2,}[a-zà-ÿ]{3,}")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")

_PT_PT_MARKERS: tuple[str, ...] = (
    "recolha",
    "secção",
    "ecrã",
    "telemóvel",
    "comboio",
    "autocarro",
    "acção",
    "direcção",
    "perceção",
    "freguesia",
    "concelho",
    "candidatura através",
    "inscreva a sua turma",
)

_THINK_LEAK_MARKERS: tuple[str, ...] = (
    "assert",
    "exercício",
    "exercicio",
    "pedir algo",
    "pedir conversão",
    "pedem ",
    "explicação curta",
    "explicacao curta",
    "sem i/o",
    "sem io",
    "nos testes",
    "de teste",
    "testes rápidos",
    "testes:",
    "respondo com",
    "seção 'o que é'",
    "secao 'o que e'",
)

_CODE_TEST_HELPER_RE = re.compile(
    r"^\s*def\s+(?:test_|testar_|levanta_|assert_|check_)", re.MULTILINE
)


def extract_json_object(raw_text: str) -> dict | None:
    """Extrai o primeiro objeto JSON válido de uma resposta de LLM."""
    text = _THINK_TAG_RE.sub("", raw_text).strip()
    m = _JSON_BLOCK_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    lo = text.find("{")
    hi = text.rfind("}")
    if lo != -1 and hi > lo:
        try:
            obj = json.loads(text[lo : hi + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def extract_tagged_fields(raw_text: str, tags: tuple[str, ...]) -> dict[str, str] | None:
    """Extrai campos delimitados por `<TAG>...</TAG>`."""
    text = _THINK_TAG_RE.sub("", raw_text).strip()
    out: dict[str, str] = {}
    for tag in tags:
        m = re.search(rf"<{tag}>\s*([\s\S]*?)\s*</{tag}>", text, re.IGNORECASE)
        if not m:
            return None
        val = m.group(1).strip()
        if tag in ("CODE", "TESTS") or tag.startswith(("CODE_", "TESTS_")):
            val = re.sub(r"^```(?:python)?\s*", "", val, flags=re.IGNORECASE)
            val = re.sub(r"\s*```$", "", val).strip()
        if not val:
            return None
        out[tag] = val
    return out


def call_openai_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    api_key: str = "EMPTY",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    reasoning_effort: str | None = "low",
    reasoning_budget_tokens: int | None = 256,
    timeout_s: float = 120.0,
) -> str:
    """Chama `/chat/completions` em stdlib puro (compatível com Basalt e llama-server)."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if reasoning_budget_tokens is not None and reasoning_budget_tokens >= 0:
        payload["reasoning_budget_tokens"] = reasoning_budget_tokens

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return str(msg.get("content") or "")


# ---------------------------------------------------------------------------
# 2. Catálogos de 52+ fraseamentos de prompt (JSON, RAG, Python Spec, Constraints)
# ---------------------------------------------------------------------------

# 52 fraseamentos distintos para extração JSON (placeholders: {text}, {keys}, {null_hint})
JSON_PROMPT_TEMPLATES: tuple[str, ...] = (
    'Texto: "{text}"\nRetorne apenas um JSON válido com as chaves {keys}.{null_hint}',
    'Texto: "{text}"\nExtraia em JSON válido com as chaves {keys}.{null_hint}',
    'Texto:\n{text}\n\nDevolva somente um objeto JSON contendo as chaves {keys}.{null_hint}',
    'Extraia do texto abaixo um único JSON válido (sem markdown) com as chaves {keys}.{null_hint}\n\nTexto:\n{text}',
    'Leia o trecho a seguir e responda apenas com um JSON contendo {keys}:{null_hint}\n\n"{text}"',
    'Converta as informações abaixo para JSON estrito usando exatamente as chaves {keys}.{null_hint}\n\n{text}',
    'A partir do texto abaixo, gere apenas o JSON correspondente às chaves {keys}.{null_hint}\n\nTexto:\n{text}',
    'Dados de entrada:\n{text}\n\nFormato de saída: somente JSON válido com as chaves {keys}.{null_hint}',
    'Responda unicamente com um objeto JSON (sem comentários) trazendo os campos {keys}.{null_hint}\n\nTrecho: "{text}"',
    'Estruture o texto seguinte em JSON puro usando as chaves {keys}.{null_hint}\n\n{text}',
    'Preciso extrair os campos {keys} do texto abaixo em formato JSON válido.{null_hint}\n\nTexto: "{text}"',
    'Transforme o relato abaixo em um único objeto JSON com as chaves {keys}.{null_hint}\n\nRelato:\n{text}',
    'Dado o texto:\n"{text}"\nRetorne exclusivamente um JSON com as chaves {keys}.{null_hint}',
    'Analise o texto abaixo e devolva apenas um JSON válido mapeando {keys}.{null_hint}\n\n{text}',
    'Quero um JSON limpo (sem blocos de código nem texto extra) com as chaves {keys} baseado nisto:{null_hint}\n\n{text}',
    'Faça a extração estruturada em JSON das chaves {keys} para o trecho abaixo.{null_hint}\n\nTrecho:\n{text}',
    'Trecho: "{text}"\nResponda só com JSON contendo exatamente as chaves {keys}.{null_hint}',
    'Preencha um objeto JSON com as chaves {keys} usando apenas os fatos do texto abaixo.{null_hint}\n\n{text}',
    'Saída esperada: objeto JSON único com as chaves {keys}.{null_hint}\n\nEntrada:\n{text}',
    'Converta para JSON (sem explicações) mantendo apenas as chaves {keys}.{null_hint}\n\n"{text}"',
    'Com base no parágrafo abaixo, retorne um JSON válido com os campos {keys}.{null_hint}\n\nParágrafo:\n{text}',
    'Retorne somente o JSON com as chaves {keys} extraídas da descrição a seguir.{null_hint}\n\nDescrição:\n{text}',
    'Informação: "{text}"\nDevolva apenas JSON válido com as chaves {keys}.{null_hint}',
    'Gere um objeto JSON estrito com as chaves {keys} a partir dos dados abaixo.{null_hint}\n\n{text}',
    'Sem adicionar markdown ou explicações, extraia em JSON os campos {keys}:{null_hint}\n\n{text}',
    'Mapeie o texto abaixo para um JSON contendo exatamente {keys}.{null_hint}\n\nTexto:\n{text}',
    'Parágrafo:\n{text}\n\nTarefa: extrair em JSON válido as chaves {keys}.{null_hint}',
    'Identifique os valores de {keys} no texto abaixo e responda apenas em JSON.{null_hint}\n\n"{text}"',
    'Crie um JSON válido (somente o objeto) com os campos {keys} retirados do texto abaixo.{null_hint}\n\n{text}',
    'Apenas JSON, por favor — chaves {keys}:{null_hint}\n\nTexto: "{text}"',
    'Registro:\n{text}\n\nRetorne apenas um objeto JSON com as chaves {keys}.{null_hint}',
    'Extraia os dados do registro abaixo para JSON puro com as chaves {keys}.{null_hint}\n\n{text}',
    'Leia:\n"{text}"\n\nAgora devolva somente o JSON com as chaves {keys}.{null_hint}',
    'Organize as informações do texto a seguir em um objeto JSON com as chaves {keys}.{null_hint}\n\n{text}',
    'Quero extrair {keys} do texto abaixo. Responda somente com um JSON válido.{null_hint}\n\n{text}',
    'Nota:\n{text}\n\nExtraia em formato JSON estrito as chaves {keys}.{null_hint}',
    'Devolva um único objeto JSON (sem texto antes ou depois) contendo {keys}.{null_hint}\n\nContexto:\n{text}',
    'Contexto: "{text}"\nProduza apenas um JSON válido com os campos {keys}.{null_hint}',
    'Passe as informações abaixo para um objeto JSON com as chaves {keys}.{null_hint}\n\n{text}',
    'Sua resposta deve ser exclusivamente um JSON com as chaves {keys}.{null_hint}\n\nTexto:\n{text}',
    'Usando o texto a seguir, monte um JSON válido contendo apenas as chaves {keys}.{null_hint}\n\n"{text}"',
    'Extraia somente o JSON correspondente aos campos {keys} do conteúdo abaixo.{null_hint}\n\nConteúdo:\n{text}',
    'Conteúdo:\n{text}\n\nResponda unicamente com JSON contendo {keys}.{null_hint}',
    'Colete os campos {keys} do texto abaixo e entregue em formato JSON válido.{null_hint}\n\n{text}',
    'Texto fonte:\n{text}\n\nSaída JSON (chaves {keys}):{null_hint}',
    'Retorne um objeto JSON válido com as chaves {keys} referente ao texto abaixo.{null_hint}\n\n"{text}"',
    'Converta o trecho abaixo em JSON puro com exatamente as chaves {keys}.{null_hint}\n\n{text}',
    'Resuma os dados abaixo em um único objeto JSON usando as chaves {keys}.{null_hint}\n\nTexto:\n{text}',
    'A partir deste texto: "{text}"\nEntregue apenas um JSON com as chaves {keys}.{null_hint}',
    'Escreva somente o objeto JSON com os campos {keys} extraídos do texto a seguir.{null_hint}\n\n{text}',
    'Documento:\n{text}\n\nExtraia para JSON válido (chaves: {keys}).{null_hint}',
    'Retorne apenas JSON estrito com {keys} conforme o texto abaixo.{null_hint}\n\n{text}',
)

_JSON_NULL_HINTS: tuple[str, ...] = (
    " Use null se algum campo não constar no texto.",
    " Caso alguma informação não apareça, preencha com null.",
    " Campos ausentes devem receber null.",
    " Se um dado não estiver no texto, use null.",
    "",
)

# 52 fraseamentos distintos para RAG ancorado (placeholders: {text}, {question})
RAG_PROMPT_TEMPLATES: tuple[str, ...] = (
    'Com base estritamente no texto abaixo, responda à pergunta. Se não constar no texto, diga "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Leia o texto a seguir e responda apenas com o que está nele (caso contrário, responda "Não consta no texto fornecido.").\n\n"{text}"\n\nPergunta: {question}',
    'Texto:\n{text}\n\nResponda à pergunta usando somente o texto acima. Se a resposta não estiver presente, escreva "Não consta no texto fornecido.".\nPergunta: {question}',
    'Pergunta: {question}\n\nUse exclusivamente o contexto abaixo para responder; se não houver essa informação, diga "Não consta no texto fornecido.".\n\nContexto:\n{text}',
    'Contexto:\n{text}\n\nCom base apenas nesse contexto, responda: {question}\n(Se não constar, responda exatamente: "Não consta no texto fornecido.")',
    'Baseando-se unicamente no trecho abaixo, responda de forma direta. Se não estiver no texto, diga "Não consta no texto fornecido.".\n\nTrecho:\n{text}\n\n{question}',
    'Responda usando só os fatos do parágrafo a seguir (ou diga "Não consta no texto fornecido." se faltar informação).\n\nParágrafo:\n{text}\n\nPergunta: {question}',
    'Trecho: "{text}"\n\nPergunta: {question}\nResponda estritamente pelo trecho; se não constar, escreva "Não consta no texto fornecido.".',
    'Atenção: responda somente com base no texto fornecido. Caso a informação não apareça, responda "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Dado o documento abaixo, responda à questão sem usar conhecimento externo. Se não constar, diga "Não consta no texto fornecido.".\n\nDocumento:\n{text}\n\nQuestão: {question}',
    'Sem inventar dados fora do texto abaixo, responda: {question}\nSe não constar, diga "Não consta no texto fornecido.".\n\nTexto:\n{text}',
    'Texto de referência:\n{text}\n\nPergunta: {question}\nSe a resposta não estiver no texto, responda "Não consta no texto fornecido.".',
    'Consulte apenas o texto a seguir para responder. Se não houver resposta nele, escreva "Não consta no texto fornecido.".\n\n{text}\n\n{question}',
    'Responda de forma concisa usando apenas o texto abaixo (ou "Não consta no texto fornecido." se a informação estiver ausente).\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Questão: {question}\n\nResponda exclusivamente com base neste texto (caso ausente: "Não consta no texto fornecido."):\n{text}',
    'Leia atentamente:\n{text}\n\nAgora responda apenas pelo que leu (ou diga "Não consta no texto fornecido."): {question}',
    'Usando somente o conteúdo fornecido abaixo, responda à pergunta. Se não constar, responda "Não consta no texto fornecido.".\n\nConteúdo:\n{text}\n\nPergunta: {question}',
    'Verifique no texto abaixo a resposta para a pergunta. Não encontrando, responda "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Texto:\n{text}\n\nDiga a resposta para "{question}" usando apenas o texto acima; se não constar, responda "Não consta no texto fornecido.".',
    'A partir exclusivamente do relato abaixo, responda: {question}\nCaso não haja essa informação, responda "Não consta no texto fornecido.".\n\nRelato:\n{text}',
    'Não use informações externas. Com base apenas no texto abaixo, responda (ou diga "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
    'Responda estritamente conforme o texto a seguir. Na ausência da informação, responda "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Pergunta: {question}\nContexto:\n{text}\n\nResponda apenas segundo o contexto; se não constar, escreva "Não consta no texto fornecido.".',
    'Extraia a resposta do texto abaixo sem supor nada além dele. Se não existir no texto, diga "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Com foco total no texto fornecido, responda à pergunta abaixo (se ausente, diga "Não consta no texto fornecido."):\n\nTexto:\n{text}\n\n{question}',
    'Fonte:\n{text}\n\nSegundo a fonte acima, {question}\n(Se a fonte não trouxer essa informação, responda "Não consta no texto fornecido.")',
    'Analise o trecho a seguir e responda de forma fiel. Se não constar no trecho, responda "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Responda à pergunta usando unicamente o texto fornecido; caso contrário, responda "Não consta no texto fornecido.".\n\nPergunta: {question}\n\nTexto:\n{text}',
    'Texto base:\n{text}\n\nPergunta: {question}\nRegra: só responda com o que está no texto base; senão escreva "Não consta no texto fornecido.".',
    'Leia o parágrafo:\n"{text}"\n\nPergunta: {question}\nSe não houver resposta no parágrafo, diga "Não consta no texto fornecido.".',
    'Use apenas o texto abaixo como verdade. Se a pergunta não puder ser respondida por ele, diga "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Base de leitura:\n{text}\n\nResponda: {question}\nSe a informação não constar, responda "Não consta no texto fornecido.".',
    'Apenas com os dados do trecho abaixo, responda (ou diga "Não consta no texto fornecido."):\n\n{text}\n\nQuestão: {question}',
    'Considere somente o texto abaixo para responder à pergunta. Ausente a informação, responda "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Informe a resposta com base estrita no trecho abaixo; se não constar, escreva "Não consta no texto fornecido.".\n\nTrecho:\n{text}\n\nPergunta: {question}',
    'Pergunta sobre o texto: {question}\n\nTexto:\n{text}\n\nSe não constar no texto, responda exatamente "Não consta no texto fornecido.".',
    'Leitura controlada — responda apenas se a informação estiver no texto (senão diga "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
    'Abaixo está um texto. Responda à pergunta apenas com fatos dele; caso não conste, diga "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'Texto fornecido:\n{text}\n\nPergunta: {question}\nNão extrapole o texto; se não constar, diga "Não consta no texto fornecido.".',
    'Responda diretamente usando apenas o parágrafo a seguir (se não constar, responda "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
    'Com base somente no texto a seguir, qual a resposta? Se não estiver lá, diga "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Trecho de consulta:\n{text}\n\nResponda à pergunta: {question}\nCaso não conste no trecho, diga "Não consta no texto fornecido.".',
    'Restrinja sua resposta ao texto abaixo. Se o dado pedido não aparecer, responda "Não consta no texto fornecido.".\n\n{text}\n\nPergunta: {question}',
    'A resposta está no texto abaixo? Se sim, responda de forma curta; se não, diga "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Dado o contexto a seguir, responda sem chutar (se faltar informação, responda "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
    'Pergunta: {question}\n\nResponda olhando somente para este trecho (ou "Não consta no texto fornecido."):\n{text}',
    'Usando estritamente as frases do texto abaixo, responda: {question}\nSe não constar, escreva "Não consta no texto fornecido.".\n\n{text}',
    'Confira no texto abaixo e responda à pergunta. Se não houver menção, diga "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'Material:\n{text}\n\nCom base apenas no material, responda: {question}\nAusente a informação, responda "Não consta no texto fornecido.".',
    'Responda somente pelo que consta no texto abaixo (em caso de ausência, responda "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
    'Leia o texto e responda de forma objetiva; se o texto não responder, escreva "Não consta no texto fornecido.".\n\nTexto:\n{text}\n\nPergunta: {question}',
    'De acordo exclusivamente com o texto a seguir, responda à pergunta (ou diga "Não consta no texto fornecido."):\n\n{text}\n\nPergunta: {question}',
)

# 52 fraseamentos para Python em estilo especificação direta (`python_spec`)
PYTHON_SPEC_TEMPLATES: tuple[str, ...] = (
    "Escreva uma função Python para resolver a tarefa abaixo.\nTarefa: {task}\nExemplo de teste: {example}\nUse exatamente a assinatura: {sig}\nResponda apenas com o código Python.",
    "Implemente em Python a função especificada.\nObjetivo: {task}\nAssinatura obrigatória: {sig}\nExemplo: {example}\nRetorne somente o código Python.",
    "Escreva apenas o código Python da função abaixo.\nAssinatura: {sig}\nDescrição: {task}\nTeste esperado: {example}",
    "Codifique em Python (sem explicações, só código):\nFunção: {sig}\nO que faz: {task}\nExemplo de uso: {example}",
    "Tarefa de programação Python: {task}\nAssinatura: {sig}\nExemplo: {example}\nResponda apenas com a função em Python.",
    "Preciso da função Python pronta abaixo (somente código):\n{sig}\nEspecificação: {task}\nExemplo: {example}",
    "Implemente a função `{sig}` em Python puro.\nRequisito: {task}\nCaso de teste: {example}\nRetorne apenas o código.",
    "Desenvolva em Python:\n- Assinatura: {sig}\n- Tarefa: {task}\n- Exemplo: {example}\nSaída: apenas código Python.",
    "Escreva a função Python `{sig}` que satisfaz: {task}\nExemplo: {example}\nResponda somente com o código.",
    "Crie a função Python abaixo sem texto extra:\nAssinatura: {sig}\nProblema: {task}\nValidação: {example}",
    "Resolva em Python usando exatamente `{sig}`.\nEnunciado: {task}\nExemplo de teste: {example}\nApenas código Python.",
    "Forneça somente o código Python para:\nTarefa: {task}\nAssinatura: {sig}\nExemplo: {example}",
    "Escreva uma função em Python puro:\nAssinatura: {sig}\nDescrição: {task}\nExemplo: {example}\nSem texto fora do código.",
    "Implementação Python solicitada:\n`{sig}` — {task}\nTeste: {example}\nResponda unicamente com o código Python.",
    "Complete a função Python com assinatura `{sig}`:\nObjetivo: {task}\nExemplo: {example}\nRetorne apenas o código.",
    "Escreva a implementação em Python (apenas código) de `{sig}`.\nRegra: {task}\nExemplo: {example}",
    "Preciso somente da definição Python de `{sig}`.\nTarefa: {task}\nExemplo de verificação: {example}",
    "Construa a função Python `{sig}` para: {task}\nExemplo: {example}\nDevolva apenas o código Python.",
    "Em Python, implemente `{sig}` conforme a especificação: {task}\nTeste de exemplo: {example}\nSó o código.",
    "Programa em Python — retorne apenas o código da função.\nAssinatura: {sig}\nDescrição: {task}\nExemplo: {example}",
    "Dado o requisito: {task}\nImplemente exatamente `{sig}` em Python.\nExemplo: {example}\nResponda apenas código.",
    "Escreva a função `{sig}` em Python.\nComportamento esperado: {task}\nExemplo: {example}\nSaída: somente código Python.",
    "Implemente em Python (sem comentários longos, apenas código):\n`{sig}`\nTarefa: {task}\nExemplo: {example}",
    "Faça a função Python `{sig}` que realiza: {task}\nExemplo: {example}\nRetorne exclusivamente o código.",
    "Especificação Python:\nAssinatura: {sig}\nTarefa: {task}\nExemplo: {example}\nResponda apenas com o código Python.",
    "Quero apenas o código Python para a função `{sig}`.\nEla deve: {task}\nExemplo: {example}",
    "Escreva em Python puro a função `{sig}`.\nFinalidade: {task}\nExemplo de teste: {example}\nApenas o código.",
    "Resolva a tarefa abaixo em Python (responda só com código):\nTarefa: {task}\nAssinatura: {sig}\nExemplo: {example}",
    "Implemente `{sig}` em Python sem bibliotecas externas.\nDescrição: {task}\nExemplo: {example}\nApenas código.",
    "Defina a função Python `{sig}`.\nRegra de negócio: {task}\nExemplo: {example}\nRetorne somente o código Python.",
    "Código Python pedido:\nAssinatura: {sig}\nProblema: {task}\nExemplo: {example}\nResponda somente com código.",
    "Escreva somente a função Python `{sig}` para resolver: {task}\nExemplo: {example}",
    "Tarefa Python: {task}\nUse exatamente: {sig}\nTeste exemplo: {example}\nDevolva somente o código.",
    "Implemente a função abaixo em Python limpo:\n{sig}\nTarefa: {task}\nExemplo: {example}\nSem explicação, só código.",
    "Produza apenas o código Python de `{sig}`.\nDescrição: {task}\nExemplo esperado: {example}",
    "Escreva o código Python para `{sig}`.\nRequisito: {task}\nExemplo: {example}\nResponda apenas com o código.",
    "Função Python requisitada: `{sig}`\nObjetivo: {task}\nExemplo: {example}\nEntregue apenas o código Python.",
    "Implemente em Python: {task}\nAssinatura obrigatória: {sig}\nExemplo: {example}\nRetorne somente código.",
    "Preciso do código Python puro de `{sig}`.\nTarefa: {task}\nTeste de exemplo: {example}\nApenas código.",
    "Escreva uma função Python com assinatura `{sig}`.\nO que deve fazer: {task}\nExemplo: {example}\nSó código Python.",
    "Monte a função `{sig}` em Python.\nEspecificação: {task}\nExemplo: {example}\nResponda unicamente com código.",
    "Codifique `{sig}` em Python puro.\nTarefa: {task}\nExemplo de teste: {example}\nResponda apenas com o código Python.",
    "Implementação direta em Python (só código):\nAssinatura: {sig}\nDescrição: {task}\nExemplo: {example}",
    "Escreva a solução Python usando `{sig}`.\nProblema: {task}\nExemplo: {example}\nDevolva apenas código Python.",
    "Forneça a implementação Python de `{sig}` (sem prosa).\nTarefa: {task}\nExemplo: {example}",
    "Desenvolva `{sig}` em Python.\nObjetivo: {task}\nExemplo de validação: {example}\nApenas código Python.",
    "Escreva em Python (apenas o código da função):\nTarefa: {task}\nAssinatura: {sig}\nExemplo: {example}",
    "Requisito em Python:\nAssinatura: {sig}\nFunção esperada: {task}\nExemplo: {example}\nRetorne apenas o código.",
    "Gere apenas o código Python para `{sig}`.\nTarefa: {task}\nExemplo: {example}",
    "Implemente `{sig}` resolvendo: {task}\nExemplo de teste: {example}\nResponda somente com código Python.",
    "Crie a definição em Python de `{sig}`.\nO que fazer: {task}\nExemplo: {example}\nResponda apenas com o código.",
    "Solução em Python puro (somente código):\nAssinatura: {sig}\nTarefa: {task}\nExemplo: {example}",
)


# ---------------------------------------------------------------------------
# 3. Verificadores determinísticos (Python, RAG, JSON e Constraints)
# ---------------------------------------------------------------------------


def has_think_meta_leak(thinking: str) -> bool:
    """Detecta vazamento de meta-prompt ou caracteres CJK no `<|think|>`."""
    if _CJK_RE.search(thinking):
        return True
    low = thinking.lower()
    return any(m in low for m in _THINK_LEAK_MARKERS)


def has_dirty_code_artifacts(code: str) -> str | None:
    """Rejeita `print(` solto ou helpers de teste vazados dentro de código."""
    if re.search(r"\bprint\s*\(", code):
        return "code_has_print"
    if _CODE_TEST_HELPER_RE.search(code):
        return "code_has_test_helper"
    return None


def extract_primary_func_name(code: str) -> str | None:
    """Retorna o nome da primeira função pública (`def nome(...)`) para deduplicação."""
    for name in _DEF_NAME_RE.findall(code):
        if not name.startswith("_"):
            return name
    return None


def extract_primary_signature(code: str) -> str | None:
    """Retorna a linha `def ...:` principal do código."""
    for ln in code.splitlines():
        if ln.strip().startswith("def ") and not ln.strip().startswith("def _"):
            return ln.strip()
    return None


def verify_python_snippet(code: str, tests: str, *, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Executa `code + tests` em subprocesso Python isolado (`-I`) com timeout curto."""
    code = code.strip()
    tests = tests.strip()
    if not code or not tests or "assert" not in tests:
        return False, "missing_code_or_assert"
    dirty = has_dirty_code_artifacts(code)
    if dirty is not None:
        return False, dirty

    forbidden = ("os.system", "subprocess", "shutil.rmtree", "socket", "urllib", "open(")
    combined = f"{code}\n\n{tests}\n"
    if any(bad in combined for bad in forbidden):
        return False, "forbidden_call"

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", combined],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1][:120] if err else f"rc={proc.returncode}")
    return True, "ok"


def is_clean_pt_paragraph(paragraph: str) -> bool:
    """Filtra parágrafos PT-BR limpos (sem URLs, e-mails, pipes, scraping colado ou PT-PT)."""
    if not (320 <= len(paragraph) <= 1250):
        return False
    low = paragraph.lower()
    bad_toks = ("http://", "https://", "www.", "@", "|", "clique aqui", " veja ")
    if any(tok in low for tok in bad_toks):
        return False
    if low.startswith(("bibliografia ", "referências ", "referencias ", "ligações externas")):
        return False
    if "AQUI" in paragraph or "==" in paragraph or "{{" in paragraph:
        return False
    if _GLUED_WORD_RE.search(paragraph):
        return False
    if any(m in low for m in _PT_PT_MARKERS):
        return False
    return True


def split_pt_sentences(paragraph: str) -> list[str]:
    """Divide um parágrafo PT-BR em frases limpas."""
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    return [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if len(s.strip()) >= 25]


def _norm_txt(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _content_words(s: str) -> set[str]:
    stop = {
        "para",
        "como",
        "mais",
        "pelo",
        "pela",
        "pelos",
        "pelas",
        "isso",
        "essa",
        "esse",
        "esta",
        "este",
        "sobre",
        "entre",
        "depois",
        "antes",
        "quando",
        "onde",
        "porque",
        "muito",
        "tambem",
        "também",
        "foram",
        "estao",
        "estão",
        "texto",
        "segundo",
        "apenas",
    }
    words = re.findall(r"[a-záéíóúàâêôãõç0-9]{4,}", s.lower())
    return {w for w in words if w not in stop}


def build_rag_pair_verified(
    paragraph: str,
    item: dict,
    *,
    template_idx: int = 0,
    include_think: bool = True,
) -> tuple[dict | None, dict | None, str]:
    """Valida citação literal em `Fk` e tenta construir par positivo + Sentence-Drop negativo."""
    sents = split_pt_sentences(paragraph)
    if len(sents) < 4:
        return None, None, "too_few_sentences"

    question = str(item.get("question", "")).strip()
    quote = str(item.get("quote", "")).strip()
    answer = str(item.get("answer", "")).strip()
    thinking = str(item.get("thinking", "")).strip()

    if not question or not quote or not answer or len(thinking.split()) > 90:
        return None, None, "missing_fields_or_long_think"
    if has_think_meta_leak(thinking):
        return None, None, "think_meta_leak"
    if len(quote) < 12 or len(answer) > 400:
        return None, None, "invalid_quote_or_answer_len"

    q_norm = _norm_txt(quote)
    hit_indices = [i for i, s in enumerate(sents) if q_norm in _norm_txt(s)]
    if len(hit_indices) != 1:
        return None, None, "quote_not_unique_in_single_sentence"

    fk_idx = hit_indices[0]
    full_ctx = " ".join(sents)
    tpl_pos = RAG_PROMPT_TEMPLATES[template_idx % len(RAG_PROMPT_TEMPLATES)]
    user_pos = tpl_pos.format(text=full_ctx, question=question)
    pos_msg: dict[str, str] = {"role": "assistant", "content": answer}
    if include_think and thinking:
        pos_msg["thinking"] = thinking
    pos_record = {
        "track": "rag_pos",
        "instruct_int_score": 5,
        "messages": [{"role": "user", "content": user_pos}, pos_msg],
    }

    dropped_sents = [s for i, s in enumerate(sents) if i != fk_idx]
    dropped_ctx = " ".join(dropped_sents)
    ans_keys = _content_words(answer) - _content_words(question)
    dropped_words = _content_words(dropped_ctx)
    neg_record: dict | None = None

    if ans_keys and not (ans_keys & dropped_words):
        tpl_neg = RAG_PROMPT_TEMPLATES[(template_idx + 17) % len(RAG_PROMPT_TEMPLATES)]
        user_neg = tpl_neg.format(text=dropped_ctx, question=question)
        neg_msg: dict[str, str] = {
            "role": "assistant",
            "content": "Não consta no texto fornecido.",
        }
        if include_think:
            neg_msg["thinking"] = (
                "Verifiquei todas as frases do texto fornecido e a informação específica "
                "pedida na pergunta não aparece em nenhum trecho."
            )
        neg_record = {
            "track": "rag_neg_sentence_drop",
            "instruct_int_score": 5,
            "messages": [{"role": "user", "content": user_neg}, neg_msg],
        }

    return pos_record, neg_record, "ok"


def verify_json_extraction(
    item: dict,
    *,
    template_idx: int = 0,
    include_think: bool = True,
    expect_null: bool = True,
) -> tuple[dict | None, str]:
    """Valida exemplo sintético de extração JSON estrita em PT-BR."""
    text = str(item.get("source_text", "")).strip()
    schema_keys = item.get("required_keys")
    answer_json = item.get("json_output")
    thinking = str(item.get("thinking", "")).strip()

    if not text or not isinstance(schema_keys, list) or not schema_keys:
        return None, "missing_schema"
    if len(thinking.split()) > 90:
        return None, "long_think"
    if has_think_meta_leak(thinking):
        return None, "think_meta_leak"

    if isinstance(answer_json, str):
        try:
            parsed = json.loads(answer_json)
        except json.JSONDecodeError:
            return None, "invalid_json_str"
    elif isinstance(answer_json, dict):
        parsed = answer_json
    else:
        return None, "invalid_json_type"

    if not isinstance(parsed, dict):
        return None, "not_json_object"
    req_set = {str(k) for k in schema_keys}
    if set(parsed.keys()) != req_set:
        return None, "keys_mismatch"

    text_low = _norm_txt(text)
    for v in parsed.values():
        if isinstance(v, str) and len(v.strip()) >= 3:
            if _norm_txt(v) not in text_low:
                return None, "hallucinated_value"

    pretty_json = json.dumps(parsed, ensure_ascii=False)
    keys_str = ", ".join(f'"{k}"' for k in schema_keys)
    has_null = any(v is None for v in parsed.values())
    null_hint = (
        _JSON_NULL_HINTS[template_idx % (len(_JSON_NULL_HINTS) - 1)]
        if (expect_null or has_null)
        else ""
    )
    tpl = JSON_PROMPT_TEMPLATES[template_idx % len(JSON_PROMPT_TEMPLATES)]
    user_prompt = tpl.format(text=text, keys=keys_str, null_hint=null_hint)
    asst_msg: dict[str, str] = {"role": "assistant", "content": pretty_json}
    if include_think and thinking:
        asst_msg["thinking"] = thinking
    record = {
        "track": "json_extract",
        "instruct_int_score": 5,
        "messages": [{"role": "user", "content": user_prompt}, asst_msg],
    }
    return record, "ok"


def verify_constraint_example(
    kind: str,
    param: int,
    answer: str,
) -> tuple[bool, str]:
    """Validador programático das 10 famílias de restrições de formato em PT-BR."""
    ans = answer.strip()
    if not ans or _CJK_RE.search(ans):
        return False, "empty_or_cjk"

    lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
    if kind == "numbered_list":
        ok = len(lines) == param and all(
            re.match(rf"^{i + 1}[.)]\s+\S+", ln) for i, ln in enumerate(lines)
        )
        return (True, "ok") if ok else (False, "numbered_list_mismatch")
    if kind == "bullet_list":
        ok = len(lines) == param and all(re.match(r"^[-*•]\s+\S+", ln) for ln in lines)
        return (True, "ok") if ok else (False, "bullet_list_mismatch")
    if kind == "one_word":
        words = ans.split()
        ok = len(words) == 1 and len(lines) == 1 and len(words[0]) <= 30
        return (True, "ok") if ok else (False, "not_one_word")
    if kind == "one_number":
        ok = len(lines) == 1 and bool(re.fullmatch(r"-?\d+(?:[.,]\d+)?%?", ans))
        return (True, "ok") if ok else (False, "not_one_number")
    if kind == "uppercase":
        has_alpha = any(c.isalpha() for c in ans)
        ok = has_alpha and ans == ans.upper() and len(ans) <= 220
        return (True, "ok") if ok else (False, "not_uppercase")
    if kind == "lowercase":
        has_alpha = any(c.isalpha() for c in ans)
        ok = has_alpha and ans == ans.lower() and len(ans) <= 220
        return (True, "ok") if ok else (False, "not_lowercase")
    if kind == "max_words":
        n_w = len(ans.split())
        ok = 3 <= n_w <= param and len(lines) <= 2
        return (True, "ok") if ok else (False, "word_count_out_of_range")
    if kind == "exact_sentences":
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ans) if s.strip()]
        ok = len(sents) == param and all(s[-1] in ".!?" for s in sents)
        return (True, "ok") if ok else (False, "sentence_count_mismatch")
    if kind == "sql_oneliner":
        ok = (
            len(lines) == 1
            and "```" not in ans
            and ans.upper().startswith("SELECT ")
            and " FROM " in ans.upper()
        )
        return (True, "ok") if ok else (False, "invalid_sql_oneliner")
    if kind == "bash_oneliner":
        ok = (
            len(lines) == 1
            and "```" not in ans
            and 4 <= len(ans) <= 140
            and not ans.startswith("#")
        )
        return (True, "ok") if ok else (False, "invalid_bash_oneliner")
    return False, f"unknown_kind:{kind}"


# ---------------------------------------------------------------------------
# 4. Catálogos de tópicos (104 Python), domínios (52 JSON) e restrições (52)
# ---------------------------------------------------------------------------

PYTHON_TOPICS: tuple[str, ...] = (
    # Strings & texto (1-18)
    "remover acentos e normalizar espaços extras em string",
    "verificar palíndromo ignorando pontuação e caixa",
    "verificar se duas strings são anagramas",
    "comprimir string com run-length encoding (RLE)",
    "descomprimir string em formato run-length encoding (RLE)",
    "converter camelCase para snake_case",
    "converter snake_case para camelCase",
    "gerar slug URL-safe a partir de título em português",
    "truncar texto com reticências sem cortar palavras ao meio",
    "contar vogais e consoantes em frase acentuada",
    "encontrar o maior prefixo comum de uma lista de strings",
    "encontrar a maior substring sem caracteres repetidos",
    "inverter a ordem das palavras de uma frase mantendo espaços limpos",
    "mascarar parcialmente e-mail ou documento preservando extremidades",
    "extrair hashtags ou menções @usuario de um texto",
    "cifrar e decifrar texto com cifra de César preservando maiúsculas",
    "calcular distância de Hamming entre duas strings de igual tamanho",
    "quebrar texto em linhas de no máximo N caracteres (word wrap)",
    # Listas, sequências & busca (19-36)
    "remover duplicatas de lista preservando ordem original",
    "achatar lista aninhada de profundidade arbitrária (flatten)",
    "dividir lista em lotes (chunks) de tamanho fixo",
    "rotacionar lista k posições para a direita ou esquerda",
    "encontrar segundo maior valor distinto de uma lista numérica",
    "encontrar todos os pares de inteiros que somam um alvo (two-sum)",
    "intercalar duas listas ordenadas em uma única lista ordenada",
    "busca binária retornando índice de inserção (bisect)",
    "encontrar maior soma de sublista contígua (Kadane)",
    "calcular soma acumulada (prefix sums) e soma de intervalo [l, r]",
    "calcular média móvel em janela deslizante de tamanho k",
    "encontrar o máximo de cada janela deslizante de tamanho k",
    "mover todos os zeros para o final da lista preservando ordem",
    "particionar lista em duas com base em predicado booleano",
    "transpor lista de tuplas ou descompactar pares",
    "encontrar elemento majoritário (que aparece mais de n/2 vezes)",
    "identificar sequências consecutivas crescentes e resumir em faixas",
    "interseção e diferença simétrica preservando ordem de listas",
    # Dicionários & agregações (37-52)
    "mesclar dois dicionários aninhados recursivamente sem mutação",
    "achatar dicionário aninhado usando chaves separadas por ponto",
    "reconstruir dicionário aninhado a partir de chaves pontilhadas",
    "agrupar lista de dicionários por uma chave específica",
    "inverter dicionário lidando com valores repetidos em listas",
    "filtrar dicionário removendo chaves com valores None ou vazios",
    "contar frequência de palavras e retornar as top-k mais comuns",
    "contar bigramas de palavras em um texto",
    "somar valores numéricos de múltiplos dicionários por chave comum",
    "ordenar lista de registros por múltiplos critérios com desempate",
    "comparar dois dicionários planos retornando adicionados/removidos/alterados",
    "indexar lista de registros por ID detectando IDs duplicados",
    "calcular tabela de contingência (contagem cruzada) entre dois campos",
    "normalizar chaves de dicionário para minúsculas recursivamente",
    "mesclar listas de eventos ordenados por timestamp sem duplicatas",
    "implementar cache LRU simples com OrderedDict",
    # Matrizes 2D & geometria discreta (53-64)
    "calcular soma da diagonal principal e secundária de matriz quadrada",
    "transpor matriz 2D retangular validando linhas irregulares",
    "rotacionar matriz 2D em 90 graus no sentido horário",
    "percorrer matriz 2D em ordem espiral",
    "contar vizinhos ativos em grade 2D (vizinhança de 8 direções)",
    "multiplicar duas matrizes 2D validando dimensões compatíveis",
    "verificar se uma matriz quadrada é simétrica",
    "encontrar ponto de sela (mínimo na linha e máximo na coluna)",
    "somar submatriz retangular definida por coordenadas (r1, c1, r2, c2)",
    "verificar se dois retângulos alinhados aos eixos se sobrepõem",
    "calcular área total coberta por dois retângulos sem contar interseção 2x",
    "validar linhas, colunas e subgrades 3x3 de um tabuleiro parcial de Sudoku",
    # Intervalos, pilhas, filas & grafos simples (65-78)
    "mesclar intervalos numéricos sobrepostos",
    "encontrar lacunas livres entre intervalos ocupados dentro de um limite",
    "inserir novo intervalo em lista ordenada mesclando sobreposições",
    "verificar balanceamento de parênteses, colchetes e chaves com pilha",
    "avaliar expressão em notação polonesa reversa (RPN) com pilha",
    "simplificar caminho UNIX com '.' e '..' usando pilha",
    "remover duplicatas adjacentes repetidamente em string usando pilha",
    "decodificar string comprimida no formato '3[a2[b]]' usando pilha",
    "encontrar próximo elemento maior à direita para cada item da lista",
    "busca em largura (BFS) para menor caminho em grafo não ponderado",
    "detectar componentes conectados em grafo não direcionado",
    "ordenação topológica (Kahn) em grafo acíclico dirigido de tarefas",
    "verificar se um grafo não direcionado é bipartido",
    "calcular grau de entrada e saída de cada vértice em grafo dirigido",
    # Matemática discreta, estatística & finanças puras (79-92)
    "testar primalidade e listar primos até N via crivo de Eratóstenes",
    "fatorar número inteiro positivo em fatores primos",
    "calcular MDC e MMC de uma lista de inteiros positivos",
    "converter inteiro positivo para algarismos romanos",
    "converter algarismos romanos para inteiro",
    "converter inteiro para qualquer base entre 2 e 36",
    "gerar a n-ésima linha do triângulo de Pascal",
    "calcular média, mediana e moda de uma lista numérica",
    "calcular desvio padrão populacional e variância sem libs externas",
    "calcular percentil linear (ex.: p50, p90, p95) de série numérica",
    "normalizar vetor numérico via min-max [0, 1] ou z-score",
    "calcular produto escalar e similaridade do cosseno entre dois vetores",
    "calcular juros compostos com aporte inicial e validação de entrada",
    "aplicar faixas de desconto progressivo (estilo imposto por faixas)",
    # Parsing, datas & validação de formatos (93-104)
    "parsear string de pares 'chave=valor' separados por ponto e vírgula",
    "parsear linha CSV simples respeitando campos entre aspas duplas",
    "parsear versão semântica 'MAJOR.MINOR.PATCH' e comparar versões",
    "validar formato de senha forte (comprimento, maiúscula, dígito, símbolo)",
    "validar endereço IPv4 verificando 4 octetos entre 0 e 255",
    "validar formato de CEP brasileiro ('NNNNN-NNN' ou 8 dígitos)",
    "validar placa de veículo no padrão Mercosul (LLLNLNN)",
    "validar data no formato 'DD/MM/AAAA' considerando anos bissextos",
    "calcular quantidade de dias úteis (segunda a sexta) entre duas datas",
    "converter duração em segundos para formato legível 'Xh Ym Zs'",
    "extrair nível e mensagem de linhas de log '[YYYY-MM-DD] LEVEL: msg'",
    "calcular dígito verificador módulo 11 de um código numérico",
)

JSON_DOMAINS: tuple[str, ...] = (
    "nota fiscal comercial",
    "incidente de servidor web",
    "cadastro de produto eletrônico",
    "agendamento de consulta médica",
    "triagem de currículo de candidato",
    "ensaio de laboratório de materiais",
    "rastreamento de encomenda logística",
    "anúncio de aluguel de imóvel residencial",
    "contrato de prestação de serviço",
    "reserva de passagem aérea",
    "reserva de hospedagem em hotel",
    "boletim de ocorrência de trânsito leve",
    "laudo de manutenção preventiva de veículo",
    "pedido de compra em atacado",
    "relatório de colheita agrícola",
    "chamado de suporte técnico de TI",
    "inscrição em curso universitário",
    "ficha técnica de livro em biblioteca",
    "registro de experimento biológico",
    "programação de evento cultural ou show",
    "resumo de reunião corporativa (ata)",
    "ficha de empréstimo bancário simples",
    "pedido de reembolso de viagem corporativa",
    "relatório de qualidade de água em estação",
    "alerta meteorológico regional",
    "registro de doação para ONG",
    "ficha de equipamento industrial em fábrica",
    "resultado de partida esportiva",
    "ficha técnica de filme ou documentário",
    "laudo de exame laboratorial simples",
    "aviso de manutenção programada de energia",
    "registro de venda em farmácia",
    "controle de estoque de supermercado",
    "proposta de seguro residencial",
    "avaliação de desempenho escolar",
    "ficha de adoção de animal em abrigo",
    "relatório de inspeção sanitária",
    "cadastro de fornecedor B2B",
    "ordem de serviço de telecomunicações",
    "receita culinária com rendimento e tempo",
    "registro de patente ou software",
    "relatório de consumo de energia solar",
    "solicitação de férias de colaborador",
    "resumo de licitação pública",
    "registro de manutenção de aeronave",
    "ficha de atleta para competição",
    "boletim de monitoramento de barragem",
    "relatório de auditoria de segurança de rede",
    "cadastro de obra de arte em museu",
    "aviso de recall de produto automotivo",
    "ficha de importação aduaneira",
    "registro de sensor IoT em estufa",
)

# 52 pares (família, parâmetro, tema/variante) para a trilha `constraints`
CONSTRAINT_SPECS: tuple[tuple[str, int, str], ...] = (
    ("numbered_list", 3, "passos para configurar um ambiente virtual Python"),
    ("numbered_list", 4, "dicas de segurança para senhas fortes"),
    ("numbered_list", 5, "biomas brasileiros"),
    ("numbered_list", 3, "vantagens de usar testes unitários"),
    ("numbered_list", 4, "etapas do ciclo da água"),
    ("numbered_list", 5, "linguagens de programação populares"),
    ("bullet_list", 3, "benefícios da prática regular de exercícios"),
    ("bullet_list", 4, "comandos essenciais do Git"),
    ("bullet_list", 5, "frutas típicas do Brasil"),
    ("bullet_list", 3, "causas comuns de lentidão em bancos de dados"),
    ("bullet_list", 4, "fontes de energia renovável"),
    ("bullet_list", 5, "capitais de estados do Nordeste"),
    ("one_word", 1, "capital do Brasil"),
    ("one_word", 1, "maior planeta do Sistema Solar"),
    ("one_word", 1, "idioma oficial da Argentina"),
    ("one_word", 1, "cor primária do céu em dia limpo"),
    ("one_word", 1, "metal líquido à temperatura ambiente"),
    ("one_word", 1, "oceano que banha o litoral brasileiro"),
    ("one_number", 1, "quantos dias tem um ano bissexto"),
    ("one_number", 1, "resultado de 17 multiplicado por 6"),
    ("one_number", 1, "quantos estados tem o Brasil (sem o DF)"),
    ("one_number", 1, "quantos minutos existem em 3 horas"),
    ("one_number", 1, "resultado de 144 dividido por 12"),
    ("one_number", 1, "quantos bits formam 2 bytes"),
    ("uppercase", 1, "aviso curto de manutenção de servidor às 22h"),
    ("uppercase", 1, "frase curta de boas-vindas a um evento técnico"),
    ("uppercase", 1, "alerta curto para salvar o trabalho antes de reiniciar"),
    ("uppercase", 1, "definição de uma linha do que é uma API"),
    ("uppercase", 1, "mensagem curta de confirmação de pagamento aprovado"),
    ("lowercase", 1, "resumo em uma frase sobre energia solar"),
    ("lowercase", 1, "descrição curta de um banco de dados relacional"),
    ("lowercase", 1, "frase curta explicando o que é backup"),
    ("lowercase", 1, "dica curta para economizar bateria de notebook"),
    ("lowercase", 1, "definição breve de memória RAM"),
    ("max_words", 12, "explicar o que é fotossíntese"),
    ("max_words", 15, "definir inteligência artificial"),
    ("max_words", 10, "resumir o papel de um compilador"),
    ("max_words", 12, "explicar o que é um endereço IP"),
    ("max_words", 15, "definir criptografia simétrica"),
    ("exact_sentences", 2, "explicar a diferença entre HTTP e HTTPS"),
    ("exact_sentences", 2, "descrever o papel do sistema operacional"),
    ("exact_sentences", 3, "explicar como funciona o versionamento com Git"),
    ("exact_sentences", 2, "resumir o que é computação em nuvem"),
    ("sql_oneliner", 1, "listar nome e email de clientes ativos na tabela clientes"),
    ("sql_oneliner", 1, "contar pedidos com status 'pago' na tabela pedidos"),
    ("sql_oneliner", 1, "buscar os 10 produtos mais caros da tabela produtos"),
    ("sql_oneliner", 1, "somar o valor total de vendas por categoria na tabela vendas"),
    ("sql_oneliner", 1, "listar funcionários com salário acima de 5000 ordenados por nome"),
    ("bash_oneliner", 1, "listar arquivos .py recursivamente no diretório atual"),
    ("bash_oneliner", 1, "mostrar o uso de disco em formato legível (GB/MB)"),
    ("bash_oneliner", 1, "contar quantas linhas tem o arquivo dados.csv"),
    ("bash_oneliner", 1, "buscar a palavra ERROR em todos os arquivos .log da pasta atual"),
)

PYTHON_SYSTEM = (
    "Você gera dados de treinamento verificáveis em português do Brasil para um assistente "
    "compacto de Python. Siga EXATAMENTE o formato de tags solicitado, sem texto extra."
)
RAG_SYSTEM = (
    "Você gera pares de leitura ancorada (RAG) em português do Brasil. "
    "Responda APENAS com um objeto JSON válido."
)
JSON_SYSTEM = (
    "Você gera exemplos concisos de extração JSON estrita em português do Brasil. "
    "Responda APENAS com um objeto JSON válido."
)
CONSTRAINT_SYSTEM = (
    "Você gera pares pergunta/resposta em português do Brasil que seguem estritamente "
    "uma restrição de formato. Responda APENAS com um objeto JSON válido."
)

_PY_TAGS = (
    "USER_1",
    "THINK_1",
    "EXPLANATION_1",
    "CODE_1",
    "TESTS_1",
    "USER_2",
    "THINK_2",
    "EXPLANATION_2",
    "CODE_2",
    "TESTS_2",
)
_PY_SPEC_TAGS = ("TASK", "PLAN", "CODE", "TESTS")


def sample_real_pt_paragraphs(n_needed: int, seed: int = 42) -> list[str]:
    """Amostra parágrafos PT-BR limpos de 4–7 frases, priorizando Wikipédia PT."""
    rng = random.Random(seed)
    wiki_files = (
        sorted((ROOT / "data/raw/wikipedia-pt").rglob("*.parquet"))
        if (ROOT / "data/raw/wikipedia-pt").exists()
        else []
    )
    gv_files = (
        sorted((ROOT / "data/raw/gigaverbo-v2").rglob("*.parquet"))
        if (ROOT / "data/raw/gigaverbo-v2").exists()
        else []
    )
    rng.shuffle(wiki_files)
    rng.shuffle(gv_files)
    candidates = wiki_files + gv_files
    if not candidates:
        return []

    paragraphs: list[str] = []
    seen_prefix: set[str] = set()
    target = max(n_needed * 3, 300)

    for pq_path in candidates:
        if len(paragraphs) >= target:
            break
        try:
            pf = pq.ParquetFile(pq_path)
        except Exception:
            continue
        col = next((c for c in ("text", "content") if c in pf.schema_arrow.names), None)
        if col is None:
            continue
        for batch in pf.iter_batches(batch_size=512, columns=[col]):
            for row in batch.to_pylist():
                raw = str(row.get(col) or "")
                for para in raw.split("\n\n"):
                    para = para.strip()
                    if not is_clean_pt_paragraph(para):
                        continue
                    sents = split_pt_sentences(para)
                    if not (4 <= len(sents) <= 7):
                        continue
                    key = para[:80].lower()
                    if key in seen_prefix:
                        continue
                    seen_prefix.add(key)
                    paragraphs.append(para)
                    if len(paragraphs) >= target:
                        break
                if len(paragraphs) >= target:
                    break
            if len(paragraphs) >= target:
                break

    rng.shuffle(paragraphs)
    return paragraphs[:target]


# ---------------------------------------------------------------------------
# 5. Geradores por trilha
# ---------------------------------------------------------------------------


def _generate_one_python_multiturn(
    idx: int,
    topic: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    reasoning_budget: int | None,
) -> tuple[list[dict], str]:
    code_only_style = (idx % 2 == 1)
    style_hint = (
        "No Turno 1, o usuário pede explicitamente apenas a função Python pronta e limpa."
        if code_only_style
        else "No Turno 1, o usuário pede a função Python acompanhada de explicação breve em PT-BR."
    )
    prompt = (
        f"Crie um diálogo técnico prático de 2 turnos em Python (seed #{idx}) sobre: {topic}.\n"
        f"{style_hint}\n"
        "No Turno 2, o usuário pede um refinamento realista ou tratamento de caso de borda.\n"
        "Regras OBRIGATÓRIAS:\n"
        "1. Respeite EXATAMENTE os nomes de função e parâmetros mencionados pelo usuário.\n"
        "2. CODE_1 e CODE_2 devem conter APENAS a função limpa (10-25 linhas, SEM print(), "
        "SEM I/O e SEM funções auxiliares de teste).\n"
        "3. Confira matematicamente à mão cada valor esperado nos 3-4 asserts de TESTS_1 e "
        "TESTS_2 (evite erros de fórmula ou sinal!).\n"
        "4. Escreva THINK_1 e THINK_2 bem curtos (<= 45 palavras em PT-BR) sempre em 1ª pessoa "
        "como o assistente resolvendo o pedido — NUNCA mencione 'assert', 'testes', 'exercício', "
        "'pedir' ou 'sem I/O'.\n"
        "Responda usando EXATAMENTE estas tags:\n"
        "<USER_1>...</USER_1>\n<THINK_1>...</THINK_1>\n<EXPLANATION_1>...</EXPLANATION_1>\n"
        "<CODE_1>...</CODE_1>\n<TESTS_1>...</TESTS_1>\n<USER_2>...</USER_2>\n"
        "<THINK_2>...</THINK_2>\n<EXPLANATION_2>...</EXPLANATION_2>\n"
        "<CODE_2>...</CODE_2>\n<TESTS_2>...</TESTS_2>"
    )
    raw = call_openai_chat(
        base_url,
        model,
        PYTHON_SYSTEM,
        prompt,
        temperature=0.75,
        max_tokens=2000,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget,
    )
    obj = extract_tagged_fields(raw, _PY_TAGS)
    if obj is None:
        return [], "tag_parse_fail"

    if len(obj["THINK_1"].split()) > 100 or len(obj["THINK_2"].split()) > 100:
        return [], "think_too_long"
    if has_think_meta_leak(obj["THINK_1"]) or has_think_meta_leak(obj["THINK_2"]):
        return [], "think_meta_leak"

    ok1, reason1 = verify_python_snippet(obj["CODE_1"], obj["TESTS_1"])
    if not ok1:
        return [], f"turn1_{reason1}"
    ok2, reason2 = verify_python_snippet(obj["CODE_2"], obj["TESTS_2"])
    if not ok2:
        return [], f"turn2_{reason2}"

    fn_name = extract_primary_func_name(obj["CODE_1"])
    ans1 = (
        f"```python\n{obj['CODE_1']}\n```"
        if code_only_style
        else f"{obj['EXPLANATION_1']}\n\n```python\n{obj['CODE_1']}\n```"
    )
    ans2 = f"{obj['EXPLANATION_2']}\n\n```python\n{obj['CODE_2']}\n```"
    include_think = (idx % 3 != 0)
    m1: dict[str, str] = {"role": "assistant", "content": ans1}
    m2: dict[str, str] = {"role": "assistant", "content": ans2}
    if include_think:
        m1["thinking"] = obj["THINK_1"]
        m2["thinking"] = obj["THINK_2"]
    rec = {
        "track": "python_multiturn",
        "topic": topic,
        "func_name": fn_name or "",
        "code_only_t1": code_only_style,
        "instruct_int_score": 5,
        "messages": [
            {"role": "user", "content": obj["USER_1"]},
            m1,
            {"role": "user", "content": obj["USER_2"]},
            m2,
        ],
    }
    return [rec], "ok"


def _generate_one_python_spec(
    idx: int,
    topic: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    reasoning_budget: int | None,
) -> tuple[list[dict], str]:
    """Gera problema Python em estilo especificação direta (com assinatura + exemplo)."""
    prompt = (
        f"Crie um problema curto e objetivo de função Python (seed #{idx}) sobre: {topic}.\n"
        "Regras:\n"
        "1. TASK: 1 frase clara em português (ou inglês técnico curto) descrevendo a função.\n"
        "2. CODE: função Python pura (5-20 linhas, SEM print(), SEM I/O, SEM imports externos).\n"
        "3. TESTS: 3-4 linhas de `assert` simples (a 1ª linha será usada como exemplo no prompt); "
        "confira à mão cada resultado esperado.\n"
        "4. PLAN: 1 frase curtíssima (<= 25 palavras em PT-BR) resumindo o algoritmo "
        "(NUNCA mencione 'assert', 'testes', 'exercício' ou 'sem I/O').\n"
        "Responda usando EXATAMENTE estas tags:\n"
        "<TASK>...</TASK>\n<PLAN>...</PLAN>\n<CODE>...</CODE>\n<TESTS>...</TESTS>"
    )
    raw = call_openai_chat(
        base_url,
        model,
        PYTHON_SYSTEM,
        prompt,
        temperature=0.75,
        max_tokens=1400,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget,
    )
    obj = extract_tagged_fields(raw, _PY_SPEC_TAGS)
    if obj is None:
        return [], "tag_parse_fail"
    if len(obj["PLAN"].split()) > 60 or has_think_meta_leak(obj["PLAN"]):
        return [], "think_invalid"

    ok, reason = verify_python_snippet(obj["CODE"], obj["TESTS"])
    if not ok:
        return [], f"spec_{reason}"

    sig = extract_primary_signature(obj["CODE"])
    first_assert = next(
        (ln.strip() for ln in obj["TESTS"].splitlines() if ln.strip().startswith("assert ")),
        "",
    )
    if not sig or not first_assert:
        return [], "missing_sig_or_assert"

    tpl = PYTHON_SPEC_TEMPLATES[idx % len(PYTHON_SPEC_TEMPLATES)]
    user_prompt = tpl.format(task=obj["TASK"], sig=sig, example=first_assert)
    # 50% direto sem `<|think|>` (rápido e imune a loop em 60M), 50% `<|think|>` de 1 frase
    include_think = (idx % 2 == 0)
    asst_msg: dict[str, str] = {"role": "assistant", "content": f"```python\n{obj['CODE']}\n```"}
    if include_think:
        asst_msg["thinking"] = obj["PLAN"]

    rec = {
        "track": "python_spec",
        "topic": topic,
        "func_name": extract_primary_func_name(obj["CODE"]) or "",
        "tests": obj["TESTS"],
        "instruct_int_score": 5,
        "messages": [{"role": "user", "content": user_prompt}, asst_msg],
    }
    return [rec], "ok"


def _generate_one_rag(
    idx: int,
    paragraph: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    reasoning_budget: int | None,
) -> tuple[list[dict], str]:
    prompt = (
        "Dado o parágrafo em português abaixo, escolha UM fato específico presente em "
        "APENAS UMA frase do parágrafo.\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"question": str (pergunta objetiva em PT-BR), '
        '"quote": str (citação LITERAL copiada exatamente dessa única frase), '
        '"thinking": str (<= 40 palavras em PT-BR localizando a frase no texto, '
        "sem inventar nomes de seções), "
        '"answer": str (resposta curta e fiel em PT-BR, 1-2 frases)}.\n\n'
        f"Parágrafo:\n{paragraph}"
    )
    raw = call_openai_chat(
        base_url,
        model,
        RAG_SYSTEM,
        prompt,
        temperature=0.6,
        max_tokens=600,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"

    pos, neg, status = build_rag_pair_verified(
        paragraph,
        obj,
        template_idx=idx,
        include_think=(idx % 2 == 0),
    )
    if pos is None:
        return [], status
    out = [pos]
    if neg is not None:
        out.append(neg)
    return out, "ok"


def _generate_one_json(
    idx: int,
    domain: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
    reasoning_budget: int | None,
) -> tuple[list[dict], str]:
    # 60% todos os campos preenchidos (realista!) e 40% com 1 campo ausente (`null`)
    want_null = (idx % 5 in (0, 3))
    null_rule = (
        "Inclua EXATAMENTE 1 campo que NÃO aparece no texto (valor null no JSON)."
        if want_null
        else "TODOS os campos de required_keys devem estar presentes no texto (nenhum valor null)."
    )
    prompt = (
        f"Crie um exemplo curto, natural e inédito (seed #{idx}) de extração JSON no domínio: "
        f"{domain}.\n{null_rule}\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"source_text": str (1 a 3 frases curtas em PT-BR natural), '
        '"required_keys": list[str] (3 a 4 chaves snake_case), '
        '"thinking": str (<= 40 palavras em PT-BR mapeando cada chave ao texto), '
        '"json_output": dict (objeto com exatamente as chaves de required_keys; '
        "valores de texto copiados literalmente de source_text, números, listas ou null)}."
    )
    raw = call_openai_chat(
        base_url,
        model,
        JSON_SYSTEM,
        prompt,
        temperature=0.8,
        max_tokens=650,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"
    rec, status = verify_json_extraction(
        obj,
        template_idx=idx,
        include_think=(idx % 2 == 0),
        expect_null=want_null,
    )
    if rec is not None:
        rec["domain"] = domain
    return ([rec], "ok") if rec is not None else ([], status)


def _generate_one_constraint(
    idx: int,
    spec: tuple[str, int, str],
    base_url: str,
    model: str,
    reasoning_effort: str,
    reasoning_budget: int | None,
) -> tuple[list[dict], str]:
    kind, param, topic = spec
    rule_desc = {
        "numbered_list": f"uma lista numerada de EXATAMENTE {param} itens (1. ... até {param}. ...), sem introdução nem conclusão",
        "bullet_list": f"uma lista com marcadores '- ' de EXATAMENTE {param} itens, sem texto antes ou depois",
        "one_word": "uma resposta de EXATAMENTE UMA PALAVRA, sem pontuação nem explicação",
        "one_number": "uma resposta contendo APENAS o número final (sem texto nem unidade)",
        "uppercase": "uma resposta curta INTEIRA EM LETRAS MAIÚSCULAS (CAIXA ALTA)",
        "lowercase": "uma resposta curta inteira em letras minúsculas (sem nenhuma maiúscula)",
        "max_words": f"uma resposta clara em PT-BR com NO MÁXIMO {param} palavras",
        "exact_sentences": f"uma resposta em PT-BR com EXATAMENTE {param} frases curtas terminadas em ponto",
        "sql_oneliner": "apenas 1 comando SQL SELECT em uma única linha, sem markdown nem explicação",
        "bash_oneliner": "apenas 1 comando Bash em uma única linha, sem markdown nem explicação",
    }[kind]

    prompt = (
        f"Crie um par (prompt do usuário em PT-BR, resposta exata) inédito (seed #{idx}) "
        f"sobre o tema '{topic}', exigindo que o assistente responda com: {rule_desc}.\n"
        "Varie bastante o fraseamento do prompt do usuário (seja natural e direto).\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"user_prompt": str (instrução clara em PT-BR deixando explícita a restrição de formato), '
        '"answer": str (resposta 100% correta que cumpre RIGOROSAMENTE a restrição)}.'
    )
    raw = call_openai_chat(
        base_url,
        model,
        CONSTRAINT_SYSTEM,
        prompt,
        temperature=0.8,
        max_tokens=500,
        reasoning_effort=reasoning_effort,
        reasoning_budget_tokens=reasoning_budget,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"
    u_prompt = str(obj.get("user_prompt", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if len(u_prompt) < 15:
        return [], "short_prompt"

    ok, status = verify_constraint_example(kind, param, ans)
    if not ok:
        return [], status

    rec = {
        "track": "constraints",
        "constraint_kind": kind,
        "constraint_param": param,
        "instruct_int_score": 5,
        "messages": [
            {"role": "user", "content": u_prompt},
            {"role": "assistant", "content": ans},
        ],
    }
    return [rec], "ok"


# ---------------------------------------------------------------------------
# 6. Orquestração paralela com retomada incremental e anti-contaminação
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Gera dataset SFT sintético verificado v2.1 (5 trilhas, 50+ fraseamentos)."
    )
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", type=str, default="Qwen4-35B-A3B")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--reasoning-effort", type=str, default="low")
    ap.add_argument("--reasoning-budget-tokens", type=int, default=256)
    ap.add_argument("--python-reasoning-budget-tokens", type=int, default=512)
    ap.add_argument("--n-python", type=int, default=250)
    ap.add_argument("--n-python-spec", type=int, default=250)
    ap.add_argument("--n-rag", type=int, default=600)
    ap.add_argument("--n-json", type=int, default=600)
    ap.add_argument("--n-constraints", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-decontaminate", action="store_true")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/sft/v2/synth_v2.jsonl",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    existing_counts: Counter[str] = Counter()
    seen_py_funcs: dict[str, set[str]] = {"python_multiturn": set(), "python_spec": set()}
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    trk = str(obj.get("track", "unknown"))
                    existing_counts[trk] += 1
                    fn = obj.get("func_name")
                    if fn and trk in seen_py_funcs:
                        seen_py_funcs[trk].add(str(fn))
                except json.JSONDecodeError:
                    continue

    need_py = max(0, args.n_python - existing_counts["python_multiturn"])
    need_py_spec = max(0, args.n_python_spec - existing_counts["python_spec"])
    need_rag = max(0, args.n_rag - existing_counts["rag_pos"])
    need_json = max(0, args.n_json - existing_counts["json_extract"])
    need_cons = max(0, args.n_constraints - existing_counts["constraints"])

    print(
        f"=== Gerador Sintético Verificado Khaos-v2.1 ===\n"
        f"  endpoint={args.base_url} | model={args.model} | workers={args.workers}\n"
        f"  reasoning={args.reasoning_effort} | budget_py={args.python_reasoning_budget_tokens} | "
        f"budget_other={args.reasoning_budget_tokens}\n"
        f"  catálogos: {len(PYTHON_TOPICS)} Py | {len(JSON_DOMAINS)} JSON dom | "
        f"{len(JSON_PROMPT_TEMPLATES)} JSON tpl | {len(RAG_PROMPT_TEMPLATES)} RAG tpl | "
        f"{len(PYTHON_SPEC_TEMPLATES)} PySpec tpl | {len(CONSTRAINT_SPECS)} Constraints\n"
        f"  já salvos={dict(existing_counts)}\n"
        f"  faltam: py_mt={need_py}, py_spec={need_py_spec}, rag={need_rag}, "
        f"json={need_json}, constraints={need_cons}",
        flush=True,
    )
    if max(need_py, need_py_spec, need_rag, need_json, need_cons) == 0:
        print("Todas as metas já foram atingidas!")
        return

    decontam = None
    if not args.no_decontaminate:
        decontam = BenchmarkDecontaminator()
        btexts = load_excluded_benchmark_texts(list(_BENCHMARK_SPECS.keys()), offline_only=True)
        for name, txts in btexts.items():
            decontam.add_texts(name, txts)
        n_sh = decontam.stats()["num_shingles"]
        print(f"  Descontaminação pronta: {n_sh:,} 13-gramas.", flush=True)

    paragraphs = sample_real_pt_paragraphs(need_rag + 50, seed=args.seed) if need_rag > 0 else []
    print(f"  Parágrafos limpos amostrados para RAG: {len(paragraphs)}", flush=True)

    write_lock = threading.Lock()
    rejects: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    t0 = time.perf_counter()

    def _save_records(recs: list[dict]) -> int:
        saved = 0
        with write_lock:
            with args.output.open("a", encoding="utf-8") as f:
                for rec in recs:
                    fn = rec.get("func_name")
                    trk = str(rec.get("track", ""))
                    if trk in seen_py_funcs and fn:
                        bucket = seen_py_funcs[trk]
                        if fn in bucket and len(bucket) < len(PYTHON_TOPICS) * 4:
                            rejects[f"{trk}:dup_func_name"] += 1
                            continue
                        bucket.add(str(fn))
                    txt = "\n".join(
                        str(m.get("thinking", "")) + "\n" + str(m.get("content", ""))
                        for m in rec["messages"]
                    )
                    if _CJK_RE.search(txt):
                        rejects["cjk_char_leak"] += 1
                        continue
                    if decontam is not None and decontam.is_contaminated(txt):
                        rejects["contaminated_13gram"] += 1
                        continue
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    accepted[rec["track"]] += 1
                    saved += 1
        return saved

    def _run_track(track_name: str, target: int, fn, items_iter) -> None:
        if target <= 0:
            return
        print(f"\n--- Trilha [{track_name}] (alvo={target}) ---", flush=True)
        attempts = 0
        got = 0
        max_attempts = max(target * 5, target + 60)
        it = iter(items_iter)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {}
            while got < target and attempts < max_attempts:
                while len(pending) < args.workers * 2 and attempts < max_attempts:
                    try:
                        arg = next(it)
                    except StopIteration:
                        break
                    attempts += 1
                    fut = pool.submit(fn, arg)
                    pending[fut] = attempts
                if not pending:
                    break
                for fut in as_completed(list(pending)):
                    pending.pop(fut, None)
                    try:
                        recs, status = fut.result()
                    except Exception as exc:
                        rejects[f"{track_name}:err:{type(exc).__name__}"] += 1
                        continue
                    if recs:
                        n_saved = _save_records(recs)
                        if n_saved > 0:
                            got += 1
                            if got % 25 == 0 or got == target:
                                dt = time.perf_counter() - t0
                                rate = 100.0 * got / max(1, attempts)
                                print(
                                    f"  [{track_name}] {got}/{target} ok ({rate:.1f}% aprov.) | "
                                    f"{dt:.0f}s | totais={dict(accepted)}",
                                    flush=True,
                                )
                    else:
                        rejects[f"{track_name}:{status}"] += 1
                    if got >= target:
                        break

    def _make_schedule(pool_items, count_needed: int, start_idx: int):
        sched = []
        buf = list(pool_items)
        for k in range(count_needed * 5):
            if k % len(buf) == 0:
                rng.shuffle(buf)
            sched.append((start_idx + k, buf[k % len(buf)]))
        return sched

    rb_py = args.python_reasoning_budget_tokens
    rb_other = args.reasoning_budget_tokens

    # Ordem: rápidas primeiro (python_spec, constraints, json, rag) -> python_multiturn por último
    _run_track(
        "python_spec",
        need_py_spec,
        lambda pair: _generate_one_python_spec(
            pair[0], pair[1], args.base_url, args.model, args.reasoning_effort, rb_py
        ),
        _make_schedule(PYTHON_TOPICS, need_py_spec, existing_counts["python_spec"]),
    )
    _run_track(
        "constraints",
        need_cons,
        lambda pair: _generate_one_constraint(
            pair[0], pair[1], args.base_url, args.model, args.reasoning_effort, rb_other
        ),
        _make_schedule(CONSTRAINT_SPECS, need_cons, existing_counts["constraints"]),
    )
    _run_track(
        "json",
        need_json,
        lambda pair: _generate_one_json(
            pair[0], pair[1], args.base_url, args.model, args.reasoning_effort, rb_other
        ),
        _make_schedule(JSON_DOMAINS, need_json, existing_counts["json_extract"]),
    )
    _run_track(
        "rag",
        need_rag,
        lambda pair: _generate_one_rag(
            pair[0], pair[1], args.base_url, args.model, args.reasoning_effort, rb_other
        ),
        list(enumerate(paragraphs, start=existing_counts["rag_pos"])),
    )
    _run_track(
        "python_multiturn",
        need_py,
        lambda pair: _generate_one_python_multiturn(
            pair[0], pair[1], args.base_url, args.model, args.reasoning_effort, rb_py
        ),
        _make_schedule(PYTHON_TOPICS, need_py, existing_counts["python_multiturn"]),
    )

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "endpoint": args.base_url,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "python_reasoning_budget_tokens": rb_py,
        "reasoning_budget_tokens": rb_other,
        "catalog_sizes": {
            "python_topics": len(PYTHON_TOPICS),
            "json_domains": len(JSON_DOMAINS),
            "json_prompt_templates": len(JSON_PROMPT_TEMPLATES),
            "rag_prompt_templates": len(RAG_PROMPT_TEMPLATES),
            "python_spec_templates": len(PYTHON_SPEC_TEMPLATES),
            "constraint_specs": len(CONSTRAINT_SPECS),
        },
        "accepted_this_run": dict(accepted),
        "rejects": dict(rejects),
        "elapsed_s": elapsed,
        "output": str(args.output),
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n=== Concluído em {elapsed}s | relatório: {report_path} ===", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
