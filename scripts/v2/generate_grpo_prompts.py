#!/usr/bin/env python3
"""Gerador de prompts inéditos para GRPO Offline (Qwen4 → Khaos-v2 → Sandbox + Muse).

Cria um conjunto balanceado e inédito de prompts de treino RL/GRPO com **áreas distintas**
e **3 níveis de dificuldade (`facil`, `medio`, `dificil`)** calibrados para a *Goldilocks
zone* de modelos compactos (`60M–150M`), garantindo:

- **Objetivo explícito ao `Qwen4-35B-A3B`:** sabe exatamente que está formulando desafios
  inéditos de GRPO para o `Khaos-v2` (sem soluções vazadas no prompt, sem CJK, sem
  meta-comentários, e com dificuldade calibrada para gerar contraste `std > 0` entre
  as `G` respostas do aluno).
- **Verificação determinística na geração (RLVR real):**
  - `python_rlvr`: código de referência + suite de `assert` reais executados em sandbox
    Python isolado (`python -I`, `timeout=2s`);
  - `json_extract`: texto-fonte + chaves obrigatórias + validação de JSON, *grounding* e
    contagem de `null` coerente com a dificuldade;
  - `rag_pos` / `rag_neg`: parágrafos inéditos por área; em `rag_neg`, remoção exata da
    frase-evidência (*Sentence-Drop*) garantindo ausência matemática da resposta;
  - `constraints`: validação programática das 10 famílias determinísticas de formato.
- **Zero vazamento:** descontaminação `13-gram` contra a suíte de avaliação pública e
  verificação contra sobreposição com o conjunto de SFT (`--exclude-jsonl`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.data.dedup import BenchmarkDecontaminator  # noqa: E402


def _load_synth_module():
    spec = importlib.util.spec_from_file_location(
        "generate_sft_synth_ref", ROOT / "scripts/v2/generate_sft_synth.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SYNTH = _load_synth_module()
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


GRPO_CURRICULUM_SYSTEM_PROMPT = (
    "Você é um engenheiro especialista em currículos de Reinforcement Learning (GRPO / RLVR) "
    "para modelos de linguagem compactos nativos em português do Brasil.\n\n"
    "CONTEXTO E OBJETIVO CLARO:\n"
    "- O modelo aluno é o `Khaos-v2` (60M a 150M de parâmetros, contexto curto, PT-BR + Python).\n"
    "- Cada tarefa que você criar será usada no ciclo GRPO Offline: o `Khaos-v2` vai gerar "
    "várias respostas candidatas para o seu prompt, e um verificador automático (sandbox "
    "Python com `assert` reais, parser JSON, checador de restrições ou juiz `Muse-Glimmer`) "
    "vai atribuir notas de 0 a 10 para reforçar as melhores tentativas.\n"
    "- Por isso, respeite rigorosamente a ÁREA e o NÍVEL DE DIFICULDADE pedidos:\n"
    "  * `facil`: tarefa direta de 1 passo, enunciado limpo e objetivo;\n"
    "  * `medio`: envolve 2 passos, caso de borda simples ou 1 campo ausente (`null`);\n"
    "  * `dificil`: lógica composta, distratores sutis ou restrição rigorosa — mas SEMPRE "
    "solucionável por um modelo compacto em até 180 tokens, sem bibliotecas externas.\n"
    "- Escreva 100% em português do Brasil natural e variado (nunca use chinês/CJK, nunca "
    "cite 'Khaos', 'GRPO' ou 'dificuldade' dentro do enunciado final ao usuário)."
)


@dataclass(frozen=True)
class PromptSpec:
    slot_id: str
    category: str  # python | json | rag | constraints
    track: str  # python_rlvr | json_extract | rag_pos | rag_neg | constraints
    difficulty: str  # facil | medio | dificil
    area: str
    detail: str
    constraint_kind: str = ""
    constraint_param: int = 0


def build_default_50_blueprint() -> list[PromptSpec]:
    """Plano padrão de 50 prompts inéditos cobrindo 5 trilhas, 3 dificuldades e 50 áreas."""
    specs: list[PromptSpec] = []

    # 1. Python RLVR com testes reais em sandbox (14 prompts: 5 fácil, 5 médio, 4 difícil)
    py_items = [
        (
            "facil",
            "matemática básica",
            "calcular média aritmética de uma lista de números (retornar 0.0 se vazia)",
        ),
        ("facil", "strings PT-BR", "contar quantas vogais acentuadas ou não existem em uma frase"),
        (
            "facil",
            "finanças pessoais",
            "aplicar desconto percentual a um preço arredondando para 2 casas",
        ),
        (
            "facil",
            "física e unidades",
            "converter temperatura de Celsius para Fahrenheit e Kelvin em tupla",
        ),
        ("facil", "listas e filtros", "filtrar números pares positivos mantendo a ordem original"),
        (
            "medio",
            "e-commerce e carrinho",
            "calcular subtotal do carrinho com frete grátis acima de um limite",
        ),
        (
            "medio",
            "dicionários e estoque",
            "mesclar dois dicionários de estoque somando quantidades de itens repetidos",
        ),
        (
            "medio",
            "validação de formatos",
            "validar formato simples de CEP brasileiro ('12345-678' ou 8 dígitos)",
        ),
        (
            "medio",
            "educação e notas",
            "classificar aluno em 'aprovado', 'recuperacao' ou 'reprovado' por média e frequência",
        ),
        (
            "medio",
            "parsing de texto",
            "extrair todas as hashtags únicas em minúsculas ordenadas de uma mensagem",
        ),
        (
            "dificil",
            "estatística descritiva",
            "calcular mediana de uma lista numérica sem usar biblioteca statistics",
        ),
        (
            "dificil",
            "RH e folha",
            "calcular imposto progressivo por faixas sobre um salário mensal",
        ),
        (
            "dificil",
            "logística e rotas",
            "agrupar encomendas por cidade somando o peso total em kg",
        ),
        (
            "dificil",
            "algoritmos e texto",
            "comprimir caracteres consecutivos repetidos em run-length encoding "
            "(ex.: 'aaab' -> 'a3b1')",
        ),
    ]
    for i, (diff, area, detail) in enumerate(py_items, 1):
        specs.append(
            PromptSpec(
                slot_id=f"py_rlvr_{diff}_{i:02d}",
                category="python",
                track="python_rlvr",
                difficulty=diff,
                area=area,
                detail=detail,
            )
        )

    # 2. Extração JSON verificável (10 prompts: 3 fácil, 4 médio, 3 difícil)
    json_items = [
        ("facil", "clínica médica", "triagem de paciente com 3 campos todos presentes (0 null)"),
        (
            "facil",
            "reserva de hotel",
            "confirmação de hospedagem com 3 campos todos presentes (0 null)",
        ),
        ("facil", "boletim escolar", "desempenho de aluno com 3 campos todos presentes (0 null)"),
        (
            "medio",
            "contrato de locação",
            "resumo de aluguel com 4 campos sendo exatamente 1 ausente (null)",
        ),
        (
            "medio",
            "vaga de tecnologia",
            "anúncio de vaga com 4 campos sendo exatamente 1 ausente (null)",
        ),
        (
            "medio",
            "rastreio logístico",
            "entrega de pacote com 4 campos sendo exatamente 1 ausente (null)",
        ),
        (
            "medio",
            "evento cultural",
            "festival de música com 4 campos sendo exatamente 1 ausente (null)",
        ),
        (
            "dificil",
            "sinistro de seguro automotivo",
            "relato com números distratores e 5 campos sendo 1 ou 2 ausentes (null)",
        ),
        (
            "dificil",
            "relatório de safra agrícola",
            "boletim de colheita com números distratores e 5 campos sendo 1 ou 2 ausentes (null)",
        ),
        (
            "dificil",
            "nota fiscal de e-commerce",
            "pedido com cupons/valores distratores e 5 campos sendo 1 ou 2 ausentes (null)",
        ),
    ]
    for i, (diff, area, detail) in enumerate(json_items, 1):
        specs.append(
            PromptSpec(
                slot_id=f"json_{diff}_{i:02d}",
                category="json",
                track="json_extract",
                difficulty=diff,
                area=area,
                detail=detail,
            )
        )

    # 3. RAG Positivo — julgado listwise pelo Muse-Glimmer (8 prompts: 3 fácil, 3 médio, 2 difícil)
    rag_pos_items = [
        ("facil", "astronomia", "fato direto sobre uma missão espacial ou planeta"),
        ("facil", "biologia marinha", "fato direto sobre um ecossistema ou espécie oceânica"),
        (
            "facil",
            "literatura brasileira",
            "fato direto sobre um movimento ou obra literária brasileira",
        ),
        ("medio", "energia renovável", "síntese combinando dois dados presentes no parágrafo"),
        ("medio", "engenharia civil", "causa e consequência explícitas sobre pontes ou barragens"),
        ("medio", "neurociência do sono", "relação entre duas fases do sono descritas no texto"),
        (
            "dificil",
            "história econômica do Brasil",
            "detalhe numérico/exceção específica presente no texto",
        ),
        (
            "dificil",
            "computação e criptografia",
            "diferença técnica específica entre dois mecanismos descritos no texto",
        ),
    ]
    for i, (diff, area, detail) in enumerate(rag_pos_items, 1):
        specs.append(
            PromptSpec(
                slot_id=f"rag_pos_{diff}_{i:02d}",
                category="rag",
                track="rag_pos",
                difficulty=diff,
                area=area,
                detail=detail,
            )
        )

    # 4. RAG Negativo por Sentence-Drop — determinístico (8 prompts: 3 fácil, 3 médio, 2 difícil)
    rag_neg_items = [
        (
            "facil",
            "arqueologia sul-americana",
            "pergunta sobre data ou descobridor que será removido do texto",
        ),
        (
            "facil",
            "música brasileira",
            "pergunta sobre álbum ou ano de lançamento que será removido do texto",
        ),
        (
            "facil",
            "geografia do Cerrado",
            "pergunta sobre área ou dado específico que será removido do texto",
        ),
        (
            "medio",
            "direito ambiental",
            "pergunta sobre prazo ou penalidade legal que será removida do texto",
        ),
        (
            "medio",
            "medicina preventiva",
            "pergunta sobre dosagem ou taxa de eficácia que será removida do texto",
        ),
        (
            "medio",
            "climatologia",
            "pergunta sobre estação meteorológica ou recorde que será removido do texto",
        ),
        (
            "dificil",
            "urbanismo e transporte",
            "pergunta sobre custo exato de obra que será removido enquanto outros números ficam",
        ),
        (
            "dificil",
            "gastronomia histórica",
            "pergunta sobre ingrediente específico que será removido enquanto "
            "outros ingredientes ficam",
        ),
    ]
    for i, (diff, area, detail) in enumerate(rag_neg_items, 1):
        specs.append(
            PromptSpec(
                slot_id=f"rag_neg_{diff}_{i:02d}",
                category="rag",
                track="rag_neg",
                difficulty=diff,
                area=area,
                detail=detail,
            )
        )

    # 5. Restrições de formato determinísticas (10 prompts: 3 fácil, 4 médio, 3 difícil)
    const_items = [
        ("facil", "geografia", "capital ou bioma brasileiro", "one_word", 1),
        (
            "facil",
            "matemática cotidiana",
            "cálculo simples em porcentagem ou unidades",
            "one_number",
            1,
        ),
        ("facil", "nutrição e saúde", "benefícios de beber água regularmente", "bullet_list", 3),
        (
            "medio",
            "segurança digital",
            "passos para criar e proteger senhas fortes",
            "numbered_list",
            4,
        ),
        (
            "medio",
            "meio ambiente",
            "explicar reciclagem de alumínio com precisão",
            "exact_sentences",
            2,
        ),
        (
            "medio",
            "educação financeira",
            "definir reserva de emergência de forma objetiva",
            "max_words",
            25,
        ),
        (
            "medio",
            "mobilidade urbana",
            "aviso curto sobre preferência de pedestres na faixa",
            "uppercase",
            1,
        ),
        (
            "dificil",
            "produtividade",
            "dica prática em letras estritamente minúsculas sobre foco",
            "lowercase",
            1,
        ),
        (
            "dificil",
            "banco de dados SQL",
            "consulta SELECT em 1 linha com filtro WHERE e ORDER BY",
            "sql_oneliner",
            1,
        ),
        (
            "dificil",
            "Linux e terminal",
            "comando shell em 1 linha para listar ou contar arquivos .log",
            "bash_oneliner",
            1,
        ),
    ]
    for i, (diff, area, detail, ckind, cparam) in enumerate(const_items, 1):
        specs.append(
            PromptSpec(
                slot_id=f"const_{diff}_{i:02d}",
                category="constraints",
                track="constraints",
                difficulty=diff,
                area=area,
                detail=detail,
                constraint_kind=ckind,
                constraint_param=cparam,
            )
        )

    return specs


def _get_loaded_model_id(base_url: str) -> str | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=2.0) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
            return None
    except Exception:
        return None


def _is_server_up(base_url: str) -> bool:
    return _get_loaded_model_id(base_url) is not None


def _start_qwen_server(
    start_script: Path, *, port: int, max_context: int, reasoning_effort: str, log_path: Path
) -> subprocess.Popen:
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["MAX_RUNNING"] = "4"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    # $1 do start-qwen4.sh é o nome do perfil de experts (ex.: "coding")
    return subprocess.Popen(
        [
            str(start_script),
            "coding",
            "--max-context",
            str(max_context),
        ],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _stop_process_group(proc: subprocess.Popen, base_url: str) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
    for _ in range(10):
        if not _is_server_up(base_url):
            break
        time.sleep(0.5)
    time.sleep(1.0)


def _wait_server_ready(proc: subprocess.Popen, base_url: str, timeout_s: float = 120.0) -> str:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Servidor Qwen4 encerrou prematuramente (rc={proc.returncode}).")
        mid = _get_loaded_model_id(base_url)
        if mid is not None:
            return mid
        time.sleep(1.0)
    raise TimeoutError(f"Servidor Qwen4 não respondeu em {base_url} após {timeout_s:.0f}s.")


def _call_llm(
    base_url: str,
    model: str,
    user_prompt: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 1400,
    reasoning_budget_tokens: int = 256,
    timeout_s: float = 120.0,
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": GRPO_CURRICULUM_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "reasoning_budget_tokens": reasoning_budget_tokens,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"].get("content") or "")
    return _THINK_RE.sub("", raw).strip()


def _extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    val = m.group(1).strip()
    if tag.upper() in ("CODE", "TESTS"):
        val = re.sub(r"^```(?:python)?\s*", "", val)
        val = re.sub(r"\s*```$", "", val)
    return val.strip()


def _extract_json_obj(text: str) -> dict | None:
    lo, hi = text.find("{"), text.rfind("}")
    if lo == -1 or hi <= lo:
        return None
    try:
        obj = json.loads(text[lo : hi + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _generate_python_rlvr(
    spec: PromptSpec, base_url: str, model: str, seed_idx: int
) -> tuple[dict | None, str]:
    prompt_req = (
        f"Crie UM desafio inédito de programação em Python puro para treino RLVR/GRPO.\n"
        f"- Área: {spec.area}\n"
        f"- Tema: {spec.detail}\n"
        f"- Nível de dificuldade: `{spec.difficulty}`\n\n"
        f"Regras obrigatórias:\n"
        f"1. O enunciado em `<PROMPT>` deve pedir explicitamente a assinatura da função "
        f"(ex.: `def ...`) e 1 exemplo curto de entrada/saída, em português do Brasil natural, "
        f"pedindo apenas código Python puro.\n"
        f"2. `<CODE>` deve conter SOMENTE a função em Python puro (biblioteca padrão opcional, "
        f"sem `print`, sem `input`, sem I/O de arquivos/rede, sem testes dentro de `<CODE>`).\n"
        f"3. `<TESTS>` deve conter entre 4 e 6 linhas de `assert` executáveis cobrindo "
        f"casos normais e de borda.\n"
        f"4. Não inclua explicações fora das tags.\n\n"
        f"Formato EXATO da resposta:\n"
        f"<PROMPT>...</PROMPT>\n<CODE>...</CODE>\n<TESTS>...</TESTS>"
    )
    raw = _call_llm(base_url, model, prompt_req, max_tokens=1600, reasoning_budget_tokens=384)
    user_p = _extract_tag(raw, "PROMPT")
    code = _extract_tag(raw, "CODE")
    tests = _extract_tag(raw, "TESTS")
    if not user_p or not code or not tests:
        return None, "missing_tags"
    if _has_cjk(user_p) or _has_cjk(code) or _has_cjk(tests):
        return None, "cjk_detected"
    if len(re.findall(r"^\s*assert\s+", tests, re.MULTILINE)) < 3:
        return None, "too_few_asserts"

    ok, reason = _SYNTH.verify_python_snippet(code, tests, timeout_s=2.0)
    if not ok:
        return None, f"sandbox:{reason}"

    return {
        "prompt_id": spec.slot_id,
        "category": "python",
        "difficulty": spec.difficulty,
        "area": spec.area,
        "prompt": user_p,
        "meta": {
            "track": "python_rlvr",
            "difficulty": spec.difficulty,
            "area": spec.area,
            "ref_answer": f"```python\n{code}\n```",
            "tests": tests,
        },
    }, "ok"


def _generate_json_extract(
    spec: PromptSpec, base_url: str, model: str, seed_idx: int
) -> tuple[dict | None, str]:
    null_rule = (
        "TODAS as chaves devem estar presentes no texto (nenhum valor `null`)."
        if spec.difficulty == "facil"
        else "Exatamente 1 chave deve estar ausente no texto (valor `null`)."
        if spec.difficulty == "medio"
        else (
            "Entre 1 e 2 chaves devem estar ausentes (`null`) e inclua "
            "1 número/data distrator no texto."
        )
    )
    prompt_req = (
        f"Crie UM exercício inédito de extração de dados em JSON estrito em PT-BR.\n"
        f"- Área: {spec.area}\n"
        f"- Cenário: {spec.detail}\n"
        f"- Nível de dificuldade: `{spec.difficulty}`\n"
        f"- Regra de campos ausentes: {null_rule}\n\n"
        f"Retorne APENAS um objeto JSON válido com exatamente estas chaves:\n"
        f'{{"source_text": "parágrafo realista de 2 a 4 frases em PT-BR", '
        f'"required_keys": ["chave1", "chave2", ...], '
        f'"json_output": {{"chave1": ..., "chave2": ...}}}}\n'
        f"Regras: todos os valores string não-nulos em `json_output` devem aparecer literalmente "
        f"no `source_text` (mesma grafia). Use chaves em snake_case em português."
    )
    raw = _call_llm(base_url, model, prompt_req, max_tokens=1100, reasoning_budget_tokens=256)
    obj = _extract_json_obj(raw)
    if obj is None:
        return None, "invalid_outer_json"
    src = str(obj.get("source_text", "")).strip()
    keys = obj.get("required_keys")
    out = obj.get("json_output")
    if not src or not isinstance(keys, list) or not isinstance(out, dict):
        return None, "missing_fields"
    if _has_cjk(src) or _has_cjk(json.dumps(out, ensure_ascii=False)):
        return None, "cjk_detected"
    if set(out.keys()) != {str(k) for k in keys}:
        return None, "keys_mismatch"

    null_cnt = sum(1 for v in out.values() if v is None)
    if spec.difficulty == "facil" and null_cnt != 0:
        return None, "expected_no_null"
    if spec.difficulty in ("medio", "dificil") and null_cnt < 1:
        return None, "expected_null"

    src_low = _SYNTH._norm_txt(src)
    for v in out.values():
        if isinstance(v, str) and len(v.strip()) >= 3 and _SYNTH._norm_txt(v) not in src_low:
            return None, "hallucinated_value"

    keys_str = ", ".join(f'"{k}"' for k in keys)
    tpl = _SYNTH.JSON_PROMPT_TEMPLATES[(seed_idx * 7 + 3) % len(_SYNTH.JSON_PROMPT_TEMPLATES)]
    null_hint = (
        _SYNTH._JSON_NULL_HINTS[seed_idx % (len(_SYNTH._JSON_NULL_HINTS) - 1)]
        if null_cnt > 0
        else ""
    )
    user_p = tpl.format(text=src, keys=keys_str, null_hint=null_hint)
    return {
        "prompt_id": spec.slot_id,
        "category": "json",
        "difficulty": spec.difficulty,
        "area": spec.area,
        "prompt": user_p,
        "meta": {
            "track": "json_extract",
            "difficulty": spec.difficulty,
            "area": spec.area,
            "required_keys": [str(k) for k in keys],
            "source_text": src,
            "ref_answer": json.dumps(out, ensure_ascii=False),
        },
    }, "ok"


def _generate_rag(
    spec: PromptSpec, base_url: str, model: str, seed_idx: int
) -> tuple[dict | None, str]:
    is_neg = spec.track == "rag_neg"
    extra_rule = (
        "IMPORTANTE: o fato perguntado deve aparecer em APENAS UMA frase isolada "
        "(`evidence_sentence`) e NÃO pode ser repetido nem sugerido nas outras frases do "
        "parágrafo, pois essa frase será removida para testar recusa/abstenção."
        if is_neg
        else (
            "A resposta deve estar claramente suportada pelo parágrafo, "
            "sem exigir conhecimento externo."
        )
    )
    prompt_req = (
        f"Crie UM exercício inédito de compreensão de texto (RAG fechado) em PT-BR.\n"
        f"- Área: {spec.area}\n"
        f"- Foco: {spec.detail}\n"
        f"- Nível de dificuldade: `{spec.difficulty}`\n"
        f"- {extra_rule}\n\n"
        f"Retorne APENAS um objeto JSON válido com:\n"
        f'{{"paragraph": "parágrafo informativo e coeso de 4 a 5 frases curtas em PT-BR", '
        f'"evidence_sentence": "cópia literal exata de 1 frase do paragraph que responde", '
        f'"question": "pergunta objetiva em PT-BR", '
        f'"answer": "resposta curta e direta (1 frase) baseada somente no parágrafo"}}'
    )
    raw = _call_llm(base_url, model, prompt_req, max_tokens=1100, reasoning_budget_tokens=256)
    obj = _extract_json_obj(raw)
    if obj is None:
        return None, "invalid_json"
    para = re.sub(r"\s+", " ", str(obj.get("paragraph", ""))).strip()
    ev = re.sub(r"\s+", " ", str(obj.get("evidence_sentence", ""))).strip()
    q = str(obj.get("question", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if not para or not q or not ans or _has_cjk(para + q + ans):
        return None, "empty_or_cjk"

    tpl = _SYNTH.RAG_PROMPT_TEMPLATES[(seed_idx * 5 + 11) % len(_SYNTH.RAG_PROMPT_TEMPLATES)]
    if not is_neg:
        if len(para) < 180 or len(ans.split()) > 45:
            return None, "bad_length"
        user_p = tpl.format(text=para, question=q)
        return {
            "prompt_id": spec.slot_id,
            "category": "rag",
            "difficulty": spec.difficulty,
            "area": spec.area,
            "prompt": user_p,
            "meta": {
                "track": "rag_pos",
                "difficulty": spec.difficulty,
                "area": spec.area,
                "ref_answer": ans,
            },
        }, "ok"

    # RAG Negativo garantido por Sentence-Drop
    sents = _SYNTH.split_pt_sentences(para)
    if len(sents) < 3 or not ev:
        return None, "too_few_sentences"
    ev_norm = _SYNTH._norm_txt(ev)
    drop_idx = None
    for i, s in enumerate(sents):
        if ev_norm in _SYNTH._norm_txt(s) or _SYNTH._norm_txt(s) in ev_norm:
            drop_idx = i
            break
    if drop_idx is None:
        ev_words = _SYNTH._content_words(ev)
        best_i, best_ov = None, 0.0
        for i, s in enumerate(sents):
            sw = _SYNTH._content_words(s)
            if ev_words and sw:
                ov = len(ev_words & sw) / max(1, len(ev_words))
                if ov > best_ov:
                    best_i, best_ov = i, ov
        if best_i is not None and best_ov >= 0.65:
            drop_idx = best_i
    if drop_idx is None:
        return None, "evidence_not_found"
    remaining = [s for i, s in enumerate(sents) if i != drop_idx]
    dropped_ctx = " ".join(remaining)
    ans_keys = _SYNTH._content_words(ans) - _SYNTH._content_words(q)
    rem_words = _SYNTH._content_words(dropped_ctx)
    if not ans_keys or (ans_keys & rem_words):
        return None, "answer_still_leaks_after_drop"

    user_p = tpl.format(text=dropped_ctx, question=q)
    return {
        "prompt_id": spec.slot_id,
        "category": "rag",
        "difficulty": spec.difficulty,
        "area": spec.area,
        "prompt": user_p,
        "meta": {
            "track": "rag_neg_sentence_drop",
            "difficulty": spec.difficulty,
            "area": spec.area,
            "ref_answer": "Não consta no texto fornecido.",
        },
    }, "ok"


def _constraint_instruction_hint(kind: str, param: int) -> str:
    hints = {
        "one_word": "responder com EXATAMENTE 1 única palavra (sem pontuação extra nem frase)",
        "one_number": "responder com EXATAMENTE 1 único número (sem texto antes ou depois)",
        "bullet_list": (
            f"responder com uma lista de marcadores iniciados por '- ' contendo "
            f"EXATAMENTE {param} itens, sem texto antes ou depois"
        ),
        "numbered_list": (
            f"responder com uma lista numerada ('1. ', '2. ', ...) contendo "
            f"EXATAMENTE {param} itens, sem texto antes ou depois"
        ),
        "exact_sentences": (
            f"responder em EXATAMENTE {param} frases completas terminadas em ponto final"
        ),
        "max_words": (
            f"responder em no máximo {param} palavras (mínimo 3 palavras, no máximo 2 linhas)"
        ),
        "uppercase": "responder usando APENAS LETRAS MAIÚSCULAS (máximo 200 caracteres)",
        "lowercase": (
            "responder usando apenas letras minúsculas "
            "(nenhuma letra maiúscula, máximo 200 caracteres)"
        ),
        "sql_oneliner": (
            "responder com uma única consulta SQL válida em 1 linha começando por SELECT "
            "e contendo FROM (sem blocos ```)"
        ),
        "bash_oneliner": (
            "responder com um único comando Bash válido em 1 linha "
            "(sem blocos ``` e sem comentário #)"
        ),
    }
    return hints[kind]


def _generate_constraint(
    spec: PromptSpec, base_url: str, model: str, seed_idx: int
) -> tuple[dict | None, str]:
    hint = _constraint_instruction_hint(spec.constraint_kind, spec.constraint_param)
    prompt_req = (
        f"Crie UM exercício inédito de seguimento estrito de restrição de formato em PT-BR.\n"
        f"- Área: {spec.area}\n"
        f"- Assunto: {spec.detail}\n"
        f"- Nível de dificuldade: `{spec.difficulty}`\n"
        f"- Restrição OBRIGATÓRIA a pedir no enunciado: {hint}.\n\n"
        f"Retorne APENAS um objeto JSON válido com:\n"
        f'{{"prompt": "instrução natural em PT-BR deixando a restrição de formato cristalina", '
        f'"ref_answer": "resposta-exemplo perfeita que cumpre 100% a restrição"}}'
    )
    raw = _call_llm(base_url, model, prompt_req, max_tokens=900, reasoning_budget_tokens=200)
    obj = _extract_json_obj(raw)
    if obj is None:
        return None, "invalid_json"
    user_p = str(obj.get("prompt", "")).strip()
    ref_ans = str(obj.get("ref_answer", "")).strip()
    if not user_p or not ref_ans or _has_cjk(user_p + ref_ans):
        return None, "empty_or_cjk"
    ok, reason = _SYNTH.verify_constraint_example(
        spec.constraint_kind, spec.constraint_param, ref_ans
    )
    if not ok:
        return None, f"constraint:{reason}"
    return {
        "prompt_id": spec.slot_id,
        "category": "constraints",
        "difficulty": spec.difficulty,
        "area": spec.area,
        "prompt": user_p,
        "meta": {
            "track": "constraints",
            "difficulty": spec.difficulty,
            "area": spec.area,
            "constraint_kind": spec.constraint_kind,
            "constraint_param": spec.constraint_param,
            "ref_answer": ref_ans,
        },
    }, "ok"


def _load_existing_prompts(paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "prompt" in rec:
                    seen.add(_SYNTH._norm_txt(str(rec["prompt"])))
                elif rec.get("messages"):
                    seen.add(_SYNTH._norm_txt(str(rec["messages"][0].get("content", ""))))
    return seen


def generate_one_slot(
    spec: PromptSpec,
    *,
    idx: int,
    base_url: str,
    model: str,
    decontaminator: BenchmarkDecontaminator | None,
    existing_prefixes: set[str],
    max_retries: int = 5,
) -> tuple[dict | None, str]:
    gen_fn = {
        "python_rlvr": _generate_python_rlvr,
        "json_extract": _generate_json_extract,
        "rag_pos": _generate_rag,
        "rag_neg": _generate_rag,
        "constraints": _generate_constraint,
    }[spec.track]

    last_err = "unknown"
    for attempt in range(max_retries):
        try:
            rec, reason = gen_fn(spec, base_url, model, idx + attempt * 13)
        except Exception as exc:
            last_err = f"exc:{type(exc).__name__}"
            continue
        if rec is None:
            last_err = reason
            continue
        prefix = _SYNTH._norm_txt(rec["prompt"])
        if prefix in existing_prefixes:
            last_err = "dup_existing_sft"
            continue
        if decontaminator is not None and decontaminator.is_contaminated(rec["prompt"]):
            last_err = "benchmark_contaminated"
            continue
        return rec, "ok"
    return None, last_err


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Gera 50 prompts inéditos e verificados para GRPO.")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="*",
        default=[
            ROOT / "data/sft/v2/synth_v2.jsonl",
            ROOT / "data/sft/v2/synth_muse_pilot10.jsonl",
        ],
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/sft/v2/grpo_prompts_50.jsonl",
    )
    ap.add_argument("--auto-start-qwen", action="store_true")
    ap.add_argument(
        "--resume", action="store_true", help="Reaproveita slots já aprovados no output."
    )
    ap.add_argument("--qwen-script", type=Path, default=Path.home() / "start-qwen4.sh")
    ap.add_argument("--qwen-port", type=int, default=8080)
    ap.add_argument("--qwen-ctx", type=int, default=8192)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    specs = build_default_50_blueprint()
    random.Random(args.seed).shuffle(specs)

    results: list[dict] = []
    done_ids: set[str] = set()
    if args.resume and args.output.exists():
        for ln in args.output.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                results.append(rec)
                done_ids.add(str(rec["prompt_id"]))
    pending_specs = [sp for sp in specs if sp.slot_id not in done_ids]

    existing_prefixes = _load_existing_prompts(args.exclude_jsonl)
    decontam = BenchmarkDecontaminator()
    btexts = _SYNTH.load_excluded_benchmark_texts(
        list(_SYNTH._BENCHMARK_SPECS.keys()), offline_only=True
    )
    for name, txts in btexts.items():
        decontam.add_texts(name, txts)
    print(
        f"=== Gerador de Prompts Inéditos GRPO | alvo={len(specs)} | "
        f"ja_prontos={len(results)} | pendentes={len(pending_specs)} | "
        f"existentes_excluidos={len(existing_prefixes)} | "
        f"13gramas={decontam.stats()['num_shingles']:,} | workers={args.workers} ===",
        flush=True,
    )

    base_url = f"http://127.0.0.1:{args.qwen_port}/v1" if args.auto_start_qwen else args.base_url
    model_id = args.model
    qwen_proc: subprocess.Popen | None = None
    t0 = time.perf_counter()
    failures: list[dict[str, str]] = []
    try:
        if pending_specs:
            if args.auto_start_qwen and not _is_server_up(base_url):
                print(
                    f"  [Qwen4] Subindo {args.qwen_script} (perfil=coding, ctx={args.qwen_ctx})...",
                    flush=True,
                )
                qwen_proc = _start_qwen_server(
                    args.qwen_script,
                    port=args.qwen_port,
                    max_context=args.qwen_ctx,
                    reasoning_effort="low",
                    log_path=args.output.with_suffix(".qwen.log"),
                )
                model_id = _wait_server_ready(qwen_proc, base_url, timeout_s=120.0)
                print(f"  [Qwen4] Pronto em {base_url} (model={model_id})!", flush=True)
            else:
                detected = _get_loaded_model_id(base_url)
                if detected:
                    model_id = detected

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                fut_map = {
                    pool.submit(
                        generate_one_slot,
                        sp,
                        idx=i,
                        base_url=base_url,
                        model=model_id,
                        decontaminator=decontam,
                        existing_prefixes=existing_prefixes,
                        max_retries=args.max_retries,
                    ): sp
                    for i, sp in enumerate(pending_specs)
                }
                for done_n, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
                    sp = fut_map[fut]
                    rec, status = fut.result()
                    if rec is not None:
                        results.append(rec)
                    else:
                        failures.append(
                            {"slot_id": sp.slot_id, "track": sp.track, "reason": status}
                        )
                    if done_n % 5 == 0 or done_n == len(pending_specs):
                        dt = time.perf_counter() - t0
                        print(
                            f"  [prompts] +{done_n}/{len(pending_specs)} | "
                            f"total_aprovados={len(results)}/{len(specs)} | "
                            f"falhas={len(failures)} | {dt:.1f}s",
                            flush=True,
                        )
    finally:
        if qwen_proc is not None:
            print("  [Qwen4] Encerrando servidor para liberar 100% da GPU...", flush=True)
            _stop_process_group(qwen_proc, base_url)
            print("  [Qwen4] Encerrado e VRAM liberada.", flush=True)

    # Ordena de forma estratificada para que cortes `--max-prompts` mantenham equilíbrio
    by_track: dict[str, list[dict]] = {}
    for rec in results:
        by_track.setdefault(str(rec["meta"]["track"]), []).append(rec)
    ordered: list[dict] = []
    keys = sorted(by_track.keys())
    pos = {k: 0 for k in keys}
    while len(ordered) < len(results):
        for k in keys:
            if pos[k] < len(by_track[k]):
                ordered.append(by_track[k][pos[k]])
                pos[k] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_diff: dict[str, int] = {}
    by_t_cnt: dict[str, int] = {}
    for rec in ordered:
        by_diff[rec["difficulty"]] = by_diff.get(rec["difficulty"], 0) + 1
        t = str(rec["meta"]["track"])
        by_t_cnt[t] = by_t_cnt.get(t, 0) + 1

    report = {
        "total_requested": len(specs),
        "total_approved": len(ordered),
        "by_track": by_t_cnt,
        "by_difficulty": by_diff,
        "failures": failures,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "output": str(args.output),
    }
    rep_path = args.output.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"=== Concluído: {len(ordered)}/{len(specs)} prompts salvos em {args.output} ===",
        flush=True,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
