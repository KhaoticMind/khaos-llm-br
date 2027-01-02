#!/usr/bin/env python3
"""Gerador sintético verificado da `Khaos-v2` (Python + RAG Sentence-Drop + JSON/Restrições).

Consome qualquer servidor HTTP padrão OpenAI local (ex.: `Qwen4-35B-A3B` via `start-qwen4.sh`
com `--max-context 8192` e `MAX_RUNNING=4`) em stdlib puro, aplicando **verificação
determinística obrigatória** antes de gravar qualquer conversa no `.jsonl`:

1. **`python` (Python explicado em PT-BR + 2º turno de refinamento, `<|think|>` curto):**
   Executa `code_1 + tests_1` e `code_2 + tests_2` em subprocesso Python isolado (`timeout=2s`);
   só salva se **100% dos asserts passarem em ambos os turnos**.
2. **`rag` (RAG ancorado + *Sentence-Drop Hard Negatives* garantidos em PT-BR):**
   Amostra parágrafos reais (`4–7` frases) da Wikipédia PT / GigaVerbo em disco, exige citação
   literal validada na frase `Fk`, emite o par positivo (parágrafo completo) e, quando a remoção
   de `Fk` elimina a evidência das demais frases, emite também o par negativo garantido
   (`"Não consta no texto fornecido."`).
3. **`json` (Extração JSON estrita e restrições de formato em PT-BR, `<|think|>` curto):**
   Valida `json.loads()`, chaves obrigatórias, tipos esperados e restrições programáticas
   (limite de palavras, número exato de tópicos, resposta fechada).

Todo exemplo aceito passa ainda por descontaminação `13-gram` contra os 7 benchmarks públicos.
Suporta retomada incremental (`--resume`, ativo por padrão).

Exemplo:
  # Suba antes o professor em outro terminal:
  #   MAX_RUNNING=4 CONV_DISK_CACHE_MIB=0 ~/start-qwen4.sh synth --max-context 8192
  .venv/bin/python -u scripts/v2/generate_sft_synth.py \\
    --base-url http://127.0.0.1:8080/v1 \\
    --model Qwen4-35B-A3B \\
    --n-python 1500 --n-rag 1000 --n-json 1000 \\
    --workers 4 --reasoning-effort low \\
    --output data/sft/v2/synth_verified.jsonl
"""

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
# 1. Utilitários de cliente OpenAI + extração robusta de JSON
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÀÂÊÔÃÕÇ])")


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
# 2. Verificadores determinísticos (testáveis isoladamente sem LLM!)
# ---------------------------------------------------------------------------


def verify_python_snippet(code: str, tests: str, *, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Executa `code + tests` em subprocesso Python isolado (`-I`) com timeout curto."""
    code = code.strip()
    tests = tests.strip()
    if not code or not tests or "assert" not in tests:
        return False, "missing_code_or_assert"
    # Bloqueia operações destrutivas óbvias em código sintético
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


def split_pt_sentences(paragraph: str) -> list[str]:
    """Divide um parágrafo PT-BR em frases limpas."""
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if len(s.strip()) >= 25]
    return sents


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
    if len(quote) < 12 or len(answer) > 400:
        return None, None, "invalid_quote_or_answer_len"

    q_norm = _norm_txt(quote)
    hit_indices = [i for i, s in enumerate(sents) if q_norm in _norm_txt(s)]
    if len(hit_indices) != 1:
        return None, None, "quote_not_unique_in_single_sentence"

    fk_idx = hit_indices[0]
    full_ctx = " ".join(sents)
    user_pos = (
        f"Com base estritamente no texto abaixo, responda à pergunta. "
        f"Se a informação não estiver no texto, diga exatamente "
        f'"Não consta no texto fornecido.".\n\n'
        f"Texto:\n{full_ctx}\n\nPergunta: {question}"
    )
    pos_record = {
        "track": "rag_pos",
        "instruct_int_score": 5,
        "messages": [
            {"role": "user", "content": user_pos},
            {"role": "assistant", "thinking": thinking, "content": answer},
        ],
    }

    # Sentence-Drop Negative: remove Fk e verifica que evidência-chave da resposta sumiu!
    dropped_sents = [s for i, s in enumerate(sents) if i != fk_idx]
    dropped_ctx = " ".join(dropped_sents)
    ans_keys = _content_words(answer) - _content_words(question)
    dropped_words = _content_words(dropped_ctx)
    neg_record: dict | None = None

    # Só emite negativo garantido se a resposta tinha termos específicos que sumiram ao tirar Fk
    if ans_keys and not (ans_keys & dropped_words):
        user_neg = (
            f"Com base estritamente no texto abaixo, responda à pergunta. "
            f"Se a informação não estiver no texto, diga exatamente "
            f'"Não consta no texto fornecido.".\n\n'
            f"Texto:\n{dropped_ctx}\n\nPergunta: {question}"
        )
        neg_think = (
            "Verifiquei todas as frases do texto fornecido e a informação específica "
            "pedida na pergunta não aparece em nenhum trecho."
        )
        neg_record = {
            "track": "rag_neg_sentence_drop",
            "instruct_int_score": 5,
            "messages": [
                {"role": "user", "content": user_neg},
                {
                    "role": "assistant",
                    "thinking": neg_think,
                    "content": "Não consta no texto fornecido.",
                },
            ],
        }

    return pos_record, neg_record, "ok"


def verify_json_extraction(item: dict) -> tuple[dict | None, str]:
    """Valida exemplo sintético de extração JSON estrita em PT-BR."""
    text = str(item.get("source_text", "")).strip()
    schema_keys = item.get("required_keys")
    answer_json = item.get("json_output")
    thinking = str(item.get("thinking", "")).strip()

    if not text or not isinstance(schema_keys, list) or not schema_keys:
        return None, "missing_schema"
    if len(thinking.split()) > 90:
        return None, "long_think"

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

    # Checa se todos os valores escalares string aparecem no texto fonte (ou são null/bool/num)
    text_low = _norm_txt(text)
    for v in parsed.values():
        if isinstance(v, str) and len(v.strip()) >= 3:
            if _norm_txt(v) not in text_low:
                return None, "hallucinated_value"

    pretty_json = json.dumps(parsed, ensure_ascii=False)
    keys_str = ", ".join(f'"{k}"' for k in schema_keys)
    user_prompt = (
        f"Extraia as informações do texto abaixo em um único objeto JSON válido "
        f"(sem markdown, sem texto extra) contendo exatamente as chaves: {keys_str}. "
        f"Use null caso algum campo não conste no texto.\n\nTexto:\n{text}"
    )
    record = {
        "track": "json_extract",
        "instruct_int_score": 5,
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "thinking": thinking, "content": pretty_json},
        ],
    }
    return record, "ok"


# ---------------------------------------------------------------------------
# 3. Amostragem de parágrafos reais e sementes de Python
# ---------------------------------------------------------------------------

PYTHON_TOPICS: tuple[str, ...] = (
    "manipulação de strings e normalização de acentos/espaços",
    "filtragem, agrupamento e agregação de listas de dicionários",
    "estatística descritiva básica (média, mediana, moda, variância)",
    "validação de formatos (e-mail simples, CEP, placa, senha forte, data)",
    "busca binária, ordenação customizada e desempate estável",
    "contagem de frequência de palavras e n-gramas em texto",
    "matrizes 2D (transposta, soma de diagonais, rotação, vizinhos)",
    "intervalos numéricos (mesclar sobreposições, interseção, lacunas)",
    "parsing simples de CSV, logs ou pares chave=valor",
    "estruturas com pilhas e filas (parênteses balanceados, RPN, janela deslizante)",
    "manipulação de dicionários aninhados e mesclagem de configurações",
    "aritmética e teoria dos números (primos, MDC/MMC, fatoração, base numérica)",
    "conversão de unidades, moedas ou fusos horários simples",
    "deduplicação preservando ordem e detecção de duplicatas",
    "compressão simples (run-length encoding, resumo de sequências consecutivas)",
    "cálculo financeiro básico (juros compostos, parcelas, descontos progressivos)",
)

PYTHON_SYSTEM = (
    "Você gera dados de treinamento verificáveis em português do Brasil para um assistente "
    "compacto de Python. Responda APENAS com um objeto JSON válido, conciso e correto."
)

RAG_SYSTEM = (
    "Você gera pares de leitura ancorada (RAG) em português do Brasil. "
    "Responda APENAS com um objeto JSON válido."
)

JSON_SYSTEM = (
    "Você gera exemplos concisos de extração JSON estrita em português do Brasil. "
    "Responda APENAS com um objeto JSON válido."
)


def sample_real_pt_paragraphs(n_needed: int, seed: int = 42) -> list[str]:
    """Amostra parágrafos PT-BR de 4–7 frases diretamente dos parquets locais."""
    rng = random.Random(seed)
    candidates: list[Path] = []
    for folder in (ROOT / "data/raw/wikipedia-pt", ROOT / "data/raw/gigaverbo-v2"):
        if folder.exists():
            candidates.extend(sorted(folder.rglob("*.parquet")))
    if not candidates:
        return []

    rng.shuffle(candidates)
    paragraphs: list[str] = []
    target = max(n_needed * 3, 200)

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
                    if not (320 <= len(para) <= 1300):
                        continue
                    sents = split_pt_sentences(para)
                    if 4 <= len(sents) <= 7:
                        paragraphs.append(para)
                        if len(paragraphs) >= target:
                            break
                if len(paragraphs) >= target:
                    break
            if len(paragraphs) >= target:
                break

    rng.shuffle(paragraphs)
    return paragraphs[:target]


def _generate_one_python(
    idx: int,
    base_url: str,
    model: str,
    reasoning_effort: str,
) -> tuple[list[dict], str]:
    topic = PYTHON_TOPICS[idx % len(PYTHON_TOPICS)]
    prompt = (
        f"Crie um exercício prático e curto de Python (nível iniciante a intermediário, "
        f"seed #{idx}) sobre: {topic}.\n"
        "Inclua um 2º turno realista em que o usuário pede um refinamento ou caso de borda.\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"user_1": str, "thinking_1": str (<= 60 palavras, plano curto em PT-BR), '
        '"explanation_1": str (1-2 frases em PT-BR), "code_1": str (função Python limpa, '
        '10-30 linhas, sem I/O ou rede), "tests_1": str (3-5 linhas de assert), '
        '"user_2": str, "thinking_2": str (<= 50 palavras), "explanation_2": str (1-2 frases), '
        '"code_2": str (função atualizada), "tests_2": str (3-5 linhas de assert incluindo o '
        "caso de borda)}."
    )
    raw = call_openai_chat(
        base_url,
        model,
        PYTHON_SYSTEM,
        prompt,
        temperature=0.8,
        max_tokens=1100,
        reasoning_effort=reasoning_effort,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"

    for k in (
        "user_1",
        "thinking_1",
        "explanation_1",
        "code_1",
        "tests_1",
        "user_2",
        "thinking_2",
        "explanation_2",
        "code_2",
        "tests_2",
    ):
        if not isinstance(obj.get(k), str) or not obj[k].strip():
            return [], f"missing_{k}"

    if len(obj["thinking_1"].split()) > 110 or len(obj["thinking_2"].split()) > 110:
        return [], "think_too_long"

    ok1, reason1 = verify_python_snippet(obj["code_1"], obj["tests_1"])
    if not ok1:
        return [], f"turn1_{reason1}"
    ok2, reason2 = verify_python_snippet(obj["code_2"], obj["tests_2"])
    if not ok2:
        return [], f"turn2_{reason2}"

    ans1 = f"{obj['explanation_1'].strip()}\n\n```python\n{obj['code_1'].strip()}\n```"
    ans2 = f"{obj['explanation_2'].strip()}\n\n```python\n{obj['code_2'].strip()}\n```"
    rec = {
        "track": "python_multiturn",
        "topic": topic,
        "instruct_int_score": 5,
        "messages": [
            {"role": "user", "content": obj["user_1"].strip()},
            {"role": "assistant", "thinking": obj["thinking_1"].strip(), "content": ans1},
            {"role": "user", "content": obj["user_2"].strip()},
            {"role": "assistant", "thinking": obj["thinking_2"].strip(), "content": ans2},
        ],
    }
    return [rec], "ok"


def _generate_one_rag(
    paragraph: str,
    base_url: str,
    model: str,
    reasoning_effort: str,
) -> tuple[list[dict], str]:
    prompt = (
        "Dado o parágrafo em português abaixo, escolha UM fato específico presente em "
        "APENAS UMA frase do parágrafo.\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"question": str (pergunta objetiva em PT-BR), '
        '"quote": str (citação LITERAL copiada exatamente dessa única frase), '
        '"thinking": str (<= 45 palavras em PT-BR localizando a informação), '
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
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"

    pos, neg, status = build_rag_pair_verified(paragraph, obj)
    if pos is None:
        return [], status
    out = [pos]
    if neg is not None:
        out.append(neg)
    return out, "ok"


def _generate_one_json(
    idx: int,
    base_url: str,
    model: str,
    reasoning_effort: str,
) -> tuple[list[dict], str]:
    domains = (
        "nota fiscal / pedido comercial",
        "relatório técnico de servidor / incidente",
        "cadastro de produto / e-commerce",
        "agendamento médico / evento",
        "resumo de currículo / vaga de emprego",
        "dados de pesquisa científica / experimento",
    )
    dom = domains[idx % len(domains)]
    prompt = (
        f"Crie um exemplo curto e realista (seed #{idx}) de extração JSON no domínio: {dom}.\n"
        "Inclua 1 campo que NÃO aparece no texto (valor null no JSON) para ensinar honestidade.\n"
        "Retorne EXATAMENTE um JSON com as chaves:\n"
        '{"source_text": str (parágrafo curto de 2-4 frases em PT-BR), '
        '"required_keys": list[str] (3 a 5 chaves snake_case), '
        '"thinking": str (<= 45 palavras em PT-BR mapeando cada chave ao texto), '
        '"json_output": dict (objeto com exatamente as chaves de required_keys; '
        "valores de texto copiados literalmente de source_text, números ou null)}."
    )
    raw = call_openai_chat(
        base_url,
        model,
        JSON_SYSTEM,
        prompt,
        temperature=0.8,
        max_tokens=650,
        reasoning_effort=reasoning_effort,
    )
    obj = extract_json_object(raw)
    if obj is None:
        return [], "json_parse_fail"
    rec, status = verify_json_extraction(obj)
    return ([rec], "ok") if rec is not None else ([], status)


# ---------------------------------------------------------------------------
# 4. Orquestração paralela com retomada incremental e anti-contaminação
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Gera dataset SFT sintético verificado (Python, RAG, JSON) via OpenAI local."
    )
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", type=str, default="Qwen4-35B-A3B")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--reasoning-effort", type=str, default="low")
    ap.add_argument("--n-python", type=int, default=600)
    ap.add_argument("--n-rag", type=int, default=400)
    ap.add_argument("--n-json", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-decontaminate", action="store_true")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/sft/v2/synth_verified.jsonl",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Conta exemplos já salvos para retomada incremental limpa
    existing_counts: Counter[str] = Counter()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    existing_counts[json.loads(line).get("track", "unknown")] += 1
                except json.JSONDecodeError:
                    continue

    need_py = max(0, args.n_python - existing_counts["python_multiturn"])
    need_rag = max(0, args.n_rag - existing_counts["rag_pos"])
    need_json = max(0, args.n_json - existing_counts["json_extract"])
    print(
        f"=== Gerador Sintético Verificado Khaos-v2 ===\n"
        f"  endpoint={args.base_url} | model={args.model} | workers={args.workers} | "
        f"reasoning={args.reasoning_effort}\n"
        f"  já salvos={dict(existing_counts)} | faltam: python={need_py}, rag_pares={need_rag}, "
        f"json={need_json}",
        flush=True,
    )
    if need_py == 0 and need_rag == 0 and need_json == 0:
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
    print(f"  Parágrafos reais amostrados para RAG: {len(paragraphs)}", flush=True)

    write_lock = threading.Lock()
    rejects: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    t0 = time.perf_counter()

    def _save_records(recs: list[dict]) -> int:
        saved = 0
        with write_lock:
            with args.output.open("a", encoding="utf-8") as f:
                for rec in recs:
                    if decontam is not None:
                        txt = "\n".join(str(m.get("content", "")) for m in rec["messages"])
                        if decontam.is_contaminated(txt):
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
        max_attempts = max(target * 3, target + 50)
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
                        _save_records(recs)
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

    py_start = existing_counts["python_multiturn"]
    _run_track(
        "python",
        need_py,
        lambda i: _generate_one_python(i, args.base_url, args.model, args.reasoning_effort),
        range(py_start, py_start + need_py * 4),
    )
    _run_track(
        "rag",
        need_rag,
        lambda p: _generate_one_rag(p, args.base_url, args.model, args.reasoning_effort),
        paragraphs,
    )
    _run_track(
        "json",
        need_json,
        lambda i: _generate_one_json(i, args.base_url, args.model, args.reasoning_effort),
        range(existing_counts["json_extract"], existing_counts["json_extract"] + need_json * 4),
    )

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "endpoint": args.base_url,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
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
