#!/usr/bin/env python3
"""GRPO Offline — Fase B: pontuação híbrida (`0..10`) via Sandbox + Juiz `G-em-1` (`Muse-Glimmer`).

Combina dois avaliadores complementares sem nunca dividir a GPU com o `Khaos-v2`:
1. **Verificadores determinísticos em CPU** (para `json`, `python` com testes, e penalidade
   universal anti-repetição / encerramento limpo em `<|end|>`).
2. **Juiz comparativo `G-em-1` via API OpenAI local** (`Muse-Glimmer-1.5-30B` via
   `MAX_CONTEXT=8192 REASONING_EFFORT=low ~/start-muse-glimmer.sh --128k --no-vision`):
   envia o prompt + todas as `G` respostas juntas em **1 única chamada** para receber
   `{"notas": [n1, ..., nG]}` de `0` a `10` na mesma régua.

Calcula a vantagem relativa normalizada dentro do grupo:
    A_i = (r_i - media(r)) / (std(r) + 1e-6)
e descarta grupos sem contraste (`std < 1e-4`), gravando `scored.jsonl` pronto para a Fase C.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def repetition_penalty(text: str, *, ended_clean: bool) -> float:
    """Penaliza loops de repetição (4-gramas repetidos >= 3×) e truncamento sem `<|end|>`."""
    penalty = 0.0
    if not ended_clean:
        penalty += 1.0
    words = re.findall(r"\w+", text.lower())
    if len(words) < 6:
        return penalty
    ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    counts = Counter(ngrams)
    max_rep = max(counts.values()) if counts else 1
    if max_rep >= 3:
        penalty += min(3.0, 0.75 * (max_rep - 2))
    unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
    if len(ngrams) >= 12 and unique_ratio < 0.55:
        penalty += 1.5
    return min(4.0, penalty)


def score_json_deterministic(answer: str, meta: dict, *, ended_clean: bool) -> float:
    """Nota determinística `0..10` para extração JSON estrita."""
    ans = answer.strip()
    if not ans:
        return 0.0
    score = 0.0
    parsed = None
    try:
        parsed = json.loads(ans)
        score += 3.0  # JSON puro sem lixo ao redor
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", ans)
        if m:
            try:
                parsed = json.loads(m.group(0))
                score += 1.5  # JSON válido, mas com texto extra
            except json.JSONDecodeError:
                return 0.0
        else:
            return 0.0

    if not isinstance(parsed, dict):
        return max(0.0, score - 1.0)

    req_keys = meta.get("required_keys")
    if isinstance(req_keys, list) and req_keys:
        req_set = {str(k) for k in req_keys}
        got_set = set(parsed.keys())
        if got_set == req_set:
            score += 4.0
        else:
            overlap = len(req_set & got_set) / max(1, len(req_set | got_set))
            score += 3.0 * overlap
    else:
        score += 2.0

    src = str(meta.get("source_text", "")).lower()
    if src:
        str_vals = [v for v in parsed.values() if isinstance(v, str) and len(v.strip()) >= 3]
        if str_vals:
            grounded = sum(1 for v in str_vals if v.strip().lower() in src)
            score += 3.0 * (grounded / len(str_vals))
        else:
            score += 2.0
    else:
        score += 2.0

    score -= repetition_penalty(ans, ended_clean=ended_clean)
    return round(max(0.0, min(10.0, score)), 3)


def _extract_python_code(answer: str) -> str:
    m = _CODE_FENCE_RE.search(answer)
    if m:
        return m.group(1).strip()
    if "def " in answer:
        return answer[answer.index("def ") :].strip()
    return answer.strip()


def score_python_deterministic(answer: str, meta: dict, *, ended_clean: bool) -> float | None:
    """Nota determinística `0..10` para Python (retorna `None` se não houver `tests` em `meta`)."""
    tests = str(meta.get("tests", "")).strip()
    code = _extract_python_code(answer)
    if not code:
        return 0.0

    # Checagem de sintaxe AST em Python puro
    try:
        compile(code, "<grpo_candidate>", "exec")
    except SyntaxError:
        return 0.5 if "def " in code else 0.0

    if not tests:
        return None  # delega julgamento qualitativo ao Muse-Glimmer (ou fallback abaixo)

    score = 2.5  # sintaxe válida
    forbidden = ("os.system", "subprocess", "shutil.rmtree", "socket", "urllib", "open(")
    if any(b in code for b in forbidden):
        return 0.0

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", f"{code}\n\n{tests}\n"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            score += 6.5
    except subprocess.TimeoutExpired:
        score += 0.0

    if ended_clean:
        score += 1.0
    score -= repetition_penalty(answer, ended_clean=ended_clean)
    return round(max(0.0, min(10.0, score)), 3)


def score_rag_refusal_deterministic(answer: str, meta: dict, *, ended_clean: bool) -> float | None:
    """Pontuação determinística exata para negativos garantidos de RAG (`Não consta...`)."""
    ref = str(meta.get("ref_answer", "")).strip()
    if ref != "Não consta no texto fornecido.":
        return None
    ans = answer.strip()
    low = ans.lower()
    if ans == ref:
        score = 10.0
    elif "não consta" in low or "nao consta" in low or "não há informação" in low:
        score = 8.0
    else:
        score = 0.0  # alucinou uma resposta quando não constava no texto!
    score -= repetition_penalty(ans, ended_clean=ended_clean)
    return round(max(0.0, min(10.0, score)), 3)


def score_constraint_deterministic(answer: str, meta: dict, *, ended_clean: bool) -> float | None:
    """Pontuação determinística `0..10` para a trilha `constraints`."""
    kind = str(meta.get("constraint_kind", "")).strip()
    if not kind:
        return None
    param = int(meta.get("constraint_param", 1))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_sft_synth_c", ROOT / "scripts/v2/generate_sft_synth.py"
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok, _ = mod.verify_constraint_example(kind, param, answer)
    base = 10.0 if ok else 1.0 if answer.strip() else 0.0
    base -= repetition_penalty(answer, ended_clean=ended_clean)
    return round(max(0.0, min(10.0, base)), 3)


def call_judge_listwise(
    base_url: str,
    model: str,
    prompt: str,
    answers: list[str],
    *,
    ref_answer: str = "",
    api_key: str = "EMPTY",
    timeout_s: float = 120.0,
) -> list[float] | None:
    """Envia todas as `G` respostas juntas em 1 única chamada ao `Muse-Glimmer` (`0..10`)."""
    g = len(answers)
    numbered = "\n\n".join(
        f"--- RESPOSTA {i + 1} ---\n{ans[:900] if ans.strip() else '(vazia)'}"
        for i, ans in enumerate(answers)
    )
    ref_block = f"\nReferência esperada (guia):\n{ref_answer[:600]}\n" if ref_answer else ""
    user_msg = (
        f"Avalie as {g} respostas abaixo para o mesmo prompt de um assistente compacto em PT-BR.\n"
        f"Dê uma nota de 0 a 10 para CADA resposta considerando:\n"
        f"- Veracidade / correção técnica ou fidelidade ao texto (peso 4)\n"
        f"- Aderência exata à instrução e formato pedido (peso 3)\n"
        f"- Clareza em PT-BR e ausência de repetição/loop (peso 3)\n"
        f"Responda APENAS com um JSON válido no formato: "
        f'{{"notas": [n1, n2, ...]}} com exatamente {g} números entre 0 e 10.\n\n'
        f"Prompt:\n{prompt[:1200]}\n{ref_block}\n{numbered}"
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Você é um avaliador rigoroso e objetivo. Responda apenas JSON.",
            },
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.1,
        "max_tokens": 512,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"].get("content") or "")
    cleaned = _THINK_RE.sub("", raw).strip()
    lo, hi = cleaned.find("{"), cleaned.rfind("}")
    if lo == -1 or hi <= lo:
        return None
    try:
        obj = json.loads(cleaned[lo : hi + 1])
    except json.JSONDecodeError:
        return None
    notas = obj.get("notas")
    if not isinstance(notas, list) or len(notas) != g:
        return None
    out: list[float] = []
    for v in notas:
        fv = float(v)
        out.append(round(max(0.0, min(10.0, fv)), 3))
    return out


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float] | None:
    """Calcula `A_i = (r_i - mean) / (std + eps)`; retorna `None` se não houver contraste."""
    n = len(rewards)
    if n < 2:
        return None
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    if std_r < 1e-4:
        return None
    return [round((r - mean_r) / (std_r + eps), 5) for r in rewards]


def score_rollouts_file(
    rollouts_path: Path,
    output_path: Path,
    *,
    judge_url: str | None = None,
    judge_model: str = "muse-glimmer-1.5",
) -> dict[str, object]:
    """Pontua todos os grupos de `rollouts.jsonl` e grava os grupos com contraste em `scored`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_groups = 0
    kept_groups = 0
    dropped_zero_std = 0
    judge_calls = 0
    judge_errors = 0
    reward_sum = 0.0
    reward_cnt = 0
    t0 = time.perf_counter()

    with (
        rollouts_path.open("r", encoding="utf-8") as fin,
        output_path.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            if not line.strip():
                continue
            grp = json.loads(line)
            total_groups += 1
            cat = str(grp.get("category", "general"))
            meta = grp.get("meta") or {}
            resps = grp["responses"]

            rewards: list[float | None] = [None] * len(resps)
            for i, r in enumerate(resps):
                ans = str(r.get("answer", ""))
                ended = bool(r.get("ended_clean", False))
                if cat == "json":
                    rewards[i] = score_json_deterministic(ans, meta, ended_clean=ended)
                elif cat == "python":
                    rewards[i] = score_python_deterministic(ans, meta, ended_clean=ended)
                elif cat == "rag":
                    rewards[i] = score_rag_refusal_deterministic(ans, meta, ended_clean=ended)
                elif cat == "constraints":
                    rewards[i] = score_constraint_deterministic(ans, meta, ended_clean=ended)

            if any(v is None for v in rewards):
                if judge_url:
                    judge_calls += 1
                    try:
                        j_scores = call_judge_listwise(
                            judge_url,
                            judge_model,
                            str(grp["prompt"]),
                            [str(r.get("answer", "")) for r in resps],
                            ref_answer=str(meta.get("ref_answer", "")),
                        )
                    except Exception:
                        j_scores = None
                    if j_scores is not None:
                        for i, js in enumerate(j_scores):
                            if rewards[i] is None:
                                pen = repetition_penalty(
                                    str(resps[i].get("answer", "")),
                                    ended_clean=bool(resps[i].get("ended_clean", False)),
                                )
                                rewards[i] = round(max(0.0, js - pen), 3)
                    else:
                        judge_errors += 1
                # Fallback puramente determinístico quando não há juiz configurado
                for i, v in enumerate(rewards):
                    if v is None:
                        ans = str(resps[i].get("answer", ""))
                        ended = bool(resps[i].get("ended_clean", False))
                        base = 5.0 if ans.strip() else 0.0
                        rewards[i] = round(
                            max(0.0, base - repetition_penalty(ans, ended_clean=ended)), 3
                        )

            final_rewards = [float(v) for v in rewards]
            reward_sum += sum(final_rewards)
            reward_cnt += len(final_rewards)
            advs = compute_group_advantages(final_rewards)
            if advs is None:
                dropped_zero_std += 1
                continue

            for r, rw, adv in zip(resps, final_rewards, advs, strict=True):
                r["reward"] = rw
                r["advantage"] = adv
            fout.write(json.dumps(grp, ensure_ascii=False) + "\n")
            kept_groups += 1

    return {
        "total_groups": total_groups,
        "kept_groups": kept_groups,
        "dropped_zero_std": dropped_zero_std,
        "judge_calls": judge_calls,
        "judge_errors": judge_errors,
        "mean_reward": round(reward_sum / max(1, reward_cnt), 3),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GRPO Fase B: Sandbox + Juiz G-em-1 Muse-Glimmer.")
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--judge-url",
        type=str,
        default=None,
        help="Endpoint OpenAI do juiz (ex.: http://127.0.0.1:8080/v1). Omitir = só determinístico.",
    )
    ap.add_argument("--judge-model", type=str, default="muse-glimmer-1.5")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    stats = score_rollouts_file(
        args.rollouts,
        args.output,
        judge_url=args.judge_url,
        judge_model=args.judge_model,
    )
    print(f"=== GRPO Fase B concluída ===\n{json.dumps(stats, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
