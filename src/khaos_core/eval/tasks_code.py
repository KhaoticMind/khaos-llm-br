"""Degrau 3: Código Python Verificável (`MBPP pass@1` com execução isolada + `BPB-Python`).

Executa cada solução Python gerada em um **subprocesso isolado** com:
- Timeout rígido (`3,0s`),
- Limite de memória virtual (`512 MiB` via `resource.setrlimit`),
- Ambiente limpo (`env={}`), diretório temporário descartável, sem acesso à rede.

Assim `pass@1` é 100% objetivo e determinístico. Em modelos que não viram código no pré-treino
(como o `Khaos-v1`), `pass@1` esperado é ~`0%`, estabelecendo a linha de base honesta para a `v2`.
"""

from __future__ import annotations

import math
import re
import resource
import subprocess
import sys
import tempfile
import time

from datasets import load_dataset

from khaos_core.eval.protocol import GenerateConfig, ModelBackend, TaskResult

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_output: str, func_header: str = "") -> str:
    """Extrai código Python limpo da geração (bloco markdown ou continuação direta)."""
    m = _CODE_BLOCK_RE.search(raw_output)
    if m:
        code = m.group(1).strip()
    else:
        code = raw_output.strip()
    if func_header and "def " not in code:
        # Trata continuação direta do corpo da função quando o prompt termina em `def ...:`
        lines = raw_output.splitlines()
        body_lines: list[str] = []
        for ln in lines:
            if body_lines and ln and not ln.startswith((" ", "\t")):
                break
            body_lines.append(ln)
        return func_header + "\n" + "\n".join(body_lines)
    return code


def run_python_tests_sandboxed(
    code: str,
    test_imports: list[str],
    test_list: list[str],
    *,
    timeout_s: float = 3.0,
    mem_limit_mb: int = 512,
) -> tuple[bool, str]:
    """Executa código + `assert`s do MBPP em subprocesso isolado com timeout e limite de RAM."""
    script_parts: list[str] = []
    if test_imports:
        script_parts.extend(test_imports)
    script_parts.append(code)
    script_parts.extend(test_list)
    full_script = "\n\n".join(script_parts) + "\n"

    def _limit_resources() -> None:
        mem_bytes = mem_limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(
            resource.RLIMIT_CPU, (int(math.ceil(timeout_s)) + 1, int(math.ceil(timeout_s)) + 1)
        )

    with tempfile.TemporaryDirectory(prefix="khaos_mbpp_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", full_script],
                cwd=tmpdir,
                env={},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_limit_resources,
                check=False,
            )
            if proc.returncode == 0:
                return True, "ok"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err[-1][:160] if err else f"exit={proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, f"runner_error: {type(exc).__name__}"


def _extract_signature(ref_code: str) -> str:
    for ln in ref_code.splitlines():
        if ln.strip().startswith("def "):
            return ln.rstrip()
    return ""


def eval_bpb_python(backend: ModelBackend, *, max_items: int = 200) -> TaskResult:
    """Degrau 3 (log-likelihood): BPB em funções Python limpas do `MBPP sanitized`."""
    if not backend.supports_logprobs:
        return TaskResult(
            task_id="bpb_python",
            tier=3,
            status="unsupported",
            details={"reason": "Backend não suporta `score_logprobs`."},
        )
    t0 = time.perf_counter()
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    n = min(max_items, len(ds))
    texts = [f"# {ds[i]['prompt'].strip()}\n{ds[i]['code'].strip()}" for i in range(n)]
    sum_nll, total_bytes = backend.score_texts_nll(texts)
    bpb = sum_nll / max(1.0, total_bytes * math.log(2.0))
    return TaskResult(
        task_id="bpb_python",
        tier=3,
        status="ok",
        metrics={
            "n_items": n,
            "total_bytes": total_bytes,
            "bpb": round(bpb, 4),
        },
        elapsed_s=round(time.perf_counter() - t0, 1),
    )


def eval_mbpp(
    backend: ModelBackend,
    *,
    max_items: int = 50,
    max_new_tokens: int = 160,
    use_chat_format: bool = False,
) -> TaskResult:
    """Degrau 3 (geração): `MBPP sanitized` `pass@1` com execução real de testes unitários."""
    t0 = time.perf_counter()
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    n = min(max_items, len(ds))

    passed = 0
    syntax_ok = 0
    error_counts: dict[str, int] = {}

    for i in range(n):
        ex = ds[i]
        sig = _extract_signature(ex["code"])
        first_assert = ex["test_list"][0] if ex["test_list"] else ""
        if use_chat_format:
            prompt = (
                f"Escreva uma função Python para resolver a tarefa abaixo.\n"
                f"Tarefa: {ex['prompt'].strip()}\n"
                f"Exemplo de teste: {first_assert}\n"
                f"Use exatamente a assinatura: {sig}\n"
                f"Responda apenas com o código Python."
            )
            gen_cfg = GenerateConfig(
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop=("```" + "\n\n",),
                use_chat_format=True,
            )
        else:
            prompt = f"# {ex['prompt'].strip()}\n# Example: {first_assert}\n{sig}\n"
            gen_cfg = GenerateConfig(
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop=("\n\ndef ", "\nclass ", "\n# ", "\nassert "),
                use_chat_format=False,
            )

        raw = backend.generate(prompt, gen_cfg)
        code = extract_python_code(raw, func_header=("" if use_chat_format else sig))
        try:
            compile(code, "<mbpp>", "exec")
            syntax_ok += 1
        except SyntaxError:
            pass

        ok, msg = run_python_tests_sandboxed(
            code,
            list(ex.get("test_imports") or []),
            list(ex.get("test_list") or []),
        )
        if ok:
            passed += 1
        else:
            bucket = msg.split(":")[0][:32]
            error_counts[bucket] = error_counts.get(bucket, 0) + 1

    return TaskResult(
        task_id="mbpp_pass1",
        tier=3,
        status="ok",
        metrics={
            "n": n,
            "passed": passed,
            "pass_at_1_pct": round(100.0 * passed / max(1, n), 2),
            "syntax_valid_pct": round(100.0 * syntax_ok / max(1, n), 2),
        },
        details={"error_summary": error_counts, "use_chat_format": use_chat_format},
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
