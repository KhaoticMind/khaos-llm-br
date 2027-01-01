"""Testes unitários da Suíte Universal de Avaliação (`src/khaos_core/eval/`)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from khaos_core.eval.backends import OpenAIBackend, _truncate_stops
from khaos_core.eval.protocol import GenerateConfig, LogprobRequest, LogprobResult, ModelBackend
from khaos_core.eval.runner import format_comparison_markdown, run_suite
from khaos_core.eval.tasks_code import extract_python_code, run_python_tests_sandboxed
from khaos_core.eval.tasks_format import eval_format_constraints_pt


class _MockBackend(ModelBackend):
    backend_name = "mock"
    model_id = "mock-model"
    supports_logprobs = True

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self._responses = responses or {}

    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        return [
            LogprobResult(
                sum_logprob=-1.5,
                num_tokens=2,
                exact_match=True,
                byte_len=max(1, len(r.continuation.encode("utf-8"))),
            )
            for r in requests
        ]

    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        total_b = sum(len(t.encode("utf-8")) for t in texts)
        return float(0.7 * total_b), total_b

    def generate(self, prompt: str, config: GenerateConfig) -> str:
        for key, val in self._responses.items():
            if key in prompt:
                return _truncate_stops(val, config.stop)
        return ""


def test_extract_python_code_fenced_and_continuation() -> None:
    fenced = "Aqui está:\n```python\ndef soma(a, b):\n    return a + b\n```\nFim."
    assert extract_python_code(fenced) == "def soma(a, b):\n    return a + b"

    cont = "    return a * 2\n\nprint('ignorar')"
    extracted = extract_python_code(cont, func_header="def dobro(a):")
    assert extracted.startswith("def dobro(a):\n    return a * 2")
    assert "print" not in extracted


def test_run_python_tests_sandboxed_pass_fail_stdlib_and_timeout() -> None:
    ok, msg = run_python_tests_sandboxed(
        "def hyp(a, b):\n    return round(math.hypot(a, b), 2)",
        ["import math"],
        ["assert hyp(3, 4) == 5.0"],
    )
    assert ok is True
    assert msg == "ok"

    ok_fail, msg_fail = run_python_tests_sandboxed(
        "def soma(a, b):\n    return a - b",
        [],
        ["assert soma(2, 3) == 5"],
    )
    assert ok_fail is False
    assert "AssertionError" in msg_fail

    ok_to, msg_to = run_python_tests_sandboxed(
        "def spin():\n    while True:\n        pass",
        [],
        ["spin()"],
        timeout_s=0.4,
    )
    assert ok_to is False
    assert msg_to == "timeout"


def test_format_constraints_pt_scoring() -> None:
    mock = _MockBackend(
        {
            "Curitiba": '{"projeto": "Khaos", "ano": 2026, "cidade": "Curitiba"}',
            "Maria comprou": '{"pessoa": "Maria", "quantidade": 3, "valor": 120}',
            "Aurora": "Dra. Helena",
            "BRASIL": "BRASIL",
            "15 + 27": "42",
        }
    )
    res = eval_format_constraints_pt(mock, max_items=30)
    assert res.status == "ok"
    assert res.tier == 4
    assert res.metrics["n"] == 30
    assert res.metrics["json_exact_pct"] == pytest.approx(20.0)
    assert res.metrics["rag_acc_pct"] == pytest.approx(10.0)
    assert res.metrics["constraint_pass_pct"] == pytest.approx(20.0)


def test_openai_backend_mocked_logprobs_and_chat() -> None:
    def _fake_post(_self, endpoint: str, payload: dict) -> dict:
        if endpoint == "/completions" and payload.get("echo"):
            return {
                "choices": [
                    {
                        "logprobs": {
                            "tokens": ["Olá", " mundo"],
                            "token_logprobs": [None, -0.5],
                            "text_offset": [0, 3],
                            "top_logprobs": [{}, {" mundo": -0.5}],
                        }
                    }
                ]
            }
        if endpoint == "/chat/completions":
            return {"choices": [{"message": {"content": "BRASIL"}}]}
        return {"choices": [{"text": "42\n\nTexto: extra"}]}

    with patch.object(OpenAIBackend, "_post_json", _fake_post):
        bk = OpenAIBackend("http://127.0.0.1:8080/v1", "mock-llm", probe_logprobs=True)
        assert bk.supports_logprobs is True

        lps = bk.score_logprobs([LogprobRequest(context="Olá", continuation=" mundo")])
        assert len(lps) == 1
        assert lps[0].sum_logprob == pytest.approx(-0.5)
        assert lps[0].num_tokens == 1
        assert lps[0].exact_match is True

        chat_out = bk.generate("Qual país?", GenerateConfig(use_chat_format=True))
        assert chat_out == "BRASIL"

        comp_out = bk.generate(
            "15+27=", GenerateConfig(use_chat_format=False, stop=("\n\nTexto:",))
        )
        assert comp_out == "42"


def test_run_suite_resume_and_comparison_markdown(tmp_path: Path) -> None:
    out_a = tmp_path / "model_a.json"
    out_b = tmp_path / "model_b.json"

    bk_a = _MockBackend({"Curitiba": '{"projeto": "Khaos", "ano": 2026, "cidade": "Curitiba"}'})
    bk_a.model_id = "model_a"
    rep = run_suite(bk_a, tasks=("format_constraints_pt",), out_path=out_a, max_items=10)
    assert out_a.exists()
    assert rep["schema_version"] == "1.0"
    assert rep["tasks"]["format_constraints_pt"]["metrics"]["json_exact_pct"] == pytest.approx(10.0)

    # Retomada usa cache sem erro
    rep2 = run_suite(
        bk_a, tasks=("format_constraints_pt",), out_path=out_a, max_items=10, resume=True
    )
    assert rep2["tasks"]["format_constraints_pt"]["metrics"]["json_exact_pct"] == pytest.approx(
        10.0
    )

    # Segundo relatório e tabela Markdown comparativa
    out_b.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "model": {"model_id": "model_b", "backend": "openai"},
                "tasks": {
                    "format_constraints_pt": {
                        "tier": 4,
                        "status": "ok",
                        "metrics": {"overall_pass_pct": 50.0, "json_exact_pct": 80.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    md = format_comparison_markdown([out_a, out_b])
    assert "| `model_a` | `mock` |" in md
    assert "| `model_b` | `openai` |" in md
    assert "80.0" in md
