"""Testes unitários do pipeline de GRPO Offline da `Khaos-v2` (Fases A, B e C em CPU)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from khaos_core.memory import CountTable, build_identity_map
from khaos_core.optim import build_muon_hybrid_optimizers
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train import (
    GRPOV2Config,
    PretrainV2Config,
    grpo_train_v2,
    load_scored_grpo_samples,
    save_v2_checkpoint,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_script(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_grpo_scoring_and_advantages() -> None:
    sc = _load_script("scripts/v2/grpo_score.py", "grpo_score")

    # JSON determinístico
    s_good = sc.score_json_deterministic(
        '{"nome": "Ana", "idade": 30}',
        {"required_keys": ["nome", "idade"], "source_text": "Ana tem 30 anos."},
        ended_clean=True,
    )
    s_bad = sc.score_json_deterministic(
        "Ana tem 30 anos.",
        {"required_keys": ["nome", "idade"], "source_text": "Ana tem 30 anos."},
        ended_clean=True,
    )
    assert s_good == 10.0 and s_bad == 0.0

    # Python determinístico
    py_ok = sc.score_python_deterministic(
        "```python\ndef dobro(x):\n    return x * 2\n```",
        {"tests": "assert dobro(3) == 6"},
        ended_clean=True,
    )
    py_fail = sc.score_python_deterministic(
        "```python\ndef dobro(x):\n    return x + 1\n```",
        {"tests": "assert dobro(3) == 6"},
        ended_clean=True,
    )
    assert py_ok == 10.0 and py_fail is not None and py_fail < 4.0

    # Penalidade de loop repetitivo
    loop_txt = "a casa azul e bonita " * 8
    assert sc.repetition_penalty(loop_txt, ended_clean=False) >= 3.0

    # Vantagens relativas e descarte de std == 0
    assert sc.compute_group_advantages([5.0, 5.0, 5.0]) is None
    adv = sc.compute_group_advantages([10.0, 0.0, 5.0, 5.0])
    assert adv is not None and adv[0] > 0.0 and adv[1] < 0.0


def test_grpo_end_to_end_phases_a_b_c_cpu(tmp_path: Path) -> None:
    ro = _load_script("scripts/v2/grpo_rollout.py", "grpo_rollout")
    sc = _load_script("scripts/v2/grpo_score.py", "grpo_score")

    # Tokenizador mínimo
    vocab = {
        "<|begin_of_text|>": 0,
        "<|end_of_text|>": 1,
        "<|pad|>": 2,
        "<|system|>": 3,
        "<|user|>": 4,
        "<|assistant|>": 5,
        "<|end|>": 6,
        "<|think|>": 7,
        "<|/think|>": 8,
        "<|unk|>": 9,
        "ola": 10,
        "mundo": 11,
        "brasil": 12,
        "python": 13,
        "codigo": 14,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(list(vocab)[:9])
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    tok = Tokenizer.from_file(str(tok_path))

    # Mini modelo + tabela COUNT
    cfg = KhaosV2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_qk_norm=True,
        count_injection="post_prelude",
        count_prelude_layers=2,
    )
    model = KhaosV2ForCausalLM(cfg)
    opts, _ = build_muon_hybrid_optimizers(model, lr=4e-3, adam_lr=1.5e-3, use_fused=False)
    sft_ckpt = tmp_path / "sft.pt"
    save_v2_checkpoint(
        sft_ckpt,
        model=model,
        optimizers=opts,
        step=5,
        tokens_seen=500,
        best_val_loss=2.0,
        model_cfg=cfg,
        train_cfg=PretrainV2Config(profile="mini", seq_len=32, micro_batch_size=2, use_fp8=False),
        train_fingerprint="abc",
    )

    arr = np.tile(np.array([10, 11, 12, 13, 14, 1], dtype=np.uint16), 20)
    tbl = CountTable.build(
        arr,
        raw_to_canon=build_identity_map(32),
        max_order=4,
        top_m=4,
        min_count=2,
        cms_log2=12,
        num_shards=2,
    )
    tbl_path = tmp_path / "full.npz"
    tbl.save(tbl_path)

    # Fase A: gera rollouts em CPU
    rollouts_path = tmp_path / "rollouts.jsonl"
    items = [
        {"prompt_id": "p1", "category": "general", "prompt": "ola mundo", "meta": {}},
        {"prompt_id": "p2", "category": "general", "prompt": "brasil python", "meta": {}},
    ]
    st_a = ro.generate_rollouts_for_items(
        model.eval(),
        tok,
        items,
        output_path=rollouts_path,
        device="cpu",
        table=tbl,
        group_size=3,
        max_new_tokens=8,
        temperature=1.0,
    )
    assert st_a["written"] == 2

    # Injeta contraste garantido para validar Fase B + Fase C
    lines = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines()]
    lines[0]["responses"][0]["ended_clean"] = True
    lines[0]["responses"][0]["answer"] = "ola mundo brasil"
    lines[0]["responses"][1]["ended_clean"] = False
    lines[0]["responses"][1]["answer"] = "ola ola ola ola ola ola ola ola"
    rollouts_path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")

    # Fase B: pontuação determinística
    scored_path = tmp_path / "scored.jsonl"
    st_b = sc.score_rollouts_file(rollouts_path, scored_path, judge_url=None)
    assert st_b["kept_groups"] >= 1

    # Fase C: treino GRPO com ratio + clip + KL k3
    samples = load_scored_grpo_samples(scored_path, max_seq_len=64)
    assert len(samples) >= 2
    out_dir = tmp_path / "grpo_out"
    grpo_cfg = GRPOV2Config(
        policy_checkpoint=sft_ckpt,
        ref_checkpoint=sft_ckpt,
        output_dir=out_dir,
        count_table_path=tbl_path,
        epochs=1,
        micro_batch_size=2,
        grad_accum_steps=1,
        lr=1e-4,
        use_bf16=False,
        use_count=True,
        device="cpu",
    )
    summary = grpo_train_v2(samples, grpo_cfg)
    assert summary["steps"] >= 1
    assert (out_dir / "best.pt").exists()
    loaded = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    m2 = KhaosV2ForCausalLM(KhaosV2Config.from_dict(loaded["model_config"]))
    m2.load_state_dict(loaded["model_state_dict"], strict=True)


def test_grpo_prompt_blueprint_50() -> None:
    gp = _load_script("scripts/v2/generate_grpo_prompts.py", "generate_grpo_prompts")
    specs = gp.build_default_50_blueprint()
    assert len(specs) == 50
    assert len({s.slot_id for s in specs}) == 50
    assert len({s.area for s in specs}) == 50
    assert {s.difficulty for s in specs} == {"facil", "medio", "dificil"}
    assert {s.track for s in specs} == {
        "python_rlvr",
        "json_extract",
        "rag_pos",
        "rag_neg",
        "constraints",
    }
    assert gp._extract_tag("<CODE>\n```python\ndef f(x): return x\n```\n</CODE>", "CODE") == (
        "def f(x): return x"
    )
    assert gp._has_cjk("olá mundo") is False
    assert gp._has_cjk("olá 世界") is True
