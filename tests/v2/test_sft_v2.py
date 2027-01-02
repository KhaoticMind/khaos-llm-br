"""Testes unitários do pipeline de SFT da `Khaos-v2` (multi-turno, `<|think|>` e `COUNT`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from khaos_core.memory import CountTable, build_identity_map
from khaos_core.optim import build_muon_hybrid_optimizers
from khaos_core.sft import (
    IGNORE_INDEX,
    encode_chat_v2,
    format_chat_prompt,
    load_sft_examples,
    split_think_and_answer,
    split_train_val,
)
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train import PretrainV2Config, SFTV2Config, save_v2_checkpoint, sft_train_v2


def _make_mini_tokenizer(tmp_path: Path) -> tuple[Tokenizer, Path]:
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
        "brasilia": 13,
        "raciocinio": 14,
        "resposta": 15,
        "python": 16,
        "codigo": 17,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(
        [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|pad|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
            "<|think|>",
            "<|/think|>",
        ]
    )
    tok_path = tmp_path / "mini_tok.json"
    tok.save(str(tok_path))
    return Tokenizer.from_file(str(tok_path)), tok_path


def test_encode_chat_v2_multiturn_and_think_masking(tmp_path: Path) -> None:
    tok, _ = _make_mini_tokenizer(tmp_path)
    msgs = [
        {"role": "user", "content": "ola brasil"},
        {"role": "assistant", "thinking": "raciocinio", "content": "brasilia"},
        {"role": "user", "content": "python"},
        {"role": "assistant", "content": "codigo"},
    ]
    res = encode_chat_v2(msgs, tok, max_seq_len=128, default_system_prompt="ola mundo")
    assert res is not None
    x_ids, y_ids = res
    assert len(x_ids) == len(y_ids)

    # Garante que tokens do sistema/usuário ficam mascarados (-100) e apenas respostas
    # (incluindo `<|think|>...<|/think|>` e `<|end|>`) recebem supervisão.
    supervised = [t for t in y_ids if t != IGNORE_INDEX]
    id_think_open = tok.token_to_id("<|think|>")
    id_think_close = tok.token_to_id("<|/think|>")
    id_end = tok.token_to_id("<|end|>")
    id_brasilia = tok.token_to_id("brasilia")
    id_codigo = tok.token_to_id("codigo")
    id_mundo = tok.token_to_id("mundo")  # pertence apenas ao system prompt

    assert id_think_open in supervised
    assert id_think_close in supervised
    assert id_brasilia in supervised
    assert id_codigo in supervised
    assert supervised.count(id_end) == 2
    assert id_mundo not in supervised

    prompt = format_chat_prompt(
        [{"role": "user", "content": "ola"}],
        default_system_prompt="ola mundo",
        add_generation_prompt=True,
    )
    assert prompt.startswith("<|begin_of_text|><|system|>\nola mundo<|end|>\n")
    assert prompt.endswith("<|assistant|>\n")


def test_split_think_and_answer() -> None:
    th, ans = split_think_and_answer("<|think|>\npasso 1\n<|/think|>\nresposta final")
    assert th == "passo 1" and ans == "resposta final"

    th2, ans2 = split_think_and_answer("resposta direta")
    assert th2 is None and ans2 == "resposta direta"

    th3, ans3 = split_think_and_answer("<|think|>\nraciocinio cortado")
    assert th3 == "raciocinio cortado" and ans3 == ""


def test_sft_v2_end_to_end_cpu_with_count(tmp_path: Path) -> None:
    tok, tok_path = _make_mini_tokenizer(tmp_path)

    # Cria um dataset JSONL misto (direto + multi-turno com `<|think|>`)
    jsonl_path = tmp_path / "sft.jsonl"
    rows = []
    for i in range(12):
        if i % 2 == 0:
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": "ola brasil"},
                        {"role": "assistant", "thinking": "raciocinio", "content": "brasilia"},
                    ],
                    "instruct_int_score": 5,
                }
            )
        else:
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": "python"},
                        {"role": "assistant", "content": "codigo"},
                        {"role": "user", "content": "ola"},
                        {"role": "assistant", "content": "resposta"},
                    ],
                    "instruct_int_score": 5,
                }
            )
    # Adiciona 1 exemplo com score baixo que deve ser filtrado
    rows.append(
        {
            "messages": [
                {"role": "user", "content": "ola"},
                {"role": "assistant", "content": "mundo"},
            ],
            "instruct_int_score": 2,
        }
    )
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    examples, stats = load_sft_examples(
        [jsonl_path], tok, max_seq_len=64, min_instruct_score=4, default_system_prompt="ola"
    )
    assert stats.kept == 12
    assert stats.skipped_score == 1
    assert stats.multiturn_kept == 6
    assert stats.think_kept == 6

    train_ex, val_ex = split_train_val(examples, val_ratio=0.2, seed=42)

    # Cria checkpoint base mini + tabela COUNT mini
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
    base_model = KhaosV2ForCausalLM(cfg)
    opts, _ = build_muon_hybrid_optimizers(base_model, lr=4e-3, adam_lr=1.5e-3, use_fused=False)
    base_ckpt = tmp_path / "base.pt"
    save_v2_checkpoint(
        base_ckpt,
        model=base_model,
        optimizers=opts,
        step=10,
        tokens_seen=1000,
        best_val_loss=3.0,
        model_cfg=cfg,
        train_cfg=PretrainV2Config(profile="mini", seq_len=32, micro_batch_size=2, use_fp8=False),
        train_fingerprint="abc",
    )

    arr = np.tile(np.array([10, 11, 12, 13, 15, 16, 17, 1], dtype=np.uint16), 20)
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

    out_dir = tmp_path / "sft_out"
    sft_cfg = SFTV2Config(
        base_checkpoint=base_ckpt,
        output_dir=out_dir,
        tokenizer_path=tok_path,
        count_table_path=tbl_path,
        epochs=2,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_lr=1e-3,
        use_bf16=False,
        use_count=True,
        log_interval=2,
        eval_interval=3,
        device="cpu",
    )
    summary = sft_train_v2(train_ex, val_ex, sft_cfg, tokenizer=tok, data_stats=stats.to_dict())
    assert summary["final_step"] > 0
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "run_meta.json").exists()

    # Garante que o checkpoint SFT carrega limpo com `strict=True`
    loaded = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    m2 = KhaosV2ForCausalLM(KhaosV2Config.from_dict(loaded["model_config"]))
    m2.load_state_dict(loaded["model_state_dict"], strict=True)


def test_synth_verifiers_python_rag_and_json() -> None:
    """Valida verificadores determinísticos do gerador sintético (`12e`) sem precisar de LLM."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generate_sft_synth",
        Path(__file__).resolve().parents[2] / "scripts/v2/generate_sft_synth.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1) Sandbox Python
    ok, _ = mod.verify_python_snippet(
        "def soma(a: int, b: int) -> int:\n    return a + b",
        "assert soma(2, 3) == 5\nassert soma(-1, 1) == 0",
    )
    assert ok
    bad, _ = mod.verify_python_snippet(
        "def soma(a, b):\n    return a - b",
        "assert soma(2, 3) == 5",
    )
    assert not bad

    # 2) RAG positivo + Sentence-Drop Hard Negative garantido
    para = (
        "O Projeto Atlas foi iniciado em Campinas com foco em sensores agrícolas. "
        "A equipe técnica utiliza placas solares para alimentar cada estação remota. "
        "Em 2024 o consórcio instalou exatamente 480 estações na região de Ribeirão Preto. "
        "Os dados coletados são publicados em formato aberto para produtores locais."
    )
    pos, neg, status = mod.build_rag_pair_verified(
        para,
        {
            "question": "Quantas estações o consórcio instalou em 2024?",
            "quote": "instalou exatamente 480 estações na região de Ribeirão Preto",
            "thinking": "A terceira frase informa a quantidade exata instalada em 2024.",
            "answer": "Foram instaladas 480 estações em Ribeirão Preto.",
        },
    )
    assert status == "ok"
    assert pos is not None and neg is not None
    assert neg["messages"][1]["content"] == "Não consta no texto fornecido."
    assert "480" not in neg["messages"][0]["content"]

    # 3) Extração JSON estrita (aceita literal + null, rejeita valor inventado)
    rec, st = mod.verify_json_extraction(
        {
            "source_text": "O pedido #904 foi feito por Marina Silva no valor de 250 reais.",
            "required_keys": ["cliente", "valor", "telefone"],
            "thinking": "Cliente e valor constam no texto; telefone não aparece, logo null.",
            "json_output": {"cliente": "Marina Silva", "valor": 250, "telefone": None},
        }
    )
    assert st == "ok" and rec is not None
    bad_rec, bad_st = mod.verify_json_extraction(
        {
            "source_text": "O pedido #904 foi feito por Marina Silva.",
            "required_keys": ["cliente"],
            "thinking": "Extrai cliente.",
            "json_output": {"cliente": "Carlos Souza"},
        }
    )
    assert bad_rec is None and bad_st == "hallucinated_value"

    # 4) Travas de auditoria (catálogos >=100/50, 50+ fraseamentos, constraints, anti-leak)
    assert len(mod.PYTHON_TOPICS) >= 100
    assert len(mod.JSON_DOMAINS) >= 50
    assert len(mod.JSON_PROMPT_TEMPLATES) >= 50
    assert len(mod.RAG_PROMPT_TEMPLATES) >= 50
    assert len(mod.PYTHON_SPEC_TEMPLATES) >= 50
    assert len(mod.CONSTRAINT_SPECS) >= 50
    assert mod.has_think_meta_leak("Pedir algo simples e valido com asserts de teste.")
    assert not mod.has_think_meta_leak("Vou decompor em NFD e remover as marcas combinantes.")
    ok_p, reason_p = mod.verify_python_snippet(
        "def f(x):\n    print(x)\n    return x",
        "assert f(1) == 1",
    )
    assert not ok_p and reason_p == "code_has_print"
    ok_h, reason_h = mod.verify_python_snippet(
        "def f(x):\n    return x\ndef levanta_erro():\n    pass",
        "assert f(1) == 1",
    )
    assert not ok_h and reason_h == "code_has_test_helper"
    dirty_p = "ObjetivoAlertar para recolha http://spam.org " + "a " * 200
    assert not mod.is_clean_pt_paragraph(dirty_p)

    # 5) Verificador de restrições determinísticas
    assert mod.verify_constraint_example("numbered_list", 3, "1. Um\n2. Dois\n3. Três")[0]
    assert not mod.verify_constraint_example("numbered_list", 3, "1. Um\n2. Dois")[0]
    assert mod.verify_constraint_example("one_word", 1, "Brasília")[0]
    assert not mod.verify_constraint_example("one_word", 1, "A capital é Brasília")[0]
    assert mod.verify_constraint_example("uppercase", 1, "AVISO DE MANUTENÇÃO")[0]
    assert mod.verify_constraint_example("sql_oneliner", 1, "SELECT nome FROM clientes;")[0]
