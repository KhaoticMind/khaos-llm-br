"""Testes unitários do loop de pré-treinamento da `Khaos-v2` (`src/khaos_v2/train/`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from khaos_core.memory import CountTable, build_identity_map
from khaos_core.optim import apply_fp8_training, build_muon_hybrid_optimizers
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM
from khaos_v2.train import PretrainV2Config, pretrain_v2, save_v2_checkpoint


def test_pretrain_v2_config_from_profiles_and_fp8_guard() -> None:
    c60 = PretrainV2Config.from_profile("pilot_60m")
    assert c60.seq_len == 1024
    assert c60.tokens_per_step == 65_536
    assert c60.muon_lr == pytest.approx(4e-3)
    assert c60.adam_lr == pytest.approx(1.5e-3)
    assert c60.adam_scale == pytest.approx(1.5e-3 / 4e-3)

    c150 = PretrainV2Config.from_profile("khaos_v2_150m")
    assert c150.seq_len == 2048
    assert c150.micro_batch_size == 8
    assert c150.tokens_per_step == 65_536

    with pytest.raises(ValueError, match="múltiplo|16"):
        PretrainV2Config(micro_batch_size=1, seq_len=10, use_fp8=True)


def test_pretrain_v2_end_to_end_train_eval_and_resume_cpu(tmp_path: Path) -> None:
    """Testa treino 2-fold COUNT, eval on/off/shuffled + domínios, checkpoint e retomada."""
    shards_dir = tmp_path / "shards"
    count_dir = tmp_path / "count"
    out_dir = tmp_path / "out"
    shards_dir.mkdir()
    count_dir.mkdir()

    # Gera shards sintéticos uint16 (vocab=128)
    pattern = np.array([10, 20, 30, 40, 50, 1], dtype=np.uint16)
    train_arr = np.tile(pattern, 300)  # 1800 tokens
    val_arr = np.tile(pattern, 80)  # 480 tokens
    train_arr.tofile(shards_dir / "train.bin")
    val_arr.tofile(shards_dir / "val.bin")
    val_arr.tofile(shards_dir / "val_pt_general.bin")
    val_arr.tofile(shards_dir / "val_python.bin")

    # Constrói 2 folds out-of-fold + full.npz com proveniência real
    cmap = build_identity_map(128)
    half = len(train_arr) // 2
    for q, (lo, hi) in enumerate([(0, half), (half, len(train_arr))]):
        tbl = CountTable.build(
            train_arr,
            raw_to_canon=cmap,
            max_order=4,
            top_m=8,
            min_count=2,
            excl_start=lo,
            excl_end=hi,
            cms_log2=16,
            num_shards=2,
        )
        tbl.save(count_dir / f"fold_{q}.npz")
    full_tbl = CountTable.build(
        train_arr,
        raw_to_canon=cmap,
        max_order=4,
        top_m=8,
        min_count=2,
        cms_log2=16,
        num_shards=2,
    )
    full_tbl.save(count_dir / "full.npz")

    model_cfg = KhaosV2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
        count_injection="post_prelude",
        count_prelude_layers=2,
        count_table_dropout=0.15,
    )
    train_cfg = PretrainV2Config(
        profile="mini_test",
        shards_dir=shards_dir,
        count_dir=count_dir,
        tokenizer_path=tmp_path / "no_tok.json",
        output_dir=out_dir,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=2,
        max_steps=5,
        warmup_steps=2,
        muon_lr=4e-3,
        adam_lr=1.5e-3,
        use_bf16=False,
        use_fp8=False,
        use_compile=False,
        use_count=True,
        num_folds=2,
        log_interval=1,
        eval_interval=3,
        eval_domain_interval=3,
        eval_batch_size=2,
        eval_batches=4,
        sample_interval=10,
        save_interval=3,
        device="cpu",
    )

    # Fase 1: roda até o passo 3 e salva latest.pt + best.pt + step_000003.pt
    s1 = pretrain_v2(model_cfg, train_cfg, stop_at_step=3)
    assert s1["final_step"] == 3
    assert s1["tokens_seen"] == 3 * train_cfg.tokens_per_step
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "step_000003.pt").exists()
    assert (out_dir / "run_meta.json").exists()
    assert "val_off" in s1["last_eval"]
    assert "val_shuffled" in s1["last_eval"]
    assert "alpha_mean" in s1["last_eval"]["val_on"]
    assert "python" in s1["last_eval"]["domains"]

    # Fase 2: retoma do step 3 até o step 5
    s2 = pretrain_v2(model_cfg, train_cfg, resume_from=out_dir / "latest.pt")
    assert s2["final_step"] == 5
    assert s2["tokens_seen"] == 5 * train_cfg.tokens_per_step
    metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) >= 7
    parsed = [json.loads(ln) for ln in metrics_lines]
    assert any(r["type"] == "eval" and r["step"] == 5 for r in parsed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requer CUDA para checkpoint FP8")
def test_fp8_checkpoint_loads_cleanly_into_non_fp8_model(tmp_path: Path) -> None:
    """Garante que checkpoint salvo em treino FP8 carrega `strict=True` em modelo limpo."""
    cfg = KhaosV2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model_fp8 = KhaosV2ForCausalLM(cfg).to("cuda")
    apply_fp8_training(model_fp8, recipe="tensorwise")
    optimizers, _ = build_muon_hybrid_optimizers(model_fp8, lr=4e-3, adam_lr=1.5e-3, use_fused=True)

    ckpt_path = tmp_path / "fp8_ckpt.pt"
    train_cfg = PretrainV2Config(
        profile="mini_fp8",
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=1,
        device="cuda",
    )
    save_v2_checkpoint(
        ckpt_path,
        model=model_fp8,
        optimizers=optimizers,
        step=1,
        tokens_seen=32,
        best_val_loss=4.5,
        model_cfg=cfg,
        train_cfg=train_cfg,
        train_fingerprint="abc123",
    )

    # Carrega em um modelo limpo (sem FP8) para inferência/avaliação
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    clean_model = KhaosV2ForCausalLM(KhaosV2Config.from_dict(ckpt["model_config"]))
    clean_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert clean_model.lm_head.weight is clean_model.embed_tokens.weight
    x = torch.randint(0, 128, (1, 8))
    logits, _ = clean_model(x)
    assert logits.shape == (1, 8, 128) and torch.isfinite(logits).all()


def test_khaos_v2_backend_score_and_generate_cpu(tmp_path: Path) -> None:
    """Valida `KhaosV2Backend` (`score_logprobs`, `score_texts_nll`, `generate` com KV-Cache)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from khaos_core.eval import GenerateConfig, KhaosV2Backend, LogprobRequest

    vocab = {
        "<|pad|>": 0,
        "<|end_of_text|>": 1,
        "<|end|>": 2,
        "<|unk|>": 3,
        "ola": 4,
        "mundo": 5,
        "brasil": 6,
        "python": 7,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    cfg = KhaosV2Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        use_qk_norm=True,
        count_injection="post_prelude",
        count_prelude_layers=2,
    )
    model = KhaosV2ForCausalLM(cfg)
    optimizers, _ = build_muon_hybrid_optimizers(model, lr=4e-3, adam_lr=1.5e-3, use_fused=False)
    ckpt_path = tmp_path / "mini_v2.pt"
    train_cfg = PretrainV2Config(
        profile="mini_eval",
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=1,
        use_fp8=False,
        device="cpu",
    )
    save_v2_checkpoint(
        ckpt_path,
        model=model,
        optimizers=optimizers,
        step=42,
        tokens_seen=1024,
        best_val_loss=2.5,
        model_cfg=cfg,
        train_cfg=train_cfg,
        train_fingerprint="deadbeef",
    )

    arr = np.tile(np.array([4, 5, 6, 7, 1], dtype=np.uint16), 20)
    tbl = CountTable.build(
        arr,
        raw_to_canon=build_identity_map(16),
        max_order=4,
        top_m=4,
        min_count=2,
        cms_log2=12,
        num_shards=2,
    )
    tbl_path = tmp_path / "full.npz"
    tbl.save(tbl_path)

    for mode in ("on", "off"):
        backend = KhaosV2Backend(
            ckpt_path,
            tokenizer_path=tok_path,
            count_table_path=tbl_path,
            count_mode=mode,
            device="cpu",
            batch_size=2,
        )
        res = backend.score_logprobs([LogprobRequest(context="ola", continuation=" mundo brasil")])
        assert len(res) == 1
        assert res[0].num_tokens >= 1
        assert np.isfinite(res[0].sum_logprob)

        nll, nbytes = backend.score_texts_nll(["ola mundo brasil python"])
        assert nll > 0.0 and nbytes > 0

        gen = backend.generate(
            "ola mundo",
            GenerateConfig(max_new_tokens=6, temperature=0.0, use_chat_format=False),
        )
        assert isinstance(gen, str)
        meta = backend.metadata()
        assert meta["step"] == 42 and meta["count_mode"] == mode
