#!/usr/bin/env python3
"""CLI interativo e em lote para geração de texto com checkpoints da `Khaos-v2`.

Usa o caminho real de inferência da v2 (`StaticKVCache` + `CountTable.lookup_last`).
Por padrão usa `--device cpu` para permitir inspecionar `best.pt` / `latest.pt` **enquanto
um pré-treino continua rodando na GPU** sem disputar VRAM (passe `--device cuda` quando
a GPU estiver livre).

Exemplos:
  # 1) Bateria padrão de 4 prompts (PT-BR, SciELO, Python, EN) contra o best.pt em CPU
  .venv/bin/python scripts/v2/generate.py

  # 2) Testar um prompt específico comparando COUNT ligado vs. desligado
  .venv/bin/python scripts/v2/generate.py \
    --checkpoint outputs/pretrain/pilot_60m/best.pt \
    --count-mode both \
    --prompt "A inteligência artificial no Brasil"

  # 3) Modo interativo (digite frases no terminal)
  .venv/bin/python scripts/v2/generate.py --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from khaos_core.memory import CountTable, pack_to_device  # noqa: E402
from khaos_core.sft.chat_format import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    format_chat_prompt,
    split_think_and_answer,
)
from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM  # noqa: E402

DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("PT-BR geral", "A inteligência artificial no Brasil"),
    ("PT-BR científico", "O objetivo deste estudo foi avaliar"),
    ("Python", "def calcular_media(valores: list[float]) -> float:\n"),
    ("EN técnico", "In distributed systems, hash tables provide"),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Geração de texto com checkpoints Khaos-v2.")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs/pretrain/pilot_60m/best.pt",
        help="Caminho para best.pt, latest.pt ou step_XXXXXX.pt.",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
        help="Tokenizador oficial Regex-BPE 32.768.",
    )
    ap.add_argument(
        "--count-table",
        type=Path,
        default=ROOT / "outputs/count_tables/v2/full.npz",
        help="Cartucho COUNT .npz usado na geração (ignorado se --count-mode off).",
    )
    ap.add_argument(
        "--count-mode",
        choices=("on", "off", "both"),
        default="on",
        help="Modo do cartucho COUNT: on, off ou both (compara lado a lado).",
    )
    ap.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Prompt a completar (pode repetir a flag várias vezes).",
    )
    ap.add_argument(
        "--interactive",
        action="store_true",
        help="Abre um loop interativo no terminal para testar frases livremente.",
    )
    ap.add_argument(
        "--chat",
        action="store_true",
        help="Formata prompts com o template de chat multi-turno da Khaos-v2 e para no <|end|>.",
    )
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Dispositivo ('cpu' por padrão para não disputar VRAM com treino ativo; ou 'cuda').",
    )
    return ap.parse_args()


@torch.no_grad()
def generate_one(
    model: KhaosV2ForCausalLM,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    device: str,
    table: CountTable | None,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
    stop_on_end: bool = False,
    return_only_new: bool = False,
) -> tuple[str, int, float]:
    """Executa prefill + decode 1-token com `StaticKVCache` e retorna `(texto, n_tok, ms/tok)`."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    autocast_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()

    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        return ("" if return_only_new else prompt), 0, 0.0

    max_ctx = model.config.max_position_embeddings
    ids = ids[-(max_ctx - max_new_tokens) :]
    eos_id = tokenizer.token_to_id("<|end_of_text|>")
    end_id = tokenizer.token_to_id("<|end|>") if stop_on_end else None

    cache = model.create_kv_cache(
        batch_size=1,
        max_seq_len=min(max_ctx, len(ids) + max_new_tokens + 1),
        dtype=dtype,
        device=device,
    )

    t0 = time.perf_counter()
    ctx_list = list(ids)
    new_ids: list[int] = []
    x_pre = torch.tensor([ctx_list], dtype=torch.long, device=device)
    pre_pack = None
    if table is not None:
        raw_pre = table.lookup_batch(np.array([ctx_list], dtype=np.uint16), top_j=2)
        pre_pack = pack_to_device(raw_pre, device, mode="on")

    with autocast_ctx:
        logits, _ = model(x_pre, count_pack=pre_pack, kv_cache=cache, start_pos=0)
    cache.advance(len(ctx_list))

    gen_rng = torch.Generator(device=device).manual_seed(seed)
    generated = 0
    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float()
        if temperature <= 1e-5:
            nxt = int(torch.argmax(next_logits, dim=-1).item())
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(next_logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1, generator=gen_rng).item())

        generated += 1
        if (eos_id is not None and nxt == eos_id) or (end_id is not None and nxt == end_id):
            if not return_only_new:
                ctx_list.append(nxt)
            break
        ctx_list.append(nxt)
        new_ids.append(nxt)
        if cache.seq_len >= cache.max_seq_len:
            break

        x_step = torch.tensor([[nxt]], dtype=torch.long, device=device)
        step_pack = None
        if table is not None:
            raw_step = table.lookup_last(np.array(ctx_list, dtype=np.uint16), top_j=2)
            step_pack = pack_to_device(raw_step, device, mode="on")
        with autocast_ctx:
            logits, _ = model(
                x_step, count_pack=step_pack, kv_cache=cache, start_pos=cache.seq_len
            )
        cache.advance(1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_tok = elapsed_ms / max(1, generated)
    decoded_ids = new_ids if return_only_new else ctx_list
    return tokenizer.decode(decoded_ids, skip_special_tokens=False), generated, ms_per_tok


def _run_prompt(
    label: str,
    prompt: str,
    *,
    model: KhaosV2ForCausalLM,
    tokenizer: Tokenizer,
    table: CountTable | None,
    args: argparse.Namespace,
) -> str:
    modes = ("on", "off") if args.count_mode == "both" else (args.count_mode,)
    formatted = (
        format_chat_prompt(
            [{"role": "user", "content": prompt}],
            default_system_prompt=args.system,
            add_generation_prompt=True,
        )
        if args.chat
        else prompt
    )
    last_answer = ""
    print(f"\n=== [{label}] ===")
    for mode in modes:
        active_tbl = table if mode == "on" else None
        text, n_tok, ms_tok = generate_one(
            model,
            tokenizer,
            formatted,
            device=args.device,
            table=active_tbl,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
            stop_on_end=args.chat,
            return_only_new=args.chat,
        )
        tag = f"COUNT={mode.upper()} | {n_tok} tok | {ms_tok:.1f} ms/tok"
        print(f"--- {tag} ---")
        if args.chat:
            think, ans = split_think_and_answer(text)
            if think:
                print(f"[think] {think}")
            print(ans)
            last_answer = ans
        else:
            print(text)
            last_answer = text
    return last_answer


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {args.checkpoint}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = KhaosV2Config.from_dict(ckpt["model_config"])
    model = KhaosV2ForCausalLM(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(args.device).eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    table: CountTable | None = None
    if args.count_mode != "off" and args.count_table.exists():
        table = CountTable.load(args.count_table)

    step = ckpt.get("step", "?")
    toks_m = ckpt.get("tokens_seen", 0) / 1e6
    val_loss = ckpt.get("best_val_loss", float("nan"))
    print(
        f"Checkpoint: {args.checkpoint} | step={step} | {toks_m:.1f}M tok | "
        f"best_val={val_loss:.4f} | device={args.device} | chat={args.chat} | "
        f"count={'OK' if table is not None else 'OFF'}",
        flush=True,
    )

    if args.interactive:
        if args.chat:
            print("Modo chat multi-turno ('/reset' limpa histórico; Ctrl+D ou vazio sai).")
            history: list[dict[str, str]] = []
            while True:
                try:
                    raw = input("\nvocê> ")
                except EOFError:
                    break
                if not raw.strip():
                    break
                if raw.strip() == "/reset":
                    history.clear()
                    print("[histórico limpo]")
                    continue
                history.append({"role": "user", "content": raw.replace("\\n", "\n")})
                prompt_str = format_chat_prompt(
                    history, default_system_prompt=args.system, add_generation_prompt=True
                )
                active_tbl = table if args.count_mode != "off" else None
                text, n_tok, ms_tok = generate_one(
                    model,
                    tokenizer,
                    prompt_str,
                    device=args.device,
                    table=active_tbl,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=args.seed,
                    stop_on_end=True,
                    return_only_new=True,
                )
                think, ans = split_think_and_answer(text)
                print(f"khaos ({n_tok} tok | {ms_tok:.1f} ms/tok)>")
                if think:
                    print(f"  [think] {think}")
                print(f"  {ans}")
                history.append({"role": "assistant", "content": ans, "thinking": think or ""})
            return

        print("Modo interativo (Ctrl+D ou linha vazia para sair; use '\\n' para quebra de linha).")
        while True:
            try:
                raw = input("\nprompt> ")
            except EOFError:
                break
            if not raw.strip():
                break
            prompt = raw.replace("\\n", "\n")
            _run_prompt(
                "Interativo", prompt, model=model, tokenizer=tokenizer, table=table, args=args
            )
        return

    if args.prompt:
        prompts = [(f"Prompt {i + 1}", p.replace("\\n", "\n")) for i, p in enumerate(args.prompt)]
    else:
        prompts = DEFAULT_PROMPTS

    for label, p in prompts:
        _run_prompt(label, p, model=model, tokenizer=tokenizer, table=table, args=args)


if __name__ == "__main__":
    main()
