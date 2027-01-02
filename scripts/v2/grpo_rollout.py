#!/usr/bin/env python3
"""GRPO Offline — Fase A: gera `G` respostas por prompt + `old_logprobs` com `Khaos-v2`.

Roda **apenas o `Khaos-v2` na GPU** (sem carregar o juiz), gera `G` variações por prompt
usando `StaticKVCache + CountTable.lookup_last`, calcula os `old_logprobs` exatos por token
da resposta (necessários para o *importance ratio* e *clipping* do GRPO) e grava tudo em
`rollouts.jsonl` com retomada incremental.

Também pode extrair prompts automaticamente de um `.jsonl` SFT verificado (`--from-synth`)
para montar o conjunto de treino de RL sem repetir código manualmente.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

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


def _extract_prompt_items_from_synth(
    synth_path: Path, max_prompts: int, *, seed: int = 42
) -> list[dict]:
    """Amostra prompts estratificados de um `.jsonl` sintético preservando metadados."""
    import random

    by_bucket: dict[str, list[dict]] = {}
    with synth_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if not msgs or msgs[0].get("role") != "user":
                continue
            track = str(rec.get("track", "general"))
            cat = (
                "python"
                if track.startswith("python")
                else "json"
                if track.startswith("json")
                else "rag"
                if track.startswith("rag")
                else "constraints"
                if track == "constraints"
                else "general"
            )
            ref_ans = msgs[1].get("content", "") if len(msgs) >= 2 else ""
            meta: dict[str, object] = {"track": track, "ref_answer": ref_ans}
            if rec.get("tests"):
                meta["tests"] = str(rec["tests"])
            if rec.get("constraint_kind"):
                meta["constraint_kind"] = str(rec["constraint_kind"])
                meta["constraint_param"] = int(rec.get("constraint_param", 1))
            if cat == "json":
                try:
                    parsed = json.loads(ref_ans)
                    if isinstance(parsed, dict):
                        meta["required_keys"] = list(parsed.keys())
                except Exception:
                    pass
                prompt_txt = str(msgs[0]["content"])
                if "Texto:\n" in prompt_txt:
                    meta["source_text"] = prompt_txt.split("Texto:\n", 1)[1].strip()
                elif 'Texto: "' in prompt_txt:
                    meta["source_text"] = prompt_txt.split('Texto: "', 1)[1].split('"', 1)[0]
            by_bucket.setdefault(track, []).append(
                {
                    "prompt_id": f"{track}_{idx:05d}",
                    "category": cat,
                    "prompt": str(msgs[0]["content"]),
                    "meta": meta,
                }
            )

    rng = random.Random(seed)
    keys = sorted(by_bucket.keys())
    for k in keys:
        rng.shuffle(by_bucket[k])

    # Round-robin estratificado entre todas as trilhas disponíveis
    items: list[dict] = []
    pos = {k: 0 for k in keys}
    while len(items) < max_prompts:
        added = False
        for k in keys:
            if pos[k] < len(by_bucket[k]):
                items.append(by_bucket[k][pos[k]])
                pos[k] += 1
                added = True
                if len(items) >= max_prompts:
                    break
        if not added:
            break
    return items


@torch.no_grad()
def compute_response_logprobs(
    model: KhaosV2ForCausalLM,
    prompt_ids: list[int],
    response_ids: list[int],
    *,
    device: str,
    autocast_ctx,
    table: CountTable | None,
    count_top_j: int = 2,
    count_backoff_alpha: float = 0.4,
    count_ref_tokens: float = 1_000_000_000.0,
) -> list[float]:
    """Computa `log p(response_ids[k] | prompt_ids + response_ids[:k])` em 1 forward exato."""
    if not response_ids:
        return []
    full = prompt_ids + response_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(full[1:], dtype=torch.long, device=device)

    cpack = None
    if table is not None:
        x_u16 = x.detach().cpu().numpy().astype(np.uint16, copy=False)
        raw = table.lookup_batch(
            x_u16,
            top_j=count_top_j,
            backoff_alpha=count_backoff_alpha,
            normalize_conf=True,
            ref_tokens=count_ref_tokens,
        )
        cpack = pack_to_device(raw, device, mode="on")

    with autocast_ctx:
        logits, _ = model(x, count_pack=cpack)
    log_probs = F.log_softmax(logits[0].float(), dim=-1)
    # Posições correspondentes aos tokens da resposta: de `len(prompt_ids)-1` até o fim
    start = len(prompt_ids) - 1
    resp_targets = y[start:]
    gathered = log_probs[start:].gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)
    return [round(float(v), 5) for v in gathered.cpu().tolist()]


@torch.no_grad()
def sample_one_response(
    model: KhaosV2ForCausalLM,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    *,
    device: str,
    autocast_ctx,
    table: CountTable | None,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> tuple[list[int], bool]:
    """Gera 1 resposta via `StaticKVCache + lookup_last` e informa se parou em `<|end|>`."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    cache_dtype = torch.bfloat16 if use_cuda else torch.float32
    max_ctx = model.config.max_position_embeddings
    room = max(8, max_ctx - len(prompt_ids) - 1)
    n_steps = min(max_new_tokens, room)

    cache = model.create_kv_cache(
        batch_size=1,
        max_seq_len=min(max_ctx, len(prompt_ids) + n_steps + 1),
        dtype=cache_dtype,
        device=device,
    )
    eos_id = tokenizer.token_to_id("<|end_of_text|>")
    end_id = tokenizer.token_to_id("<|end|>")

    ctx_list = list(prompt_ids)
    x_pre = torch.tensor([ctx_list], dtype=torch.long, device=device)
    pre_pack = None
    if table is not None:
        raw_pre = table.lookup_batch(
            np.array([ctx_list], dtype=np.uint16), top_j=2, normalize_conf=True
        )
        pre_pack = pack_to_device(raw_pre, device, mode="on")
    with autocast_ctx:
        logits, _ = model(x_pre, count_pack=pre_pack, kv_cache=cache, start_pos=0)
    cache.advance(len(ctx_list))

    rng = torch.Generator(device=device).manual_seed(seed)
    resp_ids: list[int] = []
    ended_clean = False

    for _ in range(n_steps):
        next_logits = logits[:, -1, :].float()
        if temperature <= 1e-5:
            nxt = int(torch.argmax(next_logits, dim=-1).item())
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(next_logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1, generator=rng).item())

        resp_ids.append(nxt)
        ctx_list.append(nxt)
        if (end_id is not None and nxt == end_id) or (eos_id is not None and nxt == eos_id):
            ended_clean = True
            break
        if cache.seq_len >= cache.max_seq_len:
            break

        x_step = torch.tensor([[nxt]], dtype=torch.long, device=device)
        step_pack = None
        if table is not None:
            raw_step = table.lookup_last(
                np.array(ctx_list, dtype=np.uint16), top_j=2, normalize_conf=True
            )
            step_pack = pack_to_device(raw_step, device, mode="on")
        with autocast_ctx:
            logits, _ = model(
                x_step, count_pack=step_pack, kv_cache=cache, start_pos=cache.seq_len
            )
        cache.advance(1)

    return resp_ids, ended_clean


def generate_rollouts_for_items(
    model: KhaosV2ForCausalLM,
    tokenizer: Tokenizer,
    items: list[dict],
    *,
    output_path: Path,
    device: str = "cuda",
    table: CountTable | None = None,
    group_size: int = 6,
    max_new_tokens: int = 220,
    temperature: float = 0.8,
    top_k: int = 40,
    seed: int = 42,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, int]:
    """Gera `group_size` respostas + `old_logprobs` para cada prompt e grava em `.jsonl`."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    autocast_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
    max_ctx = model.config.max_position_embeddings

    done_ids: set[str] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(str(json.loads(line)["prompt_id"]))
                    except Exception:
                        continue

    written = 0
    skipped = 0
    t0 = time.perf_counter()

    with output_path.open("a", encoding="utf-8") as out_f:
        for idx, item in enumerate(items):
            pid = str(item["prompt_id"])
            if pid in done_ids:
                skipped += 1
                continue

            formatted = format_chat_prompt(
                [{"role": "user", "content": str(item["prompt"])}],
                default_system_prompt=system_prompt,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(formatted, add_special_tokens=False).ids
            if len(prompt_ids) >= max_ctx - 32:
                skipped += 1
                continue

            responses = []
            for g in range(group_size):
                resp_ids, ended_clean = sample_one_response(
                    model,
                    tokenizer,
                    prompt_ids,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    table=table,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed + idx * 97 + g,
                )
                old_lps = compute_response_logprobs(
                    model,
                    prompt_ids,
                    resp_ids,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    table=table,
                )
                raw_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
                think, ans = split_think_and_answer(raw_text)
                for sp in ("<|end|>", "<|end_of_text|>", "<|pad|>"):
                    ans = ans.replace(sp, "")
                responses.append(
                    {
                        "text": raw_text,
                        "think": think,
                        "answer": ans.strip(),
                        "response_ids": resp_ids,
                        "old_logprobs": old_lps,
                        "ended_clean": ended_clean,
                    }
                )

            rec = {
                "prompt_id": pid,
                "category": item.get("category", "general"),
                "prompt": item["prompt"],
                "prompt_ids": prompt_ids,
                "meta": item.get("meta", {}),
                "responses": responses,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            written += 1

            if written % 25 == 0 or written == len(items):
                dt = time.perf_counter() - t0
                print(
                    f"  [rollout] {written}/{len(items)} prompts ({written * group_size} resp.) "
                    f"| {dt:.1f}s",
                    flush=True,
                )

    return {"written": written, "skipped": skipped, "group_size": group_size}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GRPO Fase A: gera G rollouts + old_logprobs.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, default=None, help="Arquivo prompts.jsonl.")
    ap.add_argument(
        "--from-synth",
        type=Path,
        default=None,
        help="Alternativa: extrai prompts de um .jsonl sintético verificado.",
    )
    ap.add_argument("--max-prompts", type=int, default=500)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
    )
    ap.add_argument(
        "--count-table",
        type=Path,
        default=ROOT / "outputs/count_tables/v2/full.npz",
    )
    ap.add_argument("--no-count", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/grpo/pilot_60m/rollouts_r1.jsonl",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.prompts is not None:
        items = [
            json.loads(ln)
            for ln in args.prompts.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ][: args.max_prompts]
    elif args.from_synth is not None:
        items = _extract_prompt_items_from_synth(
            args.from_synth, args.max_prompts, seed=args.seed
        )
    else:
        raise ValueError("Informe `--prompts` ou `--from-synth`.")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = KhaosV2ForCausalLM(KhaosV2Config.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(args.device).eval()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    table = (
        CountTable.load(args.count_table)
        if (not args.no_count and args.count_table.exists())
        else None
    )

    print(
        f"=== GRPO Fase A (Rollout) | ckpt={args.checkpoint.name} | prompts={len(items)} | "
        f"G={args.group_size} | count={table is not None} | device={args.device} ===",
        flush=True,
    )
    stats = generate_rollouts_for_items(
        model,
        tokenizer,
        items,
        output_path=args.output,
        device=args.device,
        table=table,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(f"=== Rollout concluído: {stats} -> {args.output} ===", flush=True)


if __name__ == "__main__":
    main()
