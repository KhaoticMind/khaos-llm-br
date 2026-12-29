"""Phase 2C: Controlled Algorithmic Reasoning, OOD Extrapolation & Adaptive Depth Allocation.

Standalone benchmark (zero external repo imports — runs identically locally or on Colab T4).
Tests whether a budget-conditioned Routed-Loop Transformer (`D2`) + Marginal-Gain Predictor (`E2`):
  1. Uses extra latent loops (`k = 1..4`) to solve harder multi-step problems without text CoT;
  2. Extrapolates zero-shot to deeper out-of-distribution (OOD) problems using `k = 6, 8`;
  3. Automatically allocates higher `k` to harder difficulty levels via `E2` (without being given
     the difficulty label) while preserving quality under real mixed-depth execution.

Three tasks with exact ground-truth reasoning depth `d` (ID: 1..4, OOD: 5..6):
  - `graph`: Multi-hop pointer chasing on 12-node shuffled directed graphs (`H` hops).
  - `carry`: MSB-first addition with exact carry-chain length `c` (`c=0..4` ID, `5..6` OOD).
  - `expr`:  Nested mod-10 arithmetic with exact nesting depth `d` (`1..4` ID, `5..6` OOD).

Compares 3 models on identical seeded batches (`~6.3M` params, `d_model=256`, `10` physical layers):
  - `llama_10L`  : Standard 10-layer Llama baseline (`k=1` fixed).
  - `D2_sharekv` : `2+6*k+2` D2 (universal loop 1 + mixed train + `share_kv=True` + DepthNorm).
  - `D2_fullkv`  : `2+6*k+2` D2 (`share_kv=False` — tests if refreshing K,V helps multi-hop/OOD).

Usage:
    # Fast CPU sanity check (~5s)
    python experiments/routed_loop/bench_reasoning_2c.py --smoke-test --device cpu

    # Full run on Colab T4 (~25-35 min) or local GPU (~15-20 min)
    python -u experiments/routed_loop/bench_reasoning_2c.py --steps 4500 --out res_2c.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Compact Deterministic Character Tokenizer (vocab_size = 128)
# ==============================================================================

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 128


def encode_pair(prompt: str, answer: str, max_len: int) -> tuple[list[int], list[int]]:
    """Returns (token_ids, loss_mask) where loss_mask=1 ONLY on answer tokens + EOS."""
    p_ids = [BOS_ID] + [ord(c) for c in prompt]
    a_ids = [ord(c) for c in answer] + [EOS_ID]
    full = p_ids + a_ids
    mask = [0] * len(p_ids) + [1] * len(a_ids)
    if len(full) > max_len:
        raise ValueError(f"Sequence len {len(full)} exceeds max_len={max_len}: {prompt}{answer}")
    pad_n = max_len - len(full)
    return full + [PAD_ID] * pad_n, mask + [0] * pad_n


# ==============================================================================
# 2. Programmatic Reasoning Generators (Exact Ground-Truth Depth `d`)
# ==============================================================================

NODES = list("ABCDEFGHIJKL")


def gen_graph_example(rng: random.Random, hops: int) -> tuple[str, str]:
    """Multi-hop pointer chasing on a 12-node shuffled permutation graph."""
    perm = NODES[:]
    rng.shuffle(perm)
    # Build random functional mapping (permutation avoids trivial cycles of length 1)
    nxt = {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}
    edges = [f"{u}>{v}" for u, v in nxt.items()]
    rng.shuffle(edges)
    start = rng.choice(NODES)
    cur = start
    for _ in range(hops):
        cur = nxt[cur]
    prompt = f"G:{' '.join(edges)}|S={start} H={hops}="
    return prompt, cur


def gen_carry_example(rng: random.Random, carry_len: int, n_digits: int) -> tuple[str, str]:
    """MSB-first addition with exact maximum contiguous carry-chain length `carry_len`."""
    # Construct digits from LSB to MSB so exact contiguous carry chain equals `carry_len`
    assert 0 <= carry_len <= n_digits
    for _ in range(200):
        if carry_len == 0:
            da = [rng.randint(0, 9) for _ in range(n_digits)]
            db = [rng.randint(0, 9 - a) for a in da]
        else:
            # Place a carry chain of exact length `carry_len` starting at random position `pos`
            pos = rng.randint(0, n_digits - carry_len)
            da = [0] * n_digits
            db = [0] * n_digits
            # Before chain: no carry out
            for i in range(pos):
                a = rng.randint(0, 9)
                da[i], db[i] = a, rng.randint(0, 9 - a)
            # First column of chain: sum >= 10 (creates carry=1)
            a = rng.randint(1, 9)
            b = rng.randint(10 - a, 9)
            da[pos], db[pos] = a, b
            # Subsequent columns of chain: sum + carry >= 10 (keeps carry=1)
            for i in range(pos + 1, pos + carry_len):
                a = rng.randint(0, 9)
                b = rng.randint(9 - a, 9)
                da[i], db[i] = a, b
            # Column right after chain (if any): absorb carry without producing a new one
            if pos + carry_len < n_digits:
                a = rng.randint(0, 8)
                b = rng.randint(0, 8 - a)
                da[pos + carry_len], db[pos + carry_len] = a, b
            # Remaining upper columns: no carry
            for i in range(pos + carry_len + 1, n_digits):
                a = rng.randint(0, 9)
                da[i], db[i] = a, rng.randint(0, 9 - a)

        # Verify exact max contiguous carry length
        c = 0
        cur_run = 0
        max_run = 0
        for a, b in zip(da, db, strict=True):
            if a + b + c >= 10:
                c = 1
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                c = 0
                cur_run = 0
        if max_run == carry_len:
            num_a = sum(d * (10**i) for i, d in enumerate(da))
            num_b = sum(d * (10**i) for i, d in enumerate(db))
            total = num_a + num_b
            prompt = f"A:{num_a:0{n_digits}d}+{num_b:0{n_digits}d}="
            answer = f"{total:0{n_digits + 1}d}"
            return prompt, answer
    raise RuntimeError(f"Failed to sample carry_len={carry_len}, n_digits={n_digits}")


def _build_expr(rng: random.Random, depth: int) -> tuple[str, int]:
    """Recursive nested arithmetic expression mod 10 with exact parenthesis depth `depth`."""
    if depth <= 0:
        v = rng.randint(0, 9)
        return str(v), v
    op = rng.choice(["+", "-"])
    # Ensure at least one branch reaches `depth - 1`, and keep total string compact
    if rng.random() < 0.5:
        ls, lv = _build_expr(rng, depth - 1)
        rs, rv = _build_expr(rng, rng.randint(0, min(1, depth - 1)))
    else:
        ls, lv = _build_expr(rng, rng.randint(0, min(1, depth - 1)))
        rs, rv = _build_expr(rng, depth - 1)
    val = (lv + rv) % 10 if op == "+" else (lv - rv) % 10
    return f"({ls}{op}{rs})", val


def gen_expr_example(rng: random.Random, depth: int) -> tuple[str, str]:
    expr_str, val = _build_expr(rng, depth)
    return f"E:{expr_str}=", str(val)


def sample_train_batch(
    rng: random.Random, batch_size: int, max_len: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Samples a balanced ID batch across all 3 tasks (depths 1..4, carry 0..4)."""
    xs, ys, ms = [], [], []
    for i in range(batch_size):
        task_i = i % 3
        if task_i == 0:
            d = rng.randint(1, 4)
            p, a = gen_graph_example(rng, hops=d)
        elif task_i == 1:
            c = rng.randint(0, 4)
            p, a = gen_carry_example(rng, carry_len=c, n_digits=4)
        else:
            d = rng.randint(1, 4)
            p, a = gen_expr_example(rng, depth=d)
        ids, mask = encode_pair(p, a, max_len + 1)
        xs.append(ids[:-1])
        ys.append(ids[1:])
        ms.append(mask[1:])
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
        torch.tensor(ms, dtype=torch.float32, device=device),
    )


def build_eval_suite(seed: int, n_per_bucket: int, max_len: int) -> dict[str, dict]:
    """Fixed deterministic evaluation suite covering ID (1..4) and OOD (5..6) per task."""
    rng = random.Random(seed)
    suite: dict[str, dict] = {}
    specs: list[tuple[str, str, int, bool]] = []
    for h in (1, 2, 3, 4, 5, 6):
        specs.append((f"graph_d{h}", "graph", h, h > 4))
    for c in (0, 1, 2, 3, 4, 5, 6):
        specs.append((f"carry_c{c}", "carry", c, c > 4))
    for d in (1, 2, 3, 4, 5, 6):
        specs.append((f"expr_d{d}", "expr", d, d > 4))

    for key, task, diff, is_ood in specs:
        xs, ys, ms = [], [], []
        for _ in range(n_per_bucket):
            if task == "graph":
                p, a = gen_graph_example(rng, hops=diff)
            elif task == "carry":
                n_dig = 6 if is_ood else 4
                p, a = gen_carry_example(rng, carry_len=diff, n_digits=n_dig)
            else:
                p, a = gen_expr_example(rng, depth=diff)
            ids, mask = encode_pair(p, a, max_len + 1)
            xs.append(ids[:-1])
            ys.append(ids[1:])
            ms.append(mask[1:])
        suite[key] = {
            "task": task,
            "difficulty": diff,
            "is_ood": is_ood,
            "x": torch.tensor(xs, dtype=torch.long),
            "y": torch.tensor(ys, dtype=torch.long),
            "mask": torch.tensor(ms, dtype=torch.float32),
        }
    return suite


# ==============================================================================
# 3. Self-Contained Llama & Routed-Loop D2 + E2 Architecture
# ==============================================================================


@dataclass
class SmallCfg:
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 256
    intermediate_size: int = 768
    num_hidden_layers: int = 10
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(
            x.dtype
        ) * self.weight.to(x.dtype)


def precompute_rope(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GQAAttention(nn.Module):
    def __init__(self, cfg: SmallCfg) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.groups = cfg.num_kv_groups
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        if cached_kv is None:
            k = self.k_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            kv_out = (k, v)
        else:
            k, v = cached_kv
            q, _ = apply_rope(q, q, cos, sin)
            kv_out = cached_kv
        if self.groups > 1:
            ka = k.repeat_interleave(self.groups, dim=1)
            va = v.repeat_interleave(self.groups, dim=1)
        else:
            ka, va = k, v
        out = F.scaled_dot_product_attention(q, ka, va, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out), kv_out


class TransformerBlock(nn.Module):
    def __init__(self, cfg: SmallCfg) -> None:
        super().__init__()
        self.ln1 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.ln2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        a, kv = self.attn(self.ln1(x), cos, sin, cached_kv=cached_kv)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, kv


class LoopEntry(nn.Module):
    def __init__(self, dim: int, num_adapters: int = 4, adapter_dim: int = 64) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.step_proj = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, dim))
        self.adapters = nn.ModuleList([SwiGLUMLP(dim, adapter_dim) for _ in range(num_adapters)])
        self.router = nn.Linear(dim, num_adapters)
        self.x_scale = nn.Parameter(torch.ones(1))
        self.x0_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self, x: torch.Tensor, x0: torch.Tensor, step_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x_scale.to(x.dtype) * x + self.x0_scale.to(x.dtype) * x0
        w_dt = self.step_proj[0].weight.dtype
        if step_feat.ndim == 1:
            se = self.step_proj(step_feat.view(1, 3).to(w_dt)).to(x.dtype).unsqueeze(1)
        else:
            se = self.step_proj(step_feat.to(w_dt)).to(x.dtype)
        h = self.norm(x) + se
        probs = F.softmax(self.router(h.to(self.router.weight.dtype)), dim=-1).to(x.dtype)
        mixed = torch.zeros_like(x)
        for j, ad in enumerate(self.adapters):
            mixed = mixed + probs[..., j : j + 1] * ad(h)
        return x + mixed, probs


class DepthOutputNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2 * dim))

    def forward(self, x: torch.Tensor, k_per_token: torch.Tensor) -> torch.Tensor:
        kf = k_per_token.float()
        feat = torch.stack([1.0 / kf, kf / 4.0], dim=-1)
        out = self.proj(feat.to(self.proj[0].weight.dtype)).to(x.dtype)
        gamma, beta = out.chunk(2, dim=-1)
        return x + self.norm(x) * gamma + beta


class ReasoningModel(nn.Module):
    """Unified Llama-10L baseline (`is_looped=False`) and D2 Routed-Loop (`is_looped=True`)."""

    def __init__(
        self,
        cfg: SmallCfg,
        *,
        is_looped: bool,
        share_kv: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_looped = is_looped
        self.share_kv = share_kv
        self._rng = random.Random(seed)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        if is_looped:
            self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(2)])
            self.loop_entry = LoopEntry(cfg.hidden_size, num_adapters=4, adapter_dim=64)
            self.recurrent = nn.ModuleList([TransformerBlock(cfg) for _ in range(6)])
            self.depth_norm = DepthOutputNorm(cfg.hidden_size)
            self.coda = nn.ModuleList([TransformerBlock(cfg) for _ in range(2)])
        else:
            self.layers = nn.ModuleList(
                [TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)]
            )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        if is_looped:
            for ad in self.loop_entry.adapters:
                nn.init.normal_(ad.down_proj.weight, 0.0, 0.005)
            nn.init.zeros_(self.depth_norm.proj[2].weight)
            nn.init.zeros_(self.depth_norm.proj[2].bias)
        self.lm_head.weight = self.embed.weight

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def _sample_k(self, bsz: int, seq_len: int, device: torch.device) -> tuple[int, torch.Tensor]:
        if self._rng.random() < 0.35:
            k = self._rng.choice((1, 2, 3, 4))
            return k, torch.full((bsz, seq_len), k, dtype=torch.long, device=device)
        k_max = self._rng.choice((2, 3, 4))
        raw = [-math.log(max(1e-6, self._rng.random())) for _ in range(k_max)]
        tot = sum(raw)
        probs = torch.tensor([w / tot for w in raw], dtype=torch.float32)
        g = torch.Generator().manual_seed(self._rng.randrange(1 << 31))
        kt = torch.multinomial(probs, bsz * seq_len, replacement=True, generator=g).view(
            bsz, seq_len
        )
        return k_max, (kt + 1).to(device)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        num_loops: int | None = None,
        k_per_token: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        x0 = self.embed(input_ids)
        x = x0
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]
        aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        if not self.is_looped:
            for layer in self.layers:
                x, _ = layer(x, cos, sin)
            return self.lm_head(self.norm(x)), aux_loss

        for layer in self.prelude:
            x, _ = layer(x, cos, sin)

        if k_per_token is not None:
            k_tensor = k_per_token
            k_max = int(k_per_token.max().item())
        elif num_loops is not None:
            k_max = num_loops
            k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)
        elif self.training:
            k_max, k_tensor = self._sample_k(bsz, seq_len, x.device)
        else:
            k_max = 2
            k_tensor = torch.full((bsz, seq_len), k_max, dtype=torch.long, device=x.device)

        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.recurrent)
        last_in: list[torch.Tensor | None] = [None] * len(self.recurrent)
        bal_losses: list[torch.Tensor] = []

        for loop_idx in range(k_max):
            t = loop_idx + 1
            if loop_idx == 0:
                step_feat = torch.zeros(3, device=x.device, dtype=torch.float32)
            else:
                kf = k_tensor.float().clamp(min=float(t))
                step_feat = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)

            x_prev = x
            x_cand, probs = self.loop_entry(x_prev, x0, step_feat)
            active = (k_tensor >= t) if loop_idx > 0 else None

            if self.training and return_aux:
                pf = probs.float()
                if active is not None:
                    af = active.float().unsqueeze(-1)
                    mean_p = (pf * af).sum(dim=(0, 1)) / af.sum().clamp(min=1.0)
                else:
                    mean_p = pf.mean(dim=(0, 1))
                bal_losses.append(((mean_p - 0.25) ** 2).sum() * 4.0)

            for b_idx, layer in enumerate(self.recurrent):
                if not self.share_kv:
                    if active is not None:
                        prev_in = last_in[b_idx]
                        assert prev_in is not None
                        x_cand = torch.where(active.unsqueeze(-1), x_cand, prev_in)
                    last_in[b_idx] = x_cand
                cached = kv_caches[b_idx] if (self.share_kv and loop_idx > 0) else None
                x_cand, kv_out = layer(x_cand, cos, sin, cached_kv=cached)
                if self.share_kv and loop_idx == 0:
                    kv_caches[b_idx] = kv_out

            x = torch.where(active.unsqueeze(-1), x_cand, x_prev) if active is not None else x_cand

        x = self.depth_norm(x, k_tensor)
        for layer in self.coda:
            x, _ = layer(x, cos, sin)
        if bal_losses:
            aux_loss = torch.stack(bal_losses).mean()
        return self.lm_head(self.norm(x)), aux_loss

    @torch.no_grad()
    def extract_oracle_1_to_4(
        self, input_ids: torch.Tensor, targets: torch.Tensor, amp_ctx
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(h_loop1 [B,T,D], token_nll [B,T,4])` using universal loop 1."""
        assert self.is_looped
        bsz, seq_len = input_ids.shape
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]
        with amp_ctx:
            x0 = self.embed(input_ids)
            x = x0
            for layer in self.prelude:
                x, _ = layer(x, cos, sin)
            x1, _ = self.loop_entry(x, x0, torch.zeros(3, device=x.device))
            kv_u: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.recurrent)
            for b_idx, layer in enumerate(self.recurrent):
                x1, kv_out = layer(x1, cos, sin, cached_kv=None)
                if self.share_kv:
                    kv_u[b_idx] = kv_out
            h_loop1 = x1.float().detach()

            losses = []
            for k in (1, 2, 3, 4):
                xk = x1
                kt = torch.full((bsz, seq_len), k, dtype=torch.long, device=x.device)
                for loop_idx in range(1, k):
                    t = loop_idx + 1
                    kf = kt.float()
                    sf = torch.stack([float(t) / kf, 1.0 / kf, kf / 4.0], dim=-1)
                    xk, _ = self.loop_entry(xk, x0, sf)
                    for b_idx, layer in enumerate(self.recurrent):
                        cached = kv_u[b_idx] if self.share_kv else None
                        xk, _ = layer(xk, cos, sin, cached_kv=cached)
                xk = self.depth_norm(xk, kt)
                for layer in self.coda:
                    xk, _ = layer(xk, cos, sin)
                logits = self.lm_head(self.norm(xk)).float()
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
                ).view(bsz, seq_len)
                losses.append(nll)
        return h_loop1, torch.stack(losses, dim=-1)


class DepthPredictorMLP(nn.Module):
    def __init__(self, dim: int = 256, mlp_dim: int = 128) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, 3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(h))))


# ==============================================================================
# 4. Training, Evaluation & E2 Adaptive Depth Allocation
# ==============================================================================


def masked_ce_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    nll = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
    ).view_as(y)
    return (nll * mask).sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def eval_exact_match(
    model: ReasoningModel,
    suite: dict[str, dict],
    ks: tuple[int, ...],
    device: str,
    amp_ctx,
) -> dict:
    model.eval()
    out: dict[str, dict] = {}
    for k in ks:
        k_res: dict[str, dict] = {}
        for bname, bdata in suite.items():
            x = bdata["x"].to(device)
            y = bdata["y"].to(device)
            mask = bdata["mask"].to(device)
            with amp_ctx:
                logits, _ = model(x, num_loops=(k if model.is_looped else None))
            preds = logits.argmax(dim=-1)
            # Exact match: every masked answer token (+ EOS) in the example must match!
            wrong = ((preds != y) & (mask > 0.5)).any(dim=-1)
            em = 100.0 * (1.0 - wrong.float().mean().item())
            loss = masked_ce_loss(logits, y, mask).item()
            k_res[bname] = {"em_pct": round(em, 2), "ans_loss": round(loss, 4)}
        out[f"k={k}"] = k_res
    model.train()
    return out


def train_and_eval_e2(
    model: ReasoningModel,
    suite: dict[str, dict],
    e2_batches: int,
    batch_size: int,
    max_len: int,
    device: str,
    amp_ctx,
    seed: int,
) -> dict:
    """Trains E2 on universal loop 1 and measures k̄(task, difficulty) + mixed-depth EM/loss."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    head = DepthPredictorMLP(model.cfg.hidden_size, 128).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=0.01)
    rng = random.Random(seed + 777)

    for _ in range(e2_batches):
        x, y, mask = sample_train_batch(rng, batch_size, max_len, device)
        h1, losses_14 = model.extract_oracle_1_to_4(x, y, amp_ctx)
        sel = mask > 0.5
        h_ans = h1[sel]
        l_ans = losses_14[sel]
        delta_tgt = (l_ans[:, 1:] - l_ans[:, :1]).clamp(-3.0, 3.0)
        pred = head(h_ans)
        loss = F.huber_loss(pred, delta_tgt, delta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    head.eval()
    results_by_lam: dict[str, dict] = {}
    with torch.no_grad():
        for lam in (0.05, 0.02, 0.01):
            cost = lam * torch.arange(4, device=device, dtype=torch.float32)
            per_bucket: dict[str, dict] = {}
            for bname, bdata in suite.items():
                x = bdata["x"].to(device)
                y = bdata["y"].to(device)
                mask = bdata["mask"].to(device)
                h1, losses_14 = model.extract_oracle_1_to_4(x, y, amp_ctx)
                delta = F.pad(head(h1), (1, 0))
                k_choice = 1 + (delta + cost).argmin(dim=-1)  # (B, T)
                sel = mask > 0.5
                mean_k_ans = k_choice[sel].float().mean().item()

                # Real mixed-depth execution!
                with amp_ctx:
                    logits_mix, _ = model(x, k_per_token=k_choice)
                wrong_mix = ((logits_mix.argmax(dim=-1) != y) & sel).any(dim=-1)
                em_mix = 100.0 * (1.0 - wrong_mix.float().mean().item())
                loss_mix = masked_ce_loss(logits_mix, y, mask).item()

                # Offline selected loss & shuffled mixed control
                off_nll = losses_14.gather(-1, (k_choice - 1).unsqueeze(-1)).squeeze(-1)
                loss_off = (off_nll * mask).sum().item() / mask.sum().clamp(min=1.0).item()

                perm_flat = k_choice.flatten()[
                    torch.randperm(k_choice.numel(), device=device)
                ].view_as(k_choice)
                with amp_ctx:
                    logits_shuf, _ = model(x, k_per_token=perm_flat)
                loss_shuf = masked_ce_loss(logits_shuf, y, mask).item()

                per_bucket[bname] = {
                    "mean_k_ans": round(mean_k_ans, 3),
                    "em_mixed_pct": round(em_mix, 2),
                    "loss_mixed": round(loss_mix, 4),
                    "loss_offline": round(loss_off, 4),
                    "loss_shuffled": round(loss_shuf, 4),
                    "mix_minus_off": round(loss_mix - loss_off, 5),
                    "mix_minus_shuf": round(loss_mix - loss_shuf, 5),
                }
            results_by_lam[f"lam={lam:.2f}"] = per_bucket
    return results_by_lam


def train_model(
    name: str,
    cfg: SmallCfg,
    *,
    is_looped: bool,
    share_kv: bool,
    steps: int,
    batch_size: int,
    max_len: int,
    lr: float,
    device: str,
    seed: int,
    suite: dict[str, dict],
    e2_batches: int,
) -> dict:
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed(seed)
    rng = random.Random(seed)

    use_cuda = device.startswith("cuda")
    # Avoid emulated bf16 on Turing (T4 sm_75): require Ampere+ (SM >= 8.0) for native bf16
    use_bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_cuda else nullcontext()
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    model = ReasoningModel(cfg, is_looped=is_looped, share_kv=share_kv, seed=seed).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = min(200, max(1, steps // 15))

    print(
        f"\n=== [{name}] params={n_params:,} | steps={steps} | bs={batch_size} "
        f"| device={device} | amp={'bf16' if use_bf16 else ('fp16' if use_cuda else 'fp32')} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y, mask = sample_train_batch(rng, batch_size, max_len, device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            logits, aux = model(x, return_aux=True)
            loss = masked_ce_loss(logits, y, mask) + 0.01 * aux
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step % max(1, steps // 10) == 0 or step == steps:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{steps} | loss={loss.item():.4f} | lr={cur_lr:.2e} ({dt:.1f}s)",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    ks = (1, 2, 3, 4, 6, 8) if is_looped else (1,)
    eval_res = eval_exact_match(model, suite, ks=ks, device=device, amp_ctx=amp_ctx)

    # Compact headline summary (mean ID vs mean OOD Exact Match per k)
    summary_k: dict[str, dict] = {}
    for k_str, k_map in eval_res.items():
        id_ems = [v["em_pct"] for bn, v in k_map.items() if not suite[bn]["is_ood"]]
        ood_ems = [v["em_pct"] for bn, v in k_map.items() if suite[bn]["is_ood"]]
        summary_k[k_str] = {
            "mean_id_em_pct": round(sum(id_ems) / len(id_ems), 2),
            "mean_ood_em_pct": round(sum(ood_ems) / len(ood_ems), 2),
            "graph_d4_em": k_map["graph_d4"]["em_pct"],
            "graph_d6_ood_em": k_map["graph_d6"]["em_pct"],
            "carry_c4_em": k_map["carry_c4"]["em_pct"],
            "carry_c6_ood_em": k_map["carry_c6"]["em_pct"],
            "expr_d4_em": k_map["expr_d4"]["em_pct"],
            "expr_d6_ood_em": k_map["expr_d6"]["em_pct"],
        }
        g4, g6 = k_map["graph_d4"]["em_pct"], k_map["graph_d6"]["em_pct"]
        c4, c6 = k_map["carry_c4"]["em_pct"], k_map["carry_c6"]["em_pct"]
        e4, e6 = k_map["expr_d4"]["em_pct"], k_map["expr_d6"]["em_pct"]
        print(
            f"  [eval {k_str:3s}] ID={summary_k[k_str]['mean_id_em_pct']:5.2f}% "
            f"| OOD={summary_k[k_str]['mean_ood_em_pct']:5.2f}% "
            f"| graph(d4={g4:5.1f}%, d6={g6:5.1f}%) "
            f"| carry(c4={c4:5.1f}%, c6={c6:5.1f}%) "
            f"| expr(d4={e4:5.1f}%, d6={e6:5.1f}%)",
            flush=True,
        )

    e2_res = None
    if is_looped:
        e2_res = train_and_eval_e2(
            model, suite, e2_batches, batch_size, max_len, device, amp_ctx, seed
        )
        lam2 = e2_res["lam=0.02"]
        kg1, kg4 = lam2["graph_d1"]["mean_k_ans"], lam2["graph_d4"]["mean_k_ans"]
        kc0, kc4 = lam2["carry_c0"]["mean_k_ans"], lam2["carry_c4"]["mean_k_ans"]
        ke1, ke4 = lam2["expr_d1"]["mean_k_ans"], lam2["expr_d4"]["mean_k_ans"]
        print(
            f"  [E2 λ=0.02] mean_k graph(d1={kg1:.2f}, d4={kg4:.2f}) "
            f"| carry(c0={kc0:.2f}, c4={kc4:.2f}) | expr(d1={ke1:.2f}, d4={ke4:.2f})",
            flush=True,
        )

    return {
        "n_params": n_params,
        "train_elapsed_s": round(train_s, 1),
        "headline_by_k": summary_k,
        "eval_by_k": eval_res,
        "e2_adaptive": e2_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2C: Algorithmic Reasoning & OOD Benchmark.")
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--e2-batches", type=int, default=250)
    parser.add_argument("--eval-per-bucket", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--out", type=Path, default=Path("experiments/routed_loop/reasoning_2c_results.json")
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.steps = 8
        args.batch_size = 12
        args.e2_batches = 4
        args.eval_per_bucket = 16

    cfg = SmallCfg()
    max_len = 96
    suite = build_eval_suite(
        seed=args.seed + 9999, n_per_bucket=args.eval_per_bucket, max_len=max_len
    )

    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    report = {
        "experiment": "phase_2c_algorithmic_reasoning",
        "device": dev_name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "models": {},
    }
    if args.out.exists() and not args.smoke_test:
        report = json.loads(args.out.read_text(encoding="utf-8"))

    specs = [
        ("llama_10L", False, True),
        ("D2_sharekv", True, True),
        ("D2_fullkv", True, False),
    ]
    for name, is_looped, share_kv in specs:
        if name in report["models"] and not args.smoke_test:
            print(f"[skip] {name} already completed in {args.out}")
            continue
        report["models"][name] = train_model(
            name,
            cfg,
            is_looped=is_looped,
            share_kv=share_kv,
            steps=args.steps,
            batch_size=args.batch_size,
            max_len=max_len,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
            suite=suite,
            e2_batches=args.e2_batches,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved Phase 2C results to: {args.out}")


if __name__ == "__main__":
    main()
