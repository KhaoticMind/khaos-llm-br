"""Backends plugáveis para a suíte unificada de avaliação (`hf`, `lab`, `openai`).

- `HFBackend`: modelos Hugging Face locais ou do Hub (`Khaos-v1 base/SFT`, `TeenyTinyLlama`,
  `Tucano`, etc.);
- `LabCheckpointBackend`: checkpoints locais PyTorch do Mini-Lab `22M` e futuros `Khaos-v2`
  (`Llama`, `D2`, `COUNT` com tabela `on`/`off`);
- `OpenAIBackend`: qualquer servidor HTTP padrão OpenAI (`llama-server`, `vLLM`, `Ollama`),
  com geração via `/v1/completions` ou `/v1/chat/completions` e `score_logprobs` via
  `/v1/completions` com `echo=true, logprobs=1, max_tokens=0` quando suportado pelo servidor.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from khaos_core.eval.protocol import GenerateConfig, LogprobRequest, LogprobResult, ModelBackend


def _truncate_stops(text: str, stops: tuple[str, ...]) -> str:
    if not stops:
        return text
    cut = len(text)
    for s in stops:
        if not s:
            continue
        pos = text.find(s)
        if pos != -1 and pos < cut:
            cut = pos
    return text[:cut]


def _align_ctx_cont_ids(
    encode_fn,
    context: str,
    continuation: str,
    max_seq_len: int,
) -> tuple[list[int], int]:
    """Tokeniza `context + continuation` preservando o início exato da continuação."""
    full_text = context + continuation
    ctx_ids = encode_fn(context) if context else []
    full_ids = encode_fn(full_text)
    if len(full_ids) < 2:
        return full_ids, max(1, len(full_ids) - 1)
    if len(full_ids) > max_seq_len:
        overflow = len(full_ids) - max_seq_len
        full_ids = full_ids[overflow:]
        start = max(1, len(ctx_ids) - overflow)
    else:
        start = max(1, len(ctx_ids))
    if start >= len(full_ids):
        start = len(full_ids) - 1
    return full_ids, start


def _score_batched_torch(
    forward_fn,
    seqs: list[list[int]],
    starts: list[int],
    byte_lens: list[int],
    pad_id: int,
    batch_size: int,
    device: str,
    amp_ctx,
) -> list[LogprobResult]:
    """Pontua spans `[start, len(s))` ordenados por comprimento para mínimo padding."""
    order = sorted(range(len(seqs)), key=lambda idx: len(seqs[idx]))
    results: list[LogprobResult | None] = [None] * len(seqs)

    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            b_idx = order[i : i + batch_size]
            max_l = max(len(seqs[k]) for k in b_idx)
            if max_l < 2:
                for k in b_idx:
                    results[k] = LogprobResult(0.0, 0, False, byte_lens[k])
                continue
            bsz = len(b_idx)
            inp = torch.full((bsz, max_l - 1), pad_id, dtype=torch.long, device=device)
            for bi, k in enumerate(b_idx):
                s = seqs[k]
                inp[bi, : len(s) - 1] = torch.tensor(s[:-1], dtype=torch.long, device=device)

            with amp_ctx:
                logits = forward_fn(inp)
            logp = F.log_softmax(logits.float(), dim=-1)

            for bi, k in enumerate(b_idx):
                s = seqs[k]
                st = starts[k]
                ln = len(s)
                if ln < 2 or st >= ln:
                    results[k] = LogprobResult(0.0, 0, False, byte_lens[k])
                    continue
                tgt = torch.tensor(s[st:ln], dtype=torch.long, device=device)
                span_lp = logp[bi, st - 1 : ln - 1]
                tok_lp = span_lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                pred = logits[bi, st - 1 : ln - 1].argmax(dim=-1)
                em = bool((pred == tgt).all().item())
                results[k] = LogprobResult(
                    sum_logprob=float(tok_lp.sum().item()),
                    num_tokens=int(ln - st),
                    exact_match=em,
                    byte_len=byte_lens[k],
                )

    return [r for r in results if r is not None]


# ==============================================================================
# 1. Backend Hugging Face (`Khaos-v1 base/SFT`, `TeenyTinyLlama`, `Tucano`, etc.)
# ==============================================================================


class HFBackend(ModelBackend):
    """Backend direto sobre `transformers.AutoModelForCausalLM`."""

    backend_name = "hf"

    def __init__(
        self,
        model_path_or_id: str,
        *,
        model_id: str | None = None,
        device: str = "cpu",
        dtype: str = "float32",
        batch_size: int = 8,
        max_seq_len: int | None = None,
        chat_style: str = "auto",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = model_path_or_id
        self.model_id = model_id or Path(model_path_or_id).name
        self.device = device
        self.batch_size = batch_size
        self.chat_style = chat_style

        dt_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        self._dtype = dt_map[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path_or_id, dtype=self._dtype
        ).to(device)
        self.model.eval()

        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        self.pad_id = int(pad)
        self.eos_id = (
            int(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id is not None else 1
        )
        end_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        self._stop_token_ids: list[int] = [self.eos_id]
        if isinstance(end_id, int) and end_id >= 0 and end_id != self.eos_id:
            self._stop_token_ids.append(end_id)
        cfg_max = getattr(self.model.config, "max_position_embeddings", 1024)
        self.max_seq_len = int(min(max_seq_len or cfg_max, cfg_max))
        self._amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self._dtype)
            if device.startswith("cuda") and self._dtype != torch.float32
            else nullcontext()
        )

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids).logits

    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for req in requests:
            ids, st = _align_ctx_cont_ids(
                self._encode, req.context, req.continuation, self.max_seq_len
            )
            seqs.append(ids)
            starts.append(st)
            blens.append(len(req.continuation.encode("utf-8")))
        return _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            self._amp_ctx,
        )

    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for t in texts:
            ids = self._encode(t)[: self.max_seq_len]
            if len(ids) < 2:
                continue
            decoded = self.tokenizer.decode(ids, skip_special_tokens=True)
            seqs.append(ids)
            starts.append(1)
            blens.append(len(decoded.encode("utf-8")))
        res = _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            self._amp_ctx,
        )
        return float(-sum(r.sum_logprob for r in res)), int(sum(r.byte_len for r in res))

    def _format_prompt(self, prompt: str, use_chat: bool) -> str:
        if not use_chat or self.chat_style == "none":
            return prompt
        if self.chat_style == "khaos_v1":
            return (
                "<|begin_of_text|><|system|>\n"
                "Você é um assistente útil e direto em português do Brasil.<|end|>\n"
                f"<|user|>\n{prompt.strip()}<|end|>\n"
                "<|assistant|>\n"
            )
        if getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return prompt

    @torch.no_grad()
    def generate(self, prompt: str, config: GenerateConfig) -> str:
        text_in = self._format_prompt(prompt, config.use_chat_format)
        ids = self._encode(text_in)
        max_ctx = max(16, self.max_seq_len - config.max_new_tokens)
        ids = ids[-max_ctx:]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)

        gen_kwargs: dict = {
            "max_new_tokens": config.max_new_tokens,
            "pad_token_id": self.pad_id,
            "eos_token_id": self._stop_token_ids,
            "do_sample": config.temperature > 0.0,
        }
        if config.temperature > 0.0:
            gen_kwargs["temperature"] = config.temperature

        with self._amp_ctx:
            out = self.model.generate(inp, **gen_kwargs)
        new_ids = out[0, inp.size(1) :].tolist()
        decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return _truncate_stops(decoded, config.stop)

    def metadata(self) -> dict[str, object]:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            **super().metadata(),
            "model_path": self.model_path,
            "params": n_params,
            "device": self.device,
            "dtype": str(self._dtype),
            "chat_style": self.chat_style,
        }


# ==============================================================================
# 2. Backend Local do Mini-Lab (`Llama`, `D2`, `COUNT` com tabela `on`/`off`)
# ==============================================================================


class LabCheckpointBackend(ModelBackend):
    """Backend para checkpoints locais PyTorch (`dense_10L`, `dense_16L`, `D2`, `COUNT`)."""

    backend_name = "lab"

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        arch: str,
        model_id: str | None = None,
        tokenizer_path: str | Path = "outputs/tokenizers/gigaverbo_00/tokenizer.json",
        count_table_path: str | Path | None = None,
        count_mode: str = "on",
        num_loops: int = 2,
        device: str = "cpu",
        batch_size: int = 8,
    ) -> None:
        root = Path(__file__).resolve().parents[3]
        exp_dir = str(root / "experiments")
        if exp_dir not in sys.path:
            sys.path.insert(0, exp_dir)

        from common import LAB_MODEL_CFG
        from count_memory.model import CountLlamaForCausalLM, CountRoutedLoopLlamaForCausalLM
        from count_memory.run_count_suite import BACKOFF_ALPHA, TOP_J, _pack_to_device
        from count_memory.table import CountTable
        from routed_loop.run import RoutedLoopLlamaForCausalLM
        from routed_loop.run_dense16l import build_dense16l_cfg

        from llama_khaos.model import LlamaForCausalLM

        self.ckpt_path = str(ckpt_path)
        self.arch = arch
        self.model_id = model_id or Path(ckpt_path).parent.name
        self.device = device
        self.batch_size = batch_size
        self.num_loops = num_loops
        self.count_mode = count_mode
        self._top_j = TOP_J
        self._backoff_alpha = BACKOFF_ALPHA
        self._pack_to_device = _pack_to_device

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.pad_id = 0
        eos = self.tok.token_to_id("<|end_of_text|>")
        self.eos_id = int(eos) if eos is not None else 1

        if arch == "dense_10L":
            model: torch.nn.Module = LlamaForCausalLM(LAB_MODEL_CFG)
            self._is_count = False
            self._is_routed = False
        elif arch == "dense_16L":
            model = LlamaForCausalLM(build_dense16l_cfg(16))
            self._is_count = False
            self._is_routed = False
        elif arch == "D2_k2fixed":
            model = RoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                num_adapters=1,
                adapter_dim=512,
                train_loops=(2,),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                mixed_depth_train=False,
                use_depth_norm=True,
            )
            self._is_count = False
            self._is_routed = True
        elif arch == "count_10L":
            model = CountLlamaForCausalLM(LAB_MODEL_CFG, injection="post_prelude")
            self._is_count = True
            self._is_routed = False
        elif arch == "count_dense_16L":
            model = CountLlamaForCausalLM(build_dense16l_cfg(16), injection="post_prelude")
            self._is_count = True
            self._is_routed = False
        elif arch == "count_D2_k2fixed":
            model = CountRoutedLoopLlamaForCausalLM(
                LAB_MODEL_CFG,
                injection="post_prelude",
                num_adapters=1,
                adapter_dim=512,
                train_loops=(2,),
                eval_loops=2,
                use_x0_inject=True,
                share_kv=True,
                universal_first_loop=True,
                mixed_depth_train=False,
                use_depth_norm=True,
            )
            self._is_count = True
            self._is_routed = True
        else:
            raise ValueError(f"arch desconhecida: {arch}")

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw.get("model_state_dict", raw)
        cleaned = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        model.load_state_dict(cleaned)
        self.model = model.float().eval().to(device)
        self.max_seq_len = int(LAB_MODEL_CFG.max_position_embeddings)

        self.table = None
        if self._is_count and count_table_path is not None and count_mode != "off":
            self.table = CountTable.load(Path(count_table_path))

    def _encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._is_count:
            cpack = None
            if self.table is not None and self.count_mode != "off":
                xb_u16 = input_ids.detach().cpu().numpy().astype(np.uint16)
                raw_p = self.table.lookup_batch(
                    xb_u16, top_j=self._top_j, backoff_alpha=self._backoff_alpha
                )
                cpack = self._pack_to_device(raw_p, self.device, mode=self.count_mode)
            if self._is_routed:
                return self.model(input_ids, num_loops=self.num_loops, count_pack=cpack)[0]
            return self.model(input_ids, count_pack=cpack)[0]
        if self._is_routed:
            return self.model(input_ids, num_loops=self.num_loops)[0]
        return self.model(input_ids)[0]

    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for req in requests:
            ids, st = _align_ctx_cont_ids(
                self._encode, req.context, req.continuation, self.max_seq_len
            )
            seqs.append(ids)
            starts.append(st)
            blens.append(len(req.continuation.encode("utf-8")))
        return _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            nullcontext(),
        )

    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for t in texts:
            ids = self._encode(t)[: self.max_seq_len]
            if len(ids) < 2:
                continue
            decoded = self.tok.decode(ids, skip_special_tokens=True)
            seqs.append(ids)
            starts.append(1)
            blens.append(len(decoded.encode("utf-8")))
        res = _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            nullcontext(),
        )
        return float(-sum(r.sum_logprob for r in res)), int(sum(r.byte_len for r in res))

    @torch.no_grad()
    def generate(self, prompt: str, config: GenerateConfig) -> str:
        ids = self._encode(prompt)
        max_ctx = max(16, self.max_seq_len - config.max_new_tokens)
        ids = ids[-max_ctx:]
        generated: list[int] = []

        for _ in range(config.max_new_tokens):
            ctx = (ids + generated)[-self.max_seq_len :]
            inp = torch.tensor([ctx], dtype=torch.long, device=self.device)
            logits = self._forward(inp)[:, -1, :]
            if config.temperature <= 0.0:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / config.temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            if nxt == self.eos_id:
                break
            generated.append(nxt)
            if config.stop:
                cur = self.tok.decode(generated, skip_special_tokens=True)
                if any(s in cur for s in config.stop):
                    return _truncate_stops(cur, config.stop)

        decoded = self.tok.decode(generated, skip_special_tokens=True)
        return _truncate_stops(decoded, config.stop)

    def metadata(self) -> dict[str, object]:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            **super().metadata(),
            "ckpt_path": self.ckpt_path,
            "arch": self.arch,
            "params": n_params,
            "num_loops": self.num_loops if self._is_routed else 1,
            "count_mode": self.count_mode if self._is_count else "none",
            "device": self.device,
        }


# ==============================================================================
# 3. Backend HTTP Padrão OpenAI (`llama-server`, `vLLM`, `Ollama`, servidor v2)
# ==============================================================================


class OpenAIBackend(ModelBackend):
    """Backend cliente HTTP padrão OpenAI (stdlib puro, zero dependências extras)."""

    backend_name = "openai"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        model_id: str | None = None,
        api_key: str = "EMPTY",
        timeout_s: float = 120.0,
        max_seq_len: int = 2048,
        probe_logprobs: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.model_id = model_id or model_name
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_seq_len = max_seq_len
        self.supports_logprobs = True
        if probe_logprobs:
            self.supports_logprobs = self._check_prompt_logprobs_support()

    def _post_json(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.base_url}{endpoint}"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} em {url}: {detail[:300]}") from exc

    def _check_prompt_logprobs_support(self) -> bool:
        try:
            resp = self._post_json(
                "/completions",
                {
                    "model": self.model_name,
                    "prompt": "Olá mundo",
                    "max_tokens": 0,
                    "echo": True,
                    "logprobs": 1,
                },
            )
            lp = resp["choices"][0].get("logprobs") or {}
            return bool(lp.get("token_logprobs") and lp.get("text_offset"))
        except Exception:
            return False

    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        if not self.supports_logprobs:
            raise NotImplementedError("Servidor OpenAI não expõe prompt logprobs (`echo=true`).")
        results: list[LogprobResult] = []
        for req in requests:
            full_prompt = req.context + req.continuation
            ctx_char_len = len(req.context)
            resp = self._post_json(
                "/completions",
                {
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "max_tokens": 0,
                    "echo": True,
                    "logprobs": 1,
                },
            )
            lp = resp["choices"][0]["logprobs"]
            tok_lps = lp["token_logprobs"]
            offsets = lp["text_offset"]
            tokens = lp.get("tokens", [])
            top_lps = lp.get("top_logprobs") or []

            total_lp = 0.0
            n_tok = 0
            all_greedy = True
            for idx, (off, tlp) in enumerate(zip(offsets, tok_lps, strict=False)):
                if off < ctx_char_len or tlp is None:
                    continue
                total_lp += float(tlp)
                n_tok += 1
                if idx < len(top_lps) and top_lps[idx] and idx < len(tokens):
                    best_tok = max(top_lps[idx].items(), key=lambda kv: kv[1])[0]
                    if best_tok != tokens[idx]:
                        all_greedy = False

            results.append(
                LogprobResult(
                    sum_logprob=total_lp,
                    num_tokens=n_tok,
                    exact_match=(n_tok > 0 and all_greedy),
                    byte_len=len(req.continuation.encode("utf-8")),
                )
            )
        return results

    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        reqs = [LogprobRequest(context="", continuation=t) for t in texts if t]
        res = self.score_logprobs(reqs)
        return float(-sum(r.sum_logprob for r in res)), int(sum(r.byte_len for r in res))

    def generate(self, prompt: str, config: GenerateConfig) -> str:
        if config.use_chat_format:
            payload: dict = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": config.max_new_tokens,
                "temperature": config.temperature,
            }
            if config.stop:
                payload["stop"] = list(config.stop)
            resp = self._post_json("/chat/completions", payload)
            text = resp["choices"][0]["message"]["content"] or ""
            return _truncate_stops(text, config.stop)

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature,
        }
        if config.stop:
            payload["stop"] = list(config.stop)
        resp = self._post_json("/completions", payload)
        text = resp["choices"][0].get("text", "")
        return _truncate_stops(text, config.stop)

    def metadata(self) -> dict[str, object]:
        return {
            **super().metadata(),
            "base_url": self.base_url,
            "model_name": self.model_name,
        }


# ==============================================================================
# 4. Backend nativo `Khaos-v2` (`KhaosV2ForCausalLM` + `StaticKVCache` + `COUNT`)
# ==============================================================================


class KhaosV2Backend(ModelBackend):
    """Avalia checkpoints `.pt` oficiais da `Khaos-v2` (`pilot_60m`, `150m`, `350m`)."""

    backend_name = "v2"
    supports_logprobs = True

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        model_id: str | None = None,
        tokenizer_path: str | Path = "outputs/tokenizers/khaos_v2_32k/tokenizer.json",
        count_table_path: str | Path | None = "outputs/count_tables/v2/full.npz",
        count_mode: str = "on",
        device: str = "cpu",
        batch_size: int = 8,
    ) -> None:
        from khaos_core.memory import CountTable, pack_to_device
        from khaos_v2.model import KhaosV2Config, KhaosV2ForCausalLM

        self.ckpt_path = Path(ckpt_path)
        self.device = device
        self.batch_size = batch_size
        self.count_mode = "shuffled" if count_mode == "shuffle" else count_mode
        self._pack_to_device = pack_to_device
        self._top_j = 2
        self._backoff_alpha = 0.4

        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.ckpt_step = int(ckpt.get("step", 0))
        self.ckpt_tokens_seen = int(ckpt.get("tokens_seen", 0))
        self.ckpt_best_val_loss = float(ckpt.get("best_val_loss", float("nan")))

        model_cfg = KhaosV2Config.from_dict(ckpt["model_config"])
        model = KhaosV2ForCausalLM(model_cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self._amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
        )
        self.model = model.to(device).eval()
        self.max_seq_len = int(model_cfg.max_position_embeddings)

        self.tok = Tokenizer.from_file(str(tokenizer_path))
        pad_id = self.tok.token_to_id("<|pad|>")
        self.pad_id = 0 if pad_id is None else int(pad_id)
        eos_id = self.tok.token_to_id("<|end_of_text|>")
        self.eos_id = 1 if eos_id is None else int(eos_id)

        self.table = None
        if (
            model_cfg.count_injection != "none"
            and count_table_path is not None
            and self.count_mode != "off"
            and Path(count_table_path).exists()
        ):
            self.table = CountTable.load(Path(count_table_path))

        profile = ckpt.get("train_config", {}).get("profile", "khaos_v2")
        self.model_id = model_id or f"{profile}_step{self.ckpt_step}_{self.count_mode}"

    def _encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        cpack = None
        if self.table is not None and self.count_mode != "off":
            xb_u16 = input_ids.detach().cpu().numpy().astype(np.uint16)
            raw_p = self.table.lookup_batch(
                xb_u16,
                top_j=self._top_j,
                backoff_alpha=self._backoff_alpha,
                normalize_conf=True,
            )
            cpack = self._pack_to_device(raw_p, self.device, mode=self.count_mode)
        logits, _ = self.model(input_ids, count_pack=cpack)
        return logits

    def score_logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for req in requests:
            ids, st = _align_ctx_cont_ids(
                self._encode, req.context, req.continuation, self.max_seq_len
            )
            seqs.append(ids)
            starts.append(st)
            blens.append(len(req.continuation.encode("utf-8")))
        return _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            self._amp_ctx,
        )

    def score_texts_nll(self, texts: list[str]) -> tuple[float, int]:
        seqs: list[list[int]] = []
        starts: list[int] = []
        blens: list[int] = []
        for t in texts:
            ids = self._encode(t)[: self.max_seq_len]
            if len(ids) < 2:
                continue
            decoded = self.tok.decode(ids, skip_special_tokens=True)
            seqs.append(ids)
            starts.append(1)
            blens.append(len(decoded.encode("utf-8")))
        res = _score_batched_torch(
            self._forward,
            seqs,
            starts,
            blens,
            self.pad_id,
            self.batch_size,
            self.device,
            self._amp_ctx,
        )
        return float(-sum(r.sum_logprob for r in res)), int(sum(r.byte_len for r in res))

    @torch.no_grad()
    def generate(self, prompt: str, config: GenerateConfig) -> str:
        text_in = prompt
        if config.use_chat_format:
            from khaos_core.sft.chat_format import format_chat_prompt

            text_in = format_chat_prompt(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
            )
        ids = self._encode(text_in)
        max_ctx = max(16, self.max_seq_len - config.max_new_tokens)
        ids = ids[-max_ctx:]
        if not ids:
            return ""

        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        cache_dtype = torch.bfloat16 if use_cuda else torch.float32
        cache = self.model.create_kv_cache(
            batch_size=1,
            max_seq_len=min(self.max_seq_len, len(ids) + config.max_new_tokens + 1),
            dtype=cache_dtype,
            device=self.device,
        )

        ctx_list = list(ids)
        x_pre = torch.tensor([ctx_list], dtype=torch.long, device=self.device)
        pre_pack = None
        if self.table is not None and self.count_mode != "off":
            raw_pre = self.table.lookup_batch(
                np.array([ctx_list], dtype=np.uint16),
                top_j=self._top_j,
                backoff_alpha=self._backoff_alpha,
                normalize_conf=True,
            )
            pre_pack = self._pack_to_device(raw_pre, self.device, mode=self.count_mode)
        with self._amp_ctx:
            logits, _ = self.model(x_pre, count_pack=pre_pack, kv_cache=cache, start_pos=0)
        cache.advance(len(ctx_list))

        generated: list[int] = []
        end_turn_id = self.tok.token_to_id("<|end|>")
        for _ in range(config.max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if config.temperature <= 1e-5:
                nxt = int(torch.argmax(next_logits, dim=-1).item())
            else:
                next_logits = next_logits / config.temperature
                if config.top_k > 0:
                    v, _ = torch.topk(next_logits, min(config.top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = -float("inf")
                probs = torch.softmax(next_logits, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())

            if nxt == self.eos_id or (config.use_chat_format and nxt == end_turn_id):
                break
            generated.append(nxt)
            ctx_list.append(nxt)
            if config.stop:
                cur_txt = self.tok.decode(generated, skip_special_tokens=True)
                if any(s and s in cur_txt for s in config.stop):
                    return _truncate_stops(cur_txt, config.stop)
            if cache.seq_len >= cache.max_seq_len:
                break

            x_step = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            step_pack = None
            if self.table is not None and self.count_mode != "off":
                raw_step = self.table.lookup_last(
                    np.array(ctx_list, dtype=np.uint16),
                    top_j=self._top_j,
                    backoff_alpha=self._backoff_alpha,
                    normalize_conf=True,
                )
                step_pack = self._pack_to_device(raw_step, self.device, mode=self.count_mode)
            with self._amp_ctx:
                logits, _ = self.model(
                    x_step, count_pack=step_pack, kv_cache=cache, start_pos=cache.seq_len
                )
            cache.advance(1)

        out = self.tok.decode(generated, skip_special_tokens=False)
        if config.use_chat_format:
            from khaos_core.sft.chat_format import split_think_and_answer

            _, out = split_think_and_answer(out)
        # Remove eventuais tokens especiais remanescentes na saída final
        for sp in ("<|end|>", "<|end_of_text|>", "<|begin_of_text|>", "<|pad|>"):
            out = out.replace(sp, "")
        return _truncate_stops(out.strip(), config.stop)

    def metadata(self) -> dict[str, object]:
        return {
            **super().metadata(),
            "ckpt_path": str(self.ckpt_path),
            "step": self.ckpt_step,
            "tokens_seen": self.ckpt_tokens_seen,
            "best_val_loss": self.ckpt_best_val_loss,
            "count_mode": self.count_mode,
            "has_count_table": self.table is not None,
            "num_parameters": self.model.num_parameters(),
        }
