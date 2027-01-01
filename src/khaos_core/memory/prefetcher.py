"""Prefetcher assíncrono `K-fold` estrito e transferência `COUNT` CPU → GPU.

Garante duas propriedades críticas durante o pré-treinamento da `Khaos-v2`:
1. **Zero vazamento *in-fold*:** o corpus de treino é dividido em `K` quadrantes disjuntos
   (`K = 4`). Cada janela sorteada no quadrante `q` fica **estritamente contida** dentro
   de `[q_start, q_end)` e consulta **exclusivamente** a tabela `fold_tables[q]` (construída
   com `excl_start = q_start, excl_end = q_end`).
2. **Zero gargalo na GPU:** enquanto a GPU calcula *forward/backward* do micro-lote `t`,
   uma thread dedicada em CPU faz o lookup OpenMP na tabela `COUNT` do micro-lote `t + 1`
   e coloca os tensores em memória *pinned* prontos para `non_blocking=True`.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import torch

from khaos_core.memory.table import CountTable
from khaos_core.nn.count_memory import CountPackNp

CountPackTorch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def pack_to_device(
    raw_pack: CountPackNp,
    device: str | torch.device,
    *,
    mode: str = "on",
    shuffle_seed: int = 123,
) -> CountPackTorch | None:
    """Converte um `CountPackNp` para tensores PyTorch no dispositivo-alvo.

    Modos de avaliação causal:
    - `"on"`: tabela ativa normalmente;
    - `"off"`: retorna `None` (desliga o módulo `CountFusionModule`);
    - `"shuffled"`: permuta as posições no tempo mantendo estatísticas marginais idênticas
      (controle causal para provar que o modelo usa o conteúdo semântico da tabela).
    """
    if mode == "off":
        return None
    tok_ids, weights, log_cnt, orders = raw_pack
    if mode == "shuffled":
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(tok_ids.shape[1])
        tok_ids = tok_ids[:, perm]
        weights = weights[:, perm]
        log_cnt = log_cnt[:, perm]
        orders = orders[:, perm]
    elif mode != "on":
        raise ValueError(f"mode inválido: {mode!r} (esperado 'on', 'off' ou 'shuffled')")

    dev = torch.device(device)
    nb = dev.type == "cuda"
    return (
        torch.from_numpy(tok_ids.astype(np.int64)).to(dev, non_blocking=nb),
        torch.from_numpy(weights).to(dev, non_blocking=nb),
        torch.from_numpy(log_cnt).to(dev, non_blocking=nb),
        torch.from_numpy(orders).to(dev, non_blocking=nb),
    )


class KFoldCountPrefetcher:
    """Amostrador assíncrono `K-fold` com lookup `COUNT` sobreposto ao treino na GPU."""

    def __init__(
        self,
        train_data: np.ndarray,
        fold_tables: list[CountTable],
        *,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
        top_j: int = 2,
        backoff_alpha: float = 0.4,
        normalize_conf: bool = True,
        ref_tokens: float = 1_000_000_000.0,
        queue_size: int = 4,
        pin_memory: bool = True,
    ) -> None:
        if not fold_tables:
            raise ValueError("fold_tables não pode estar vazio.")
        self.train_data = train_data
        self.fold_tables = fold_tables
        self.num_folds = len(fold_tables)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.top_j = top_j
        self.backoff_alpha = backoff_alpha
        self.normalize_conf = normalize_conf
        self.ref_tokens = ref_tokens
        self.pin_memory = pin_memory and torch.cuda.is_available()

        self._fold_size = len(train_data) // self.num_folds
        if self._fold_size <= seq_len + 1:
            raise ValueError(f"Quadrante muito pequeno ({self._fold_size}) para seq_len={seq_len}.")
        self._rng = np.random.default_rng(seed)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _sample_one(self) -> tuple[torch.Tensor, torch.Tensor, CountPackTorch]:
        q = int(self._rng.integers(0, self.num_folds))
        q_start = q * self._fold_size
        q_end = len(self.train_data) if q == self.num_folds - 1 else (q + 1) * self._fold_size
        high = q_end - self.seq_len - 1
        starts = self._rng.integers(q_start, high, size=self.batch_size)
        offsets = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunk = self.train_data[starts[:, None] + offsets]  # [B, T+1] uint16
        xb_u16 = np.ascontiguousarray(chunk[:, :-1], dtype=np.uint16)
        yb_u16 = np.ascontiguousarray(chunk[:, 1:], dtype=np.uint16)

        tok_ids, weights, log_cnt, orders = self.fold_tables[q].lookup_batch(
            xb_u16,
            top_j=self.top_j,
            backoff_alpha=self.backoff_alpha,
            normalize_conf=self.normalize_conf,
            ref_tokens=self.ref_tokens,
        )

        x_t = torch.from_numpy(xb_u16.astype(np.int64))
        y_t = torch.from_numpy(yb_u16.astype(np.int64))
        c_ids = torch.from_numpy(tok_ids.astype(np.int64))
        c_w = torch.from_numpy(weights)
        c_lc = torch.from_numpy(log_cnt)
        c_ord = torch.from_numpy(orders)

        if self.pin_memory:
            x_t = x_t.pin_memory()
            y_t = y_t.pin_memory()
            c_ids = c_ids.pin_memory()
            c_w = c_w.pin_memory()
            c_lc = c_lc.pin_memory()
            c_ord = c_ord.pin_memory()

        return x_t, y_t, (c_ids, c_w, c_lc, c_ord)

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                item = self._sample_one()
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc

    def next_batch(
        self, device: str | torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, CountPackTorch]:
        """Retorna `(x, y, count_pack)` já transferidos para `device`."""
        if self._error is not None:
            raise RuntimeError("Erro na thread do KFoldCountPrefetcher") from self._error
        x_t, y_t, (c_ids, c_w, c_lc, c_ord) = self._queue.get()
        dev = torch.device(device)
        nb = dev.type == "cuda"
        return (
            x_t.to(dev, non_blocking=nb),
            y_t.to(dev, non_blocking=nb),
            (
                c_ids.to(dev, non_blocking=nb),
                c_w.to(dev, non_blocking=nb),
                c_lc.to(dev, non_blocking=nb),
                c_ord.to(dev, non_blocking=nb),
            ),
        )

    def close(self) -> None:
        self._stop.set()
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)

    def __enter__(self) -> KFoldCountPrefetcher:
        return self

    def __exit__(self, *_args) -> None:
        self.close()
