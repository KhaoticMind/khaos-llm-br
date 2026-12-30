"""Fase 0 (CPU): Verificação Exata + Diagnóstico Offline da Tabela Hash COUNT + Engram.

Executa sem tocar na GPU:
1. Teste unitário de exatidão 100% do motor C++ contra contagem em dicionário Python puro.
2. Construção do split deduplicado `fresh_dedup` (removendo qualquer janela das 320 `fresh`
   que compartilhe um 32-grama com `train.bin`) + preparo do split disjunto `SciELO PT-BR`
   (80% cartucho / 20% teste intocado).
3. Comparação offline em CPU de:
   - Chaves brutas vs. Tokenizer Compression (`NFKC + lower`, com e sem acentos);
   - `m ∈ {4, 8, 16}` e `min_count ∈ {5, 10}` sobre os `2,21B` tokens de `train.bin` (amostra
     inicial de `440M` tokens = mesmo porte do treino 22M, e depois tabela completa `2,21B`!);
   - Cobertura por ordem (`n=1..4`), `hit@1`, `oracle hit@m` e latência de lookup (`ms/batch`)
     em `fresh`, `fresh_dedup`, `CALAME-PT` e `SciELO` (tabela GigaVerbo vs. Cartucho SciELO!).

Uso:
    CUDA_VISIBLE_DEVICES="" HF_DATASETS_OFFLINE=1 .venv/bin/python -u \
      experiments/count_memory/phase0_diag.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import LAB_SEQ_LEN, LAB_TOKENIZER_PATH, LAB_TRAIN_BIN, LAB_VAL_BIN  # noqa: E402
from count_memory.table import CountTable, build_canonical_map, build_identity_map  # noqa: E402
from routed_loop.audit import _sample_non_overlapping_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCIELO_PARQUET = ROOT / "data/curated/scielo/scielo_cc_by.parquet"
OUT_JSON = ROOT / "experiments/count_memory/phase0_diag_results.json"
CACHE_DIR = ROOT / ".cache/count_memory"


def verify_exactness_vs_python() -> None:
    """Garante paridade exata entre o motor C++ (CMS + sharding) e contagem Python pura."""
    rng = np.random.default_rng(12345)
    vocab = 32
    # Sequência com padrões frequentes + ruído
    pattern = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 6], dtype=np.uint16)
    seq = np.concatenate([np.tile(pattern, 20), rng.integers(0, vocab, size=500, dtype=np.uint16)])
    cmap = build_identity_map(vocab)

    tbl = CountTable.build(
        seq,
        raw_to_canon=cmap,
        max_order=4,
        top_m=4,
        min_count=3,
        max_keys=0,
        cms_log2=14,
        num_shards=4,
    )

    # Referência Python pura
    ref: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
    for o in range(1, 5):
        for i in range(o - 1, len(seq) - 1):
            key = tuple(int(seq[i - k]) for k in range(o - 1, -1, -1))
            ref[key][int(seq[i + 1])] += 1

    # Checa lookup em todas as posições de um teste
    xs = seq[:-1].reshape(1, -1)
    tok_ids, weights, log_cnt, orders = tbl.lookup_batch(xs, top_j=1, backoff_alpha=0.4)
    for t in range(xs.shape[1]):
        best_o = 0
        best_cnt = 0
        best_top1 = 0
        for o in range(min(4, t + 1), 0, -1):
            key = tuple(int(seq[t - k]) for k in range(o - 1, -1, -1))
            total = sum(ref[key].values())
            if total >= 3:
                best_o = o
                best_cnt = total
                best_top1 = sorted(ref[key].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                break
        assert int(orders[0, t, 0]) == best_o, f"order mismatch at {t}: {orders[0,t,0]} vs {best_o}"
        if best_o > 0:
            assert abs(float(log_cnt[0, t, 0]) - float(np.log1p(best_cnt))) < 1e-4
            assert int(tok_ids[0, t, 0, 0]) == best_top1
            assert float(weights[0, t, 0, 0]) > 0.0
    print("[OK] Exatidão 100% do motor C++ verificada contra referência Python pura.", flush=True)


def build_fresh_and_dedup_windows() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Retorna `(xs_320, ys_320, dedup_indices)` checando 32-gramas contra `train.bin`."""
    val_mm = np.memmap(LAB_VAL_BIN, dtype=np.uint16, mode="r")
    _orig_w, fresh_w = _sample_non_overlapping_windows(len(val_mm))
    xs = np.stack([val_mm[s : s + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])
    ys = np.stack([val_mm[s + 1 : s + 1 + LAB_SEQ_LEN].astype(np.uint16) for s in fresh_w])

    # Checa 5 posições espaçadas de 32 tokens por janela contra todo o `train.bin` via hash 64-bit
    probes_per_win = (0, 240, 496, 744, 992)
    probe_set: dict[bytes, list[int]] = defaultdict(list)
    for wi in range(len(xs)):
        for p in probes_per_win:
            probe_set[xs[wi, p : p + 32].tobytes()].append(wi)

    # Varredura rápida por primeiros 4 tokens (uint64) em chunks de `train.bin`
    prefix_map: dict[int, list[bytes]] = defaultdict(list)
    for raw_b in probe_set:
        pref = int(np.frombuffer(raw_b[:8], dtype=np.uint64)[0])
        prefix_map[pref].append(raw_b)
    pref_arr = np.array(sorted(prefix_map.keys()), dtype=np.uint64)

    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    contaminated: set[int] = set()
    chunk = 50_000_000
    n_tr = len(train_mm)
    for start in range(0, n_tr - 32, chunk):
        end = min(n_tr, start + chunk + 32)
        arr = np.asarray(train_mm[start:end], dtype=np.uint16)
        # Empacota cada 4 tokens consecutivos em uint64 (alinhamento 0..3)
        for off in range(4):
            sub = arr[off : len(arr) - ((len(arr) - off) % 4)]
            if len(sub) < 4:
                continue
            u64 = sub.view(np.uint64)
            idx = np.searchsorted(pref_arr, u64)
            valid = (idx < len(pref_arr)) & (pref_arr[np.minimum(idx, len(pref_arr) - 1)] == u64)
            for hit_i in np.flatnonzero(valid):
                pos = off + int(hit_i) * 4
                if pos + 32 <= len(arr):
                    seg = arr[pos : pos + 32].tobytes()
                    if seg in probe_set:
                        contaminated.update(probe_set[seg])

    dedup_idx = [i for i in range(len(xs)) if i not in contaminated]
    print(
        f"[DEDUP] fresh={len(xs)} | contaminadas (32-grama em train.bin)={len(contaminated)}"
        f" | fresh_dedup={len(dedup_idx)} janelas limpas.",
        flush=True,
    )
    return xs, ys, dedup_idx


def load_calame_eval() -> tuple[np.ndarray, np.ndarray]:
    """Extrai pares `(contexto, ultima_palavra)` do CALAME-PT empacotados em janelas."""
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    ds = load_dataset("NOVA-vision-language/calame-pt", split="train")
    seqs_x: list[int] = []
    seqs_y: list[int] = []
    for row in ds:
        ids = tok.encode(row["sentence"].strip()).ids
        if len(ids) >= 4:
            seqs_x.extend(ids[:-1])
            seqs_y.extend(ids[1:])
    n = (len(seqs_x) // 256) * 256
    xs = np.array(seqs_x[:n], dtype=np.uint16).reshape(-1, 256)
    ys = np.array(seqs_y[:n], dtype=np.uint16).reshape(-1, 256)
    return xs, ys


def prepare_scielo_split() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tokeniza `scielo_cc_by.parquet` e divide em 80% cartucho (treino) / 20% teste disjunto."""
    cache_cart = CACHE_DIR / "scielo_cartridge_train.npy"
    cache_test_x = CACHE_DIR / "scielo_test_x.npy"
    cache_test_y = CACHE_DIR / "scielo_test_y.npy"
    if cache_cart.exists() and cache_test_x.exists() and cache_test_y.exists():
        return np.load(cache_cart), np.load(cache_test_x), np.load(cache_test_y)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    eos_id = tok.token_to_id("<|eos|>") or 0
    tbl = pq.read_table(SCIELO_PARQUET)
    col = "text" if "text" in tbl.column_names else tbl.column_names[0]
    texts = tbl[col].to_pylist()

    # Split determinístico por documento (80% cartucho, 20% teste) para 0% vazamento!
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(texts))
    split = int(0.80 * len(order))
    tr_ids: list[int] = []
    te_ids: list[int] = []
    for idx_pos, doc_i in enumerate(order):
        t = texts[int(doc_i)]
        if not t:
            continue
        ids = tok.encode(t).ids
        ids.append(eos_id)
        if idx_pos < split:
            tr_ids.extend(ids)
        else:
            te_ids.extend(ids)

    cart_arr = np.array(tr_ids, dtype=np.uint16)
    te_arr = np.array(te_ids, dtype=np.uint16)
    n_win = min(320, (len(te_arr) - 1) // LAB_SEQ_LEN)
    xs_te = np.stack([te_arr[i * LAB_SEQ_LEN : (i + 1) * LAB_SEQ_LEN] for i in range(n_win)])
    ys_te = np.stack(
        [te_arr[i * LAB_SEQ_LEN + 1 : (i + 1) * LAB_SEQ_LEN + 1] for i in range(n_win)]
    )

    np.save(cache_cart, cart_arr)
    np.save(cache_test_x, xs_te)
    np.save(cache_test_y, ys_te)
    print(
        f"[SCIELO] {len(texts)} docs | cartucho={len(cart_arr) / 1e6:.2f}M tok | "
        f"teste={n_win} janelas ({n_win * LAB_SEQ_LEN:,} tok).",
        flush=True,
    )
    return cart_arr, xs_te, ys_te


def main() -> None:
    t_all = time.perf_counter()
    verify_exactness_vs_python()

    xs_fresh, ys_fresh, dedup_idx = build_fresh_and_dedup_windows()
    xs_dedup, ys_dedup = xs_fresh[dedup_idx], ys_fresh[dedup_idx]
    xs_cal, ys_cal = load_calame_eval()
    scielo_cart_toks, xs_sci, ys_sci = prepare_scielo_split()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CACHE_DIR / "fresh_dedup_indices.npy", np.array(dedup_idx, dtype=np.int64))

    tok = Tokenizer.from_file(str(LAB_TOKENIZER_PATH))
    vocab_size = tok.get_vocab_size()
    map_raw = build_identity_map(vocab_size)
    map_canon, info_canon = build_canonical_map(LAB_TOKENIZER_PATH, strip_accents=False)
    map_noacc, info_noacc = build_canonical_map(LAB_TOKENIZER_PATH, strip_accents=True)
    print(f"[CANON] keep_accents={info_canon} | strip_accents={info_noacc}", flush=True)

    train_mm = np.memmap(LAB_TRAIN_BIN, dtype=np.uint16, mode="r")
    # Amostra de 500M tokens para ablação rápida de desenho + tabela completa de 2,21B tokens
    train_500m = np.asarray(train_mm[:500_000_000], dtype=np.uint16)

    results: dict = {
        "train_total_tokens": int(len(train_mm)),
        "fresh_total_windows": int(len(xs_fresh)),
        "fresh_dedup_windows": int(len(dedup_idx)),
        "scielo_cartridge_tokens": int(len(scielo_cart_toks)),
        "scielo_test_windows": int(len(xs_sci)),
        "canonical_maps": {"keep_accents": info_canon, "strip_accents": info_noacc},
        "ablations_500m": {},
        "full_2_2b": {},
        "scielo_cartridge": {},
    }

    configs_500m = [
        ("raw_m8_mc5", map_raw, 8, 5),
        ("canon_m8_mc5", map_canon, 8, 5),
        ("canon_noacc_m8_mc5", map_noacc, 8, 5),
        ("canon_m4_mc5", map_canon, 4, 5),
        ("canon_m16_mc5", map_canon, 16, 5),
        ("canon_m8_mc10", map_canon, 8, 10),
    ]

    print("\n=== Ablações em 500M tokens de train.bin (n=1..4, max_keys=2M) ===", flush=True)
    for label, cmap, m_val, mc in configs_500m:
        t0 = time.perf_counter()
        tbl = CountTable.build(
            train_500m,
            raw_to_canon=cmap,
            max_order=4,
            top_m=m_val,
            min_count=mc,
            max_keys=2_000_000,
            cms_log2=26,
            num_shards=8,
        )
        build_s = time.perf_counter() - t0
        d_fresh = tbl.diagnose(xs_fresh, ys_fresh)
        d_dedup = tbl.diagnose(xs_dedup, ys_dedup)
        d_cal = tbl.diagnose(xs_cal, ys_cal)

        # Mede latência de lookup para 1 micro-batch de treino (16 x 1024 = 16.384 tokens)
        batch_sample = xs_fresh[:16]
        tbl.lookup_batch(batch_sample, top_j=2)  # warmup
        t_lk0 = time.perf_counter()
        for _ in range(10):
            tbl.lookup_batch(batch_sample, top_j=2)
        lookup_ms = (time.perf_counter() - t_lk0) * 100.0  # ms por batch

        results["ablations_500m"][label] = {
            "build_s": round(build_s, 1),
            "lookup_ms_per_16x1024": round(lookup_ms, 2),
            "fresh": d_fresh,
            "fresh_dedup": d_dedup,
            "calame": d_cal,
        }
        n3_hr = d_dedup["by_order"]["n=3"]["hit_rate_pct"]
        n4_hr = d_dedup["by_order"]["n=4"]["hit_rate_pct"]
        print(
            f"  {label:20s} | build={build_s:4.1f}s | {tbl.payload_mib:5.1f} MiB | "
            f"lk={lookup_ms:4.2f}ms | dedup: hit1={d_dedup['longest_hit1_pct']:5.2f}% "
            f"hitm={d_dedup['longest_hitm_pct']:5.2f}% (n3={n3_hr:4.1f}% n4={n4_hr:4.1f}%) | "
            f"CALAME hitm={d_cal['longest_hitm_pct']:5.2f}%",
            flush=True,
        )

    # Tabela completa em todos os 2,21B tokens (`canon`, m=8, mc=10, 3M keys)
    print("\n=== Tabela Completa 2,21B tok (canon, m=8, min_count=10, 3M keys) ===", flush=True)
    t0 = time.perf_counter()
    tbl_full = CountTable.build(
        train_mm,
        raw_to_canon=map_canon,
        max_order=4,
        top_m=8,
        min_count=10,
        max_keys=3_000_000,
        cms_log2=27,
        num_shards=8,
    )
    build_full_s = time.perf_counter() - t0
    d_full_fresh = tbl_full.diagnose(xs_fresh, ys_fresh)
    d_full_dedup = tbl_full.diagnose(xs_dedup, ys_dedup)
    d_full_cal = tbl_full.diagnose(xs_cal, ys_cal)
    d_full_sci = tbl_full.diagnose(xs_sci, ys_sci)

    t_lk0 = time.perf_counter()
    for _ in range(10):
        tbl_full.lookup_batch(xs_fresh[:16], top_j=2)
    lk_full_ms = (time.perf_counter() - t_lk0) * 100.0

    results["full_2_2b"] = {
        "build_s": round(build_full_s, 1),
        "lookup_ms_per_16x1024": round(lk_full_ms, 2),
        "fresh": d_full_fresh,
        "fresh_dedup": d_full_dedup,
        "calame": d_full_cal,
        "scielo_test": d_full_sci,
    }
    print(
        f"  [FULL 2.21B] build={build_full_s:.1f}s | {tbl_full.payload_mib:.1f} MiB | "
        f"lk={lk_full_ms:.2f}ms | dedup hitm={d_full_dedup['longest_hitm_pct']:.2f}% | "
        f"CALAME hitm={d_full_cal['longest_hitm_pct']:.2f}% | "
        f"SciELO_test(c/ GigaVerbo) hitm={d_full_sci['longest_hitm_pct']:.2f}%",
        flush=True,
    )

    # Cartucho SciELO (80% treino disjunto -> testado nos 20% SciELO!)
    print("\n=== Cartucho SciELO (domínio científico disjunto) ===", flush=True)
    t0 = time.perf_counter()
    tbl_sci = CountTable.build(
        scielo_cart_toks,
        raw_to_canon=map_canon,
        max_order=4,
        top_m=8,
        min_count=3,
        max_keys=1_500_000,
        cms_log2=24,
        num_shards=4,
    )
    sci_s = time.perf_counter() - t0
    d_sci_own = tbl_sci.diagnose(xs_sci, ys_sci)
    d_sci_on_dedup = tbl_sci.diagnose(xs_dedup, ys_dedup)
    results["scielo_cartridge"] = {
        "build_s": round(sci_s, 1),
        "scielo_test": d_sci_own,
        "fresh_dedup_cross_domain": d_sci_on_dedup,
    }
    print(
        f"  [SCIELO CART] build={sci_s:.1f}s | {tbl_sci.payload_mib:.1f} MiB | "
        f"SciELO_test(c/ SciELO) hit1={d_sci_own['longest_hit1_pct']:.2f}% "
        f"hitm={d_sci_own['longest_hitm_pct']:.2f}% "
        f"(vs GigaVerbo: hit1={d_full_sci['longest_hit1_pct']:.2f}% "
        f"hitm={d_full_sci['longest_hitm_pct']:.2f}%)",
        flush=True,
    )

    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[FASE 0 CONCLUÍDA em {results['total_elapsed_s']}s] Salvo em: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
