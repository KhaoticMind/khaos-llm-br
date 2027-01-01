r"""Experimento Controlado de Tokenizador v2 (`experiments/tokenizer_v2/`).

Compara no mesmo corpus aberto estratificado (PT-BR 55% + Python 30% + EN técnico 15%)
e nos mesmos 6 conjuntos *held-out* estritamente disjuntos:
1. `v1_16k`           : Baseline congelado do Khaos-v1 (GPT-2 ByteLevel BPE, 16.384, só PT-BR)
2. `regex_bpe_32k_d1` : Regex-BPE moderno (padrão Qwen/DeepSeek: dígitos `\p{N}`, `[\p{L}\p{M}]+`,
                        indentação Python preservada, aspas/JSON isolados, 32.768)
3. `regex_bpe_32k_d3` : Mesmo Regex-BPE moderno, mas dígitos em blocos `\p{N}{1,3}` (estilo Llama 3)
4. `superbpe_32k_t28k`: SuperBPE 2 fases (0->28k com `REGEX_D1`; 28k->32.768 liberando fusão de
                        palavras por espaços simples, mantendo paredes em dígitos/JSON/linhas)
5. `superbpe_32k_t26k`: Mesmo SuperBPE com transição em 26k (6.768 supermerges)

Mede compressão (`bytes/tok`), fertilidade (`tok/palavra`, `tok/linha`), indentação `4 spaces`,
granularidade de dígitos e chaves JSON, `round-trip` UTF-8 (100%), entropia normalizada (Rényi) e
**taxa de cobertura/hit de 1..4-gramas no motor C++ `COUNT`**!
"""

from __future__ import annotations

import heapq
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from count_memory.table import CountTable, build_identity_map  # noqa: E402

CACHE = ROOT / ".cache/tokenizer_v2"
TRAIN_DIR = CACHE / "train"
EVAL_DIR = CACHE / "eval"
TOK_OUT = CACHE / "tokenizers"
V1_TOK_PATH = ROOT / "outputs/tokenizers/gigaverbo_00/tokenizer.json"

VOCAB_SIZE = 32_768

V2_SPECIAL_TOKENS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|think|>",
    "<|/think|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]

# Regex moderna (Qwen3/4 + DeepSeek + higiene JSON/Python):
# - contrações EN;
# - palavras com diacríticos Unicode completos (`[\p{L}\p{M}]+`) + espaço opcional à esquerda
#   (sem grudar aspas/chaves JSON na palavra!);
# - dígitos (`\p{N}` para d1 ou `\p{N}{1,3}` para d3);
# - indentação Python (` {2,8}` ou `\t+`);
# - quebras de linha `\s*[\r\n]+`;
# - operadores/pontuação agrupados;
# - demais espaços.
REGEX_D1 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"|\s*[\r\n]+"
    r"| {2,8}|\t+"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s+(?!\S)|\s+"
)

REGEX_D3 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[\p{L}\p{M}]+"
    r"|\p{N}{1,3}"
    r"|\s*[\r\n]+"
    r"| {2,8}|\t+"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s+(?!\S)|\s+"
)

# SuperBPE Fase 2: libera espaços simples entre palavras consecutivas, mas MANTÉM
# paredes rígidas em dígitos, quebras de linha, indentação Python e pontuação/JSON!
SUPER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[\p{L}\p{M}]+(?: [\p{L}\p{M}]+)*"
    r"|\p{N}"
    r"|\s*[\r\n]+"
    r"| {2,8}|\t+"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s+(?!\S)|\s+"
)

TRAIN_FILES = [
    "pt_gigaverbo.jsonl",
    "pt_scielo.jsonl",
    "pt_wiki.jsonl",
    "python_codeparrot.jsonl",
    "en_fineweb_edu.jsonl",
]

EVAL_SPLITS = [
    "pt_general",
    "pt_scielo",
    "python_mbpp",
    "python_projects",
    "json_numbers",
    "en_tech",
]


def iter_train_texts():
    for fname in TRAIN_FILES:
        path = TRAIN_DIR / fname
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)["text"]


def load_eval_texts(split: str) -> list[str]:
    path = EVAL_DIR / f"{split}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def _make_pretokenizer(pattern: str):
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def train_regex_bpe(name: str, pattern: str, vocab_size: int) -> tuple[Tokenizer, float]:
    out_path = TOK_OUT / f"{name}.json"
    if out_path.exists():
        print(f"  [cache] {name} ({out_path.name})", flush=True)
        return Tokenizer.from_file(str(out_path)), 0.0

    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = _make_pretokenizer(pattern)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=V2_SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(iter_train_texts(), trainer=trainer)
    elapsed = time.perf_counter() - t0
    TOK_OUT.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(f"  [train] {name}: vocab={tok.get_vocab_size()} em {elapsed:.1f}s", flush=True)
    return tok, elapsed


def train_superbpe(name: str, transition_vocab: int, target_vocab: int) -> tuple[Tokenizer, float]:
    """SuperBPE 2 fases: Fase 1 (`0->transition`) Regex-BPE + Fase 2 supermerges entre palavras."""
    out_path = TOK_OUT / f"{name}.json"
    if out_path.exists():
        print(f"  [cache] {name} ({out_path.name})", flush=True)
        return Tokenizer.from_file(str(out_path)), 0.0

    t0 = time.perf_counter()
    p1_name = f"phase1_d1_{transition_vocab}"
    p1_tok, _ = train_regex_bpe(p1_name, REGEX_D1, transition_vocab)

    # Extrai vocabulário e merges da Fase 1 em formato JSON nativo do `tokenizers`
    p1_data = json.loads(p1_tok.to_str())
    vocab: dict[str, int] = dict(p1_data["model"]["vocab"])
    merges: list[tuple[str, str]] = [
        tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in p1_data["model"]["merges"]
    ]
    id_to_tok: list[str] = [""] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[v] = k

    # Fase 2: segmenta o corpus com SUPER_REGEX (apenas trechos multi-palavra!),
    # codifica cada trecho com p1_tok e conta frequências de sequências de IDs.
    # Usamos apenas os pedaços que contêm espaço entre palavras (onde supermerges podem ocorrer).
    print(f"  [superbpe] {name}: contando sequências multi-palavra da Fase 2...", flush=True)
    multi_word_re = re.compile(r" ?[^\W\d_]+(?: [^\W\d_]+)+", re.UNICODE)
    seq_counts: Counter[tuple[int, ...]] = Counter()
    batch_chunks: list[str] = []

    def _flush(chunks: list[str], counter: Counter[tuple[int, ...]]) -> None:
        if not chunks:
            return
        encs = p1_tok.encode_batch(chunks)
        for enc in encs:
            ids = enc.ids
            if len(ids) >= 2:
                counter[tuple(ids)] += 1

    for txt in iter_train_texts():
        for m in multi_word_re.finditer(txt):
            # Cap em 12 palavras por trecho para evitar sequências gigantes raras
            span = m.group(0)
            if len(span) <= 120:
                batch_chunks.append(span)
                if len(batch_chunks) >= 8192:
                    _flush(batch_chunks, seq_counts)
                    batch_chunks.clear()
    _flush(batch_chunks, seq_counts)
    batch_chunks.clear()

    # Filtra sequências com freq >= 3 (elimina cauda única sem alterar top merges)
    seqs: list[list[int]] = []
    freqs: list[int] = []
    for seq, freq in seq_counts.items():
        if freq >= 3:
            seqs.append(list(seq))
            freqs.append(freq)
    seq_counts.clear()

    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_to_seqs: dict[tuple[int, int], set[int]] = defaultdict(set)
    for sid, seq in enumerate(seqs):
        fr = freqs[sid]
        for j in range(len(seq) - 1):
            pair = (seq[j], seq[j + 1])
            pair_counts[pair] += fr
            pair_to_seqs[pair].add(sid)

    heap: list[tuple[int, tuple[int, int]]] = [(-c, p) for p, c in pair_counts.items() if c >= 3]
    heapq.heapify(heap)

    n_need = target_vocab - len(vocab)
    added = 0
    print(
        f"  [superbpe] {name}: executando {n_need} supermerges sobre {len(seqs):,} sequências...",
        flush=True,
    )

    while added < n_need and heap:
        neg_c, pair = heapq.heappop(heap)
        cur_c = pair_counts.get(pair, 0)
        if -neg_c != cur_c:
            continue
        if cur_c < 3:
            break

        a, b = pair
        new_str = id_to_tok[a] + id_to_tok[b]
        if new_str in vocab:
            pair_counts[pair] = 0
            continue

        new_id = len(id_to_tok)
        vocab[new_str] = new_id
        id_to_tok.append(new_str)
        merges.append((id_to_tok[a], id_to_tok[b]))
        added += 1

        affected = list(pair_to_seqs.pop(pair, ()))
        pair_counts[pair] = 0
        touched_pairs: set[tuple[int, int]] = set()

        for sid in affected:
            seq = seqs[sid]
            fr = freqs[sid]
            if len(seq) < 2:
                continue
            # Substitui todas as ocorrências não-sobrepostas de (a, b) por new_id
            new_seq: list[int] = []
            idx = 0
            changed = False
            n_s = len(seq)
            while idx < n_s:
                if idx + 1 < n_s and seq[idx] == a and seq[idx + 1] == b:
                    new_seq.append(new_id)
                    idx += 2
                    changed = True
                else:
                    new_seq.append(seq[idx])
                    idx += 1
            if not changed:
                continue

            # Atualiza contagens diferenciais dos pares da sequência antiga vs. nova
            for j in range(n_s - 1):
                op = (seq[j], seq[j + 1])
                if op != pair:
                    pair_counts[op] -= fr
                    touched_pairs.add(op)
            seqs[sid] = new_seq
            for j in range(len(new_seq) - 1):
                npair = (new_seq[j], new_seq[j + 1])
                pair_counts[npair] += fr
                pair_to_seqs[npair].add(sid)
                touched_pairs.add(npair)

        for tp in touched_pairs:
            c_tp = pair_counts.get(tp, 0)
            if c_tp >= 3:
                heapq.heappush(heap, (-c_tp, tp))

    # Monta tokenizador 100% nativo em Rust (`tokenizers`) com SUPER_REGEX + merges F1+F2
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
    tok.add_special_tokens(V2_SPECIAL_TOKENS)
    tok.pre_tokenizer = _make_pretokenizer(SUPER_REGEX)
    tok.decoder = decoders.ByteLevel()

    elapsed = time.perf_counter() - t0
    TOK_OUT.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(
        f"  [train] {name}: vocab={tok.get_vocab_size()} (+{added} supermerges) em {elapsed:.1f}s",
        flush=True,
    )
    return tok, elapsed


def _renyi_efficiency(counts: Counter[int], vocab_size: int, alpha: float = 2.5) -> float:
    """Eficiência de Rényi (Zouhar et al., ACL 2023): 1.0 = distribuição perfeitamente uniforme."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.fromiter(counts.values(), dtype=np.float64) / float(total)
    h_alpha = (1.0 / (1.0 - alpha)) * math.log(float(np.sum(probs**alpha)))
    return h_alpha / math.log(float(vocab_size))


def _audit_count_coverage(tok: Tokenizer, train_texts: list[str], eval_texts: list[str]) -> dict:
    """Constrói uma mini-tabela `COUNT` (ordens 1..4) e mede taxa de hit em held-out."""
    eos_id = tok.token_to_id("<|end_of_text|>")
    if eos_id is None:
        eos_id = 1
    tr_ids: list[np.ndarray] = []
    for enc in tok.encode_batch(train_texts):
        tr_ids.append(np.asarray(enc.ids, dtype=np.uint16))
        tr_ids.append(np.asarray([eos_id], dtype=np.uint16))
    corpus = np.concatenate(tr_ids)

    table = CountTable.build(
        corpus,
        raw_to_canon=build_identity_map(tok.get_vocab_size()),
        max_order=4,
        top_m=16,
        min_count=3,
        max_keys=400_000,
        cms_log2=22,
        num_shards=4,
    )

    ev_ids = [enc.ids for enc in tok.encode_batch(eval_texts) if len(enc.ids) >= 64]
    seq_len = 256
    windows = []
    for ids in ev_ids:
        for st in range(0, len(ids) - seq_len, seq_len):
            windows.append(ids[st : st + seq_len + 1])
            if len(windows) >= 256:
                break
        if len(windows) >= 256:
            break
    arr = np.asarray(windows, dtype=np.uint16)
    xs, ys = arr[:, :-1], arr[:, 1:]
    c_ids, c_w, _, c_ord = table.lookup_batch(xs, top_j=2, backoff_alpha=0.4)
    max_ord = c_ord[..., 0]
    target_hit = ((c_ids == ys[..., None, None]) & (c_w > 0)).any(axis=(2, 3))
    hist = np.bincount(max_ord.flatten(), minlength=5)
    tot = float(max_ord.size)
    return {
        "num_keys": int(table.num_keys),
        "hit_any_pct": round(100.0 * float((max_ord > 0).mean()), 2),
        "hit_ord34_pct": round(100.0 * float((max_ord >= 3).mean()), 2),
        "target_in_top16_pct": round(100.0 * float(target_hit.mean()), 2),
        "order_dist_pct": [round(100.0 * float(h) / tot, 2) for h in hist],
    }


def audit_tokenizer(
    name: str, tok: Tokenizer, count_ref_pt: list[str], count_ref_py: list[str]
) -> dict:
    vsize = tok.get_vocab_size()
    split_metrics: dict[str, dict] = {}
    all_counts: Counter[int] = Counter()
    rt_ok = 0
    rt_total = 0

    for split in EVAL_SPLITS:
        texts = load_eval_texts(split)
        encs = tok.encode_batch(texts)
        n_bytes = 0
        n_tokens = 0
        n_words = 0
        n_lines = 0
        for txt, enc in zip(texts, encs, strict=True):
            n_bytes += len(txt.encode("utf-8"))
            n_tokens += len(enc.ids)
            n_words += len(txt.split())
            n_lines += txt.count("\n") + 1
            all_counts.update(enc.ids)
            # Round-trip exato (testa em amostra representativa de até 200 docs por split)
            if rt_total < 1200:
                rt_total += 1
                if tok.decode(enc.ids, skip_special_tokens=False) == txt:
                    rt_ok += 1

        split_metrics[split] = {
            "docs": len(texts),
            "bytes": n_bytes,
            "tokens": n_tokens,
            "bytes_per_token": round(n_bytes / max(1, n_tokens), 4),
            "tokens_per_word": round(n_tokens / max(1, n_words), 4),
            "tokens_per_line": round(n_tokens / max(1, n_lines), 4),
        }

    # Probes estruturais cirúrgicos (indentação Python, dígitos isolados, chaves JSON)
    indent4_len = len(tok.encode("    ").ids)
    indent8_len = len(tok.encode("        ").ids)
    num_2026_toks = tok.encode("2026").tokens
    num_1500_toks = tok.encode("1500").tokens
    json_probe = tok.encode('{"projeto": "Khaos", "ano": 2026, "valor": 120.50}').tokens
    py_probe = tok.encode("    def soma(a: int, b: int) -> int:\n        return a + b\n").tokens
    pt_probe = tok.encode("A inteligência artificial no Brasil cresce a cada ano.").tokens

    # Cobertura real no motor C++ COUNT (PT-BR e Python)
    count_pt = _audit_count_coverage(tok, count_ref_pt, load_eval_texts("pt_scielo"))
    count_py = _audit_count_coverage(tok, count_ref_py, load_eval_texts("python_projects"))

    # Quantos tokens do vocabulário contêm espaço interno (superwords reais)
    vocab = tok.get_vocab()
    n_superwords = sum(1 for t in vocab if "Ġ" in t[1:])

    return {
        "name": name,
        "vocab_size": vsize,
        "n_superword_tokens": n_superwords,
        "round_trip_pct": round(100.0 * rt_ok / max(1, rt_total), 4),
        "vocab_used_eval_pct": round(100.0 * len(all_counts) / max(1, vsize), 2),
        "renyi_efficiency_a25": round(_renyi_efficiency(all_counts, vsize, alpha=2.5), 4),
        "splits": split_metrics,
        "probes": {
            "indent4_tokens": indent4_len,
            "indent8_tokens": indent8_len,
            "digits_2026_count": len(num_2026_toks),
            "digits_1500_count": len(num_1500_toks),
            "json_probe_len": len(json_probe),
            "json_probe_tokens": json_probe[:16],
            "py_probe_len": len(py_probe),
            "py_probe_tokens": py_probe[:16],
            "pt_probe_len": len(pt_probe),
            "pt_probe_tokens": pt_probe,
        },
        "count_interaction": {
            "pt_scielo": count_pt,
            "python_projects": count_py,
        },
    }


def main() -> None:
    t_all = time.perf_counter()
    print(
        "=== Experimento Tokenizador v2 (Regex-BPE 32k vs SuperBPE 32k vs v1 16k) ===", flush=True
    )

    candidates: list[tuple[str, Tokenizer]] = []
    candidates.append(("v1_16k", Tokenizer.from_file(str(V1_TOK_PATH))))

    tok_d1, _ = train_regex_bpe("regex_bpe_32k_d1", REGEX_D1, VOCAB_SIZE)
    candidates.append(("regex_bpe_32k_d1", tok_d1))

    tok_d3, _ = train_regex_bpe("regex_bpe_32k_d3", REGEX_D3, VOCAB_SIZE)
    candidates.append(("regex_bpe_32k_d3", tok_d3))

    tok_s28, _ = train_superbpe("superbpe_32k_t28k", 28_000, VOCAB_SIZE)
    candidates.append(("superbpe_32k_t28k", tok_s28))

    tok_s26, _ = train_superbpe("superbpe_32k_t26k", 26_000, VOCAB_SIZE)
    candidates.append(("superbpe_32k_t26k", tok_s26))

    # Amostras fixas de treino para o teste de cobertura COUNT (rápido e 100% justo)
    def _head_jsonl(fname: str, limit: int) -> list[str]:
        out = []
        with (TRAIN_DIR / fname).open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                out.append(json.loads(line)["text"])
        return out

    count_ref_pt = _head_jsonl("pt_scielo.jsonl", 1500)
    count_ref_py = _head_jsonl("python_codeparrot.jsonl", 2500)

    results = {}
    for name, tok in candidates:
        print(f"-> Auditando {name}...", flush=True)
        results[name] = audit_tokenizer(name, tok, count_ref_pt, count_ref_py)

    out_path = Path(__file__).with_name("results.json")
    payload = {
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "vocab_size_target": VOCAB_SIZE,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== TABELA COMPARATIVA (bytes/token ↑ | COUNT hit% ↑) ===", flush=True)
    header = (
        f"{'Tokenizador':20s} | {'PT_gen':>6s} | {'SciELO':>6s} | {'MBPP':>6s} | "
        f"{'PyProj':>6s} | {'JSON':>6s} | {'EN':>6s} | {'Ind4':>4s} | {'2026':>4s} | "
        f"{'Rényi':>6s} | {'CNT_PT':>6s} | {'CNT_PY':>6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, r in results.items():
        sp = r["splits"]
        pr = r["probes"]
        ci = r["count_interaction"]
        print(
            f"{name:20s} | {sp['pt_general']['bytes_per_token']:6.3f} | "
            f"{sp['pt_scielo']['bytes_per_token']:6.3f} | "
            f"{sp['python_mbpp']['bytes_per_token']:6.3f} | "
            f"{sp['python_projects']['bytes_per_token']:6.3f} | "
            f"{sp['json_numbers']['bytes_per_token']:6.3f} | "
            f"{sp['en_tech']['bytes_per_token']:6.3f} | "
            f"{pr['indent4_tokens']:4d} | {pr['digits_2026_count']:4d} | "
            f"{r['renyi_efficiency_a25']:6.4f} | "
            f"{ci['pt_scielo']['target_in_top16_pct']:5.1f}% | "
            f"{ci['python_projects']['target_in_top16_pct']:5.1f}%",
            flush=True,
        )
    print(f"\nSalvo em: {out_path} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
