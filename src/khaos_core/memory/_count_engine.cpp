// Motor C++17 (OpenMP) para construção exata (2 passadas CMS + sharding) e lookup O(1)
// de tabelas hash multi-n COUNT (Magnusson et al., 2026) + Tokenizer Compression (Engram, 2026).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Chave determinística de 64 bits com a ordem `order` (1..8) codificada para nunca colidir entre ordens.
inline uint64_t hash_ngram(const uint16_t* canon_seq, int64_t pos, int order) {
    if (order == 1) {
        return (1ULL << 60) | static_cast<uint64_t>(canon_seq[pos]);
    }
    uint64_t h = splitmix64(static_cast<uint64_t>(order) * 0x517cc1b727220a95ULL);
    for (int k = order - 1; k >= 0; --k) {
        uint64_t tok = static_cast<uint64_t>(canon_seq[pos - k]);
        h ^= splitmix64(tok + 0x9e3779b97f4a7c15ULL + (static_cast<uint64_t>(k) << 32));
        h = (h << 13) | (h >> 51);
        h = h * 5ULL + 0xe6546b64ULL;
    }
    uint64_t mixed = splitmix64(h);
    // Evita 0 (sentinela de slot vazio na hash table)
    return mixed == 0 ? 1ULL : mixed;
}

inline uint64_t hash_ngram_from_raw(
    const uint16_t* raw_seq, const uint16_t* raw_to_canon, int64_t pos, int order
) {
    if (order == 1) {
        return (1ULL << 60) | static_cast<uint64_t>(raw_to_canon[raw_seq[pos]]);
    }
    uint64_t h = splitmix64(static_cast<uint64_t>(order) * 0x517cc1b727220a95ULL);
    for (int k = order - 1; k >= 0; --k) {
        uint64_t tok = static_cast<uint64_t>(raw_to_canon[raw_seq[pos - k]]);
        h ^= splitmix64(tok + 0x9e3779b97f4a7c15ULL + (static_cast<uint64_t>(k) << 32));
        h = (h << 13) | (h >> 51);
        h = h * 5ULL + 0xe6546b64ULL;
    }
    uint64_t mixed = splitmix64(h);
    return mixed == 0 ? 1ULL : mixed;
}

inline void cms_inc_capped(uint8_t* cell, uint8_t cap) {
    uint8_t cur = __atomic_load_n(cell, __ATOMIC_RELAXED);
    while (cur < cap) {
        if (__atomic_compare_exchange_n(
                cell,
                &cur,
                static_cast<uint8_t>(cur + 1),
                true,
                __ATOMIC_RELAXED,
                __ATOMIC_RELAXED
            )) {
            break;
        }
    }
}

struct Pair {
    uint64_t key;
    uint16_t next_tok;
};

struct Entry {
    uint64_t key;
    uint32_t total_count;
    std::vector<uint16_t> tok_ids;
    std::vector<uint8_t> probs;
};

struct CountTableHandle {
    int64_t num_keys;
    int top_m;
    uint64_t mask;
    std::vector<uint64_t> keys;
    std::vector<uint32_t> counts;
    std::vector<uint16_t> tok_ids;  // [num_keys * top_m]
    std::vector<uint8_t> probs;     // [num_keys * top_m]
    std::vector<uint64_t> ht_keys;  // open addressing: 0 = vazio
    std::vector<int32_t> ht_idx;    // índice em [0, num_keys)

    inline int32_t find(uint64_t key) const {
        uint64_t slot = key & mask;
        while (true) {
            uint64_t k = ht_keys[slot];
            if (k == key) return ht_idx[slot];
            if (k == 0) return -1;
            slot = (slot + 1) & mask;
        }
    }
};

}  // namespace

extern "C" {

// Constrói uma tabela COUNT multi-n (1..max_order) em 2 passadas (CMS filtro + extração exata).
// Retorna um `CountTableHandle*` pronto para lookup ou exportação para buffers NumPy.
void* count_build_table(
    const uint16_t* raw_tokens,
    int64_t n_tokens,
    const uint16_t* raw_to_canon,
    int64_t excl_start,
    int64_t excl_end,
    int max_order,
    int top_m,
    uint32_t min_count,
    int64_t max_keys,
    int cms_log2,
    int num_shards
) {
    // 0) Detecta se `raw_to_canon` é o mapa identidade para evitar alocar `2 * n_tokens` bytes (~6,4 GiB em 3,2B tok!)
    uint16_t max_raw_u16 = 0;
#pragma omp parallel for schedule(static) reduction(max : max_raw_u16)
    for (int64_t i = 0; i < n_tokens; ++i) {
        if (raw_tokens[i] > max_raw_u16) max_raw_u16 = raw_tokens[i];
    }
    bool is_identity = true;
    for (uint32_t v = 0; v <= static_cast<uint32_t>(max_raw_u16); ++v) {
        if (raw_to_canon[v] != static_cast<uint16_t>(v)) {
            is_identity = false;
            break;
        }
    }

    std::vector<uint16_t> canon_buf;
    const uint16_t* canon_ptr = raw_tokens;
    if (!is_identity) {
        canon_buf.resize(static_cast<size_t>(n_tokens));
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n_tokens; ++i) {
            canon_buf[static_cast<size_t>(i)] = raw_to_canon[raw_tokens[i]];
        }
        canon_ptr = canon_buf.data();
    }

    const uint64_t cms_size = 1ULL << cms_log2;
    const uint64_t cms_mask = cms_size - 1ULL;
    const uint8_t min_c_u8 = static_cast<uint8_t>(std::min<uint32_t>(min_count, 255U));
    const int n_shards = std::max(1, num_shards);
#ifdef _OPENMP
    const int num_threads = std::max(1, omp_get_max_threads());
#else
    const int num_threads = 1;
#endif

    std::vector<Entry> all_entries;
    all_entries.reserve(256 * 1024);

    // Processa cada ordem separadamente para manter o pico de RAM controlado
    for (int order = 1; order <= max_order; ++order) {
        if (order == 1) {
            // Caminho O(N) exato e paralelo para unigrama (order=1) com vocabulário dinâmico
            uint16_t max_c = 0;
            if (is_identity) {
                max_c = max_raw_u16;
            } else {
                for (uint32_t v = 0; v <= static_cast<uint32_t>(max_raw_u16); ++v) {
                    if (raw_to_canon[v] > max_c) max_c = raw_to_canon[v];
                }
            }
            const size_t n_c = static_cast<size_t>(max_c) + 1;
            const size_t n_v = static_cast<size_t>(max_raw_u16) + 1;

            std::vector<std::vector<uint32_t>> local_totals(
                static_cast<size_t>(num_threads), std::vector<uint32_t>(n_c, 0)
            );
#pragma omp parallel
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& lt = local_totals[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n_tokens - 1; ++i) {
                    if (excl_end > excl_start && i + 1 >= excl_start && i < excl_end) continue;
                    ++lt[canon_ptr[i]];
                }
            }
            std::vector<uint32_t> totals(n_c, 0);
            for (int t = 0; t < num_threads; ++t) {
                const auto& lt = local_totals[static_cast<size_t>(t)];
                for (size_t c = 0; c < n_c; ++c) totals[c] += lt[c];
            }
            local_totals.clear();
            local_totals.shrink_to_fit();

            // Agrupa pares por baldes paralelos (16 faixas de chave canônica) para contar exato!
            const int n_buckets = 16;
            std::vector<std::vector<Entry>> bucket_entries(static_cast<size_t>(n_buckets));
#pragma omp parallel for schedule(dynamic, 1)
            for (int b = 0; b < n_buckets; ++b) {
                const size_t c_lo = (n_c * static_cast<size_t>(b)) / static_cast<size_t>(n_buckets);
                const size_t c_hi =
                    (n_c * static_cast<size_t>(b + 1)) / static_cast<size_t>(n_buckets);
                const size_t span = c_hi - c_lo;
                if (span == 0) continue;
                std::vector<std::vector<uint32_t>> rows(span);
                for (size_t r = 0; r < span; ++r) {
                    if (totals[c_lo + r] >= min_count) rows[r].assign(n_v, 0);
                }
                for (int64_t i = 0; i < n_tokens - 1; ++i) {
                    if (excl_end > excl_start && i + 1 >= excl_start && i < excl_end) continue;
                    size_t c = static_cast<size_t>(canon_ptr[i]);
                    if (c >= c_lo && c < c_hi && !rows[c - c_lo].empty()) {
                        ++rows[c - c_lo][raw_tokens[i + 1]];
                    }
                }
                std::vector<std::pair<uint32_t, uint16_t>> cand;
                cand.reserve(256);
                for (size_t r = 0; r < span; ++r) {
                    if (rows[r].empty()) continue;
                    cand.clear();
                    const auto& row = rows[r];
                    for (size_t v = 0; v < n_v; ++v) {
                        if (row[v] > 0) cand.emplace_back(row[v], static_cast<uint16_t>(v));
                    }
                    const size_t keep = std::min<size_t>(static_cast<size_t>(top_m), cand.size());
                    std::partial_sort(
                        cand.begin(),
                        cand.begin() + static_cast<std::ptrdiff_t>(keep),
                        cand.end(),
                        [](const auto& a, const auto& b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        }
                    );
                    Entry e;
                    e.key = (1ULL << 60) | static_cast<uint64_t>(c_lo + r);
                    e.total_count = totals[c_lo + r];
                    e.tok_ids.assign(static_cast<size_t>(top_m), 0);
                    e.probs.assign(static_cast<size_t>(top_m), 0);
                    for (size_t k = 0; k < keep; ++k) {
                        e.tok_ids[k] = cand[k].second;
                        double prob =
                            static_cast<double>(cand[k].first) / static_cast<double>(e.total_count);
                        int qprob = static_cast<int>(std::lround(prob * 255.0));
                        e.probs[k] = static_cast<uint8_t>(std::clamp(qprob, 1, 255));
                    }
                    bucket_entries[static_cast<size_t>(b)].push_back(std::move(e));
                }
            }
            for (auto& ve : bucket_entries) {
                for (auto& e : ve) all_entries.push_back(std::move(e));
            }
            continue;
        }

        // 1) Passada 1: Count-Min Sketch paralelo (atômico saturante em `min_c_u8`, 0 falsos negativos)
        std::vector<uint8_t> cms1;
        std::vector<uint8_t> cms2;
        const bool use_cms = (min_count > 1);
        if (use_cms) {
            cms1.assign(static_cast<size_t>(cms_size), 0);
            cms2.assign(static_cast<size_t>(cms_size), 0);
            uint8_t* p1 = cms1.data();
            uint8_t* p2 = cms2.data();
#pragma omp parallel for schedule(static)
            for (int64_t i = order - 1; i < n_tokens - 1; ++i) {
                if (excl_end > excl_start && i + 1 >= excl_start && (i - order + 1) < excl_end) {
                    continue;
                }
                uint64_t k = hash_ngram(canon_ptr, i, order);
                uint64_t h1 = k & cms_mask;
                uint64_t h2 = splitmix64(k ^ 0x2545f4914f6cdd1dULL) & cms_mask;
                cms_inc_capped(p1 + h1, min_c_u8);
                cms_inc_capped(p2 + h2, min_c_u8);
            }
        }

        // 2) Passada 2: Extração e ordenação 100% paralelas em blocos de até 8 shards
        const int eff_shards = n_shards;
        const int shard_batch = std::min(eff_shards, 8);
        const uint8_t* p1 = cms1.data();
        const uint8_t* p2 = cms2.data();
        for (int sb = 0; sb < eff_shards; sb += shard_batch) {
            const int s_end = std::min(eff_shards, sb + shard_batch);
            const int local_n = s_end - sb;

            // Buffers thread-locais: varredura paralela com ZERO locks e ZERO contenção
            std::vector<std::vector<std::vector<Pair>>> thread_pairs(
                static_cast<size_t>(num_threads),
                std::vector<std::vector<Pair>>(static_cast<size_t>(local_n))
            );
#pragma omp parallel
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& my_shards = thread_pairs[static_cast<size_t>(tid)];
#pragma omp for schedule(static)
                for (int64_t i = order - 1; i < n_tokens - 1; ++i) {
                    if (excl_end > excl_start && i + 1 >= excl_start &&
                        (i - order + 1) < excl_end) {
                        continue;
                    }
                    uint64_t k = hash_ngram(canon_ptr, i, order);
                    int s = static_cast<int>(k % static_cast<uint64_t>(eff_shards));
                    if (s < sb || s >= s_end) continue;
                    if (use_cms) {
                        uint64_t h1 = k & cms_mask;
                        uint64_t h2 = splitmix64(k ^ 0x2545f4914f6cdd1dULL) & cms_mask;
                        if (p1[h1] < min_c_u8 || p2[h2] < min_c_u8) continue;
                    }
                    my_shards[static_cast<size_t>(s - sb)].push_back(Pair{k, raw_tokens[i + 1]});
                }
            }

            std::vector<std::vector<Entry>> shard_entries(static_cast<size_t>(local_n));
#pragma omp parallel for schedule(dynamic, 1)
            for (int ls = 0; ls < local_n; ++ls) {
                size_t total_pairs = 0;
                for (int t = 0; t < num_threads; ++t) {
                    total_pairs += thread_pairs[static_cast<size_t>(t)][static_cast<size_t>(ls)].size();
                }
                if (total_pairs == 0) continue;

                std::vector<Pair> pairs;
                pairs.reserve(total_pairs);
                for (int t = 0; t < num_threads; ++t) {
                    auto& tp = thread_pairs[static_cast<size_t>(t)][static_cast<size_t>(ls)];
                    if (!tp.empty()) {
                        pairs.insert(pairs.end(), tp.begin(), tp.end());
                        tp.clear();
                        tp.shrink_to_fit();
                    }
                }

                std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
                    if (a.key != b.key) return a.key < b.key;
                    return a.next_tok < b.next_tok;
                });

                size_t idx = 0;
                const size_t n_pairs = pairs.size();
                std::vector<std::pair<uint32_t, uint16_t>> cand;
                cand.reserve(64);
                auto& out_vec = shard_entries[static_cast<size_t>(ls)];

                while (idx < n_pairs) {
                    uint64_t cur_key = pairs[idx].key;
                    size_t j = idx;
                    while (j < n_pairs && pairs[j].key == cur_key) ++j;
                    uint32_t total = static_cast<uint32_t>(j - idx);
                    if (total >= min_count) {
                        cand.clear();
                        size_t p = idx;
                        while (p < j) {
                            uint16_t tok = pairs[p].next_tok;
                            size_t q = p + 1;
                            while (q < j && pairs[q].next_tok == tok) ++q;
                            cand.emplace_back(static_cast<uint32_t>(q - p), tok);
                            p = q;
                        }
                        const size_t keep =
                            std::min<size_t>(static_cast<size_t>(top_m), cand.size());
                        std::partial_sort(
                            cand.begin(),
                            cand.begin() + static_cast<std::ptrdiff_t>(keep),
                            cand.end(),
                            [](const auto& a, const auto& b) {
                                if (a.first != b.first) return a.first > b.first;
                                return a.second < b.second;
                            }
                        );
                        Entry e;
                        e.key = cur_key;
                        e.total_count = total;
                        e.tok_ids.assign(static_cast<size_t>(top_m), 0);
                        e.probs.assign(static_cast<size_t>(top_m), 0);
                        for (size_t r = 0; r < keep; ++r) {
                            e.tok_ids[r] = cand[r].second;
                            double prob =
                                static_cast<double>(cand[r].first) / static_cast<double>(total);
                            int qprob = static_cast<int>(std::lround(prob * 255.0));
                            e.probs[r] = static_cast<uint8_t>(std::clamp(qprob, 1, 255));
                        }
                        out_vec.push_back(std::move(e));
                    }
                    idx = j;
                }
                pairs.clear();
                pairs.shrink_to_fit();
            }
            for (auto& ve : shard_entries) {
                for (auto& e : ve) all_entries.push_back(std::move(e));
            }
        }
        cms1.clear();
        cms1.shrink_to_fit();
        cms2.clear();
        cms2.shrink_to_fit();
    }

    // Limita a `max_keys` mantendo os n-gramas de maior contagem total (desempate determinístico por chave)
    if (max_keys > 0 && static_cast<int64_t>(all_entries.size()) > max_keys) {
        std::nth_element(
            all_entries.begin(),
            all_entries.begin() + static_cast<std::ptrdiff_t>(max_keys),
            all_entries.end(),
            [](const Entry& a, const Entry& b) {
                if (a.total_count != b.total_count) return a.total_count > b.total_count;
                return a.key < b.key;
            }
        );
        all_entries.resize(static_cast<size_t>(max_keys));
    }
    std::sort(all_entries.begin(), all_entries.end(), [](const Entry& a, const Entry& b) {
        return a.key < b.key;
    });

    auto* handle = new CountTableHandle();
    handle->num_keys = static_cast<int64_t>(all_entries.size());
    handle->top_m = top_m;
    handle->keys.resize(static_cast<size_t>(handle->num_keys));
    handle->counts.resize(static_cast<size_t>(handle->num_keys));
    handle->tok_ids.resize(static_cast<size_t>(handle->num_keys) * static_cast<size_t>(top_m));
    handle->probs.resize(static_cast<size_t>(handle->num_keys) * static_cast<size_t>(top_m));

    uint64_t cap = 16;
    while (cap < static_cast<uint64_t>(handle->num_keys) * 2ULL) cap <<= 1;
    handle->mask = cap - 1ULL;
    handle->ht_keys.assign(static_cast<size_t>(cap), 0ULL);
    handle->ht_idx.assign(static_cast<size_t>(cap), -1);

    for (int64_t i = 0; i < handle->num_keys; ++i) {
        const auto& e = all_entries[static_cast<size_t>(i)];
        handle->keys[static_cast<size_t>(i)] = e.key;
        handle->counts[static_cast<size_t>(i)] = e.total_count;
        std::memcpy(
            handle->tok_ids.data() + static_cast<size_t>(i) * static_cast<size_t>(top_m),
            e.tok_ids.data(),
            static_cast<size_t>(top_m) * sizeof(uint16_t)
        );
        std::memcpy(
            handle->probs.data() + static_cast<size_t>(i) * static_cast<size_t>(top_m),
            e.probs.data(),
            static_cast<size_t>(top_m) * sizeof(uint8_t)
        );
        uint64_t slot = e.key & handle->mask;
        while (handle->ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & handle->mask;
        handle->ht_keys[slot] = e.key;
        handle->ht_idx[slot] = static_cast<int32_t>(i);
    }

    return handle;
}

// Cria handle a partir de vetores já carregados (ex.: do disco).
void* count_load_table(
    const uint64_t* keys,
    const uint32_t* counts,
    const uint16_t* tok_ids,
    const uint8_t* probs,
    int64_t num_keys,
    int top_m
) {
    auto* handle = new CountTableHandle();
    handle->num_keys = num_keys;
    handle->top_m = top_m;
    handle->keys.assign(keys, keys + num_keys);
    handle->counts.assign(counts, counts + num_keys);
    handle->tok_ids.assign(tok_ids, tok_ids + num_keys * top_m);
    handle->probs.assign(probs, probs + num_keys * top_m);

    uint64_t cap = 16;
    while (cap < static_cast<uint64_t>(num_keys) * 2ULL) cap <<= 1;
    handle->mask = cap - 1ULL;
    handle->ht_keys.assign(static_cast<size_t>(cap), 0ULL);
    handle->ht_idx.assign(static_cast<size_t>(cap), -1);

    for (int64_t i = 0; i < num_keys; ++i) {
        uint64_t k = keys[i];
        uint64_t slot = k & handle->mask;
        while (handle->ht_keys[slot] != 0ULL) slot = (slot + 1ULL) & handle->mask;
        handle->ht_keys[slot] = k;
        handle->ht_idx[slot] = static_cast<int32_t>(i);
    }
    return handle;
}

int64_t count_num_keys(const void* h_ptr) {
    return static_cast<const CountTableHandle*>(h_ptr)->num_keys;
}

void count_export_table(
    const void* h_ptr,
    uint64_t* out_keys,
    uint32_t* out_counts,
    uint16_t* out_tok_ids,
    uint8_t* out_probs
) {
    const auto* h = static_cast<const CountTableHandle*>(h_ptr);
    std::memcpy(out_keys, h->keys.data(), static_cast<size_t>(h->num_keys) * sizeof(uint64_t));
    std::memcpy(out_counts, h->counts.data(), static_cast<size_t>(h->num_keys) * sizeof(uint32_t));
    std::memcpy(
        out_tok_ids,
        h->tok_ids.data(),
        static_cast<size_t>(h->num_keys) * static_cast<size_t>(h->top_m) * sizeof(uint16_t)
    );
    std::memcpy(
        out_probs,
        h->probs.data(),
        static_cast<size_t>(h->num_keys) * static_cast<size_t>(h->top_m) * sizeof(uint8_t)
    );
}

void count_free_table(void* h_ptr) {
    delete static_cast<CountTableHandle*>(h_ptr);
}

// Lookup vetorizado O(1) em batch (B, T) pegando os `top_j` sufixos mais longos que deram hit.
// Saídas pré-alocadas:
//   out_tok_ids: [B * T * top_j * top_m] (uint16)
//   out_weights: [B * T * top_j * top_m] (float32, já com stupid-backoff entre os J sufixos)
//   out_log_cnt: [B * T * top_j]         (float32, log1p(total_count), 0 se miss)
//   out_orders:  [B * T * top_j]         (uint8, ordem 1..max_order ou 0 se miss)
void count_lookup_batch(
    const void* h_ptr,
    const uint16_t* raw_batch,
    int64_t bsz,
    int64_t seq_len,
    const uint16_t* raw_to_canon,
    int max_order,
    int top_j,
    float backoff_alpha,
    uint16_t* out_tok_ids,
    float* out_weights,
    float* out_log_cnt,
    uint8_t* out_orders
) {
    const auto* h = static_cast<const CountTableHandle*>(h_ptr);
    const int top_m = h->top_m;
    const size_t total_pos = static_cast<size_t>(bsz * seq_len);
    std::memset(out_tok_ids, 0, total_pos * static_cast<size_t>(top_j * top_m) * sizeof(uint16_t));
    std::memset(out_weights, 0, total_pos * static_cast<size_t>(top_j * top_m) * sizeof(float));
    std::memset(out_log_cnt, 0, total_pos * static_cast<size_t>(top_j) * sizeof(float));
    std::memset(out_orders, 0, total_pos * static_cast<size_t>(top_j) * sizeof(uint8_t));

#pragma omp parallel for schedule(static) if (total_pos >= 256)
    for (int64_t b = 0; b < bsz; ++b) {
        const uint16_t* seq = raw_batch + b * seq_len;
        for (int64_t t = 0; t < seq_len; ++t) {
            const int max_o = static_cast<int>(std::min<int64_t>(max_order, t + 1));
            int found = 0;
            int best_order = 0;
            const size_t base_pos = static_cast<size_t>(b * seq_len + t);

            // Primeiro coleta até `top_j` ordens mais longas que dão match
            int32_t hit_idx[8];
            int hit_ord[8];
            for (int o = max_o; o >= 1 && found < top_j; --o) {
                uint64_t key = hash_ngram_from_raw(seq, raw_to_canon, t, o);
                int32_t idx = h->find(key);
                if (idx >= 0) {
                    if (found == 0) best_order = o;
                    hit_idx[found] = idx;
                    hit_ord[found] = o;
                    ++found;
                }
            }
            if (found == 0) continue;

            // Normaliza pesos de Stupid Backoff entre os `found` sufixos encontrados
            float ord_w[8];
            float sum_ow = 0.0f;
            for (int j = 0; j < found; ++j) {
                float w = std::pow(backoff_alpha, static_cast<float>(best_order - hit_ord[j]));
                ord_w[j] = w;
                sum_ow += w;
            }
            const float inv_ow = (sum_ow > 0.0f) ? (1.0f / sum_ow) : 0.0f;

            for (int j = 0; j < found; ++j) {
                const int32_t idx = hit_idx[j];
                const float scale = ord_w[j] * inv_ow / 255.0f;
                const size_t slot_j = base_pos * static_cast<size_t>(top_j) + static_cast<size_t>(j);
                out_log_cnt[slot_j] = std::log1p(static_cast<float>(h->counts[idx]));
                out_orders[slot_j] = static_cast<uint8_t>(hit_ord[j]);

                const uint16_t* src_tok = h->tok_ids.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
                const uint8_t* src_prb = h->probs.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
                uint16_t* dst_tok = out_tok_ids + slot_j * static_cast<size_t>(top_m);
                float* dst_w = out_weights + slot_j * static_cast<size_t>(top_m);
                for (int m = 0; m < top_m; ++m) {
                    dst_tok[m] = src_tok[m];
                    dst_w[m] = static_cast<float>(src_prb[m]) * scale;
                }
            }
        }
    }
}

// Lookup ultrarrápido para 1 única posição (último token de `ctx`, sem OpenMP) para decode token-a-token.
void count_lookup_last(
    const void* h_ptr,
    const uint16_t* ctx,
    int64_t ctx_len,
    const uint16_t* raw_to_canon,
    int max_order,
    int top_j,
    float backoff_alpha,
    uint16_t* out_tok_ids,
    float* out_weights,
    float* out_log_cnt,
    uint8_t* out_orders
) {
    const auto* h = static_cast<const CountTableHandle*>(h_ptr);
    const int top_m = h->top_m;
    std::memset(out_tok_ids, 0, static_cast<size_t>(top_j * top_m) * sizeof(uint16_t));
    std::memset(out_weights, 0, static_cast<size_t>(top_j * top_m) * sizeof(float));
    std::memset(out_log_cnt, 0, static_cast<size_t>(top_j) * sizeof(float));
    std::memset(out_orders, 0, static_cast<size_t>(top_j) * sizeof(uint8_t));
    if (ctx_len <= 0) return;

    const int64_t t = ctx_len - 1;
    const int max_o = static_cast<int>(std::min<int64_t>(max_order, ctx_len));
    int found = 0;
    int best_order = 0;
    int32_t hit_idx[8];
    int hit_ord[8];
    for (int o = max_o; o >= 1 && found < top_j; --o) {
        uint64_t key = hash_ngram_from_raw(ctx, raw_to_canon, t, o);
        int32_t idx = h->find(key);
        if (idx >= 0) {
            if (found == 0) best_order = o;
            hit_idx[found] = idx;
            hit_ord[found] = o;
            ++found;
        }
    }
    if (found == 0) return;

    float ord_w[8];
    float sum_ow = 0.0f;
    for (int j = 0; j < found; ++j) {
        float w = std::pow(backoff_alpha, static_cast<float>(best_order - hit_ord[j]));
        ord_w[j] = w;
        sum_ow += w;
    }
    const float inv_ow = (sum_ow > 0.0f) ? (1.0f / sum_ow) : 0.0f;
    for (int j = 0; j < found; ++j) {
        const int32_t idx = hit_idx[j];
        const float scale = ord_w[j] * inv_ow / 255.0f;
        out_log_cnt[j] = std::log1p(static_cast<float>(h->counts[idx]));
        out_orders[j] = static_cast<uint8_t>(hit_ord[j]);
        const uint16_t* src_tok =
            h->tok_ids.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
        const uint8_t* src_prb =
            h->probs.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
        uint16_t* dst_tok = out_tok_ids + static_cast<size_t>(j) * static_cast<size_t>(top_m);
        float* dst_w = out_weights + static_cast<size_t>(j) * static_cast<size_t>(top_m);
        for (int m = 0; m < top_m; ++m) {
            dst_tok[m] = src_tok[m];
            dst_w[m] = static_cast<float>(src_prb[m]) * scale;
        }
    }
}

// Diagnóstico offline por ordem individual: mede hits, hit@1, hit@m e prob média no alvo real `y`.
void count_diag_batch(
    const void* h_ptr,
    const uint16_t* raw_x,
    const uint16_t* raw_y,
    int64_t bsz,
    int64_t seq_len,
    const uint16_t* raw_to_canon,
    int max_order,
    int64_t* out_hits_by_order,        // [max_order]
    int64_t* out_hit1_by_order,        // [max_order]
    int64_t* out_hitm_by_order,        // [max_order]
    double* out_target_prob_by_order,  // [max_order]
    int64_t* out_longest_order_hist,   // [max_order + 1] (0 = miss)
    int64_t* out_longest_hit1,         // [1]
    int64_t* out_longest_hitm          // [1]
) {
    const auto* h = static_cast<const CountTableHandle*>(h_ptr);
    const int top_m = h->top_m;
    std::memset(out_hits_by_order, 0, static_cast<size_t>(max_order) * sizeof(int64_t));
    std::memset(out_hit1_by_order, 0, static_cast<size_t>(max_order) * sizeof(int64_t));
    std::memset(out_hitm_by_order, 0, static_cast<size_t>(max_order) * sizeof(int64_t));
    std::memset(out_target_prob_by_order, 0, static_cast<size_t>(max_order) * sizeof(double));
    std::memset(out_longest_order_hist, 0, static_cast<size_t>(max_order + 1) * sizeof(int64_t));
    out_longest_hit1[0] = 0;
    out_longest_hitm[0] = 0;

    for (int64_t b = 0; b < bsz; ++b) {
        const uint16_t* seq_x = raw_x + b * seq_len;
        const uint16_t* seq_y = raw_y + b * seq_len;
        for (int64_t t = 0; t < seq_len; ++t) {
            const uint16_t target = seq_y[t];
            const int max_o = static_cast<int>(std::min<int64_t>(max_order, t + 1));
            int best_o = 0;
            int32_t best_idx = -1;
            for (int o = 1; o <= max_o; ++o) {
                uint64_t key = hash_ngram_from_raw(seq_x, raw_to_canon, t, o);
                int32_t idx = h->find(key);
                if (idx >= 0) {
                    best_o = o;
                    best_idx = idx;
                    ++out_hits_by_order[o - 1];
                    const uint16_t* toks = h->tok_ids.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
                    const uint8_t* prbs = h->probs.data() + static_cast<size_t>(idx) * static_cast<size_t>(top_m);
                    if (toks[0] == target && prbs[0] > 0) ++out_hit1_by_order[o - 1];
                    for (int m = 0; m < top_m; ++m) {
                        if (prbs[m] == 0) break;
                        if (toks[m] == target) {
                            ++out_hitm_by_order[o - 1];
                            out_target_prob_by_order[o - 1] += static_cast<double>(prbs[m]) / 255.0;
                            break;
                        }
                    }
                }
            }
            ++out_longest_order_hist[best_o];
            if (best_idx >= 0) {
                const uint16_t* toks = h->tok_ids.data() + static_cast<size_t>(best_idx) * static_cast<size_t>(top_m);
                const uint8_t* prbs = h->probs.data() + static_cast<size_t>(best_idx) * static_cast<size_t>(top_m);
                if (toks[0] == target && prbs[0] > 0) ++out_longest_hit1[0];
                for (int m = 0; m < top_m; ++m) {
                    if (prbs[m] == 0) break;
                    if (toks[m] == target) {
                        ++out_longest_hitm[0];
                        break;
                    }
                }
            }
        }
    }
}

}  // extern "C"
