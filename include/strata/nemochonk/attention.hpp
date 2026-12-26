// include/strata/nemochonk/attention.hpp - reference dense causal MQA for n_kv <= indexer_top_k (2048).
// Upstream llama.cpp b13445 returns LLAMA_ROPE_TYPE_NONE for nemochonk and build_mqa applies no
// rotary or q/k normalization: this is plain scaled dot-product attention, 16 query heads over
// one KV head of width 256. The lightning indexer only activates above indexer_top_k.
#pragma once

#include "strata/nemochonk/ffn.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::nemochonk {

struct AttentionState {
    std::vector<float> k, v; // [capacity, head_dim]
    int64_t head_dim = 0, heads = 0, capacity = 0, len = 0;
    void init(int64_t H, int64_t D, int64_t cap) {
        heads = H; head_dim = D; capacity = cap; len = 0;
        k.assign((size_t)(cap * D), 0.0f);
        v.assign((size_t)(cap * D), 0.0f);
    }
};

struct AttentionViews {
    TensorView q, k, v, out;
};

inline void attention_step(const AttentionViews& w, AttentionState& st, const std::vector<float>& x,
                           std::vector<float>& y) {
    const int64_t H = st.heads, D = st.head_dim;
    if (st.len >= st.capacity) throw std::out_of_range("attention_step: cache full");
    std::vector<float> q((size_t)w.q.rows()), k((size_t)w.k.rows()), v((size_t)w.v.rows());
    bool batched = false;
    if (g_matvec_batch_accel) {
        const MatvecBatchJob jobs[3] = {
            {w.q.data, w.q.type, w.q.row_elements(), w.q.rows(), q.data()},
            {w.k.data, w.k.type, w.k.row_elements(), w.k.rows(), k.data()},
            {w.v.data, w.v.type, w.v.row_elements(), w.v.rows(), v.data()},
        };
        batched = g_matvec_batch_accel(jobs, 3, x.data());
    }
    if (!batched) { linear(w.q, x, q); linear(w.k, x, k); linear(w.v, x, v); }
    if ((int64_t)q.size() != H * D || (int64_t)k.size() != D || (int64_t)v.size() != D)
        throw std::invalid_argument("attention_step: projection shape mismatch");
    const int64_t n = st.len + 1;
    for (int64_t d = 0; d < D; ++d) {
        st.k[(size_t)(st.len * D + d)] = k[(size_t)d];
        st.v[(size_t)(st.len * D + d)] = v[(size_t)d];
    }
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> ctx((size_t)(H * D)), scores((size_t)n);
    for (int64_t h = 0; h < H; ++h) {
        float best = -INFINITY;
        for (int64_t t = 0; t < n; ++t) {
            float dot = 0.0f;
            for (int64_t d = 0; d < D; ++d)
                dot += q[(size_t)(h * D + d)] * st.k[(size_t)(t * D + d)];
            const float s = dot * scale;
            scores[(size_t)t] = s;
            best = std::max(best, s);
        }
        float denom = 0.0f;
        for (int64_t t = 0; t < n; ++t) { scores[(size_t)t] = std::exp(scores[(size_t)t] - best); denom += scores[(size_t)t]; }
        for (int64_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int64_t t = 0; t < n; ++t)
                acc += (scores[(size_t)t] / denom) * st.v[(size_t)(t * D + d)];
            ctx[(size_t)(h * D + d)] = acc;
        }
    }
    linear(w.out, ctx, y);
    ++st.len;
}

} // namespace strata::nemochonk
