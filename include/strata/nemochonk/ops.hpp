// include/strata/nemochonk/ops.hpp - scalar reference building blocks for the native
// NemoChonk forward pass. Slow by design (correctness oracle for later HIP kernels).
#pragma once

#include "strata/nemochonk/accel.hpp"
#include "strata/nemochonk/weights.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk {

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
// NemoChonk clamps ReLU at 16 before squaring (hparams.relu_clamp).
inline float relu_sqr(float x, float limit = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    if (x > limit) x = limit;
    return x * x;
}

// out = x / sqrt(mean(x^2) + eps) * weight
inline void rmsnorm(const float* x, const float* weight, int64_t n, float eps, float* out) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float scale = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

// y[o] = dot(W row o, x), W row o has `row_elements()` values. Works for every
// encoding supported by dequant_row. Reuses one row buffer across rows.
inline void matvec(const TensorView& W, const float* x, float* y, uint64_t out_rows, uint64_t first_row = 0) {
    if (first_row > W.rows() || out_rows > W.rows() - first_row)
        throw std::out_of_range("matvec: output rows outside tensor");
    const uint64_t n = W.row_elements();
    if (g_matvec_accel && g_matvec_accel(W.data, W.type, n, out_rows, first_row, x, y)) return;
    std::vector<float> row((size_t)n);
    for (uint64_t o = 0; o < out_rows; ++o) {
        dequant_row(W, first_row + o, row.data(), n);
        double sum = 0.0;
        for (uint64_t i = 0; i < n; ++i) sum += (double)row[i] * x[i];
        y[o] = (float)sum;
    }
}

// Read the `row`-th embedding vector (vocabulary row) as F32.
inline void embedding_row(const TensorView& emb, uint64_t row, float* out) {
    if (row >= emb.rows()) throw std::out_of_range("embedding token id out of range");
    dequant_row(emb, row, out, emb.row_elements());
}

// Hyper-connection read: cur[d] = rmsnorm(sum_s read[s] * streams[s][d], norm, eps).
inline void hc_read(const std::vector<std::vector<float>>& streams, const float* read,
                    const float* norm, float rms_eps, std::vector<float>& cur,
                    std::vector<float>& scratch) {
    if (streams.empty() || read == nullptr) throw std::invalid_argument("hc_read: empty streams");
    const size_t n = streams[0].size();
    scratch.assign(n, 0.0f);
    for (size_t s = 0; s < streams.size(); ++s) {
        if (streams[s].size() != n) throw std::invalid_argument("hc_read: stream width mismatch");
        for (size_t i = 0; i < n; ++i) scratch[i] += read[s] * streams[s][i];
    }
    cur.resize(n);
    rmsnorm(scratch.data(), norm, n, rms_eps, cur.data());
}

// Hyper-connection write: streams'[s][d] = sum_j mix[s][j] * streams[j][d] + write[s] * update[d].
inline void hc_write(std::vector<std::vector<float>>& streams, const float* mix, const float* write,
                     const std::vector<float>& update) {
    if (streams.empty() || mix == nullptr || write == nullptr) throw std::invalid_argument("hc_write: null input");
    const size_t ns = streams.size();
    if (ns != 3 || update.size() != streams[0].size()) throw std::invalid_argument("hc_write: expected 3 streams");
    std::vector<std::vector<float>> next(ns, std::vector<float>(update.size(), 0.0f));
    for (size_t s = 0; s < ns; ++s)
        for (size_t i = 0; i < update.size(); ++i) {
            float v = write[s] * update[i];
            for (size_t j = 0; j < ns; ++j) v += mix[s * ns + j] * streams[j][i];
            next[s][i] = v;
        }
    streams.swap(next);
}

} // namespace strata::nemochonk
