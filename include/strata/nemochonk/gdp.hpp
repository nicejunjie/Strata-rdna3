// include/strata/nemochonk/gdp.hpp - reference gated delta-net recurrence core used by the
// 32 recurrent NemoChonk layers. Projections/conv/L2-norm pack their outputs into the expanded
// step-major inputs consumed here:
//   q, k, v : [r][H][D]  (q is zero before the last step; v is zero-padded D-v per group)
//   g, beta : [r][H]     (g is log decay, only step 0 nonzero; beta is sigmoid gate)
// Output: [H][D] for the last step, before the per-head gate/RMSNorm/output projection.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk {

struct GdpState {
    int64_t D = 0, H = 0, R = 0;
    std::vector<float> s; // [H][D][D], stored transposed: row j holds S[i][j] over i
    void init(int64_t d, int64_t h, int64_t r) {
        D = d; H = h; R = r;
        s.assign((size_t)(h * d * d), 0.0f);
        if (d <= 0 || h <= 0 || r <= 0) throw std::invalid_argument("GdpState::init: bad geometry");
    }
};

// One token through the recurrence. Returns H*D values read at the last step.
inline void gdp_step(GdpState& st, const float* q, const float* k, const float* v,
                     const float* g, const float* beta, std::vector<float>& out) {
    const int64_t D = st.D, H = st.H, R = st.R;
    out.assign((size_t)(H * D), 0.0f);
    std::vector<float> delta((size_t)D);
    const float scale = 1.0f / std::sqrt((float)D);
    for (int64_t h = 0; h < H; ++h) {
        float* S = st.s.data() + (size_t)(h * D * D);
        for (int64_t step = 0; step < R; ++step) {
            const float* qs = q + ((size_t)(step * H + h) * D);
            const float* ks = k + ((size_t)(step * H + h) * D);
            const float* vs = v + ((size_t)(step * H + h) * D);
            const float gs = g[(size_t)(step * H + h)];
            const float bs = beta[(size_t)(step * H + h)];
            const float decay = std::exp(gs);
            for (int64_t j = 0; j < D; ++j) {
                float* row = S + (size_t)(j * D);
                for (int64_t i = 0; i < D; ++i) row[i] *= decay;
                float dot = 0.0f;
                for (int64_t i = 0; i < D; ++i) dot += row[i] * ks[i];
                delta[(size_t)j] = (vs[j] - dot) * bs;
            }
            for (int64_t j = 0; j < D; ++j) {
                float* row = S + (size_t)(j * D);
                const float dj = delta[(size_t)j];
                for (int64_t i = 0; i < D; ++i) row[i] += ks[i] * dj;
            }
            if (step == R - 1) {
                for (int64_t j = 0; j < D; ++j) {
                    const float* row = S + (size_t)(j * D);
                    float sum = 0.0f;
                    for (int64_t i = 0; i < D; ++i) sum += row[i] * qs[i];
                    out[(size_t)(h * D + j)] = sum * scale;
                }
            }
        }
    }
}

} // namespace strata::nemochonk
