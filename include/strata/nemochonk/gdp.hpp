// include/strata/nemochonk/gdp.hpp - reference gated delta-net recurrence core used by the
// 32 recurrent NemoChonk layers. Projections/conv/L2-norm pack their outputs into the expanded
// step-major inputs consumed here:
//   q, k, v : [r][H][D]  (q is zero before the last step; v is zero-padded D-v per group)
//   g, beta : [r][H]     (g is log decay, only step 0 nonzero; beta is sigmoid gate)
// Output: [H][D] for the last step, before the per-head gate/RMSNorm/output projection.
#pragma once

#include "strata/nemochonk/ffn.hpp"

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
    const float scale = 1.0f / std::sqrt((float)D);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t h = 0; h < H; ++h) {
        std::vector<float> delta((size_t)D);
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

struct GdpLayerViews {
    TensorView wq, wk, wv, wg, ssm_alpha, ssm_beta, ssm_a, ssm_dt_bias, ssm_conv1d, ssm_norm, wo;
};

struct GdpParams {
    int64_t H = 24, D = 128, R = 3, inner = 1536, conv = 4;
    float rms_eps = 1e-5f, l2_eps = 1e-6f;
};

struct GdpLayerState {
    GdpState delta;
    std::vector<float> conv_hist; // [channels][conv-1], oldest -> newest raw projection
    std::vector<float> conv_w;    // [channels][conv] F32 weight cache, loaded once
    int64_t channels = 0, conv = 0, V = 0;
    void init(const GdpParams& p) {
        delta.init(p.D, p.H, p.R);
        V = p.inner / p.H;
        channels = p.H * p.D + p.R * p.H * p.D + p.R * p.H * V;
        conv = p.conv;
        conv_hist.assign((size_t)(channels * (conv - 1)), 0.0f);
    }
};

inline void gdp_forward_layer(const GdpLayerViews& w, const GdpParams& p, GdpLayerState& st,
                              const std::vector<float>& x, std::vector<float>& out) {
    const int64_t H = p.H, D = p.D, R = p.R, V = st.V, C = st.channels, K = p.conv - 1;
    if (st.channels == 0) throw std::invalid_argument("gdp_forward_layer: state not initialized");
    std::vector<float> qraw((size_t)w.wq.rows()), kraw((size_t)w.wk.rows()), vraw((size_t)w.wv.rows());
    std::vector<float> gate_raw((size_t)w.wg.rows()), alpha_raw((size_t)w.ssm_alpha.rows()), beta_raw((size_t)w.ssm_beta.rows());
    bool batched = false;
    if (g_matvec_batch_accel) {
        const MatvecBatchJob jobs[6] = {
            {w.wq.data, w.wq.type, w.wq.row_elements(), w.wq.rows(), qraw.data()},
            {w.wk.data, w.wk.type, w.wk.row_elements(), w.wk.rows(), kraw.data()},
            {w.wv.data, w.wv.type, w.wv.row_elements(), w.wv.rows(), vraw.data()},
            {w.wg.data, w.wg.type, w.wg.row_elements(), w.wg.rows(), gate_raw.data()},
            {w.ssm_alpha.data, w.ssm_alpha.type, w.ssm_alpha.row_elements(), w.ssm_alpha.rows(), alpha_raw.data()},
            {w.ssm_beta.data, w.ssm_beta.type, w.ssm_beta.row_elements(), w.ssm_beta.rows(), beta_raw.data()},
        };
        batched = g_matvec_batch_accel(jobs, 6, x.data());
    }
    if (!batched) {
        linear(w.wq, x, qraw); linear(w.wk, x, kraw); linear(w.wv, x, vraw); linear(w.wg, x, gate_raw);
        linear(w.ssm_alpha, x, alpha_raw); linear(w.ssm_beta, x, beta_raw);
    }
    if ((int64_t)qraw.size() != H * D || (int64_t)kraw.size() != R * H * D ||
        (int64_t)vraw.size() != R * H * V || (int64_t)gate_raw.size() != H * V ||
        (int64_t)alpha_raw.size() != H || (int64_t)beta_raw.size() != R * H)
        throw std::invalid_argument("gdp_forward_layer: projection shape mismatch");

    std::vector<float> a((size_t)H), dt((size_t)H), norm((size_t)(H * V));
    dequant_row(w.ssm_a, 0, a.data(), (uint64_t)H);
    dequant_row(w.ssm_dt_bias, 0, dt.data(), (uint64_t)H);
    dequant_row(w.ssm_norm, 0, norm.data(), (uint64_t)(H * V));

    // concat projections, causal conv (zero history), SiLU
    std::vector<float> raw((size_t)C), mixed((size_t)C);
    std::copy(qraw.begin(), qraw.end(), raw.begin());
    std::copy(kraw.begin(), kraw.end(), raw.begin() + H * D);
    std::copy(vraw.begin(), vraw.end(), raw.begin() + H * D + R * H * D);
    if ((int64_t)st.conv_w.size() != C * p.conv) {
        st.conv_w.resize((size_t)(C * p.conv));
        for (int64_t c = 0; c < C; ++c)
            dequant_row(w.ssm_conv1d, (uint64_t)c, st.conv_w.data() + (size_t)(c * p.conv), (uint64_t)p.conv);
    }
    const float* convw = st.conv_w.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t c = 0; c < C; ++c) {
        const float* cw = convw + (size_t)(c * p.conv);
        float* hist = st.conv_hist.data() + (size_t)(c * K);
        float sum = raw[(size_t)c] * cw[(size_t)K];
        for (int64_t k = 0; k < K; ++k) sum += hist[(size_t)k] * cw[(size_t)k];
        for (int64_t k = 0; k + 1 < K; ++k) hist[(size_t)k] = hist[(size_t)(k + 1)];
        if (K > 0) hist[(size_t)(K - 1)] = raw[(size_t)c];
        mixed[(size_t)c] = silu(sum);
    }

    auto l2 = [&](const float* src, float* dst, int64_t n) {
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) ss += (double)src[i] * src[i];
        const float scale = 1.0f / std::max(std::sqrt((float)ss), p.l2_eps);
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * scale;
    };

    const size_t qk_sz = (size_t)(R * H * D);
    std::vector<float> qexp(qk_sz, 0.0f), kexp(qk_sz, 0.0f), vexp(qk_sz, 0.0f);
    const float* qm = mixed.data();
    const float* km = mixed.data() + H * D;
    const float* vm = mixed.data() + H * D + R * H * D;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t h = 0; h < H; ++h) {
        // q: normalized raw per head, placed at the last update step only
        l2(qm + h * D, qexp.data() + ((size_t)((R - 1) * H + h) * D), D);
        for (int64_t step = 0; step < R; ++step) {
            const int64_t sh = step * H + h;
            l2(km + sh * D, kexp.data() + (size_t)(sh * D), D);
            for (int64_t vi = 0; vi < V; ++vi)
                vexp[(size_t)(sh * D + vi)] = vm[(size_t)(sh * V + vi)];
        }
    }
    std::vector<float> g((size_t)(R * H), 0.0f), beta((size_t)(R * H));
    for (int64_t h = 0; h < H; ++h)
        g[(size_t)h] = softplus(alpha_raw[(size_t)h] + dt[(size_t)h]) * a[(size_t)h];
    for (int64_t step = 0; step < R; ++step)
        for (int64_t h = 0; h < H; ++h)
            beta[(size_t)(step * H + h)] = sigmoid(beta_raw[(size_t)(step * H + h)]);

    std::vector<float> rec;
    gdp_step(st.delta, qexp.data(), kexp.data(), vexp.data(), g.data(), beta.data(), rec);
    std::vector<float> gated((size_t)(H * V)), arr((size_t)(H * V));
    for (int64_t h = 0; h < H; ++h)
        for (int64_t vi = 0; vi < V; ++vi) {
            const size_t gi = (size_t)(h * V + vi);
            gated[gi] = rec[(size_t)(h * D + vi)] * silu(gate_raw[gi]);
        }
    for (int64_t h = 0; h < H; ++h)
        rmsnorm(gated.data() + h * V, norm.data() + h * V, V, p.rms_eps, arr.data() + h * V);
    linear(w.wo, arr, out);
}

} // namespace strata::nemochonk
