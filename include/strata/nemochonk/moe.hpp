// include/strata/nemochonk/moe.hpp - reference NemoChonk latent MoE layer.
//
// Matches llama.cpp b13445's build_moe_ffn for this architecture:
//   logits = gate_inp(routed); probs = sigmoid(logits)
//   selection = probs + exp_probs_b (router_bias_space = score)
//   top-k by selection; weights from UNBIASED probs; weights /= sum(weights) (sum clamped
//   to 6.103515625e-5); weights *= expert_weights_scale (3.16)
//   latent = latent_down(routed); each expert: down(relu_clamp16(up(latent))^2)
//   sum weights * expert_out; RMSNorm with ffn_routed_norm; latent_up;
//   plus shared expert dense_ffn(routed? no: x) on the original mixer input x.
#pragma once

#include "strata/nemochonk/ffn.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

namespace strata::nemochonk {

struct MoeViews {
    TensorView gate_inp, exp_probs_b, latent_down, latent_up, routed_norm;
    TensorView up_exps, down_exps, up_shexp, down_shexp;
};

struct MoeParams {
    int64_t n_expert = 0;
    int64_t n_expert_used = 0;
    int64_t latent = 0;
    int64_t expert_ff = 0;
    float weights_scale = 3.16f;
    float rms_eps = 1e-5f;
};

// `x` is the mixer output (feeds the shared expert); `routed` feeds router + latent down.
inline void moe_forward(const MoeViews& w, const MoeParams& p, const std::vector<float>& x,
                        const std::vector<float>& routed, std::vector<float>& out) {
    const int64_t N = p.n_expert, K = p.n_expert_used, L = p.latent, FF = p.expert_ff;
    if (N <= 0 || K <= 0 || K > N || L <= 0 || FF <= 0) throw std::invalid_argument("moe_forward: bad params");
    std::vector<float> logits((size_t)w.gate_inp.rows()), latent((size_t)w.latent_down.rows());
    bool batched = false;
    if (g_matvec_batch_accel) {
        const MatvecBatchJob jobs[2] = {
            {w.gate_inp.data, w.gate_inp.type, w.gate_inp.row_elements(), w.gate_inp.rows(), logits.data()},
            {w.latent_down.data, w.latent_down.type, w.latent_down.row_elements(), w.latent_down.rows(), latent.data()},
        };
        batched = g_matvec_batch_accel(jobs, 2, routed.data());
    }
    if (!batched) { linear(w.gate_inp, routed, logits); linear(w.latent_down, routed, latent); }
    std::vector<float> probs, bias, selection;
    if ((int64_t)logits.size() != N) throw std::invalid_argument("moe_forward: router rows != expert_count");
    probs.resize(N);
    for (int64_t e = 0; e < N; ++e) probs[e] = sigmoid(logits[e]);
    bias.resize(N);
    dequant_row(w.exp_probs_b, 0, bias.data(), N);
    selection.resize(N);
    for (int64_t e = 0; e < N; ++e) selection[e] = probs[e] + bias[e];

    std::vector<int> order((size_t)N);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return selection[(size_t)a] > selection[(size_t)b];
    });
    order.resize((size_t)K);

    float sumw = 0.0f;
    for (int e : order) sumw += probs[(size_t)e];
    if (sumw < 6.103515625e-5f) sumw = 6.103515625e-5f;
    const float wscale = p.weights_scale / sumw;

    if ((int64_t)latent.size() != L) throw std::invalid_argument("moe_forward: latent rows mismatch");
    std::vector<float> acc((size_t)L, 0.0f), hidden((size_t)FF), eout((size_t)L);
    std::vector<float> expert_w((size_t)K);
    for (int64_t k = 0; k < K; ++k) expert_w[(size_t)k] = probs[(size_t)order[(size_t)k]] * wscale;
    bool gpu_done = false;
    if (g_moe_experts_accel && w.up_exps.type == 39 && w.down_exps.type == 39)
        gpu_done = g_moe_experts_accel(w.up_exps.data, w.down_exps.data, latent.data(), L, FF,
                                       order.data(), expert_w.data(), (int)K, acc.data());
    if (!gpu_done) {
        for (int64_t k = 0; k < K; ++k) {
            const int e = order[(size_t)k];
            const float weight = expert_w[(size_t)k];
            matvec(w.up_exps, latent.data(), hidden.data(), (uint64_t)FF, (uint64_t)e * (uint64_t)FF);
            for (float& v : hidden) v = relu_sqr(v);
            matvec(w.down_exps, hidden.data(), eout.data(), (uint64_t)L, (uint64_t)e * (uint64_t)L);
            for (int64_t j = 0; j < L; ++j) acc[(size_t)j] += weight * eout[(size_t)j];
        }
    }
    std::vector<float> rnorm((size_t)L), normed((size_t)L);
    dequant_row(w.routed_norm, 0, rnorm.data(), (uint64_t)L);
    rmsnorm(acc.data(), rnorm.data(), L, p.rms_eps, normed.data());
    std::vector<float> projected, shared, unused;
    linear(w.latent_up, normed, projected);
    if ((int64_t)projected.size() != (int64_t)x.size())
        throw std::invalid_argument("moe_forward: latent_up rows != embedding width");
    dense_ffn(w.up_shexp, w.down_shexp, x, shared, unused);
    out.resize(x.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = projected[i] + shared[i];
}

} // namespace strata::nemochonk
