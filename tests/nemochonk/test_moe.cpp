// tests/nemochonk/test_moe.cpp - reference latent MoE with synthetic F32 weights.
#include "strata/nemochonk/moe.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)
static bool close(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol; }

static TensorView f32(const float* p, size_t n, std::vector<uint64_t> shape) {
    TensorView v;
    v.data = (const uint8_t*)p; v.bytes = n * sizeof(float); v.type = 0;
    for (size_t i = 0; i < shape.size(); ++i) v.shape[i] = shape[i];
    return v;
}

int main() {
    // E=2, L=1, FF=1, N=3, K=2.
    const float gate[6] = {0, 0, 0, 0, 2, 0};
    const float bias[3] = {0.6f, 0.1f, 0.0f};
    const float latent_down[2] = {1, 2};
    const float up_exps[3] = {2, 3, -1};   // one value per expert
    const float down_exps[3] = {5, 7, 9};
    const float routed_norm[1] = {1};
    const float latent_up[2] = {1, 2};      // two output rows, width 1
    const float up_shexp[2] = {1, 0};       // one row, width 2
    const float down_shexp[2] = {1, 2};     // two rows, width 1
    MoeViews w;
    w.gate_inp = f32(gate, 6, {2, 3, 1, 1});
    w.exp_probs_b = f32(bias, 3, {3, 1, 1, 1});
    w.latent_down = f32(latent_down, 2, {2, 1, 1, 1});
    w.latent_up = f32(latent_up, 2, {1, 2, 1, 1});
    w.routed_norm = f32(routed_norm, 1, {1, 1, 1, 1});
    w.up_exps = f32(up_exps, 3, {1, 1, 3, 1});
    w.down_exps = f32(down_exps, 3, {1, 1, 3, 1});
    w.up_shexp = f32(up_shexp, 2, {2, 1, 1, 1});
    w.down_shexp = f32(down_shexp, 2, {1, 2, 1, 1});
    MoeParams p;
    p.n_expert = 3; p.n_expert_used = 2; p.latent = 1; p.expert_ff = 1;
    p.weights_scale = 1.0f; p.rms_eps = 1e-5f;

    const std::vector<float> routed = {1, 0};
    const std::vector<float> x = {3, 0};
    std::vector<float> out;
    moe_forward(w, p, x, routed, out);

    const float p2 = sigmoid(2.0f);
    const float w0 = 0.5f / (0.5f + p2);
    const float acc = w0 * 20.0f; // expert 0: up=2*1=2 -> relu^2=4 -> down=5*4=20; expert2 is negative -> 0.
    const float normed = acc / std::sqrt(acc * acc + 1e-5f);
    CHECK(out.size() == 2);
    CHECK(close(out[0], normed + 9.0f));
    CHECK(close(out[1], 2.0f * normed + 18.0f));

    // Scaling router weights changes only the routed branch, not shared.
    p.weights_scale = 0.0f;
    moe_forward(w, p, x, routed, out);
    CHECK(close(out[0], 9.0f, 1e-6f));
    CHECK(close(out[1], 18.0f, 1e-6f));

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("moe reference: PASS");
    return 0;
}
