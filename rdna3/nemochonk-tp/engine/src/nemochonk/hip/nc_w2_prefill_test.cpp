// Regression test for the gfx1100 prefill expert path:
//   generic W1 (MXFP4 -> BF16 WMMA + clamped ReLU2)
//   + default warp-private, order-preserving W2
//   + private per-task FP32 partials reduced by k_mxfp4_w2_partial_reduce.
// Uses all-unit E2M1 weights so every output can be checked against an analytic
// CPU reference, checks every latent column, and repeats for bit determinism.
#include "nc_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static uint32_t f32_bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
static float bits_f32(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
static uint16_t round_bf16(float x) {
    uint32_t u = f32_bits(x);
    u = ((u & 0x7FFFFFFFu) > 0x7F800000u) ? ((u >> 16) | 64u) : ((u + ((u >> 16) & 1u) + 0x7FFFu) >> 16);
    return (uint16_t)u;
}
static float bf16_to_f32(uint16_t b) { return bits_f32((uint32_t)b << 16); }

int main() {
    constexpr int T = 5, L = 768, I = 4096, K = 1;
    constexpr float clamp_scale = 1.0f;
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_w2_prefill_test: skipped (not gfx1100/gfx1101/gfx1103)\n");
        return 0;
    }
    // Confirm the default path is the one under test.
    setenv("STRATA_NC_W2_WARP_PRIVATE", "1", 1);
    setenv("STRATA_NC_W2_SLICED", "0", 1);

    // Token constants chosen to exercise distinct positive clamped-ReLU2 outputs.
    const float token_val[T] = {1.0f / 8192.0f, 1.0f / 4096.0f, 1.0f / 2048.0f, 1.0f / 1024.0f, 3.0f / 2048.0f};
    const float wt[T] = {1.0f, 0.5f, 0.25f, 0.75f, 1.25f};
    std::vector<uint16_t> h_in((size_t)T * K * L);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < L; ++j) h_in[(size_t)t * L + j] = round_bf16(token_val[t]);

    // MXFP4 0x22 => both E2M1 codes are 1.0; E8M0=127 => scale 1.0.
    // Weight unpack gives 2*E2M1 and the kernel multiplies by 0.5*2^(127-127).
    std::vector<uint8_t> w1p((size_t)I * (L / 2), 0x22u), w2p((size_t)L * (I / 2), 0x22u);
    std::vector<uint8_t> w1s((size_t)I * (L / 32), 127u), w2s((size_t)L * (I / 32), 127u);

    __nv_bfloat16 *d_in = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    int32_t *d_tok = nullptr, *d_slots = nullptr;
    float *d_wt = nullptr, *d_acc = nullptr, *d_part = nullptr;
    ck(cudaMalloc(&d_in, h_in.size() * 2), "in");
    ck(cudaMalloc(&d_inter, (size_t)T * I * 2), "inter");
    ck(cudaMalloc(&d_w1p, w1p.size()), "w1p");
    ck(cudaMalloc(&d_w1s, w1s.size()), "w1s");
    ck(cudaMalloc(&d_w2p, w2p.size()), "w2p");
    ck(cudaMalloc(&d_w2s, w2s.size()), "w2s");
    ck(cudaMalloc(&d_tok, T * sizeof(int32_t)), "tok");
    ck(cudaMalloc(&d_slots, T * sizeof(int32_t)), "slots");
    ck(cudaMalloc(&d_wt, T * sizeof(float)), "wt");
    ck(cudaMalloc(&d_acc, (size_t)T * L * sizeof(float)), "acc");
    ck(cudaMalloc(&d_part, (size_t)T * L * sizeof(float)), "part");
    ck(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice), "in h2d");
    ck(cudaMemcpy(d_w1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice), "w1p h2d");
    ck(cudaMemcpy(d_w1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice), "w1s h2d");
    ck(cudaMemcpy(d_w2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice), "w2p h2d");
    ck(cudaMemcpy(d_w2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice), "w2s h2d");
    int32_t h_tok[T], h_slots[T];
    for (int t = 0; t < T; ++t) h_tok[t] = h_slots[t] = t;
    ck(cudaMemcpy(d_tok, h_tok, sizeof(h_tok), cudaMemcpyHostToDevice), "tok h2d");
    ck(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice), "slots h2d");
    ck(cudaMemcpy(d_wt, wt, sizeof(wt), cudaMemcpyHostToDevice), "wt h2d");

    GpuExpertGroup grp{};
    grp.w1_packed = d_w1p; grp.w1_scale = d_w1s;
    grp.w2_packed = d_w2p; grp.w2_scale = d_w2s;
    grp.tok_offset = 0; grp.count = T;
    GpuExpertGroup* d_grp = nullptr;
    ck(cudaMalloc(&d_grp, sizeof(grp)), "grp");
    ck(cudaMemcpy(d_grp, &grp, sizeof(grp), cudaMemcpyHostToDevice), "grp h2d");

    double exp_val[T];
    for (int t = 0; t < T; ++t) {
        const float x = token_val[t] * (float)L;
        float c = clamp_scale * std::tanh(x);
        c = bf16_to_f32(round_bf16(c));
        double v = c > 0.0f ? (double)c * (double)c : 0.0;
        v = bf16_to_f32(round_bf16((float)v)); // W1 BF16 output
        exp_val[t] = (double)wt[t] * (double)I * v;
    }

    std::vector<float> first((size_t)T * L);
    for (int pass = 0; pass < 2; ++pass) {
        ck(cudaMemset(d_acc, 0, (size_t)T * L * sizeof(float)), "zero acc");
        nc_mxfp4_experts_gpu_grouped(
            d_in, d_grp, 1, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
            nullptr, false, false, 1, d_part, d_slots, K, T);
        ck(cudaGetLastError(), "grouped launch");
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got((size_t)T * L);
        ck(cudaMemcpy(got.data(), d_acc, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "acc d2h");
        for (int t = 0; t < T; ++t) {
            const uint32_t refbits = f32_bits(got[(size_t)t * L]);
            for (int j = 1; j < L; ++j) {
                if (f32_bits(got[(size_t)t * L + j]) != refbits) {
                    std::fprintf(stderr, "FAIL W2 columns differ: token %d col0=%g col%d=%g\n",
                                 t, got[(size_t)t * L], j, got[(size_t)t * L + j]);
                    return 1;
                }
            }
            const float g = got[(size_t)t * L];
            const float rel = std::fabs((double)g - exp_val[t]) / std::fmax(1e-6, std::fabs(exp_val[t]));
            std::printf("token %d expected %.4f got %.4f rel %.5f\n", t, exp_val[t], g, rel);
            if (!std::isfinite(g) || rel > 0.01f) {
                std::fprintf(stderr, "FAIL W2 value token %d\n", t);
                return 1;
            }
        }
        if (pass == 0) first = got;
        else if (std::memcmp(first.data(), got.data(), got.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL deterministic repeat differs\n");
            return 1;
        }
    }
    std::printf("nc_w2_prefill_test: PASS (%d tokens x %d latent cols, two identical runs)\n", T, L);
    return 0;
}
