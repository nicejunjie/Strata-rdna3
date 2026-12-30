// Regression test for the Phase 5 native FP16 expert prefill kernels.
// Uses all-unit E2M1 weights (0x22 nibbles) and E8M0=127 so every output has
// an analytic reference.  Covers the Phase 4 BF16 reference, FP16 tile64 with
// BF16/fp16 intermediate, and Krater-style FP16 tile128 with both intermediate
// representations, including partial token tiles and deterministic repeats.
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
    constexpr int T = 100, L = 768, I = 4096, K = 1;
    constexpr float clamp_scale = 1.0f;
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_fp16_prefill_test: skipped (not gfx1100/gfx1101/gfx1103)\n");
        return 0;
    }
    // Exercise positive and negative pre-activations plus partial token tiles.
    const float token_val[T] = {
        1.0f / 8192.0f, 1.0f / 4096.0f, 1.0f / 2048.0f, 1.0f / 1024.0f, 3.0f / 2048.0f,
        -1.0f / 4096.0f, 1.0f / 512.0f, 5.0f / 2048.0f, -3.0f / 4096.0f, 7.0f / 4096.0f,
    };
    std::vector<float> h_val(T);
    std::vector<uint16_t> h_in((size_t)T * K * L);
    for (int t = 0; t < T; ++t) {
        h_val[t] = token_val[t % 10] * (1.0f + (float)(t / 10) * 0.125f);
        for (int j = 0; j < L; ++j) h_in[(size_t)t * L + j] = round_bf16(h_val[t]);
    }
    std::vector<uint8_t> w1p((size_t)I * (L / 2), 0x22u), w2p((size_t)L * (I / 2), 0x22u);
    std::vector<uint8_t> w1s((size_t)I * (L / 32), 127u), w2s((size_t)L * (I / 32), 127u);
    float wt[T];
    for (int t = 0; t < T; ++t) {
        const float w5[5] = {1.0f, 0.5f, 0.25f, 0.75f, 1.25f};
        wt[t] = w5[t % 5] * (1.0f + (float)(t / 10) * 0.0625f);
    }

    __nv_bfloat16 *d_in = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    int32_t *d_tok = nullptr, *d_wt_task = nullptr, *d_slots = nullptr;
    float *d_wt = nullptr, *d_acc = nullptr, *d_part = nullptr;
    ck(cudaMalloc(&d_in, h_in.size() * 2), "in");
    ck(cudaMalloc(&d_inter, (size_t)T * I * 2), "inter");
    ck(cudaMalloc(&d_w1p, w1p.size()), "w1p");
    ck(cudaMalloc(&d_w1s, w1s.size()), "w1s");
    ck(cudaMalloc(&d_w2p, w2p.size()), "w2p");
    ck(cudaMalloc(&d_w2s, w2s.size()), "w2s");
    ck(cudaMalloc(&d_tok, T * sizeof(int32_t)), "tok");
    ck(cudaMalloc(&d_slots, T * sizeof(int32_t)), "slots");
    ck(cudaMalloc(&d_wt_task, T * sizeof(int32_t)), "wt_task");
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
    ck(cudaMemcpy(d_wt_task, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice), "wt_task h2d");
    ck(cudaMemcpy(d_wt, wt, sizeof(wt), cudaMemcpyHostToDevice), "wt h2d");

    GpuExpertGroup grp{};
    grp.w1_packed = d_w1p; grp.w1_scale = d_w1s;
    grp.w2_packed = d_w2p; grp.w2_scale = d_w2s;
    grp.tok_offset = 0; grp.count = T;
    GpuExpertGroup* d_grp = nullptr;
    ck(cudaMalloc(&d_grp, sizeof(grp)), "grp");
    ck(cudaMemcpy(d_grp, &grp, sizeof(grp), cudaMemcpyHostToDevice), "grp h2d");

    const char* names[5] = {"bf16_ref", "fp16_tile64_bf16inter", "fp16_tile64_fp16inter",
                            "fp16_tile128_bf16inter", "fp16_tile128_fp16inter"};
    for (int mode = 0; mode <= 4; ++mode) {
        double exp_val[T];
        for (int t = 0; t < T; ++t) {
            // BF16 input rows preserve the token value within bf16; all-unit
            // weights make the W1 pre-activation exactly L * x (within FP32
            // accumulation rounding of the WMMA order).
            const float x = h_val[t] * (float)L;
            const bool fp16_inter = (mode == 2 || mode == 4);
            float c = clamp_scale * std::tanh(x);
            double v;
            if (fp16_inter) {
                v = c > 0.0f ? (double)c * (double)c : 0.0;
            } else {
                c = bf16_to_f32(round_bf16(c));
                v = c > 0.0f ? (double)c * (double)c : 0.0;
                v = bf16_to_f32(round_bf16((float)v));
            }
            exp_val[t] = (double)wt[t] * (double)I * v;
        }
        std::vector<float> first((size_t)T * L);
        for (int pass = 0; pass < 2; ++pass) {
            ck(cudaMemset(d_acc, 0, (size_t)T * L * sizeof(float)), "zero acc");
            const int mtiles = 8;
            nc_mxfp4_experts_gpu_grouped(
                d_in, d_grp, 1, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
                nullptr, false, false, mtiles, d_part, d_slots, K, T, mode, 3);
            ck(cudaGetLastError(), "grouped launch");
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> got((size_t)T * L);
            ck(cudaMemcpy(got.data(), d_acc, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "acc d2h");
            for (int t = 0; t < T; ++t) {
                const uint32_t refbits = f32_bits(got[(size_t)t * L]);
                for (int j = 1; j < L; ++j) {
                    if (f32_bits(got[(size_t)t * L + j]) != refbits) {
                        std::fprintf(stderr, "FAIL mode=%s token %d col0=%g col%d=%g\n",
                                     names[mode], t, got[(size_t)t * L], j, got[(size_t)t * L + j]);
                        return 1;
                    }
                }
                const float g = got[(size_t)t * L];
                const double denom = std::fmax(1e-6, std::fabs(exp_val[t]));
                const float rel = (float)(std::fabs((double)g - exp_val[t]) / denom);
                // Unscaled FP16 tile WMMA sums per K16 in FP32 with an exact
                // power-of-two weight gain; the analytic check is tight.
                const float tol = (mode == 2 || mode == 4) ? 0.015f : 0.01f;
                if (!std::isfinite(g) || (exp_val[t] > 0.0 ? rel : std::fabs((double)g - exp_val[t])) > tol) {
                    uint16_t is[3] = {0, 0, 0}; float ps[3] = {0, 0, 0};
                    ck(cudaMemcpy(&is[0], d_inter, 2, cudaMemcpyDeviceToHost), "dbg inter0");
                    ck(cudaMemcpy(&is[1], d_inter + 64, 2, cudaMemcpyDeviceToHost), "dbg inter64");
                    ck(cudaMemcpy(&is[2], d_inter + I - 1, 2, cudaMemcpyDeviceToHost), "dbg interlast");
                    ck(cudaMemcpy(&ps[0], d_part, 4, cudaMemcpyDeviceToHost), "dbg part0");
                    ck(cudaMemcpy(&ps[1], d_part + 64, 4, cudaMemcpyDeviceToHost), "dbg part64");
                    ck(cudaMemcpy(&ps[2], d_part + L - 1, 4, cudaMemcpyDeviceToHost), "dbg partlast");
                    std::fprintf(stderr,
                        "FAIL mode=%s token %d expected %.6f got %.6f rel %.5f inter=0x%04x/0x%04x/0x%04x part=%g/%g/%g\n",
                        names[mode], t, exp_val[t], g, rel, (unsigned)is[0], (unsigned)is[1], (unsigned)is[2],
                        (double)ps[0], (double)ps[1], (double)ps[2]);
                    return 1;
                }
            }
            if (pass == 0) first = got;
            else if (std::memcmp(first.data(), got.data(), got.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL mode=%s deterministic repeat differs\n", names[mode]);
                return 1;
            }
        }
        std::printf("mode %d (%s): PASS, %d tokens x %d cols, deterministic\n", mode, names[mode], T, L);
    }
    std::printf("nc_fp16_prefill_test: PASS (all five expert prefill modes)\n");
    return 0;
}
