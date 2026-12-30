// Standalone gfx1100 expert-prefill microbenchmark (Phase 5).
// Allocates one synthetic MXFP4 expert set per benchmark group (no 50 GB model
// load), runs W1 and W2 separately for the Phase 4 BF16 reference and the new
// native FP16 tile64/tile128 paths, validates a sample against an independent
// analytic reference, and reports useful and padded expert-token throughput.
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

struct Scenario {
    const char* name;
    int groups;
    int count;
    int tokens;     // representative prompt chunk size
    int mtiles;     // Phase 4 BF16 selector for that chunk
};

int main(int argc, char** argv) {
    int iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "usage: %s [--iters N]\n", argv[0]);
            return 2;
        }
    }
    constexpr int L = 768, I = 4096;
    constexpr float clamp_scale = 1.0f;
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_expert_prefill_bench: skipped (not gfx10/11 WMMA target)\n");
        return 0;
    }
    const Scenario scenarios[] = {
        {"resident_c256_avg4",    256,   4,   256, 1},
        {"hamburg_c512_avg8",     256,   8,   512, 4},
        {"resident_c1024_avg16",  256,  16,  1024, 8},
        {"chunk2048_avg32",       256,  32,  2048, 8},
        {"chunk4096_avg64",       256,  64,  4096, 8},
        {"chunk8192_avg128",      256, 128,  8192, 8},
        {"chunk16384_avg256",     512, 128, 16384, 8},
    };
    const int max_groups = 512;
    const int max_tasks = 65536;
    const size_t w1p_n = (size_t)I * (L / 2), w1s_n = (size_t)I * (L / 32);
    const size_t w2p_n = (size_t)L * (I / 2), w2s_n = (size_t)L * (I / 32);
    std::vector<uint8_t> w1p(w1p_n * (size_t)max_groups, 0x22u);
    std::vector<uint8_t> w1s(w1s_n * (size_t)max_groups, 127u);
    std::vector<uint8_t> w2p(w2p_n * (size_t)max_groups, 0x22u);
    std::vector<uint8_t> w2s(w2s_n * (size_t)max_groups, 127u);
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    ck(cudaMalloc(&d_w1p, w1p.size()), "w1p");
    ck(cudaMalloc(&d_w1s, w1s.size()), "w1s");
    ck(cudaMalloc(&d_w2p, w2p.size()), "w2p");
    ck(cudaMalloc(&d_w2s, w2s.size()), "w2s");
    ck(cudaMemcpy(d_w1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice), "w1p h2d");
    ck(cudaMemcpy(d_w1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice), "w1s h2d");
    ck(cudaMemcpy(d_w2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice), "w2p h2d");
    ck(cudaMemcpy(d_w2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice), "w2s h2d");
    w1p.clear(); w1p.shrink_to_fit(); w1s.clear(); w1s.shrink_to_fit();
    w2p.clear(); w2p.shrink_to_fit(); w2s.clear(); w2s.shrink_to_fit();

    const float token_val = 1.0f / 512.0f;   // exactly BF16; x = 1.5 at W1
    std::vector<uint16_t> h_lat((size_t)max_tasks * L);
    const uint16_t tok_bits = round_bf16(token_val);
    for (auto& v : h_lat) v = tok_bits;
    __nv_bfloat16* d_lat = nullptr;
    __nv_bfloat16* d_inter = nullptr;
    ck(cudaMalloc(&d_lat, h_lat.size() * 2), "lat");
    ck(cudaMalloc(&d_inter, (size_t)max_tasks * I * 2), "inter");
    ck(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice), "lat h2d");
    h_lat.clear(); h_lat.shrink_to_fit();

    std::vector<int32_t> h_tok((size_t)max_tasks);
    for (int i = 0; i < max_tasks; ++i) h_tok[i] = i;
    std::vector<float> h_wt((size_t)max_tasks, 0.125f);
    int32_t *d_tok = nullptr, *d_slots = nullptr;
    float *d_wt = nullptr, *d_acc = nullptr, *d_part = nullptr;
    ck(cudaMalloc(&d_tok, (size_t)max_tasks * sizeof(int32_t)), "tok");
    ck(cudaMalloc(&d_slots, (size_t)max_tasks * sizeof(int32_t)), "slots");
    ck(cudaMalloc(&d_wt, (size_t)max_tasks * sizeof(float)), "wt");
    ck(cudaMalloc(&d_acc, (size_t)max_tasks * L * sizeof(float)), "acc");
    ck(cudaMalloc(&d_part, (size_t)max_tasks * L * sizeof(float)), "part");
    ck(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "tok h2d");
    ck(cudaMemcpy(d_slots, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "slots h2d");
    ck(cudaMemcpy(d_wt, h_wt.data(), h_wt.size() * sizeof(float), cudaMemcpyHostToDevice), "wt h2d");

    GpuExpertGroup* h_groups = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    ck(cudaMallocHost(&h_groups, (size_t)max_groups * sizeof(GpuExpertGroup)), "h_groups");
    ck(cudaMalloc(&d_groups, (size_t)max_groups * sizeof(GpuExpertGroup)), "d_groups");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    const float x = token_val * (float)L;
    const float c_bf = bf16_to_f32(round_bf16(clamp_scale * std::tanh(x)));
    const double v_bf = bf16_to_f32(round_bf16(c_bf > 0.0f ? c_bf * c_bf : 0.0f));
    const float c_f16 = clamp_scale * std::tanh(x);
    const double v_f16 = c_f16 > 0.0f ? (double)c_f16 * (double)c_f16 : 0.0;

    const char* mode_names[5] = {"bf16_ref", "fp16_tile64_bf16inter", "fp16_tile64_fp16inter",
                                 "fp16_tile128_bf16inter", "fp16_tile128_fp16inter"};
    std::printf("scenario,stage,mode,groups,count,useful_tokens,padded_tokens,ms,useful_tok_s,padded_tok_s,tflops_useful,max_rel_err\n");
    for (const Scenario& sc : scenarios) {
        const int tasks = sc.groups * sc.count;
        for (int g = 0; g < sc.groups; ++g) {
            GpuExpertGroup& grp = h_groups[(size_t)g];
            grp.w1_packed = d_w1p + (size_t)g * w1p_n;
            grp.w1_scale = d_w1s + (size_t)g * w1s_n;
            grp.w2_packed = d_w2p + (size_t)g * w2p_n;
            grp.w2_scale = d_w2s + (size_t)g * w2s_n;
            grp.tok_offset = g * sc.count;
            grp.count = sc.count;
        }
        ck(cudaMemcpy(d_groups, h_groups, (size_t)sc.groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "groups h2d");
        const int useful = tasks;
        const int padded_per_group = ((sc.count + 15) / 16) * 16;
        const int padded = sc.groups * padded_per_group;
        for (int mode = 0; mode <= 4; ++mode) {
            const int mtiles = (mode >= 3) ? 8 : std::min(8, std::max(1, sc.mtiles));
            if (mode == 0 && sc.count > mtiles * 16) continue;
            if (mode > 0 && mode < 3 && sc.count > mtiles * 16) continue;
            const double expect_inter = (mode == 2 || mode == 4) ? v_f16 : v_bf;
            const double expect_w2 = (double)0.125f * (double)I * expect_inter;

            // W1 validation + timing.
            ck(cudaMemset(d_inter, 0, (size_t)tasks * I * 2), "zero inter");
            nc_mxfp4_experts_gpu_grouped(
                d_lat, d_groups, sc.groups, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
                nullptr, false, false, mtiles, d_part, d_slots, 1, tasks, mode, 1);
            ck(cudaGetLastError(), "W1 launch");
            ck(cudaDeviceSynchronize(), "W1 sync");
            uint16_t sample_bits = 0;
            ck(cudaMemcpy(&sample_bits, d_inter, 2, cudaMemcpyDeviceToHost), "inter sample");
            double got_inter = (mode == 2 || mode == 4) ? (double)bits_f32((uint32_t)sample_bits << 16)
                                                        : (double)bf16_to_f32(sample_bits);
            // Decode FP16 sample exactly on host.
            if (mode == 2 || mode == 4) {
                const uint16_t h = sample_bits;
                const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, mant = h & 0x3FF;
                if (exp == 0) got_inter = (mant ? std::ldexp((double)((h & 0x8000) ? -mant : mant), -24) : 0.0);
                else got_inter = std::ldexp((double)((sign ? -1 : 1) * (1024 + mant)), exp - 25);
            }
            const double rel1 = std::fabs(got_inter - expect_inter) / std::fmax(1e-9, expect_inter);
            ck(cudaEventRecord(ev0), "ev0 W1");
            for (int it = 0; it < iters; ++it) {
                nc_mxfp4_experts_gpu_grouped(
                    d_lat, d_groups, sc.groups, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
                    nullptr, false, false, mtiles, d_part, d_slots, 1, tasks, mode, 1);
            }
            ck(cudaEventRecord(ev1), "ev1 W1");
            ck(cudaEventSynchronize(ev1), "sync W1");
            float ms1 = 0.0f;
            ck(cudaEventElapsedTime(&ms1, ev0, ev1), "time W1");
            const double sec1 = (double)ms1 / 1000.0 / iters;
            const double useful_per_s1 = useful / sec1;
            const double padded_per_s1 = padded / sec1;
            const double tflops1 = 2.0 * (double)useful * L * I / sec1 / 1e12;
            std::printf("%s,W1,%s,%d,%d,%d,%d,%.4f,%.2f,%.2f,%.3f,%.5f\n",
                        sc.name, mode_names[mode], sc.groups, sc.count, useful, padded, ms1 / iters,
                        useful_per_s1, padded_per_s1, tflops1, rel1);

            // W2 validation + timing. d_inter holds this mode's W1 output.
            ck(cudaMemset(d_part, 0, (size_t)tasks * L * sizeof(float)), "zero part");
            nc_mxfp4_experts_gpu_grouped(
                d_lat, d_groups, sc.groups, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
                nullptr, false, false, mtiles, d_part, nullptr, 1, tasks, mode, 2);
            ck(cudaGetLastError(), "W2 launch");
            ck(cudaDeviceSynchronize(), "W2 sync");
            float sample_part = 0.0f;
            ck(cudaMemcpy(&sample_part, d_part, 4, cudaMemcpyDeviceToHost), "part sample");
            const double rel2 = std::fabs((double)sample_part - expect_w2) / std::fmax(1e-9, expect_w2);
            if (rel1 > 0.02 || rel2 > 0.03) {
                std::fprintf(stderr, "VALIDATION FAIL %s %s rel1=%.5f rel2=%.5f\n",
                             sc.name, mode_names[mode], rel1, rel2);
                return 1;
            }
            ck(cudaEventRecord(ev0), "ev0 W2");
            for (int it = 0; it < iters; ++it) {
                nc_mxfp4_experts_gpu_grouped(
                    d_lat, d_groups, sc.groups, d_tok, d_wt, d_inter, d_acc, L, I, clamp_scale,
                    nullptr, false, false, mtiles, d_part, nullptr, 1, tasks, mode, 2);
            }
            ck(cudaEventRecord(ev1), "ev1 W2");
            ck(cudaEventSynchronize(ev1), "sync W2");
            float ms2 = 0.0f;
            ck(cudaEventElapsedTime(&ms2, ev0, ev1), "time W2");
            const double sec2 = (double)ms2 / 1000.0 / iters;
            const double useful_per_s2 = useful / sec2;
            const double padded_per_s2 = padded / sec2;
            const double tflops2 = 2.0 * (double)useful * L * I / sec2 / 1e12;
            std::printf("%s,W2,%s,%d,%d,%d,%d,%.4f,%.2f,%.2f,%.3f,%.5f\n",
                        sc.name, mode_names[mode], sc.groups, sc.count, useful, padded, ms2 / iters,
                        useful_per_s2, padded_per_s2, tflops2, rel2);
        }
    }
    std::printf("# done: %d iterations per launch; shapes L=%d I=%d; useful/padded expert-token metrics\n", iters, L, I);
    return 0;
}
