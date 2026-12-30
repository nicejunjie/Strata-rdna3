// Phase 6 adaptive-dispatch microbenchmark: per-group useful-token geometry.
// Measures BF16 MT1/MT4/MT8 and FP16 tile64/tile128 per group count, W1 and W2
// separately, with fixed group count and real NemoChonk expert dimensions.
#include "nc_kernels.cuh"

#include <algorithm>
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

struct Variant {
    const char* name;
    int mode;
    int mt;
    int max_count;
    const char* label;
};

int main(int argc, char** argv) {
    int groups = 64, iters = 20;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--groups") && i + 1 < argc) groups = std::max(1, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "usage: %s [--iters N] [--groups G]\n", argv[0]);
            return 2;
        }
    }
    constexpr int L = 768, I = 4096;
    constexpr float clamp_scale = 16.0f;
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_adaptive_bench: skipped (not gfx11 WMMA target)\n");
        return 0;
    }
    const int max_count = 128;
    const int max_tasks = groups * max_count;
    const size_t w1p_n = (size_t)I * (L / 2), w1s_n = (size_t)I * (L / 32);
    const size_t w2p_n = (size_t)L * (I / 2), w2s_n = (size_t)L * (I / 32);
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    int32_t *d_tok = nullptr, *d_slots = nullptr;
    float *d_wt = nullptr, *d_acc = nullptr, *d_part = nullptr;
    GpuExpertGroup *d_groups = nullptr;
    std::vector<GpuExpertGroup> h_groups((size_t)groups);
    ck(cudaMalloc(&d_w1p, (size_t)w1p_n * groups), "w1p");
    ck(cudaMalloc(&d_w1s, (size_t)w1s_n * groups), "w1s");
    ck(cudaMalloc(&d_w2p, (size_t)w2p_n * groups), "w2p");
    ck(cudaMalloc(&d_w2s, (size_t)w2s_n * groups), "w2s");
    ck(cudaMemset(d_w1p, 0x22, (size_t)w1p_n * groups), "w1p fill");
    ck(cudaMemset(d_w1s, 127, (size_t)w1s_n * groups), "w1s fill");
    ck(cudaMemset(d_w2p, 0x22, (size_t)w2p_n * groups), "w2p fill");
    ck(cudaMemset(d_w2s, 127, (size_t)w2s_n * groups), "w2s fill");
    ck(cudaMalloc(&d_lat, (size_t)max_tasks * L * 2), "lat");
    ck(cudaMalloc(&d_inter, (size_t)max_tasks * I * 2), "inter");
    ck(cudaMalloc(&d_tok, (size_t)max_tasks * 4), "tok");
    ck(cudaMalloc(&d_slots, (size_t)max_tasks * 4), "slots");
    ck(cudaMalloc(&d_wt, (size_t)max_tasks * 4), "wt");
    ck(cudaMalloc(&d_acc, (size_t)max_tasks * L * 4), "acc");
    ck(cudaMalloc(&d_part, (size_t)max_tasks * L * 4), "part");
    std::vector<int32_t> h_tok((size_t)max_tasks);
    std::vector<float> h_wt((size_t)max_tasks, 0.125f);
    for (int i = 0; i < max_tasks; ++i) h_tok[(size_t)i] = i;
    std::vector<uint16_t> h_lat((size_t)max_tasks * L);
    // 1/32 in BF16 is exact; W1 pre-activation is 24 -> near clamp plateau.
    for (int i = 0; i < max_tasks; ++i)
        for (int j = 0; j < L; ++j)
            h_lat[(size_t)i * L + j] = (uint16_t)0x3D00u;
    ck(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice), "lat h2d");
    ck(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice), "tok h2d");
    ck(cudaMemcpy(d_slots, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice), "slots h2d");
    ck(cudaMemcpy(d_wt, h_wt.data(), h_wt.size() * 4, cudaMemcpyHostToDevice), "wt h2d");
    ck(cudaMalloc(&d_groups, (size_t)groups * sizeof(GpuExpertGroup)), "groups");
    for (int g = 0; g < groups; ++g) {
        GpuExpertGroup& grp = h_groups[(size_t)g];
        grp.w1_packed = d_w1p + (size_t)g * w1p_n;
        grp.w1_scale = d_w1s + (size_t)g * w1s_n;
        grp.w2_packed = d_w2p + (size_t)g * w2p_n;
        grp.w2_scale = d_w2s + (size_t)g * w2s_n;
    }
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    const Variant variants[] = {
        {"bf16_mt1", 0, 1, 16, "bf16"},
        {"bf16_mt4", 0, 4, 64, "bf16"},
        {"bf16_mt8", 0, 8, 128, "bf16"},
        {"fp16_tile64_mt1", 1, 1, 16, "fp16_t64"},
        {"fp16_tile64_mt4", 1, 4, 64, "fp16_t64"},
        {"fp16_tile64_mt8", 1, 8, 128, "fp16_t64"},
        {"fp16_tile128", 3, 8, 128, "fp16_t128"},
    };
    const int counts[] = {1, 2, 4, 8, 9, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128};
    std::printf("count,groups,variant,label,w1_us,w2_us,w1_useful_tflops,w2_useful_tflops\n");
    for (int count : counts) {
        const int tasks = groups * count;
        for (int g = 0; g < groups; ++g) {
            h_groups[(size_t)g].tok_offset = g * count;
            h_groups[(size_t)g].count = count;
        }
        ck(cudaMemcpy(d_groups, h_groups.data(), (size_t)groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice), "groups h2d");
        for (const Variant& v : variants) {
            if (count > v.max_count) continue;
            // Warm/initialize W1 output, then time W1 only.
            ck(cudaMemset(d_part, 0, (size_t)tasks * L * 4), "zero part");
            ck(cudaMemset(d_acc, 0, (size_t)tasks * L * 4), "zero acc");
            nc_mxfp4_experts_gpu_grouped(d_lat, d_groups, groups, d_tok, d_wt, d_inter, d_acc,
                                          L, I, clamp_scale, nullptr, false, false, v.mt,
                                          nullptr, nullptr, 0, 0, v.mode, 1);
            ck(cudaDeviceSynchronize(), "warm W1");
            ck(cudaEventRecord(ev0), "ev0w1");
            for (int it = 0; it < iters; ++it)
                nc_mxfp4_experts_gpu_grouped(d_lat, d_groups, groups, d_tok, d_wt, d_inter, d_acc,
                                              L, I, clamp_scale, nullptr, false, false, v.mt,
                                              nullptr, nullptr, 0, 0, v.mode, 1);
            ck(cudaEventRecord(ev1), "ev1w1");
            ck(cudaEventSynchronize(ev1), "sync W1");
            float ms1 = 0.0f;
            ck(cudaEventElapsedTime(&ms1, ev0, ev1), "W1 ms");
            ck(cudaEventRecord(ev0), "ev0w2");
            for (int it = 0; it < iters; ++it)
                nc_mxfp4_experts_gpu_grouped(d_lat, d_groups, groups, d_tok, d_wt, d_inter, d_acc,
                                              L, I, clamp_scale, nullptr, false, false, v.mt,
                                              d_part, nullptr, 0, 0, v.mode, 2);
            ck(cudaEventRecord(ev1), "ev1w2");
            ck(cudaEventSynchronize(ev1), "sync W2");
            float ms2 = 0.0f;
            ck(cudaEventElapsedTime(&ms2, ev0, ev1), "W2 ms");
            const double sec1 = (double)ms1 / 1000.0 / iters;
            const double sec2 = (double)ms2 / 1000.0 / iters;
            const double fl = 2.0 * (double)tasks * (double)L * (double)I / 1e12;
            std::printf("%d,%d,%s,%s,%.2f,%.2f,%.2f,%.2f\n", count, groups, v.name, v.label,
                        sec1 * 1e6, sec2 * 1e6, fl / sec1, fl / sec2);
        }
    }
    std::printf("# done: %d iters, %d groups per point, L=%d I=%d; useful TFLOPS includes only real routed tokens\n",
                iters, groups, L, I);
    return 0;
}
