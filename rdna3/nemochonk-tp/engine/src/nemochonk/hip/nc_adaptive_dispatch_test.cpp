// Regression test: per-group adaptive BF16 geometry (MT1/MT4/MT8) must produce
// the same expert outputs as the single rank-wide MT8 launch in the CPU plan.
#include "nc_kernels.cuh"

#include <algorithm>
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
static uint16_t round_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    u = ((u & 0x7FFFFFFFu) > 0x7F800000u) ? ((u >> 16) | 64u) : ((u + ((u >> 16) & 1u) + 0x7FFFu) >> 16);
    return (uint16_t)u;
}

int main() {
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_adaptive_dispatch_test: skipped\n");
        return 0;
    }
    constexpr int T = 1024, K = 2, E = 64, L = 768, I = 4096;
    constexpr float clamp_scale = 16.0f;
    constexpr int cap_groups = 256;
    uint32_t rng = 0xC0FFEE11u;
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    int active_cats[4] = {0, 0, 0, 0};
    for (int t = 0; t < T; ++t) {
        float u = (float)(next() & 0xFFFFFFu) / 16777216.0f;
        int a = (int)(std::pow(u, 2.6f) * (float)E);
        a = std::min(E - 1, std::max(0, a));
        for (int k = 0; k < K; ++k) {
            int e = (a + k * 17) % E;
            h_ids[(size_t)t * K + k] = e;
            h_wts[(size_t)t * K + k] = 0.05f + 0.2f * (float)((t + 3 * k) % 13) / 13.0f;
        }
    }
    std::vector<uint16_t> h_lat((size_t)T * L);
    for (auto& v : h_lat) {
        float f = ((float)(next() & 0xFFFFu) / 32768.0f - 1.0f) * 0.08f;
        v = round_bf16(f);
    }
    const size_t w1p_n = (size_t)I * (L / 2), w1s_n = (size_t)I * (L / 32);
    const size_t w2p_n = (size_t)L * (I / 2), w2s_n = (size_t)L * (I / 32);
    const size_t eb_total = w1p_n + w1s_n + w2p_n + w2s_n;
    std::vector<uint8_t> pool((size_t)E * eb_total);
    for (size_t p = 0; p < pool.size(); p += 5) {
        size_t region = p % eb_total;
        if (region < w1p_n) pool[p] = (uint8_t)(next() & 0xFF);
        else if (region < w1p_n + w1s_n) pool[p] = (uint8_t)(126 + (next() % 3));
        else if (region < w1p_n + w1s_n + w2p_n) pool[p] = (uint8_t)(next() & 0xFF);
        else pool[p] = (uint8_t)(126 + (next() % 3));
    }
    // Fill full bytes thoroughly (coarse stride above leaves gaps zero, which is valid E2M1 zero).
    for (size_t p = 0; p < pool.size(); ++p) {
        size_t region = p % eb_total;
        if (region < w1p_n || (region >= w1p_n + w1s_n && region < w1p_n + w1s_n + w2p_n))
            pool[p] = (uint8_t)(next() & 0xFF);
        else
            pool[p] = (uint8_t)(126 + (next() % 3));
    }

    int32_t *d_ids = nullptr, *d_counts = nullptr, *d_off = nullptr, *d_btok = nullptr;
    int32_t *d_task_tok = nullptr, *d_token = nullptr, *d_meta = nullptr, *d_chunk = nullptr;
    int32_t *d_route_pos = nullptr, *d_bucket_to_task = nullptr;
    float *d_wts = nullptr, *d_bwt = nullptr, *d_task_wt = nullptr;
    uint8_t* d_pool = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    float *d_acc = nullptr, *d_part = nullptr;
    ck(cudaMalloc(&d_ids, h_ids.size() * 4), "ids");
    ck(cudaMalloc(&d_wts, h_wts.size() * 4), "wts");
    ck(cudaMalloc(&d_counts, E * 4), "counts");
    ck(cudaMalloc(&d_off, (E + 1) * 4), "off");
    ck(cudaMalloc(&d_btok, h_ids.size() * 4), "btok");
    ck(cudaMalloc(&d_bwt, h_wts.size() * 4), "bwt");
    ck(cudaMalloc(&d_chunk, (size_t)((T * K + 255) / 256) * E * 4), "chunk");
    ck(cudaMalloc(&d_route_pos, h_ids.size() * 4), "route_pos");
    ck(cudaMalloc(&d_bucket_to_task, h_ids.size() * 4), "bucket_to_task");
    ck(cudaMalloc(&d_task_tok, h_ids.size() * 4), "task_tok");
    ck(cudaMalloc(&d_task_wt, h_wts.size() * 4), "task_wt");
    ck(cudaMalloc(&d_token, h_ids.size() * 4), "token");
    ck(cudaMalloc(&d_meta, 16 * 4), "meta");
    ck(cudaMalloc(&d_groups, (size_t)4 * cap_groups * sizeof(GpuExpertGroup)), "groups");
    ck(cudaMalloc(&d_pool, (size_t)E * eb_total), "pool");
    ck(cudaMalloc(&d_lat, h_lat.size() * 2), "lat");
    ck(cudaMalloc(&d_inter, (size_t)T * K * I * 2), "inter");
    ck(cudaMalloc(&d_acc, (size_t)T * L * 4), "acc");
    ck(cudaMalloc(&d_part, (size_t)T * K * L * 4), "part");
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pool, pool.data(), pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    nc_moe_plan_prepare(d_ids, d_wts, T, K, 0, E, d_counts, d_off, d_btok, d_bwt, d_chunk,
                        d_route_pos, st);
    cudaMemsetAsync(d_token, 0xFF, h_ids.size() * 4, st);
    nc_moe_plan_build_resident(d_counts, d_off, d_btok, d_bwt, nullptr, E, 0, d_pool, eb_total,
                               w1p_n, w1p_n + w1s_n, w1p_n + w1s_n + w2p_n,
                               128, 0, 0, 1, d_task_tok, d_task_wt, d_groups, cap_groups,
                               d_bucket_to_task, d_meta, st);
    nc_moe_plan_map_tokens_resident(d_ids, d_route_pos, d_bucket_to_task, nullptr, 0,
                                    T, K, 0, E, d_token, st);
    ck(cudaStreamSynchronize(st), "plan sync");
    int32_t h_meta[8] = {};
    cudaMemcpy(h_meta, d_meta, 16 * 4, cudaMemcpyDeviceToHost);
    for (int c = 0; c < 4; ++c) active_cats[c] = h_meta[c];
    std::printf("adaptive groups MT1/MT4/MT8/tile128 = %d/%d/%d/%d tasks=%d\n",
                active_cats[0], active_cats[1], active_cats[2], active_cats[3], h_meta[4]);
    if (active_cats[0] <= 0 || active_cats[1] <= 0 || active_cats[2] <= 0) {
        std::fprintf(stderr, "FAIL: routing did not populate all BF16 categories\n");
        return 1;
    }

    // Variant A: adaptive per-category launches, one final partial reduce.
    cudaMemsetAsync(d_acc, 0, (size_t)T * L * 4, st);
    for (int cat = 0; cat < 4; ++cat) {
        int ng = active_cats[cat];
        if (ng <= 0) continue;
        int mt1 = cat == 0 ? 1 : (cat == 1 ? 4 : 8);
        int mt2 = cat == 0 ? 8 : (cat == 1 ? 4 : 8);
        int mode = cat == 3 ? 3 : 0;
        nc_mxfp4_experts_gpu_grouped(d_lat, d_groups + (size_t)cat * cap_groups, ng,
                                     d_task_tok, d_task_wt, d_inter, d_acc, L, I, clamp_scale,
                                     st, false, false, mt1, nullptr, nullptr, 0, 0, mode, 1);
        nc_mxfp4_experts_gpu_grouped(d_lat, d_groups + (size_t)cat * cap_groups, ng,
                                     d_task_tok, d_task_wt, d_inter, d_acc, L, I, clamp_scale,
                                     st, false, false, mt2, d_part, nullptr, 0, 0, mode, 2);
    }
    nc_mxfp4_w2_partial_reduce_external(d_part, d_token, K, d_acc, T, L, st);
    ck(cudaStreamSynchronize(st), "adaptive sync");
    std::vector<float> got((size_t)T * L);
    cudaMemcpy(got.data(), d_acc, got.size() * 4, cudaMemcpyDeviceToHost);

    // Variant B: reference rank-wide MT8 launch over all groups concatenated.
    std::vector<GpuExpertGroup> h_groups;
    std::vector<GpuExpertGroup> h_cat((size_t)4 * cap_groups);
    cudaMemcpy(h_cat.data(), d_groups, h_cat.size() * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost);
    for (int cat = 0; cat < 4; ++cat)
        for (int j = 0; j < active_cats[cat]; ++j)
            h_groups.push_back(h_cat[(size_t)cat * cap_groups + j]);
    GpuExpertGroup* d_all = nullptr;
    ck(cudaMalloc(&d_all, h_groups.size() * sizeof(GpuExpertGroup)), "all groups");
    cudaMemcpy(d_all, h_groups.data(), h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemsetAsync(d_acc, 0, (size_t)T * L * 4, st);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_all, (int)h_groups.size(), d_task_tok, d_task_wt,
                                 d_inter, d_acc, L, I, clamp_scale, st, false, false, 8,
                                 d_part, d_token, K, T, 0, 3);
    ck(cudaStreamSynchronize(st), "ref sync");
    std::vector<float> ref((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc, ref.size() * 4, cudaMemcpyDeviceToHost);
    int diffs = 0;
    double max_err = 0.0;
    int first_t = -1, first_l = -1;
    for (int t = 0; t < T; ++t) {
        for (int l = 0; l < L; ++l) {
            uint32_t a, b;
            std::memcpy(&a, &got[(size_t)t * L + l], 4);
            std::memcpy(&b, &ref[(size_t)t * L + l], 4);
            if (a != b) {
                if (diffs == 0) { first_t = t; first_l = l; }
                ++diffs;
                double d = std::fabs((double)got[(size_t)t * L + l] - (double)ref[(size_t)t * L + l]);
                if (d > max_err) max_err = d;
            }
        }
    }
    std::printf("adaptive vs MT8: diffs=%d max_abs=%.9g first=%d,%d\n", diffs, max_err, first_t, first_l);
    if (diffs != 0) {
        std::fprintf(stderr, "FAIL: adaptive geometry changed expert output bits\n");
        return 1;
    }
    std::printf("nc_adaptive_dispatch_test: PASS (bitwise parity)\n");
    return 0;
}
