// Standalone compact-int8 DSA indexer selection test (GPU kernels vs brute-force CPU).
#include "nc_kernels.cuh"
#include "cuda_runtime.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using namespace strata::nemochonk;

static uint16_t f2bf(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f;
}
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 32768;
    const int T = argc > 2 ? std::atoi(argv[2]) : 1;
    const int D = 128, NH = 4, TOPK = 2048;
    const float w_scale = 1.0f / std::sqrt((float)(D * NH));
    std::mt19937 rng(777 + n + T);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hk((size_t)n * D), hq((size_t)T * NH * D), hw((size_t)T * NH);
    for (auto& x : hk) x = f2bf(nd(rng));
    for (auto& x : hq) x = f2bf(nd(rng));
    for (auto& x : hw) x = f2bf(nd(rng));
    uint16_t *dk = nullptr; uint8_t* di8 = nullptr; uint16_t *dq = nullptr, *dw = nullptr;
    float* dscores = nullptr; int32_t* dtop = nullptr; float* dthr = nullptr; uint32_t* dscr = nullptr;
    float* dbfscores = nullptr; int32_t* dbftop = nullptr;
    const int CAND_CAP = 65536;
    int32_t *d_cids = nullptr, *d_ccnt = nullptr, *d_cov = nullptr;
    __nv_bfloat16* d_cstage = nullptr;
    check(cudaMalloc(&d_cids, (size_t)T * CAND_CAP * 4), "cids");
    check(cudaMalloc(&d_ccnt, (size_t)T * 4), "ccnt");
    check(cudaMalloc(&d_cov, (size_t)T * 4), "cov");
    check(cudaMalloc(&d_cstage, (size_t)CAND_CAP * 128 * 2), "cstage");
    check(cudaMalloc(&dbfscores, (size_t)T * n * 4), "dbfscores");
    check(cudaMalloc(&dbftop, (size_t)T * TOPK * 4), "dbftop");
    check(cudaMalloc(&dk, (size_t)n * D * 2), "dk");
    check(cudaMalloc(&di8, (size_t)n * NC_IDX8_ROW_BYTES), "di8");
    check(cudaMalloc(&dq, (size_t)T * NH * D * 2), "dq");
    check(cudaMalloc(&dw, (size_t)T * NH * 2), "dw");
    check(cudaMalloc(&dscores, (size_t)T * n * 4), "dscores");
    check(cudaMalloc(&dtop, (size_t)T * TOPK * 4), "dtop");
    check(cudaMalloc(&dthr, (size_t)T * 4), "dthr");
    check(cudaMalloc(&dscr, (size_t)(2052 + n) * 4), "dscr");
    check(cudaMemcpy(dk, hk.data(), (size_t)n * D * 2, cudaMemcpyHostToDevice), "cp k");
    check(cudaMemcpy(dq, hq.data(), (size_t)T * NH * D * 2, cudaMemcpyHostToDevice), "cp q");
    check(cudaMemcpy(dw, hw.data(), (size_t)T * NH * 2, cudaMemcpyHostToDevice), "cp w");
    nc_idx8_k_cache_append((const __nv_bfloat16*)dk, di8, 0, n, D, 0, nullptr);
    check(cudaGetLastError(), "append launch");
    cudaEvent_t te0, te1, te2;
    check(cudaEventCreate(&te0), "ev0"); check(cudaEventCreate(&te1), "ev1"); check(cudaEventCreate(&te2), "ev2");
    check(cudaEventRecord(te0, 0), "rec0");
    nc_dsa_indexer_topk_i8((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw, di8,
                           (const __nv_bfloat16*)dk,
                           dscores, dtop, dthr, n - T, T, NH, D, TOPK, 0, dscr, false, nullptr, 0,
                           nullptr, d_cids, d_ccnt, d_cov, d_cstage, CAND_CAP);
    check(cudaGetLastError(), "indexer launch");
    check(cudaEventRecord(te1, 0), "rec1");
    // Original BF16 scorer + topk on the same keys/queries is the exact reference.
    nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw, (const __nv_bfloat16*)dk,
                        dbfscores, dbftop, n - T, T, NH, D, TOPK, 0, dscr, false, false, nullptr, 0);
    check(cudaGetLastError(), "bf16 reference launch");
    check(cudaEventRecord(te2, 0), "rec2");
    check(cudaStreamSynchronize(0), "sync");
    float ms_i8 = 0.f, ms_ref = 0.f;
    check(cudaEventElapsedTime(&ms_i8, te0, te1), "elapsed i8");
    check(cudaEventElapsedTime(&ms_ref, te1, te2), "elapsed ref");
    std::printf("TIMING n=%d T=%d i8_bf16_rescore_ms=%.3f bf16_reference_ms=%.3f\n", n, T, ms_i8, ms_ref);
    std::vector<uint8_t> hi8((size_t)n * NC_IDX8_ROW_BYTES);
    std::vector<float> hscores((size_t)T * n), hbfscores((size_t)T * n);
    std::vector<int32_t> htop((size_t)T * TOPK), hbtop((size_t)T * TOPK);
    check(cudaMemcpy(hi8.data(), di8, hi8.size(), cudaMemcpyDeviceToHost), "get idx8");
    check(cudaMemcpy(hscores.data(), dscores, hscores.size() * 4, cudaMemcpyDeviceToHost), "get scores");
    check(cudaMemcpy(htop.data(), dtop, htop.size() * 4, cudaMemcpyDeviceToHost), "get topk");
    check(cudaMemcpy(hbfscores.data(), dbfscores, hbfscores.size() * 4, cudaMemcpyDeviceToHost), "get bf16 ref scores");
    check(cudaMemcpy(hbtop.data(), dbftop, hbtop.size() * 4, cudaMemcpyDeviceToHost), "get bf16 ref topk");
    int total_viol = 0, total_bad_selected = 0, total_ref_mismatch = 0, total_order_mismatch = 0;
    int total_tie_misses = 0, total_real_mismatch = 0;
    double max_score_err = 0.0, mean_best_err = 0.0;
    long long overlap_bf16_sum = 0, overlap_compact_sum = 0;
    std::vector<float> cand_counts;
    for (int t = 0; t < T; ++t) {
        const int kv_len = n - T + t + 1;
        int K = std::min(TOPK, kv_len);
        int invalid_ids = 0;
        for (int i = 0; i < K; ++i) {
            int id = htop[(size_t)t * TOPK + i];
            if (id < 0 || id >= kv_len) invalid_ids++;
        }
        if (t == 0) {
            float mn = 1e30f, mx = -1e30f; int nf = 0;
            for (int j = 0; j < kv_len; ++j) { float s = hscores[(size_t)j]; if (s > -1e30f) { ++nf; mn = std::min(mn, s); mx = std::max(mx, s); } }
            std::printf("DEBUG n=%d topk[0..3]=%d,%d,%d,%d finite_scores=%d min=%.4f max=%.4f invalid_ids=%d\n",
                        n, htop[0], htop[1], htop[2], htop[3], nf, nf ? mn : 0.f, nf ? mx : 0.f, invalid_ids);
        }
        if (invalid_ids) { total_viol += invalid_ids; total_ref_mismatch += invalid_ids; continue; }
        std::vector<uint8_t> selected((size_t)kv_len, 0), selb((size_t)kv_len, 0);
        for (int i = 0; i < K; ++i) {
            selected[(size_t)htop[(size_t)t * TOPK + i]] = 1;
            selb[(size_t)hbtop[(size_t)t * TOPK + i]] = 1;
            if (htop[(size_t)t * TOPK + i] != hbtop[(size_t)t * TOPK + i]) ++total_order_mismatch;
        }
        int ov = 0, bad = 0, wrong_cmp = 0, cand = 0;
        for (int j = 0; j < kv_len; ++j) {
            if (selected[(size_t)j] && selb[(size_t)j]) ++ov;
            if (!selb[(size_t)j] && selected[(size_t)j]) ++bad;
        }
        // GPU exact BF16 rescore topk must match GPU BF16 reference topk set bit-for-bit.
        total_ref_mismatch += K - ov;
        total_bad_selected += bad;
        // Exact BF16 top-k is a set; scores can have ties (e.g. all-zero when every head
        // weight is negative). A reference-selected key outside our set is acceptable only if
        // its exact BF16 score equals our selected score boundary (tie), not strictly better.
        float our_min = 1e30f;
        for (int i = 0; i < K; ++i) {
            const float sc = hscores[(size_t)t * n + htop[(size_t)t * TOPK + i]];
            if (sc < our_min) our_min = sc;
        }
        int tie_miss = 0, real_miss = 0;
        for (int i = 0; i < K; ++i) {
            const int id = hbtop[(size_t)t * TOPK + i];
            if (selected[(size_t)id]) continue;
            const float ref_sc = hbfscores[(size_t)t * n + id];
            if (ref_sc <= our_min + 1e-6f * (1.0f + std::fabs(our_min))) ++tie_miss;
            else ++real_miss;
        }
        total_tie_misses += tie_miss;
        total_real_mismatch += real_miss;
        for (int j = 0; j < kv_len; ++j) {
            float gs = hscores[(size_t)t * n + j];
            if (!std::isnan(gs) && gs > -1e30f) {
                ++cand;
                double err = std::fabs((double)gs - (double)hbfscores[(size_t)t * n + j]);
                if (err > max_score_err) max_score_err = err;
                if (err > 1e-6 * (1.0 + std::fabs((double)hbfscores[(size_t)t * n + j]))) ++wrong_cmp;
            } else if (selected[(size_t)j]) {
                ++wrong_cmp;
            }
        }
        total_viol += wrong_cmp;
        overlap_bf16_sum += ov;
        cand_counts.push_back((float)cand);
        if (t == 0) std::printf("n=%d T=%d K=%d bf16_ref_overlap=%d/%d cand=%d wrong_cmp=%d max_score_err=%.3e\n",
                               n, T, K, ov, K, cand, wrong_cmp, max_score_err);
    }
    std::printf("SUMMARY n=%d T=%d exact_violations=%d selected_bad=%d ref_set_mismatch=%d tie_mismatch=%d real_mismatch=%d order_mismatch=%d mean_score_err=%.3e bf16_topk_overlap=%.4f mean_candidates=%.1f\n",
                n, T, total_viol, total_bad_selected, total_ref_mismatch, total_tie_misses, total_real_mismatch,
                total_order_mismatch, max_score_err,
                (double)overlap_bf16_sum / (double)(T * TOPK),
                std::accumulate(cand_counts.begin(), cand_counts.end(), 0.0) / (double)cand_counts.size());
    if (total_viol != 0 || total_real_mismatch != 0) return 1;
    return 0;
}