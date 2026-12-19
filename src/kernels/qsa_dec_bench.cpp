// [claude] decode-window QSA selection cost at a long context: block scores and top-k exactly as verify.cpp's
// idx_select launches them (no active block count, capacity --max-context), timed separately.
// Usage: qsa_dec_bench [ctx=262144] [rows=3] [reps=50] [capacity=262144]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/layer.hpp"   // STRATA_QSA_DPF_LAYOUT

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <thread>
#include <chrono>

namespace k = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 262144;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 3;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 50;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : 262144;
    const float outl = argc > 6 ? (float) std::atof(argv[6]) : 1.f;   // [claude qsasplit] outlier channels 0-3 (real keys have them)
    const float sig = argc > 5 ? (float) std::atof(argv[5]) : 0.5f;   // [claude qsasplit] key signal (smaller: a longer DPF list)
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / 4 + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dir(128), pooled((size_t) (max_blocks * 128)), dead(128), q((size_t) (nq * 512));
    for (auto& x : dir) x = nd(rng);
    for (int64_t b = 0; b < max_blocks; ++b) {
        const float a = nd(rng);
        for (int d = 0; d < 128; ++d) pooled[(size_t) (b * 128 + d)] = (sig * a * dir[d] + nd(rng)) * (d < 4 ? outl : 1.f);
    }
    for (auto& x : dead) x = nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int d = 0; d < 512; ++d) q[(size_t) (i * 512 + d)] = 0.2f * dir[d % 128] + 0.1f * nd(rng);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    float *d_pooled, *d_dead, *d_q, *sc;
    int32_t *d_steps, *ids;
    ck(cudaMalloc(&d_pooled, pooled.size() * 4), "m"); ck(cudaMemcpy(d_pooled, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMalloc(&d_dead, 512), "m"); ck(cudaMemcpy(d_dead, dead.data(), 512, cudaMemcpyHostToDevice), "u");
    ck(cudaMalloc(&d_q, q.size() * 4), "m"); ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMalloc(&d_steps, steps.size() * 4), "m"); ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "u");
    ck(cudaMalloc(&sc, (size_t) (nq * max_blocks) * 4), "m");
    ck(cudaMalloc(&ids, (size_t) (nq * cap) * 4), "m");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    if (std::getenv("PFSEL")) {   // [claude 12-13] the prompt selection: the pre-filter against scores_tc + topk (active count), timed
        const int64_t active = (ctx) / 4 + 1;
        int32_t* ids2; ck(cudaMalloc(&ids2, (size_t) (nq * cap) * 4), "m");
        auto ref = [&] {
            if (!k::qsa_block_scores_tc(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc, st, active))
                k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc, st, active);
            k::qsa_block_topk(sc, d_steps, nq, max_blocks, cap, s, ids, st, active);
        };
        // PFPREV=1: before each timed call, the previous 256 positions' call (this layer's previous batch, for STRATA_PFSEL_SUBSET);
        // PFPREV=2: the same with unrelated queries (a poor subset: still the same ids)
        const int prevm = std::getenv("PFPREV") ? std::atoi(std::getenv("PFPREV")) : 0;
        std::vector<int32_t> sp(steps);
        for (int64_t i = 0; i < nq; ++i) {
            int32_t* x = sp.data() + i * k::kStepCount;
            const int64_t pos = ctx - 2 * nq + i;
            x[k::kStepPos] = (int32_t) pos; x[k::kStepNKv] = (int32_t) (pos + 1); x[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
            x[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
        }
        std::vector<float> q2(q.size());
        for (auto& v : q2) v = nd(rng);
        int32_t* d_sp; float* d_q2; int32_t* ids3; float* sc3;
        ck(cudaMalloc(&d_sp, sp.size() * 4), "m"); ck(cudaMemcpy(d_sp, sp.data(), sp.size() * 4, cudaMemcpyHostToDevice), "u");
        ck(cudaMalloc(&d_q2, q2.size() * 4), "m"); ck(cudaMemcpy(d_q2, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice), "u");
        ck(cudaMalloc(&ids3, (size_t) (nq * cap) * 4), "m"); ck(cudaMalloc(&sc3, (size_t) (nq * max_blocks) * 4), "m");
        auto prev = [&] { if (prevm) k::qsa_block_select_prefilter(d_pooled, d_dead, prevm == 2 ? d_q2 : d_q, d_sp, nq, max_blocks, cap, s, sc3, ids3, st,
                                                                    (ctx - nq) / 4 + 1); };
        auto pf = [&] { return k::qsa_block_select_prefilter(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, cap, s, sc, ids2, st, active); };
        ref(); prev(); if (!pf()) { std::printf("prefilter: declined\n"); return 0; }
        ck(cudaStreamSynchronize(st), "sync");
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto timeit = [&](auto f) { float tot = 0; for (int r = 0; r < reps; ++r) { prev(); cudaEventRecord(e0, st); f(); cudaEventRecord(e1, st);
                                      cudaEventSynchronize(e1); float y = 0; cudaEventElapsedTime(&y, e0, e1); tot += y; } return 1e3f * tot / reps; };
        const float tr = timeit(ref);
        std::vector<int32_t> h1((size_t) (nq * cap)), h2((size_t) (nq * cap));
        ck(cudaMemcpy(h1.data(), ids, h1.size() * 4, cudaMemcpyDeviceToHost), "d");
        const float tp = timeit(pf);
        ck(cudaMemcpy(h2.data(), ids2, h2.size() * 4, cudaMemcpyDeviceToHost), "d");
        int64_t diff = 0; for (size_t i = 0; i < h1.size(); ++i) diff += h1[i] != h2[i];
        std::printf("pfsel ctx %lld q %lld: ref %.1f us, prefilter %.1f us, ids %s (%lld differ)\n", (long long) ctx, (long long) nq, tr, tp,
                    diff == 0 ? "IDENTICAL" : "DIFFER", (long long) diff);
        if (std::getenv("STRATA_PFSEL_TIMING")) { std::fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(21)); }
        return diff == 0 ? 0 : 1;
    }
    auto scores = [&] { k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc, st); };
    auto topk = [&] { k::qsa_block_topk(sc, d_steps, nq, max_blocks, cap, s, ids, st); };
    for (int w = 0; w < 3; ++w) { scores(); topk(); }
    ck(cudaStreamSynchronize(st), "sync");
    cudaEvent_t a0, a1, a2;
    cudaEventCreate(&a0); cudaEventCreate(&a1); cudaEventCreate(&a2);
    float ms_s = 0, ms_t = 0;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a0, st); scores(); cudaEventRecord(a1, st); topk(); cudaEventRecord(a2, st);
        cudaEventSynchronize(a2);
        float x = 0, y = 0;
        cudaEventElapsedTime(&x, a0, a1); cudaEventElapsedTime(&y, a1, a2);
        ms_s += x; ms_t += y;
    }
    ms_s /= reps; ms_t /= reps;
    const double gb = (double) (ctx / 4 + 1) * 512.0 / 1e9;
    std::vector<int32_t> h((size_t) (nq * cap));
    ck(cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost), "d");
    unsigned long long x = 1469598103934665603ull;
    for (auto v : h) x = (x ^ (uint32_t) v) * 1099511628211ull;
    std::printf("ctx %lld rows %lld: scores %.1f us (%.0f GB/s of keys), topk %.1f us, ids hash %016llx\n", (long long) ctx,
                (long long) nq, 1e3 * ms_s, gb / (ms_s / 1e3), 1e3 * ms_t, x);
#if STRATA_QSA_DPF_LAYOUT
    {   // [claude qsasplit] DPF: the decode selection with the int8 pre-filter; the same ids as above, timed per call
        uint8_t* shadow; int32_t *list, *ctl, *epoch, *hist, *ids2; uint32_t* bits; float *L, *sc2;
        ck(cudaMalloc(&shadow, (size_t) max_blocks * 144), "m"); ck(cudaMemset(shadow, 0, (size_t) max_blocks * 144), "z");
        ck(cudaMalloc(&list, (size_t) max_blocks * 4), "m"); ck(cudaMalloc(&ctl, 16), "m"); ck(cudaMemset(ctl, 0, 16), "z");
        ck(cudaMalloc(&epoch, 4), "m"); const int32_t one = 1; ck(cudaMemcpy(epoch, &one, 4, cudaMemcpyHostToDevice), "u");
        ck(cudaMalloc(&bits, (size_t) k::qsa_dpf_bits_words(max_blocks) * 4), "m"); ck(cudaMalloc(&L, k::kQsaDpfLFloats * 4), "m");
        ck(cudaMalloc(&hist, (size_t) 8 * 65536 * 4), "m"); ck(cudaMemset(hist, 0, (size_t) 8 * 65536 * 4), "z");
        ck(cudaMalloc(&sc2, (size_t) (nq * max_blocks) * 4), "m"); ck(cudaMalloc(&ids2, (size_t) (nq * cap) * 4), "m");
        auto dpf = [&] { return k::qsa_decode_select_dpf(d_pooled, d_dead, shadow, d_q, d_steps, nq, max_blocks, cap, s, sc2, ids2, list,
                                                         ctl, epoch, bits, L, hist, st); };
        if (!dpf()) { std::printf("dpf: not available\n"); return 0; }
        for (int w = 0; w < 3; ++w) dpf();
        ck(cudaStreamSynchronize(st), "sync");
        float ms_d = 0;
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(a0, st); dpf(); cudaEventRecord(a1, st); cudaEventSynchronize(a1);
            float y = 0; cudaEventElapsedTime(&y, a0, a1); ms_d += y;
        }
        ms_d /= reps;
        std::vector<int32_t> h2((size_t) (nq * cap)), c4(4);
        ck(cudaMemcpy(h2.data(), ids2, h2.size() * 4, cudaMemcpyDeviceToHost), "d");
        ck(cudaMemcpy(c4.data(), ctl, 16, cudaMemcpyDeviceToHost), "d");
        int64_t diff = 0;
        for (size_t i = 0; i < h.size(); ++i) diff += h[i] != h2[i];
        std::printf("dpf: %.1f us/call, list %d blocks, ids %s (%lld of %zu differ)\n", 1e3 * ms_d, c4[1],
                    diff == 0 ? "IDENTICAL" : "DIFFER", (long long) diff, h.size());
        if (std::getenv("STRATA_DPF_TIMING")) { std::fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(21)); }
    }
#endif
    return 0;
}
