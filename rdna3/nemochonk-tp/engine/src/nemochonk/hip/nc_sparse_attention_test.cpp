// Phase 7 standalone sparse indexer/top-k/WMMA-attention microbenchmark + correctness test.
// Uses real NemoChonk TP2 geometry: 8 local query heads, head_dim=256, GQA/MQA KV=1,
// indexer 4 heads x 128 dims, topk=2048, BF16 KV. Compares the scalar Strata
// reference attention against the native gfx1100 WMMA kernel and validates indexer
// scores, deterministic top-k tie breaking and causal padding.
#include "nc_kernels.cuh"
#include "cuda_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
static uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static void set_env_bool(const char* key, bool value) {
#ifdef _WIN32
    _putenv_s(key, value ? "1" : "0");
#else
    setenv(key, value ? "1" : "0", 1);
#endif
}
static void set_env_str(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

static int test_topk_ties() {
    const int N = 256, T = 64, TOPK = 32;
    std::vector<float> h((size_t)T * N);
    const float vals[8] = {-INFINITY, -2.0f, -1.0f, 0.0f, 1.0f, 1.0f, 2.0f, 3.0f};
    uint32_t s = 1234567u;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < N; ++j) {
            s = s * 1664525u + 1013904223u;
            if (j <= t) h[(size_t)t * N + j] = vals[(s >> 24) & 7u];
            else h[(size_t)t * N + j] = NAN; // must be ignored by causal boundary
        }
    }
    float* ds = nullptr;
    int32_t* dout = nullptr;
    ck(cudaMalloc(&ds, h.size() * 4), "tie scores");
    ck(cudaMalloc(&dout, (size_t)T * TOPK * 4), "tie out");
    ck(cudaMemcpy(ds, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "tie h2d");
    nc_dsa_select_scores(ds, N, T, TOPK, 0, dout, 0);
    ck(cudaGetLastError(), "select ties launch");
    ck(cudaDeviceSynchronize(), "select ties sync");
    std::vector<int32_t> out((size_t)T * TOPK);
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "tie d2h");
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int kv = t + 1;
        std::vector<int32_t> exp(TOPK, -1);
        if (kv <= TOPK) {
            for (int i = 0; i < kv; ++i) exp[TOPK - kv + i] = i;
        } else {
            std::vector<int32_t> ids((size_t)kv);
            std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                const float va = h[(size_t)t * N + a], vb = h[(size_t)t * N + b];
                if (va != vb) return va > vb;
                return a < b;
            });
            ids.resize(TOPK);
            std::sort(ids.begin(), ids.end());
            exp = ids;
        }
        for (int i = 0; i < TOPK; ++i) {
            if (out[(size_t)t * TOPK + i] != exp[i]) {
                if (bad < 8)
                    std::fprintf(stderr, "topk tie mismatch row=%d i=%d got=%d exp=%d\n",
                                 t, i, out[(size_t)t * TOPK + i], exp[i]);
                ++bad;
            }
        }
    }
    cudaFree(ds); cudaFree(dout);
    if (bad) { std::fprintf(stderr, "topk tie/causal test: FAIL bad=%d\n", bad); return 1; }
    std::printf("[PASS] top-k ties, -inf, causal mask, padding (%d rows)\n", T);
    return 0;
}

static int test_indexer() {
    const int N = 9200, T = 8, NH = 4, D = 128, TOPK = 2048, POS = 4000;
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<uint16_t> qk((size_t)T * NH * D), wk((size_t)T * NH), kk((size_t)N * D);
    for (auto& x : qk) x = f2bf(nd(rng));
    for (auto& x : wk) x = f2bf(nd(rng));
    for (auto& x : kk) x = f2bf(nd(rng));
    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float* dsc = nullptr;
    float* dsc_ref = nullptr;
    int32_t* dout = nullptr;
    ck(cudaMalloc(&dq, qk.size() * 2), "idx q"); ck(cudaMalloc(&dw, wk.size() * 2), "idx w");
    ck(cudaMalloc(&dk, kk.size() * 2), "idx k");
    ck(cudaMalloc(&dsc, (size_t)T * (POS + T) * 4), "idx scores");
    ck(cudaMalloc(&dsc_ref, (size_t)T * (POS + T) * 4), "idx ref scores");
    ck(cudaMalloc(&dout, (size_t)T * TOPK * 4), "idx topk");
    ck(cudaMemcpy(dq, qk.data(), qk.size() * 2, cudaMemcpyHostToDevice), "q h2d");
    ck(cudaMemcpy(dw, wk.data(), wk.size() * 2, cudaMemcpyHostToDevice), "w h2d");
    ck(cudaMemcpy(dk, kk.data(), kk.size() * 2, cudaMemcpyHostToDevice), "k h2d");
    set_env_bool("STRATA_NC_IDX_REF", false);
    nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                        (const __nv_bfloat16*)dk, dsc, dout, POS, T, NH, D, TOPK,
                        0, nullptr, false, false, nullptr, 0);
    ck(cudaGetLastError(), "indexer launch");
    ck(cudaDeviceSynchronize(), "indexer sync");
    set_env_bool("STRATA_NC_IDX_REF", true);
    nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                        (const __nv_bfloat16*)dk, dsc_ref, dout, POS, T, NH, D, TOPK,
                        0, nullptr, false, true, nullptr, 0);
    ck(cudaGetLastError(), "indexer ref launch");
    ck(cudaDeviceSynchronize(), "indexer ref sync");
    set_env_bool("STRATA_NC_IDX_REF", false);
    const int max_kv = POS + T;
    std::vector<float> sc((size_t)T * max_kv);
    std::vector<float> sc_ref((size_t)T * max_kv);
    std::vector<int32_t> out((size_t)T * TOPK);
    ck(cudaMemcpy(sc.data(), dsc, sc.size() * 4, cudaMemcpyDeviceToHost), "scores d2h");
    ck(cudaMemcpy(sc_ref.data(), dsc_ref, sc_ref.size() * 4, cudaMemcpyDeviceToHost), "ref scores d2h");
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "topk d2h");
    set_env_bool("STRATA_NC_IDX_Q2", true);
    nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                        (const __nv_bfloat16*)dk, dsc, dout, POS, T, NH, D, TOPK,
                        0, nullptr, false, true, nullptr, 0);
    ck(cudaGetLastError(), "indexer q2 launch");
    ck(cudaDeviceSynchronize(), "indexer q2 sync");
    set_env_bool("STRATA_NC_IDX_Q2", false);
    std::vector<float> sc_q2((size_t)T * max_kv);
    ck(cudaMemcpy(sc_q2.data(), dsc, sc_q2.size() * 4, cudaMemcpyDeviceToHost), "q2 scores d2h");
    int score_bits_bad = 0, q2_bits_bad = 0;
    for (int t = 0; t < T; ++t) {
        const int last = POS + t;
        for (int j = 0; j <= last; ++j) {
            const float a = sc[(size_t)t * max_kv + j];
            const float b = sc_ref[(size_t)t * max_kv + j];
            const float c = sc_q2[(size_t)t * max_kv + j];
            uint32_t ua, ub, uc;
            std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4); std::memcpy(&uc, &c, 4);
            if (ua != ub) ++score_bits_bad;
            if (uc != ub) ++q2_bits_bad;
        }
    }
    const float w_scale = 1.0f / std::sqrt((float)(D * NH));
    double max_err = 0.0;
    int selected_bad = 0, order_bad = 0;
    for (int t = 0; t < T; ++t) {
        const int last = POS + t;
        std::vector<double> ref((size_t)last + 1);
        for (int j = 0; j <= last; ++j) {
            double tot = 0.0;
            for (int h = 0; h < NH; ++h) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double)bf2f(qk[(size_t)(t * NH + h) * D + d]) *
                           (double)bf2f(kk[(size_t)j * D + d]);
                tot += (double)(bf2f(wk[(size_t)t * NH + h]) * w_scale) * std::max(0.0, dot);
            }
            ref[(size_t)j] = tot;
            const float got = sc[(size_t)t * max_kv + j];
            max_err = std::max(max_err, std::fabs((double)got - tot));
        }
        std::vector<int32_t> ids((size_t)last + 1);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
            if (ref[(size_t)a] != ref[(size_t)b]) return ref[(size_t)a] > ref[(size_t)b];
            return a < b;
        });
        ids.resize(TOPK);
        std::sort(ids.begin(), ids.end());
        for (int i = 0; i < TOPK; ++i) {
            const int32_t g = out[(size_t)t * TOPK + i];
            if (g != ids[(size_t)i]) {
                if (selected_bad < 8)
                    std::fprintf(stderr, "indexer selection mismatch row=%d i=%d got=%d exp=%d\n",
                                 t, i, g, ids[(size_t)i]);
                ++selected_bad;
            }
            if (i && g <= out[(size_t)t * TOPK + i - 1]) ++order_bad;
        }
    }
    // Phase 10: exact T=1 long-context indexer dispatch across all CTA shapes.
    // Reference scores use the original 8-key/128-thread scorer at POS=9000.
    const int POS1 = 9000, T1 = 1, max_kv1 = POS1 + T1;
    set_env_str("STRATA_NC_IDX_Q2", "0");
    set_env_bool("STRATA_NC_IDX_REF", true);
    set_env_str("STRATA_NC_IDX_KPG", "0");
    nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                        (const __nv_bfloat16*)dk, dsc_ref, dout, POS1, T1, NH, D, TOPK,
                        0, nullptr, false, true, nullptr, 0);
    ck(cudaGetLastError(), "indexer t1 ref launch");
    ck(cudaDeviceSynchronize(), "indexer t1 ref sync");
    std::vector<float> t1_ref((size_t)max_kv1), t1_got((size_t)max_kv1);
    ck(cudaMemcpy(t1_ref.data(), dsc_ref, t1_ref.size() * 4, cudaMemcpyDeviceToHost), "t1 ref d2h");
    int kpg_bits_bad = 0;
    cudaEvent_t ke0, ke1;
    cudaEventCreate(&ke0); cudaEventCreate(&ke1);
    const int kpgs[] = {2, 4, 8, 16, 32};
    for (int kpg : kpgs) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%d", kpg);
        set_env_str("STRATA_NC_IDX_KPG", buf);
        set_env_bool("STRATA_NC_IDX_REF", false);
        nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                            (const __nv_bfloat16*)dk, dsc, dout, POS1, T1, NH, D, TOPK,
                            0, nullptr, false, true, nullptr, 0);
        ck(cudaGetLastError(), "indexer t1 kpg launch");
        ck(cudaDeviceSynchronize(), "indexer t1 kpg sync");
        ck(cudaMemcpy(t1_got.data(), dsc, t1_got.size() * 4, cudaMemcpyDeviceToHost), "t1 got d2h");
        int bad_this = 0;
        for (int j = 0; j < max_kv1; ++j) {
            uint32_t a, b;
            std::memcpy(&a, &t1_got[(size_t)j], 4);
            std::memcpy(&b, &t1_ref[(size_t)j], 4);
            if (a != b) ++bad_this;
        }
        kpg_bits_bad += bad_this;
        const int RIDX = 20;
        cudaEventRecord(ke0, 0);
        for (int rep = 0; rep < RIDX; ++rep)
            nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                                (const __nv_bfloat16*)dk, dsc, dout, POS1, T1, NH, D, TOPK,
                                0, nullptr, false, true, nullptr, 0);
        cudaEventRecord(ke1, 0);
        cudaEventSynchronize(ke1);
        float kms = 0.0f;
        cudaEventElapsedTime(&kms, ke0, ke1);
        std::printf("[CHECK] T=1 N=%d kpg=%d grid_keys=%d bit_mismatches=%d latency_us=%.2f\n",
                    max_kv1, kpg, kpg * 16, bad_this, (double)kms * 1000.0 / RIDX);
    }
    cudaEventDestroy(ke0); cudaEventDestroy(ke1);
    set_env_str("STRATA_NC_IDX_KPG", "0");
    set_env_bool("STRATA_NC_IDX_REF", false);

    // Timing microbench for the BF16 indexer score + radix selection on realistic width.
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int REPS = 5;
    cudaEventRecord(e0, 0);
    for (int r = 0; r < REPS; ++r)
        nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw,
                            (const __nv_bfloat16*)dk, dsc, dout, POS, T, NH, D, TOPK,
                            0, nullptr, false, false, nullptr, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dsc_ref); cudaFree(dout);
    std::printf("[BENCH] BF16 indexer N=%d T=%d topk=%d: %.3f ms/call; max |score-double ref|=%.3e\n",
                max_kv, T, TOPK, (double)ms / REPS, max_err);
    std::printf("[CHECK] indexer score bitwise mismatches vs old scorer: h4=%d q2=%d\n",
                score_bits_bad, q2_bits_bad);
    if (selected_bad || order_bad || score_bits_bad || q2_bits_bad || kpg_bits_bad || max_err > 0.25) {
        std::fprintf(stderr, "indexer test: FAIL selected_bad=%d order_bad=%d score_bits_bad=%d q2_bits_bad=%d kpg_bits_bad=%d max_err=%.4g\n",
                     selected_bad, order_bad, score_bits_bad, q2_bits_bad, kpg_bits_bad, max_err);
        return 1;
    }
    std::printf("[PASS] indexer scores/selection (selected=%d, order_bad=%d, bits_bad=%d)\n",
                selected_bad, order_bad, score_bits_bad);
    return 0;
}

static int check_attention_case(int T, int N, int TOPK, int pos_start, bool dense,
                                const char* label) {
    constexpr int NH = 8, HD = 256;
    std::mt19937 rng(777u + T + N);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int q_elems = T * NH * HD;
    std::vector<uint16_t> qh((size_t)q_elems), kh((size_t)N * HD), vh((size_t)N * HD);
    for (auto& x : qh) x = f2bf(nd(rng));
    for (auto& x : kh) x = f2bf(nd(rng));
    for (auto& x : vh) x = f2bf(nd(rng));
    std::vector<int32_t> idx((size_t)T * TOPK, -1);
    if (!dense) {
        for (int t = 0; t < T; ++t) {
            const int valid = std::min(TOPK, std::min(N, pos_start + t + 1));
            for (int i = 0; i < valid; ++i) {
                int v = (t * 37 + i * 13 + (i / 17)) % std::min(N, pos_start + t + 1);
                if (v < 0) v = 0;
                if (i > 3 && (i % 97) == 0) v = idx[(size_t)t * TOPK + i - 1]; // repeated KV id
                idx[(size_t)t * TOPK + i] = v;
            }
            // irregular mask: scatter a few -1 holes without changing selected ids
            for (int i = 7; i < valid; i += 113) idx[(size_t)t * TOPK + i] = -1;
        }
    }
    __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dref = nullptr, *dw = nullptr, *dw2 = nullptr;
    int32_t* didx = nullptr;
    ck(cudaMalloc(&dq, (size_t)q_elems * 2), "q"); ck(cudaMalloc(&dk, (size_t)N * HD * 2), "k");
    ck(cudaMalloc(&dv, (size_t)N * HD * 2), "v"); ck(cudaMalloc(&dref, (size_t)q_elems * 2), "ref");
    ck(cudaMalloc(&dw, (size_t)q_elems * 2), "wmma"); ck(cudaMalloc(&dw2, (size_t)q_elems * 2), "wmma2");
    ck(cudaMalloc(&didx, (dense ? 1 : (size_t)T * TOPK) * 4), "idx");
    ck(cudaMemcpy(dq, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice), "q h2d");
    ck(cudaMemcpy(dk, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice), "k h2d");
    ck(cudaMemcpy(dv, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice), "v h2d");
    if (!dense) ck(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice), "idx h2d");
    const int max_splits = 32;
    float *spo = nullptr, *spm = nullptr;
    ck(cudaMalloc(&spo, (size_t)T * NH * max_splits * 256 * 4), "split o");
    ck(cudaMalloc(&spm, (size_t)T * NH * max_splits * 2 * 4), "split m");
    set_env_bool("STRATA_NC_ATTN_WMMA", false);
    nc_mqa_attention(dq, dk, dv, dense ? nullptr : didx, TOPK, dref, spo, spm,
                     pos_start, T, NH, HD, 0, nullptr, NcKvType::BF16, false, nullptr);
    ck(cudaGetLastError(), "attn ref launch");
    ck(cudaDeviceSynchronize(), "attn ref sync");
    set_env_bool("STRATA_NC_ATTN_WMMA", true);
    nc_mqa_attention(dq, dk, dv, dense ? nullptr : didx, TOPK, dw, spo, spm,
                     pos_start, T, NH, HD, 0, nullptr, NcKvType::BF16, false, nullptr);
    ck(cudaGetLastError(), "attn wmma launch");
    ck(cudaDeviceSynchronize(), "attn wmma sync");
    nc_mqa_attention(dq, dk, dv, dense ? nullptr : didx, TOPK, dw2, spo, spm,
                     pos_start, T, NH, HD, 0, nullptr, NcKvType::BF16, false, nullptr);
    ck(cudaGetLastError(), "attn wmma repeat launch");
    ck(cudaDeviceSynchronize(), "attn wmma repeat sync");
    std::vector<uint16_t> href((size_t)q_elems), hw((size_t)q_elems), hw2((size_t)q_elems);
    ck(cudaMemcpy(href.data(), dref, href.size() * 2, cudaMemcpyDeviceToHost), "ref d2h");
    ck(cudaMemcpy(hw.data(), dw, hw.size() * 2, cudaMemcpyDeviceToHost), "wmma d2h");
    ck(cudaMemcpy(hw2.data(), dw2, hw2.size() * 2, cudaMemcpyDeviceToHost), "wmma2 d2h");
    set_env_bool("STRATA_NC_ATTN_WMMA", false);
    double max_abs = 0.0, mean = 0.0, refmax = 0.0;
    int nonfinite = 0, nondet = 0;
    for (size_t i = 0; i < href.size(); ++i) {
        const float a = bf2f(href[i]), b = bf2f(hw[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        max_abs = std::max(max_abs, (double)std::fabs(a - b));
        refmax = std::max(refmax, (double)std::fabs(a));
        mean += std::fabs(a - b);
        if (hw[i] != hw2[i]) ++nondet;
    }
    mean /= (double)href.size();
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dref); cudaFree(dw); cudaFree(dw2);
    cudaFree(didx); cudaFree(spo); cudaFree(spm);
    std::printf("[ATTN] %-24s T=%d N=%d topk=%d dense=%d refmax=%.3f maxabs=%.4g meanabs=%.4g nondet=%d nonfinite=%d\n",
                label, T, N, TOPK, dense ? 1 : 0, refmax, max_abs, mean, nondet, nonfinite);
    // BF16 output rounding plus FP32 reduction-order differences against scalar reference.
    if (nonfinite || nondet || max_abs > 0.125 || mean > 0.01) {
        std::fprintf(stderr, "attention case %s FAIL\n", label);
        return 1;
    }
    return 0;
}

static int check_attention_q8_case() {
    constexpr int T = 32, N = 2048, NH = 8, HD = 256, TOPK = 2048, POS = 1024;
    std::mt19937 rng(20261099u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const int q_elems = T * NH * HD;
    std::vector<uint16_t> qh((size_t)q_elems), kh((size_t)N * HD), vh((size_t)N * HD);
    for (auto& x : qh) x = f2bf(nd(rng));
    for (auto& x : kh) x = f2bf(nd(rng));
    for (auto& x : vh) x = f2bf(nd(rng));
    std::vector<int32_t> idx((size_t)T * TOPK, -1);
    for (int t = 0; t < T; ++t) {
        const int valid = std::min(TOPK, POS + t + 1);
        for (int i = 0; i < valid; ++i) {
            int v = (t * 37 + i * 13 + (i / 17)) % valid;
            if (i > 3 && (i % 97) == 0) v = idx[(size_t)t * TOPK + i - 1];
            idx[(size_t)t * TOPK + i] = v;
        }
        for (int i = 7; i < valid; i += 113) idx[(size_t)t * TOPK + i] = -1;
    }
    __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dref = nullptr, *dw = nullptr, *dw2 = nullptr;
    uint8_t *kq = nullptr, *vq = nullptr;
    int32_t* didx = nullptr;
    ck(cudaMalloc(&dq, (size_t)q_elems * 2), "q8 q"); ck(cudaMalloc(&dk, (size_t)N * HD * 2), "q8 k");
    ck(cudaMalloc(&dv, (size_t)N * HD * 2), "q8 v"); ck(cudaMalloc(&dref, (size_t)q_elems * 2), "q8 ref");
    ck(cudaMalloc(&dw, (size_t)q_elems * 2), "q8 wmma"); ck(cudaMalloc(&dw2, (size_t)q_elems * 2), "q8 wmma2");
    ck(cudaMalloc(&kq, (size_t)N * 272), "q8 kcache"); ck(cudaMalloc(&vq, (size_t)N * 272), "q8 vcache");
    ck(cudaMalloc(&didx, idx.size() * 4), "q8 idx");
    ck(cudaMemcpy(dq, qh.data(), qh.size() * 2, cudaMemcpyHostToDevice), "q8 q h2d");
    ck(cudaMemcpy(dk, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice), "q8 k h2d");
    ck(cudaMemcpy(dv, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice), "q8 v h2d");
    ck(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice), "q8 idx h2d");
    nc_kv_cache_append(dk, dv, kq, vq, 0, N, HD, 0, NcKvType::Q8_0, nullptr);
    ck(cudaGetLastError(), "q8 cache append launch");
    ck(cudaDeviceSynchronize(), "q8 cache append sync");
    float *spo = nullptr, *spm = nullptr;
    ck(cudaMalloc(&spo, (size_t)T * NH * 32 * 256 * 4), "q8 split o");
    ck(cudaMalloc(&spm, (size_t)T * NH * 32 * 2 * 4), "q8 split m");
    set_env_bool("STRATA_NC_ATTN_WMMA", false);
    nc_mqa_attention(dq, kq, vq, didx, TOPK, dref, spo, spm,
                     POS, T, NH, HD, 0, nullptr, NcKvType::Q8_0, false, nullptr);
    ck(cudaGetLastError(), "q8 attn ref launch");
    ck(cudaDeviceSynchronize(), "q8 attn ref sync");
    set_env_bool("STRATA_NC_ATTN_WMMA", true);
    set_env_bool("STRATA_NC_ATTN_WMMA_Q8", true);
    nc_mqa_attention(dq, kq, vq, didx, TOPK, dw, spo, spm,
                     POS, T, NH, HD, 0, nullptr, NcKvType::Q8_0, false, nullptr);
    ck(cudaGetLastError(), "q8 attn wmma launch");
    ck(cudaDeviceSynchronize(), "q8 attn wmma sync");
    nc_mqa_attention(dq, kq, vq, didx, TOPK, dw2, spo, spm,
                     POS, T, NH, HD, 0, nullptr, NcKvType::Q8_0, false, nullptr);
    ck(cudaGetLastError(), "q8 attn repeat launch");
    ck(cudaDeviceSynchronize(), "q8 attn repeat sync");
    std::vector<uint16_t> href((size_t)q_elems), hw((size_t)q_elems), hw2((size_t)q_elems);
    ck(cudaMemcpy(href.data(), dref, href.size() * 2, cudaMemcpyDeviceToHost), "q8 ref d2h");
    ck(cudaMemcpy(hw.data(), dw, hw.size() * 2, cudaMemcpyDeviceToHost), "q8 wmma d2h");
    ck(cudaMemcpy(hw2.data(), dw2, hw2.size() * 2, cudaMemcpyDeviceToHost), "q8 wmma2 d2h");
    set_env_bool("STRATA_NC_ATTN_WMMA", false);
    set_env_bool("STRATA_NC_ATTN_WMMA_Q8", false);
    double max_abs = 0.0, mean = 0.0, refmax = 0.0;
    int nonfinite = 0, nondet = 0;
    for (size_t i = 0; i < href.size(); ++i) {
        const float a = bf2f(href[i]), b = bf2f(hw[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) ++nonfinite;
        max_abs = std::max(max_abs, (double)std::fabs(a - b));
        refmax = std::max(refmax, (double)std::fabs(a));
        mean += std::fabs(a - b);
        if (hw[i] != hw2[i]) ++nondet;
    }
    mean /= (double)href.size();
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dref); cudaFree(dw); cudaFree(dw2);
    cudaFree(kq); cudaFree(vq); cudaFree(didx); cudaFree(spo); cudaFree(spm);
    std::printf("[ATTN] %-24s T=%d N=%d topk=%d dense=%d refmax=%.3f maxabs=%.4g meanabs=%.4g nondet=%d nonfinite=%d\n",
                "q8_wmma_sparse", T, N, TOPK, 0, refmax, max_abs, mean, nondet, nonfinite);
    if (nonfinite || nondet || max_abs > 0.125 || mean > 0.01) {
        std::fprintf(stderr, "attention case q8_wmma_sparse FAIL\n");
        return 1;
    }
    return 0;
}

static void bench_attention() {
    constexpr int T = 64, N = 4096, NH = 8, HD = 256, TOPK = 2048;
    std::mt19937 rng(99u);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    const size_t qn = (size_t)T * NH * HD, kn = (size_t)N * HD;
    std::vector<uint16_t> qh(qn), kh(kn), vh(kn);
    for (auto& x : qh) x = f2bf(ud(rng) * 0.35f);
    for (auto& x : kh) x = f2bf(ud(rng) * 0.35f);
    for (auto& x : vh) x = f2bf(ud(rng) * 0.35f);
    std::vector<int32_t> idx((size_t)T * TOPK);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < TOPK; ++i) idx[(size_t)t * TOPK + i] = (t * 53 + i * 7) % N;
    __nv_bfloat16 *dq, *dk, *dv, *dout;
    uint8_t* kq8 = nullptr; uint8_t* vq8 = nullptr;
    int32_t* didx;
    ck(cudaMalloc(&dq, qn * 2), "bq"); ck(cudaMalloc(&dk, kn * 2), "bk");
    ck(cudaMalloc(&dv, kn * 2), "bv"); ck(cudaMalloc(&dout, qn * 2), "bo");
    ck(cudaMalloc(&kq8, kn / HD * 272), "bkq"); ck(cudaMalloc(&vq8, kn / HD * 272), "bvq");
    ck(cudaMalloc(&didx, idx.size() * 4), "bidx");
    ck(cudaMemcpy(dq, qh.data(), qn * 2, cudaMemcpyHostToDevice), "bqh");
    ck(cudaMemcpy(dk, kh.data(), kn * 2, cudaMemcpyHostToDevice), "bkh");
    ck(cudaMemcpy(dv, vh.data(), kn * 2, cudaMemcpyHostToDevice), "bvh");
    ck(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice), "bidxh");
    nc_kv_cache_append(dk, dv, kq8, vq8, 0, N, HD, 0, NcKvType::Q8_0, nullptr);
    ck(cudaGetLastError(), "bench q8 append");
    ck(cudaDeviceSynchronize(), "bench q8 append sync");
    float *spo = nullptr, *spm = nullptr;
    ck(cudaMalloc(&spo, 1), "noop"); // n_splits=1 for T=64; valid pointer not read
    (void)spm;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int REPS = 10;
    const char* labels[4] = {"scalar_bf16", "wmma_bf16", "scalar_q8", "wmma_q8"};
    for (int which = 0; which < 4; ++which) {
        const bool q8 = which >= 2;
        set_env_bool("STRATA_NC_ATTN_WMMA", (which & 1) == 1);
        set_env_bool("STRATA_NC_ATTN_WMMA_Q8", (which & 1) == 1);
        const void* kp = q8 ? static_cast<const void*>(kq8) : static_cast<const void*>(dk);
        const void* vp = q8 ? static_cast<const void*>(vq8) : static_cast<const void*>(dv);
        const NcKvType kt = q8 ? NcKvType::Q8_0 : NcKvType::BF16;
        nc_mqa_attention(dq, kp, vp, didx, TOPK, dout, spo, nullptr,
                         1024, T, NH, HD, 0, nullptr, kt, false, nullptr);
        ck(cudaDeviceSynchronize(), "bench warmup");
        cudaEventRecord(e0, 0);
        for (int r = 0; r < REPS; ++r)
            nc_mqa_attention(dq, kp, vp, didx, TOPK, dout, spo, nullptr,
                             1024, T, NH, HD, 0, nullptr, kt, false, nullptr);
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("[BENCH] attention %-11s T=%d topk=%d: %.3f ms/call\n",
                    labels[which], T, TOPK, (double)ms / REPS);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(didx); cudaFree(spo);
    cudaFree(kq8); cudaFree(vq8);
}

int main() {
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_sparse_attention_test: skipped (not gfx11)\n");
        return 0;
    }
    int fail = 0;
    fail |= test_topk_ties();
    fail |= test_indexer();
    fail |= check_attention_case(17, 256, 2048, 120, true, "dense_partial_tile");
    fail |= check_attention_case(32, 2048, 2048, 1024, false, "sparse_irregular_repeat");
    fail |= check_attention_case(8, 128, 64, 40, false, "small_fallback");
    fail |= check_attention_q8_case();
    bench_attention();
    if (fail) {
        std::fprintf(stderr, "nc_sparse_attention_test: FAIL\n");
        return 1;
    }
    std::printf("nc_sparse_attention_test: PASS\n");
    return 0;
}
