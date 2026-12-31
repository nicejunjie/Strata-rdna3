// Phase 9 standalone exact Top-K correctness + microbenchmark.
// Compares the adaptive-range hierarchical kernel against both the legacy
// radix kernel (STRATA_NC_TOPK_REF=1) and an independent CPU reference over
// realistic indexer-like score distributions, ties, infinities and lengths
// from short prompts to 32K.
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
static void set_env_bool(const char* key, bool value) {
#ifdef _WIN32
    _putenv_s(key, value ? "1" : "0");
#else
    setenv(key, value ? "1" : "0", 1);
#endif
}
static uint32_t order_key(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
static std::vector<int32_t> cpu_topk(const float* row, int kv, int topk) {
    std::vector<int32_t> out((size_t)topk, -1);
    if (kv <= topk) {
        const int pad = topk - kv;
        for (int i = 0; i < kv; ++i) out[(size_t)pad + i] = i;
        return out;
    }
    std::vector<int32_t> ids((size_t)kv);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        const uint32_t ka = order_key(row[a]), kb = order_key(row[b]);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    ids.resize((size_t)topk);
    std::sort(ids.begin(), ids.end());
    out = ids;
    return out;
}

struct Case {
    const char* name;
    int T;
    int stride;
    int pos_start;
    int topk;
    int mode; // 0 realistic positive, 1 uniform signed, 2 few distinct ties, 3 all equal, 4 constant -inf, 5 mixed infinities/signed zeros
};

static int run_case(const Case& c, bool verbose) {
    std::vector<float> h((size_t)c.T * c.stride, 0.0f);
    std::mt19937 rng(20261229u + (uint32_t)c.mode * 97u + (uint32_t)c.stride);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float vals[12] = {-INFINITY, -100.0f, -3.0f, -1.0f, -0.0f, 0.0f,
                            0.5f, 1.0f, 1.0f, 2.0f, 5.0f, INFINITY};
    for (int t = 0; t < c.T; ++t) {
        const int kv = c.pos_start + t + 1;
        float* row = h.data() + (size_t)t * c.stride;
        for (int j = 0; j < kv; ++j) {
            float v = 0.0f;
            switch (c.mode) {
                case 0: {
                    // Lightning-indexer-like: nonnegative ReLU-weighted sum of 4 dots.
                    float s = 0.0f;
                    for (int hd = 0; hd < 4; ++hd) s += std::fabs(nd(rng)) * (0.2f + 0.1f * hd);
                    v = s;
                    if ((rng() & 63u) == 0u) v = 0.0f;
                    break;
                }
                case 1: v = nd(rng); break;
                case 2: v = vals[(rng() >> 20) % 8u]; break;
                case 3: v = 3.25f; break;
                case 4: v = -INFINITY; break;
                case 5: v = vals[(rng() >> 20) % 12u]; break;
                default: break;
            }
            row[j] = v;
        }
    }
    const int max_kv = c.pos_start + c.T;
    float* ds = nullptr;
    int32_t* dnew = nullptr;
    int32_t* dref = nullptr;
    ck(cudaMalloc(&ds, h.size() * sizeof(float)), "scores");
    ck(cudaMalloc(&dnew, (size_t)c.T * c.topk * sizeof(int32_t)), "new out");
    ck(cudaMalloc(&dref, (size_t)c.T * c.topk * sizeof(int32_t)), "ref out");
    ck(cudaMemcpy(ds, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "scores h2d");
    set_env_bool("STRATA_NC_TOPK_ADAPTIVE", true);
    set_env_bool("STRATA_NC_TOPK_REF", false);
    nc_dsa_select_scores(ds, c.stride, c.T, c.topk, c.pos_start, dnew, 0);
    ck(cudaGetLastError(), "adaptive launch");
    set_env_bool("STRATA_NC_TOPK_ADAPTIVE", false);
    set_env_bool("STRATA_NC_TOPK_REF", true);
    nc_dsa_select_scores(ds, c.stride, c.T, c.topk, c.pos_start, dref, 0);
    ck(cudaGetLastError(), "legacy launch");
    ck(cudaDeviceSynchronize(), "topk sync");
    set_env_bool("STRATA_NC_TOPK_REF", false);
    std::vector<int32_t> got((size_t)c.T * c.topk), old((size_t)c.T * c.topk);
    ck(cudaMemcpy(got.data(), dnew, got.size() * 4, cudaMemcpyDeviceToHost), "new d2h");
    ck(cudaMemcpy(old.data(), dref, old.size() * 4, cudaMemcpyDeviceToHost), "ref d2h");
    int bad_cpu = 0, bad_old = 0;
    for (int t = 0; t < c.T; ++t) {
        const int kv = c.pos_start + t + 1;
        const int stride = ((c.stride + 3) & ~3); // padding not part of row; GPU reads only kv
        (void)stride;
        std::vector<int32_t> exp = cpu_topk(h.data() + (size_t)t * c.stride, kv, c.topk);
        for (int i = 0; i < c.topk; ++i) {
            const int32_t g = got[(size_t)t * c.topk + i];
            const int32_t o = old[(size_t)t * c.topk + i];
            if (g != exp[(size_t)i]) {
                if (bad_cpu < 4 && verbose)
                    std::fprintf(stderr, "  %s row=%d kv=%d i=%d got=%d exp=%d\n",
                                 c.name, t, kv, i, g, exp[(size_t)i]);
                ++bad_cpu;
            }
            if (g != o) ++bad_old;
        }
    }
    cudaFree(ds); cudaFree(dnew); cudaFree(dref);
    std::printf("[%s] topk %-26s T=%d stride=%d pos=%d kvmax=%d topk=%d bad_cpu=%d bad_old=%d\n",
                (bad_cpu == 0 && bad_old == 0) ? "PASS" : "FAIL", c.name, c.T, c.stride,
                c.pos_start, max_kv, c.topk, bad_cpu, bad_old);
    return (bad_cpu == 0 && bad_old == 0) ? 0 : 1;
}

static void bench_suite(int T, int stride, int pos_start, int topk, const char* label) {
    const int max_kv = pos_start + T;
    std::vector<float> h((size_t)T * stride, 0.0f);
    std::mt19937 rng(424242u + (uint32_t)max_kv);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int t = 0; t < T; ++t) {
        const int kv = pos_start + t + 1;
        float* row = h.data() + (size_t)t * stride;
        for (int j = 0; j < kv; ++j) {
            float s = 0.0f;
            for (int hd = 0; hd < 4; ++hd) s += std::fabs(nd(rng)) * (0.2f + 0.1f * hd);
            row[j] = s;
        }
    }
    float* ds = nullptr;
    int32_t* dout = nullptr;
    ck(cudaMalloc(&ds, h.size() * sizeof(float)), "bench scores");
    ck(cudaMalloc(&dout, (size_t)T * topk * sizeof(int32_t)), "bench out");
    ck(cudaMemcpy(ds, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "bench h2d");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int REPS = 40;
    for (int which = 0; which < 2; ++which) {
        set_env_bool("STRATA_NC_TOPK_REF", false);
        set_env_bool("STRATA_NC_TOPK_ADAPTIVE", which == 0);
        nc_dsa_select_scores(ds, stride, T, topk, pos_start, dout, 0);
        ck(cudaDeviceSynchronize(), "warmup");
        cudaEventRecord(e0, 0);
        for (int r = 0; r < REPS; ++r)
            nc_dsa_select_scores(ds, stride, T, topk, pos_start, dout, 0);
        cudaEventRecord(e1, 0);
        ck(cudaDeviceSynchronize(), "bench sync");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("[BENCH] topk %-10s %-8s kvmax=%d T=%d topk=%d: %.2f us/call\n",
                    label, which ? "legacy" : "adaptive", max_kv, T, topk,
                    (double)ms * 1000.0 / REPS);
    }
    set_env_bool("STRATA_NC_TOPK_REF", false);
    set_env_bool("STRATA_NC_TOPK_ADAPTIVE", false);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(ds); cudaFree(dout);
}

int main() {
    int fail = 0;
    std::vector<Case> cases = {
        {"realistic_2k",        32, 2048,  0,    2048, 0},
        {"realistic_4k",        64, 4096,  0,    2048, 0},
        {"realistic_mid_12k",   32, 12288, 0,    2048, 0},
        {"realistic_long_32k",  8,  32768, 0,    2048, 0},
        {"realistic_pos_24k",   32, 32768, 24000 - 31, 2048, 0},
        {"signed_uniform",      64, 8192,  0,    2048, 1},
        {"few_distinct_ties",   64, 4096,  0,    2048, 2},
        {"all_equal",           32, 8192,  0,    2048, 3},
        {"all_neg_inf",         32, 8192,  0,    2048, 4},
        {"mixed_inf_zero",      64, 16384, 0,    2048, 5},
        {"short_topk32",        64, 256,   0,    32,   2},
        {"boundary_exact",      8,  4128,  4096 - 7, 2048, 2},
        {"unaligned_stride",    16, 12289, 0,    2048, 0},
    };
    for (const Case& c : cases) fail |= run_case(c, true);
    bench_suite(32, 12288, 12288 - 32, 2048, "12K");
    bench_suite(32, 24288, 24288 - 32, 2048, "24K");
    bench_suite(32, 32768, 32768 - 32, 2048, "32K");
    if (fail) {
        std::fprintf(stderr, "nc_topk_test: FAIL\n");
        return 1;
    }
    std::printf("nc_topk_test: PASS\n");
    return 0;
}
