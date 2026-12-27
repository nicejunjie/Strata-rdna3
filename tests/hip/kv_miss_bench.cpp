// [claude 12-27] What a window pays for K/V blocks that are not in VRAM: ten QSA layers' kv_stream_resolve_multi over 16 seats of two rows each (512 blocks a row), with a
// set number of blocks a row missing.  The median window, MiB copied and the rate; all hits = the resolve alone.  A measurement, not a check: by hand on an idle card.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
namespace k = strata::kernels;
template <class T> static T* dev(size_t n) { T* p = nullptr; if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) std::exit(77); cudaMemset(p, 0, n * sizeof(T)); return p; }
int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) return 77;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = 1;
    constexpr int L = 10, S = 16, Q = 2, B = 512;
    const int64_t PS = s.page_size, slots = 4096, blocks = 16384, HD = s.head_dim, gr = HD / k::KV_Q8_GROUP;   // a seat: 16K resident cells of a 64K prompt
    const size_t rows = (size_t) (blocks * PS);
    auto pin = [](size_t n) { void* p = nullptr; if (cudaHostAlloc(&p, n, cudaHostAllocPortable) != cudaSuccess) std::exit(77); for (size_t i = 0; i < n; i += 4096) ((char*) p)[i] = 1; return p; };
    static k::KvStreamMap m[L][S];
    static k::QsaAttnPools at[L][S];
    static k::KvHostPools h[L][S];
    for (int l = 0; l < L; ++l) for (int i = 0; i < S; ++i) {
        const size_t r = (size_t) (slots * PS);
        k::KvStreamMap& x = m[l][i];
        x.page_table = dev<int32_t>(blocks); x.slot_block = dev<int32_t>(slots); x.slot_stamp = dev<int32_t>(slots); x.slot_ref = dev<int32_t>(slots); x.ctl = dev<int32_t>(k::kKvCtlInts);
        x.miss_block = dev<int32_t>(slots); x.miss_slot = dev<int32_t>(slots); x.n_blocks = blocks; x.n_slots = slots;
        k::kv_stream_reset(x, nullptr);
        at[l][i].k_q = dev<int8_t>(r * HD); at[l][i].v_q = dev<int8_t>(r * HD); at[l][i].k_scale = dev<uint16_t>(r * gr); at[l][i].v_scale = dev<uint16_t>(r * gr); at[l][i].page_table = x.page_table;
        h[l][i].k_q = (int8_t*) pin(rows * 2 * HD); h[l][i].v_q = (int8_t*) pin(rows * 2 * HD); h[l][i].k_scale = (uint16_t*) pin(rows * 4 * gr); h[l][i].v_scale = (uint16_t*) pin(rows * 4 * gr);
        h[l][i].head_step = 2;
    }
    const int nq = S * Q, cap = (int) (B * PS);
    int32_t *ids = dev<int32_t>((size_t) nq * cap), *steps = dev<int32_t>((size_t) nq * k::kStepCount);
    std::vector<int32_t> hs((size_t) nq * k::kStepCount, 0), hi((size_t) nq * cap);
    for (int q = 0; q < nq; ++q) hs[(size_t) q * k::kStepCount + k::kStepWidth] = cap;
    cudaMemcpy(steps, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    int q0[S], n3[S];
    for (int i = 0; i < S; ++i) { q0[i] = i * Q; n3[i] = Q; }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) return 1;
    std::mt19937 rng(3);
    std::vector<std::vector<int>> now((size_t) nq);   // a row's blocks: its own half of the prompt, so rows name different blocks
    for (int q = 0; q < nq; ++q) { std::vector<int> a((size_t) blocks / Q); for (size_t i = 0; i < a.size(); ++i) a[i] = (int) i + (q % Q) * (int) (blocks / Q); std::shuffle(a.begin(), a.end(), rng); now[(size_t) q] = a; }
    for (const int fresh : {0, 4, 16, 64, 128, 256}) {   // blocks a row that were not named for a long time
        std::vector<double> ms;
        unsigned long long m0 = 0, m1 = 0;
        const int W = 60, warm = 20;
        for (int w = 0; w < W; ++w) {
            for (int q = 0; q < nq; ++q) {
                auto& a = now[(size_t) q];
                std::rotate(a.begin(), a.begin() + fresh, a.end());
                std::vector<int> b(a.begin(), a.begin() + B);
                std::sort(b.begin(), b.end());
                for (int i = 0; i < B; ++i) for (int c = 0; c < PS; ++c) hi[(size_t) q * cap + (size_t) (i * PS + c)] = (int32_t) (b[(size_t) i] * PS + c);
            }
            cudaMemcpy(ids, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice);
            if (w == warm) for (auto& x : m[0]) m0 += k::kv_stream_counters(x).misses;
            cudaStreamSynchronize(cs);
            const auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < L; ++l) for (int i = 0; i < S; i += k::kKvResolveMaxMaps)
                k::kv_stream_resolve_multi(m[l] + i, at[l] + i, h[l] + i, k::kKvInt8, q0 + i, n3 + i, std::min(S - i, (int) k::kKvResolveMaxMaps), ids, steps, cap, s, cs, false);
            if (cudaStreamSynchronize(cs) != cudaSuccess) return 1;
            if (w >= warm) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        bool over = false;
        for (auto& x : m[0]) { const auto c = k::kv_stream_counters(x); m1 += c.misses; over = over || c.overflow; }
        std::sort(ms.begin(), ms.end());
        const double mib = (double) (m1 - m0) / (W - warm) * L * (double) k::kv_block_bytes(s, k::kKvInt8) / 1048576.0, t = ms[ms.size() / 2];
        static double base = 0;
        if (fresh == 0) base = t;
        std::printf("%3d of 512 blocks a row fresh: %6.1f MiB a window, %7.3f ms (p90 %.3f), above all-hits %7.3f ms = %5.1f GB/s%s\n", fresh, mib, t, ms[ms.size() * 9 / 10], t - base,
                    t > base ? mib * 1048576.0 / 1e6 / (t - base) : 0.0, over ? "  OVERFLOW" : "");
    }
    return 0;
}
