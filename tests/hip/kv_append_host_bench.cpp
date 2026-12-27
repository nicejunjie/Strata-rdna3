// [claude 12-27] What a window's K/V appends cost with a second copy of each new cell in pinned host RAM (KvHostPools) against the pool alone: ten QSA layers' launches,
// one card's K/V head, on one stream; the median of many windows, the two in turn.  A measurement, not a check: run it by hand on an idle card.
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace k = strata::kernels;
template <class T> static T* dev(size_t n) { T* p = nullptr; if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) std::exit(77); cudaMemset(p, 0, n * sizeof(T)); return p; }
int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) return 77;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = 1;
    const int64_t PS = s.page_size, pages = 65536, HD = s.head_dim, gr = HD / k::KV_Q8_GROUP;
    constexpr int L = 10, most = 40;
    int8_t *kq[L], *vq[L]; uint16_t *ks[L], *vs[L];
    k::KvHostPools h[L];
    auto pin = [](size_t n) { void* p = nullptr; if (cudaHostAlloc(&p, n, cudaHostAllocPortable) != cudaSuccess) std::exit(77); return p; };
    for (int l = 0; l < L; ++l) {
        const size_t rows = (size_t) (pages * PS);
        kq[l] = dev<int8_t>(rows * HD); vq[l] = dev<int8_t>(rows * HD); ks[l] = dev<uint16_t>(rows * gr); vs[l] = dev<uint16_t>(rows * gr);
        h[l].k_q = (int8_t*) pin(rows * 2 * HD); h[l].v_q = (int8_t*) pin(rows * 2 * HD); h[l].k_scale = (uint16_t*) pin(rows * 4 * gr); h[l].v_scale = (uint16_t*) pin(rows * 4 * gr);
        h[l].head_step = 2;
    }
    std::vector<int32_t> id((size_t) pages);
    for (size_t i = 0; i < id.size(); ++i) id[i] = (int32_t) i;
    int32_t* table = dev<int32_t>((size_t) pages);
    cudaMemcpy(table, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    float *kc = dev<float>((size_t) (most * HD)), *vc = dev<float>((size_t) (most * HD));
    std::vector<float> x((size_t) (most * HD));
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((i * 7919) % 1000) / 500.0f - 1.0f;
    cudaMemcpy(kc, x.data(), x.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(vc, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    int32_t* st = dev<int32_t>((size_t) most * k::kStepCount);
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) return 1;
    for (const int rows : {1, 4, 16, 40}) {
        std::vector<double> ms[2];
        int64_t at = 0;
        for (int w = 0; w < 800; ++w) {
            std::vector<int32_t> hs((size_t) rows * k::kStepCount);
            for (int j = 0; j < rows; ++j) k::qsa_step_fill(hs.data() + j * k::kStepCount, (at + j) % (pages * PS), s);
            at += rows;
            cudaMemcpy(st, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
            const int v = w & 1;
            cudaStreamSynchronize(cs);
            const auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < L; ++l)
                k::kv_append_q8_steps(kq[l], vq[l], ks[l], vs[l], table, st, k::kStepCount, kc, vc, (int) HD, rows, s, cs, v ? &h[l] : nullptr);
            if (cudaStreamSynchronize(cs) != cudaSuccess) return 1;
            if (w >= 100) ms[v].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        for (auto& m : ms) std::sort(m.begin(), m.end());
        std::printf("%2d rows, ten layers: pool %.3f ms, pool and host RAM %.3f ms: %+.3f ms a window (p90 %.3f / %.3f)\n", rows, ms[0][ms[0].size() / 2], ms[1][ms[1].size() / 2],
                    ms[1][ms[1].size() / 2] - ms[0][ms[0].size() / 2], ms[0][ms[0].size() * 9 / 10], ms[1][ms[1].size() * 9 / 10]);
    }
    return 0;
}
