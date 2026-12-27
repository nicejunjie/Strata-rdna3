// [claude 12-27] kv_shared_send: runs of one card's shared K/V pool into other runs of the other card's (and of the same card's), some layers, the cells, the
// keys or both: exactly those bytes arrive and no other byte of the pool changes.  Exits 0 when all match, 77 with fewer than two cards.
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
int main() {
#if !__has_include("strata/core/geometry_selected.hpp")
    std::printf("not in this build\n");
    return 77;
#else
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 2) { std::printf("needs two cards\n"); return 77; }
    strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    g.n_head /= 2; g.n_head_kv /= 2;   // one card of a pair
    const int64_t L = 5, UNIT = 256, RUNS = 24;
    strata::core::KvSharedPool P[2];
    std::vector<uint8_t> was[2];
    uint8_t* stage[2] = {nullptr, nullptr};
    std::mt19937_64 rng(5);
    int bad = 0;
    auto ck = [](bool ok, const char* w) { if (!ok) { std::fprintf(stderr, "failed: %s\n", w); std::exit(2); } };
    uint64_t run = 0;
    for (int r = 0; r < 2; ++r) {
        ck(cudaSetDevice(r) == cudaSuccess, "device");
        ck(strata::core::kv_shared_open(g, L, UNIT * RUNS, UNIT * RUNS, false, P[r]), "open");
        run = 0;
        for (const auto& a : P[r].arrays) run += a.second * UNIT;
        ck(cudaMalloc((void**) &stage[r], 4 * run) == cudaSuccess, "stage");
        was[r].resize(run * RUNS);
        for (size_t i = 0; i + 8 <= was[r].size(); i += 8) { const uint64_t x = rng(); __builtin_memcpy(&was[r][i], &x, 8); }
        uint64_t at = 0;
        for (const auto& a : P[r].arrays) { ck(cudaMemcpy(P[r].range->base() + a.first, was[r].data() + at, a.second * UNIT * RUNS, cudaMemcpyHostToDevice) == cudaSuccess, "fill"); at += a.second * UNIT * RUNS; }
    }
    const int32_t from[4] = {3, 9, 4, 17};
    int32_t to[4] = {20, 1, 8, 2};
    struct Case { int s, d; int64_t lo, hi; bool cells, keys; };
    for (const Case c : {Case{0, 1, 0, L, true, true}, Case{1, 0, 2, L, true, false}, Case{0, 1, 0, 3, false, true}, Case{1, 1, 1, 4, true, true}, Case{1, 0, 0, 1, true, true}}) {
        const auto t0 = std::chrono::steady_clock::now();
        ck(strata::core::kv_shared_send(P[c.s], c.s, P[c.d], c.d, UNIT, from, to, 4, c.lo, c.hi, c.cells, c.keys, stage[c.s], stage[c.d]), "send");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        uint64_t at = 0;   // the same on the host copies
        for (size_t a = 0; a < P[0].arrays.size(); ++a) {
            const uint64_t w = P[0].arrays[a].second * UNIT;
            const int64_t l = (int64_t) a / 5;
            if (l >= c.lo && l < c.hi && (a % 5 == 4 ? c.keys : c.cells))
                for (int i = 0; i < 4; ++i) std::copy_n(was[c.s].data() + at + from[i] * w, w, was[c.d].data() + at + to[i] * w);
            at += w * RUNS;
        }
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            std::vector<uint8_t> got(was[r].size());
            at = 0;
            for (const auto& a : P[r].arrays) { ck(cudaMemcpy(got.data() + at, P[r].range->base() + a.first, a.second * UNIT * RUNS, cudaMemcpyDeviceToHost) == cudaSuccess, "read"); at += a.second * UNIT * RUNS; }
            if (got != was[r]) { ++bad; std::printf("  DIFFERS on card %d\n", r); }
        }
        std::printf("card %d -> %d, layers %lld..%lld%s%s: %.2f ms\n", c.s, c.d, (long long) c.lo, (long long) c.hi - 1, c.cells ? ", cells" : "", c.keys ? ", keys" : "", ms);
    }
    std::printf(bad == 0 ? "kv_shared_send: ok\n" : "kv_shared_send: %d differ\n", bad);
    return bad == 0 ? 0 : 1;
#endif
}
