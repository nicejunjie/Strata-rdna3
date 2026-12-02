// [claude] q4tpidle P3/P4: the gfx11 prompt GEMM (strata_pf_gemm_f16_ld, the padded path Gemm::native takes) on row pieces of
// X equals one call on all rows, bit for bit - the TP read out-projects / in-projects in row pieces.  Shapes: the GDN
// out-projection (N 2560, K 6144, X stride 6208) and in-projection rows (N 1024, K 2560), pieces as the engine cuts them.
// Usage: hip_pf_gemm_rows [T ...] (default 4352 15417 17344)
#include "wmma_gemm.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
static uint16_t h(float f) { _Float16 x = (_Float16) f; uint16_t u; std::memcpy(&u, &x, 2); return u; }
int main(int argc, char** argv) {
    std::vector<int64_t> Ts = {4352, 15417, 17344};
    if (argc > 1) { Ts.clear(); for (int i = 1; i < argc; ++i) Ts.push_back(std::atoll(argv[i])); }
    struct Sh { int64_t N, K, ldx; } shapes[] = {{2560, 6144, 6208}, {1024, 2560, 2560}, {2560, 2560, 2560}};
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (const Sh& sh : shapes) for (int64_t T : Ts) {
        std::vector<uint16_t> X((size_t) T * sh.ldx), W((size_t) sh.N * sh.K);
        for (auto& v : X) v = h(nd(rng) * 0.5f); for (auto& v : W) v = h(nd(rng) * 0.05f);
        uint16_t *dX, *dW; float *dY0, *dY1;
        ck(cudaMalloc(&dX, X.size() * 2), "m"); ck(cudaMalloc(&dW, W.size() * 2), "m");
        ck(cudaMalloc(&dY0, (size_t) T * sh.N * 4), "m"); ck(cudaMalloc(&dY1, (size_t) T * sh.N * 4), "m");
        ck(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice), "c"); ck(cudaMemcpy(dW, W.data(), W.size() * 2, cudaMemcpyHostToDevice), "c");
        if (!strata_pf_gemm_f16_ld(dX, sh.ldx, dW, sh.K, dY0, T, sh.N, sh.K, sh.N, 0.f, nullptr)) { std::printf("whole call refused\n"); return 2; }
        // pieces: 4 on a 1024 grid (the engine's piece_ends), plus 2 halves on a 32 grid, plus an odd split
        std::vector<std::vector<int64_t>> cuts = {{T / 4 / 1024 * 1024, T / 2 / 1024 * 1024, 3 * T / 4 / 1024 * 1024}, {T / 2 / 32 * 32}, {64, T - 64}};
        for (auto& c : cuts) {
            ck(cudaMemset(dY1, 0xff, (size_t) T * sh.N * 4), "s");
            int64_t b = 0; bool ok = true;
            std::vector<int64_t> e = c; e.push_back(T);
            for (int64_t x : e) { if (x - b >= 64) ok &= strata_pf_gemm_f16_ld(dX + b * sh.ldx, sh.ldx, dW, sh.K, dY1 + b * sh.N, x - b, sh.N, sh.K, sh.N, 0.f, nullptr); else if (x > b) ok = false; b = x; }
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> a((size_t) T * sh.N), z((size_t) T * sh.N);
            ck(cudaMemcpy(a.data(), dY0, a.size() * 4, cudaMemcpyDeviceToHost), "d"); ck(cudaMemcpy(z.data(), dY1, z.size() * 4, cudaMemcpyDeviceToHost), "d");
            size_t d = 0; for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &z[i], 4) != 0;
            std::printf("N %lld K %lld ldx %lld T %lld pieces %zu: %s, %zu differing of %zu\n", (long long) sh.N, (long long) sh.K, (long long) sh.ldx,
                        (long long) T, e.size(), ok ? "launched" : "REFUSED", d, a.size());
            bad += (d != 0) || !ok;
        }
        cudaFree(dX); cudaFree(dW); cudaFree(dY0); cudaFree(dY1);
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS: row pieces are bit-identical");
    return bad ? 1 : 0;
}
