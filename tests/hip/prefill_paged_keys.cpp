// [claude 12-27] The prompt path's indexer keys in the shared K/V pool (QsaIndexerBuffers::key_page): the append writes the same keys into the rows the table
// names, and the block selection - below and above the pre-filter's length - picks the same cells as over keys in order.  Prints both times.  Exits 0 / 1.
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace k = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); } }
template <typename T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc((void**) &d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    return d;
}
template <typename T> static std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
int main() {
#if !__has_include("strata/core/geometry_selected.hpp")
    std::printf("not in this build\n");
    return 77;
#else
    setenv("STRATA_SELECT_WMMA", "1", 1);
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = strata::core::kCompiledGeometry.n_head; s.n_head_kv = strata::core::kCompiledGeometry.n_head_kv;
    int bad = 0;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");
    for (const int64_t ctx : {(int64_t) 16384, (int64_t) 65537, (int64_t) 98301, (int64_t) 262144}) {
        const int64_t T = 2048, B = ctx / 4 + 2, RUN = 256, cap = k::qsa_selection_width(k::kTopkMaxCells, s), nb = 256;
        const int64_t p0 = ctx - T, rowsA = B, rowsB = (B + RUN - 1) / RUN * RUN;
        std::vector<float> keys((size_t) (rowsA * 128)), raw((size_t) (T * 128)), tail(3 * 128), gam(128, 1.0f), q((size_t) (nb * s.idx_n_head * 128));
        for (float& x : keys) x = nd(rng) * 0.6f;
        for (float& x : raw) x = nd(rng);
        for (float& x : tail) x = nd(rng);
        for (float& x : q) x = nd(rng) * 0.6f;
        for (int way = 1; way < 3; ++way) {   // 1: runs of 256 pages in any order (the pool's), 2: every page anywhere
            std::vector<int32_t> tab((size_t) rowsB);
            if (way == 1) {
                std::vector<int32_t> r((size_t) (rowsB / RUN));
                for (size_t i = 0; i < r.size(); ++i) r[i] = (int32_t) i;
                std::shuffle(r.begin(), r.end(), rng);
                for (int64_t i = 0; i < rowsB; ++i) tab[(size_t) i] = r[(size_t) (i / RUN)] * (int32_t) RUN + (int32_t) (i % RUN);
            } else {
                for (int64_t i = 0; i < rowsB; ++i) tab[(size_t) i] = (int32_t) i;
                std::shuffle(tab.begin(), tab.end(), rng);
            }
            std::vector<float> pk((size_t) (rowsB * 128), 7e33f);   // a row that is not a completed block must never be read
            for (int64_t b = 0; b < p0 / 4; ++b) std::copy_n(&keys[(size_t) (b * 128)], 128, &pk[(size_t) (tab[(size_t) b] * 128)]);
            float *dA = up(keys), *dB = up(pk), *dr = up(raw), *dg = up(gam), *dq = up(q);
            const int32_t* dt = up(tab);
            float* sp[2] = {up(std::vector<float>(128, 0.25f)), up(std::vector<float>(128, 0.25f))};
            float* tl[2] = {up(tail), up(tail)};
            int32_t* bp[2] = {up(std::vector<int32_t>(1, 0)), up(std::vector<int32_t>(1, 0))};
            k::QsaIndexerBuffers ib[2] = {{tl[0], sp[0], dA, bp[0]}, {tl[1], sp[1], dB, bp[1]}};
            ib[1].key_page = dt;
            for (int i = 0; i < 2; ++i) k::native_qsa_indexer_append_batch(dr, T, p0, 0, dg, 1e-6f, ib[i], s, ctx + 8, k::rope_scaling(), cs);
            ck(cudaStreamSynchronize(cs), "append");
            long kd = 0;
            {
                const std::vector<float> a = down(dA, keys.size()), b = down(dB, pk.size());
                for (int64_t i = 0; i < ctx / 4; ++i) kd += std::memcmp(&a[(size_t) (i * 128)], &b[(size_t) (tab[(size_t) i] * 128)], 512) != 0;
                kd += std::memcmp(down(tl[0], 384).data(), down(tl[1], 384).data(), 1536) != 0;
                kd += down(bp[0], 1)[0] != down(bp[1], 1)[0];
            }
            std::vector<int32_t> st((size_t) (nb * k::kStepCount));
            for (int64_t i = 0; i < nb; ++i) k::qsa_step_fill(&st[(size_t) (i * k::kStepCount)], ctx - nb + i, s);
            const int32_t* ds = up(st);
            const int64_t active = ctx / 4 + 1, mb = active + 1;
            float* sc = nullptr;
            ck(cudaMalloc((void**) &sc, (size_t) (nb * mb * 4)), "scores");
            int32_t* id[2] = {up(std::vector<int32_t>((size_t) (nb * cap), -1)), up(std::vector<int32_t>((size_t) (nb * cap), -1))};
            bool pf = false;
            double us[2] = {1e30, 1e30};
            for (int rep = 0; rep < 12; ++rep)
                for (int i = 0; i < 2; ++i) {
                    ck(cudaStreamSynchronize(cs), "sync");
                    const auto t0 = std::chrono::steady_clock::now();
                    pf = k::qsa_block_select_prefilter(ib[i].pooled, ib[i].dead, dq, ds, nb, mb, cap, s, sc, id[i], cs, active, ib[i].key_page);
                    if (!pf) {
                        if (!k::qsa_block_scores_tc(ib[i].pooled, ib[i].dead, dq, ds, nb, mb, s, sc, cs, active, ib[i].key_page)) { std::printf("the WMMA scorer does not run here\n"); return 77; }
                        k::qsa_block_topk(sc, ds, nb, mb, cap, s, id[i], cs, active);
                    }
                    ck(cudaStreamSynchronize(cs), "select");
                    us[i] = std::min(us[i], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
            const std::vector<int32_t> a = down(id[0], (size_t) (nb * cap)), b = down(id[1], (size_t) (nb * cap));
            long wd = 0;
            for (int64_t i = 0; i < nb; ++i) wd += std::memcmp(&a[(size_t) (i * cap)], &b[(size_t) (i * cap)], (size_t) st[(size_t) (i * k::kStepCount + k::kStepWidth)] * 4) != 0;
            std::printf("history %lld, %s, %s: %ld keys differ, %ld of %lld queries pick other cells; %.0f us in order, %.0f us by table\n", (long long) ctx,
                        way == 1 ? "runs anywhere" : "pages anywhere", pf ? "pre-filter" : "scores + top-k", kd, wd, (long long) nb, us[0], us[1]);
            bad += kd != 0 || wd != 0;
            for (void* p : {(void*) dA, (void*) dB, (void*) dr, (void*) dg, (void*) dq, (void*) dt, (void*) sp[0], (void*) sp[1], (void*) tl[0], (void*) tl[1], (void*) bp[0],
                            (void*) bp[1], (void*) ds, (void*) sc, (void*) id[0], (void*) id[1]}) cudaFree(p);
        }
    }
    std::printf("%s\n", bad == 0 ? "OK" : "FAILED");
    return bad != 0;
#endif
}
