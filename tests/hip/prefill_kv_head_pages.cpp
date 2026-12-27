// [claude 12-27] kv_append with one table entry per (page, K/V head), every one-head page anywhere, writes the bytes it writes with one entry a page
// (docs: QsaAttnPools::head_stride).  INT8 K/V; exits 0 / 1.
#include "strata/kernels/kv_q4.hpp"
#include "strata/prefill/kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); } }
template <typename T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc((void**) &d, h.size() * sizeof(T)));
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
int main() {
    int bad = 0;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    for (const int64_t PS : {(int64_t) 4, (int64_t) 64})
        for (const int64_t pos0 : {(int64_t) 0, (int64_t) 101}) {
            const int64_t T = 1000, np = (pos0 + T + PS - 1) / PS + 3, rows = np * 2 * PS;
            std::vector<float> K((size_t) (T * 512)), V(K.size());
            for (float& x : K) x = nd(rng);
            for (float& x : V) x = nd(rng);
            std::vector<int32_t> t1((size_t) np), t2((size_t) (np * 2));
            for (size_t i = 0; i < t1.size(); ++i) t1[i] = (int32_t) i;
            for (size_t i = 0; i < t2.size(); ++i) t2[i] = (int32_t) i;
            std::shuffle(t1.begin(), t1.end(), rng);
            std::shuffle(t2.begin(), t2.end(), rng);
            float *dk = up(K), *dv = up(V);
            const int32_t *d1 = up(t1), *d2 = up(t2);
            std::vector<int8_t> q[2][2];
            std::vector<uint16_t> sc[2][2];
            for (int way = 0; way < 2; ++way) {
                int8_t* p[2];
                uint16_t* c[2];
                for (int a = 0; a < 2; ++a) { p[a] = up(std::vector<int8_t>((size_t) (rows * 256), 0x5a)); c[a] = up(std::vector<uint16_t>((size_t) (rows * 4), 0x5a5a)); }
                strata::prefill::kv_append(dk, dv, T, pos0, way == 0 ? d1 : d2, PS, nullptr, nullptr, p[0], p[1], c[0], c[1], nullptr, nullptr, nullptr, way == 0 ? 0 : (int32_t) np);
                ck(cudaDeviceSynchronize());
                for (int a = 0; a < 2; ++a) {
                    q[way][a].resize((size_t) (rows * 256));
                    sc[way][a].resize((size_t) (rows * 4));
                    ck(cudaMemcpy(q[way][a].data(), p[a], q[way][a].size(), cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(sc[way][a].data(), c[a], sc[way][a].size() * 2, cudaMemcpyDeviceToHost));
                    cudaFree(p[a]); cudaFree(c[a]);
                }
            }
            long diff = 0;
            for (int a = 0; a < 2; ++a)
                for (int64_t h = 0; h < 2; ++h)
                    for (int64_t g = 0; g < np; ++g) {   // the whole pool: the cells not written keep their bytes
                        const int64_t x = (int64_t) t1[(size_t) g] * 2 + h, y = t2[(size_t) (h * np + g)];
                        diff += std::memcmp(&q[0][a][(size_t) (x * PS * 256)], &q[1][a][(size_t) (y * PS * 256)], (size_t) (PS * 256)) != 0;
                        diff += std::memcmp(&sc[0][a][(size_t) (x * PS * 4)], &sc[1][a][(size_t) (y * PS * 4)], (size_t) (PS * 8)) != 0;
                    }
            std::printf("kv_append page %lld pos %lld: %ld of %lld one-head pages differ\n", (long long) PS, (long long) pos0, diff, (long long) (np * 8));
            bad += diff != 0;
            cudaFree(dk); cudaFree(dv);
        }
    std::printf("%s\n", bad == 0 ? "OK" : "FAILED");
    return bad != 0;
}
