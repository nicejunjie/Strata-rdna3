// Isolated TP2 large-payload all-reduce stress test with known expected sums.
// Catches the peer-copy / in-place-add read-write race when streams overlap.
#include "nc_tp_allreduce.hpp"
#include "cuda_runtime.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 80;
    const int N = argc > 2 ? std::atoi(argv[2]) : 196608; // 768 KiB f32, production latent shape
    const size_t bytes = (size_t)N * sizeof(float);
    if (N <= 0 || N % 16 != 0 || bytes > (32ull << 20)) {
        std::fprintf(stderr, "invalid N\n");
        return 2;
    }
    std::string err;
    NcTpAllReduce ar;
    if (!ar.init({0, 1}, err, bytes)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    cudaStream_t s[2] = {nullptr, nullptr};
    float* d_buf[2] = {nullptr, nullptr};
    float* d_peer_expected[2] = {nullptr, nullptr}; // unused, keeps sizing explicit
    float* h_src[2] = {nullptr, nullptr};
    float* h_out[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set device");
        check(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking), "stream create");
        check(cudaMalloc(&d_buf[r], bytes), "buffer malloc");
        check(cudaMallocHost((void**)&h_src[r], bytes), "src host");
        check(cudaMallocHost((void**)&h_out[r], bytes), "out host");
        std::memset(h_src[r], 0, bytes);
        std::memset(h_out[r], 0, bytes);
    }
    (void)d_peer_expected;
    std::mt19937 rng(1234567);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    int bad = 0;
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < N; ++i) {
                // Distinct rank patterns; corruption from overwritten source is obvious.
                const float v = std::floor(dist(rng) * 4.0f) * 0.25f + (float)(it % 7) * 0.125f;
                h_src[r][i] = (r == 0) ? v : (v * 0.5f - 1.25f);
            }
        }
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set device");
            check(cudaMemcpyAsync(d_buf[r], h_src[r], bytes, cudaMemcpyHostToDevice, s[r]), "H2D");
        }
        float* ptrs[2] = {d_buf[0], d_buf[1]};
        ar.allreduce_large_f32(ptrs, N, s);
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set device");
            check(cudaMemcpyAsync(h_out[r], d_buf[r], bytes, cudaMemcpyDeviceToHost, s[r]), "D2H");
            check(cudaStreamSynchronize(s[r]), "sync");
        }
        for (int i = 0; i < N; ++i) {
            const float expct = h_src[0][i] + h_src[1][i];
            if (h_out[0][i] != expct || h_out[1][i] != expct) {
                if (bad < 8) {
                    std::fprintf(stderr, "FAIL it=%d i=%d a=%g b=%g exp=%g got0=%.9g got1=%.9g\n",
                                 it, i, h_src[0][i], h_src[1][i], expct, h_out[0][i], h_out[1][i]);
                }
                ++bad;
            }
        }
        if ((it + 1) % 20 == 0) std::fprintf(stderr, "iter %d bad=%d\n", it + 1, bad);
    }
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaStreamDestroy(s[r]);
        cudaFree(d_buf[r]);
        cudaFreeHost(h_src[r]);
        cudaFreeHost(h_out[r]);
    }
    ar.destroy();
    std::printf("TP2 large AR stress: iters=%d N=%d bad=%d\n", iters, N, bad);
    return bad == 0 ? 0 : 1;
}
