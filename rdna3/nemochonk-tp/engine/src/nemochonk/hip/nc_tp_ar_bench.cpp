// Isolated TP2 communication microbenchmark: fast mapped-host, large peer DMA, raw peer copy.
#include "nc_tp_allreduce.hpp"
#include "cuda_runtime.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
static double wall_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    const int H = 3072, L = 768;
    const int64_t n_bf16 = H;
    const int64_t n_f32 = L;
    const size_t bytes_bf16 = (size_t)H * 2;
    const size_t bytes_pack = (size_t)L * 4 + (size_t)H * 2;
    const size_t max_payload = std::max(bytes_pack, (size_t)1 << 20);
    std::string err;
    NcTpAllReduce ar;
    if (!ar.init({0, 1}, err, max_payload)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    cudaStream_t s[2] = {nullptr, nullptr};
    float* f32[2] = {nullptr, nullptr};
    __nv_bfloat16* bf16[2] = {nullptr, nullptr};
    void* peer_dst[2] = {nullptr, nullptr};
    cudaEvent_t e0[2] = {nullptr, nullptr}, e1[2] = {nullptr, nullptr};
    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        check(cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking), "stream");
        check(cudaMalloc(&f32[r], (size_t)L * 4), "f32");
        check(cudaMalloc(&bf16[r], bytes_bf16), "bf16");
        check(cudaMalloc(&peer_dst[r], bytes_bf16), "peer_dst");
        check(cudaMemset(f32[r], 0, (size_t)L * 4), "memset f32");
        check(cudaMemset(bf16[r], 0, bytes_bf16), "memset bf16");
        check(cudaEventCreate(&e0[r]), "event0");
        check(cudaEventCreate(&e1[r]), "event1");
    }
    check(cudaSetDevice(0), "set0");
    check(cudaStreamSynchronize(s[0]), "sync0");
    check(cudaSetDevice(1), "set1");
    check(cudaStreamSynchronize(s[1]), "sync1");

    auto print_elapsed = [&](const char* name, double w) {
        float ms[2] = {0, 0};
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            check(cudaStreamSynchronize(s[r]), "sync");
            check(cudaEventElapsedTime(&ms[r], e0[r], e1[r]), "elapsed");
        }
        std::printf("%-28s wall_us=%.2f gpu0_us=%.2f gpu1_us=%.2f\n",
                    name, w * 1000.0 / iters, ms[0] * 1000.0 / iters, ms[1] * 1000.0 / iters);
    };

    // Warm loaded kernels/context before timing.
    for (int i = 0; i < 20; ++i) {
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            ar.launch_fast_bf16(r, bf16[r], n_bf16, s[r]);
        }
    }
    for (int r = 0; r < 2; ++r) check(cudaStreamSynchronize(s[r]), "warm sync");

    // 1. Fast mapped-host BF16 (H=3072) and packed F32+BF16 (latent+shared).
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    double w = wall_ms();
    for (int i = 0; i < iters; ++i)
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            ar.launch_fast_bf16(r, bf16[r], n_bf16, s[r]);
        }
    w = wall_ms() - w;
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    print_elapsed("fast_bf16_H3072", w);

    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    w = wall_ms();
    for (int i = 0; i < iters; ++i)
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            ar.launch_fast_f32_bf16(r, f32[r], n_f32, bf16[r], n_bf16, s[r]);
        }
    w = wall_ms() - w;
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    print_elapsed("fast_f32L768_bf16H3072", w);

    // 2. Raw bidirectional peer DMA of 6 KiB.
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    w = wall_ms();
    for (int i = 0; i < iters; ++i)
        for (int r = 0; r < 2; ++r) {
            check(cudaSetDevice(r), "set");
            check(cudaMemcpyPeerAsync(peer_dst[r], r, bf16[r ^ 1], r ^ 1, bytes_bf16, s[r]), "peer copy");
        }
    w = wall_ms() - w;
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    print_elapsed("peer_dma_bf16_6KiB", w);

    // 3. Large path (peer DMA + add kernel) for BF16 H=3072.
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    w = wall_ms();
    __nv_bfloat16* bptrs[2] = {bf16[0], bf16[1]};
    for (int i = 0; i < iters; ++i) ar.allreduce_large_bf16(bptrs, n_bf16, s);
    w = wall_ms() - w;
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    print_elapsed("large_peerDMA_add_H3072", w);

    // 4. Large path for F32 latent+BF16 shared via two sequential calls.
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e0[r], s[r]), "rec0"); }
    w = wall_ms();
    float* fptrs[2] = {f32[0], f32[1]};
    for (int i = 0; i < iters; ++i) ar.allreduce_large_f32_bf16(fptrs, n_f32, bptrs, n_bf16, s);
    w = wall_ms() - w;
    for (int r = 0; r < 2; ++r) { check(cudaSetDevice(r), "set"); check(cudaEventRecord(e1[r], s[r]), "rec1"); }
    print_elapsed("large_f32L768_bf16H3072", w);

    for (int r = 0; r < 2; ++r) {
        check(cudaSetDevice(r), "set");
        cudaEventDestroy(e0[r]);
        cudaEventDestroy(e1[r]);
        cudaStreamDestroy(s[r]);
        cudaFree(f32[r]);
        cudaFree(bf16[r]);
        cudaFree(peer_dst[r]);
    }
    ar.destroy();
    return 0;
}
