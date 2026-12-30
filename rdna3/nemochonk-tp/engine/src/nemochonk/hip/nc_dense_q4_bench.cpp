// Phase 8 standalone Dense Q4 benchmark and correctness check.
// Uses actual NemoChonk per-rank production tensor dimensions, synthetic
// packed Q4 weights/INT8 activation images with deterministic data, and compares
// every v2 tile geometry bit-for-bit against the Phase 7 64x32 kernel.
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static uint16_t f2bf16_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__global__ void k_mem_read_bw(const uint4* __restrict__ p, size_t n, uint32_t* out) {
    uint32_t s = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(p + i);
        s ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if ((threadIdx.x & 31) == 0) atomicXor(out + (blockIdx.x & 63), s);
}

struct Shape {
    const char* name;
    int N;
    int K;
};

static const Shape kShapes[] = {
    {"gdp_fused_in", 9264, 3072},
    {"dsa_fused_in", 2692, 3072},
    {"dense_w1", 6144, 3072},
    {"dense_w2", 3072, 6144},
    {"shared_w1", 2048, 3072},
    {"shared_w2", 3072, 2048},
    {"down_proj", 768, 3072},
    {"up_proj", 3072, 768},
    {"gate", 512, 3072},
};
static const int kNumShapes = (int)(sizeof(kShapes) / sizeof(kShapes[0]));

static const char* kVariantNames[] = {"0_old64x32", "1_64x32", "2_64x64",
                                      "3_128x32", "4_128x64", "5_128x128", "6_64x128",
                                      "7_64x128_b2", "8_128x64_b2", "9_64x64_b2"};
static constexpr int kNumVariants = 10;

struct Bufs {
    uint8_t* q = nullptr;
    __nv_bfloat16* sc = nullptr;
    __nv_bfloat16* A = nullptr;
    __nv_bfloat16* C = nullptr;
    uint8_t* act = nullptr;
    size_t act_bytes = 0;
    void release() {
        if (q) cudaFree(q);
        if (sc) cudaFree(sc);
        if (A) cudaFree(A);
        if (C) cudaFree(C);
        if (act) cudaFree(act);
        q = nullptr; sc = nullptr; A = nullptr; C = nullptr; act = nullptr;
    }
};

static Bufs make_bufs(int M, int N, int K, uint32_t seed) {
    Bufs b;
    const int KB = K >> 7;
    ck(cudaMalloc(&b.q, (size_t)N * (size_t)(K >> 1)), "q");
    ck(cudaMalloc(&b.sc, (size_t)N * (size_t)KB * 2), "sc");
    ck(cudaMalloc(&b.A, (size_t)M * (size_t)K * 2), "A");
    ck(cudaMalloc(&b.C, (size_t)M * (size_t)N * 2), "C");
    b.act_bytes = (size_t)M * (size_t)K + (size_t)M * (size_t)KB * 4u + 256u;
    ck(cudaMalloc(&b.act, b.act_bytes), "act");

    std::vector<uint8_t> hq((size_t)N * (size_t)(K >> 1));
    uint64_t s = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (auto& v : hq) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = (uint8_t)(s >> 56);
    }
    std::vector<uint16_t> hs((size_t)N * (size_t)KB);
    for (size_t i = 0; i < hs.size(); ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const float mag = 0.003f + 0.0005f * (float)((s >> 56) % 17);
        hs[i] = f2bf16_host(mag);
    }
    std::vector<uint16_t> ha((size_t)M * (size_t)K);
    for (size_t i = 0; i < ha.size(); ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const float v = ((float)((s >> 52) & 0xffu) - 127.5f) * 0.01f;
        ha[i] = f2bf16_host(v);
    }
    ck(cudaMemcpy(b.q, hq.data(), hq.size(), cudaMemcpyHostToDevice), "q h2d");
    ck(cudaMemcpy(b.sc, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice), "sc h2d");
    ck(cudaMemcpy(b.A, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), "A h2d");
    return b;
}

static void run_variant(Bufs& b, int M, int N, int K, int variant, cudaStream_t stream) {
    nc_q4_prefill_set_variant(variant);
    NcLinearWeight W{};
    W.N = N; W.K = K; W.qtype = NcQuantType::BF16; W.is_q4 = true;
    W.q4_q = b.q; W.q4_sc = b.sc;
    nc_q4_linear(b.A, W, b.C, M, b.act, stream, nullptr, false);
}

static float time_variant(Bufs& b, int M, int N, int K, int variant,
                          cudaStream_t stream, int iters) {
    for (int i = 0; i < 2; ++i) run_variant(b, M, N, K, variant, stream);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev0");
    ck(cudaEventCreate(&e1), "ev1");
    ck(cudaEventRecord(e0, stream), "rec0");
    for (int i = 0; i < iters; ++i) run_variant(b, M, N, K, variant, stream);
    ck(cudaEventRecord(e1, stream), "rec1");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / (float)iters;
}

static int check_variants(int M, int N, int K, int* bad_total) {
    Bufs b = make_bufs(M, N, K, 0x5eedu + (uint32_t)N + (uint32_t)M);
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    const size_t nout = (size_t)M * (size_t)N;
    std::vector<uint16_t> ref(nout);
    run_variant(b, M, N, K, 0, stream);
    ck(cudaStreamSynchronize(stream), "sync ref");
    ck(cudaMemcpy(ref.data(), b.C, nout * 2, cudaMemcpyDeviceToHost), "ref out");
    int bad = 0;
    for (int v = 1; v < kNumVariants; ++v) {
        run_variant(b, M, N, K, v, stream);
        ck(cudaStreamSynchronize(stream), "sync var");
        std::vector<uint16_t> out(nout);
        ck(cudaMemcpy(out.data(), b.C, nout * 2, cudaMemcpyDeviceToHost), "var out");
        size_t mism = 0, first = 0;
        for (size_t i = 0; i < nout; ++i) {
            if (out[i] != ref[i]) {
                if (!mism) first = i;
                ++mism;
            }
        }
        if (mism) {
            ++bad;
            std::fprintf(stderr, "CHECK FAIL M=%d N=%d K=%d variant=%d mismatches=%zu first=%zu ref=%04x got=%04x\n",
                         M, N, K, v, mism, first, ref[first], out[first]);
        }
    }
    if (bad_total) *bad_total += bad;
    cudaStreamDestroy(stream);
    b.release();
    return bad;
}

static double measure_read_bw(cudaStream_t stream) {
    const size_t bytes = 512ull << 20;
    const size_t n = bytes / 16;
    uint4* p = nullptr;
    uint32_t* out = nullptr;
    ck(cudaMalloc(&p, bytes), "bw p");
    ck(cudaMalloc(&out, 64 * 4), "bw out");
    ck(cudaMemset(p, 0x5a, bytes), "bw init");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 2; ++i) k_mem_read_bw<<<64 * 32, 256, 0, stream>>>(p, n, out);
    cudaEventRecord(e0, stream);
    const int iters = 10;
    for (int i = 0; i < iters; ++i) k_mem_read_bw<<<64 * 32, 256, 0, stream>>>(p, n, out);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaFree(p); cudaFree(out);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return (double)bytes * iters / (ms * 1e-3) / 1e9;
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s [--check] [--iters N] [--m 4096] [--decode] [--json PATH]\n", argv0);
}

int main(int argc, char** argv) {
    bool check_only = false, do_decode = false;
    int iters = 12;
    int M = 4096;
    const char* json_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--check")) check_only = true;
        else if (!std::strcmp(argv[i], "--decode")) do_decode = true;
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--m") && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json_path = argv[++i];
        else { usage(argv[0]); return 2; }
    }
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_dense_q4_bench: skipped (not gfx1100/gfx1101/gfx1103)\n");
        return 0;
    }
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    if (check_only) {
        int bad = 0;
        check_variants(37, 2692, 3072, &bad);
        check_variants(129, 9264, 3072, &bad);
        check_variants(257, 768, 3072, &bad);
        check_variants(65, 512, 768, &bad);
        // all-zero and single-nonzero activations are handled by the same tile
        // path; explicitly checking a partial-N/partial-M tile exercises tails.
        std::printf("dense_q4_check: %s (%d failing variant checks)\n", bad == 0 ? "PASS" : "FAIL", bad);
        cudaStreamDestroy(stream);
        return bad == 0 ? 0 : 1;
    }

    std::string json = "[\n";
    bool first_row = true;
    auto emit = [&](const std::string& row) {
        if (!first_row) json += ",\n";
        first_row = false;
        json += row;
    };

    for (int si = 0; si < kNumShapes; ++si) {
        const Shape& sh = kShapes[si];
        Bufs b = make_bufs(M, sh.N, sh.K, 1234u + (uint32_t)si);
        float ms[kNumVariants] = {};
        bool ok[kNumVariants] = {};
        for (int v = 0; v < kNumVariants; ++v) ms[v] = time_variant(b, M, sh.N, sh.K, v, stream, iters);
        // Bitwise output check against old kernel for the timed shape.
        const size_t nout = (size_t)M * (size_t)sh.N;
        std::vector<uint16_t> ref(nout), out(nout);
        run_variant(b, M, sh.N, sh.K, 0, stream);
        ck(cudaStreamSynchronize(stream), "sync ref");
        ck(cudaMemcpy(ref.data(), b.C, nout * 2, cudaMemcpyDeviceToHost), "ref");
        for (int v = 1; v < kNumVariants; ++v) {
            run_variant(b, M, sh.N, sh.K, v, stream);
            ck(cudaStreamSynchronize(stream), "sync v");
            ck(cudaMemcpy(out.data(), b.C, nout * 2, cudaMemcpyDeviceToHost), "out");
            ok[v] = (std::memcmp(ref.data(), out.data(), nout * 2) == 0);
        }
        const double flops = 2.0 * (double)M * (double)sh.N * (double)sh.K;
        std::printf("PREFILL shape=%s M=%d N=%d K=%d variant=%s bitwise=%d us=%.1f tflops=%.2f speedup=%.3f\n",
                    sh.name, M, sh.N, sh.K, kVariantNames[0], 1, ms[0] * 1000.0, flops / (ms[0] * 1e-3) / 1e12, 1.0);
        for (int v = 1; v < kNumVariants; ++v) {
            std::printf("PREFILL shape=%s M=%d N=%d K=%d variant=%s bitwise=%d us=%.1f tflops=%.2f speedup=%.3f\n",
                        sh.name, M, sh.N, sh.K, kVariantNames[v], ok[v] ? 1 : 0, ms[v] * 1000.0,
                        flops / (ms[v] * 1e-3) / 1e12, ms[0] / ms[v]);
        }
        emit("{\"kind\":\"prefill\",\"shape\":\"" + std::string(sh.name) + "\",\"M\":" + std::to_string(M) +
             ",\"N\":" + std::to_string(sh.N) + ",\"K\":" + std::to_string(sh.K) + ",\"runs\":[");
        for (int v = 0; v < kNumVariants; ++v) {
            if (v) json += ",";
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "{\"variant\":%d,\"name\":\"%s\",\"bitwise\":%d,\"us\":%.2f,\"tflops\":%.4f,\"speedup\":%.4f}",
                v, kVariantNames[v], (v == 0 || ok[v]) ? 1 : 0, ms[v] * 1000.0,
                flops / (ms[v] * 1e-3) / 1e12, ms[0] / ms[v]);
            json += buf;
        }
        json += "]}";
        b.release();
        (void)sh;
    }

    if (do_decode) {
        const double peak_bw = measure_read_bw(stream);
        std::printf("MEMORY_BW read_only_gbps=%.1f\n", peak_bw);
        emit("{\"kind\":\"memory_bw\",\"read_only_gbps\":" + std::to_string(peak_bw) + "}");
        for (int si = 0; si < kNumShapes; ++si) {
            const Shape& sh = kShapes[si];
            Bufs b = make_bufs(1, sh.N, sh.K, 777u + (uint32_t)si);
            nc_q4_prefill_set_variant(0);
            float ms = time_variant(b, 1, sh.N, sh.K, 0, stream, std::max(iters * 4, 64));
            const double wbytes = (double)sh.N * (sh.K / 2) + (double)sh.N * (sh.K / 128) * 2.0;
            const double gbps = wbytes / (ms * 1e-3) / 1e9;
            std::printf("DECODE shape=%s N=%d K=%d us=%.2f weight_bytes=%.0f weight_gbps=%.1f pct_peak=%.1f\n",
                        sh.name, sh.N, sh.K, ms * 1000.0, wbytes, gbps, 100.0 * gbps / peak_bw);
            emit("{\"kind\":\"decode\",\"shape\":\"" + std::string(sh.name) + "\",\"N\":" +
                 std::to_string(sh.N) + ",\"K\":" + std::to_string(sh.K) + ",\"us\":" +
                 std::to_string(ms * 1000.0) + ",\"weight_bytes\":" + std::to_string(wbytes) +
                 ",\"weight_gbps\":" + std::to_string(gbps) + ",\"pct_peak\":" +
                 std::to_string(100.0 * gbps / peak_bw) + "}");
            b.release();
        }
    }
    json += "\n]\n";
    if (json_path) {
        FILE* f = std::fopen(json_path, "wb");
        if (f) { std::fwrite(json.data(), 1, json.size(), f); std::fclose(f); }
    }
    cudaStreamDestroy(stream);
    return 0;
}
