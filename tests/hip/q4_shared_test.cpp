// HIP regression for the Qwen4 resident route + shared expert. Link against the q4_lite build.
// STRATA_Q4_RSHARED_WMMA=1 STRATA_Q4_SHEXP_ROWS=8 ./hip_q4_shared_test --wmma
// Use --scalar for the default path. Q4S_BENCH=1 adds median HIP event timings.
#include <cstdint>
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/router_top10.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;
constexpr int cols = 8, hidden = 512, width = 2048;
struct W { _Float16 d; int8_t q[32]; };
struct X { _Float16 d, sum; int8_t q[32]; };
static_assert(sizeof(W) == 34 && sizeof(X) == 36);
void check(hipError_t r) {
    if (r != hipSuccess) { std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(r)); std::exit(2); }
}
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "%s failed\n", what); std::exit(2); }
}
template<class T> struct Buffer {
    std::vector<T> host;
    T* p = nullptr;
    explicit Buffer(size_t n) : host(n) { check(hipMalloc(&p, bytes())); }
    ~Buffer() { (void)hipFree(p); }
    size_t bytes() const { return host.size() * sizeof(T); }
    void upload() { check(hipMemcpy(p, host.data(), bytes(), hipMemcpyHostToDevice)); }
    void read() { check(hipMemcpy(host.data(), p, bytes(), hipMemcpyDeviceToHost)); }
    void poison(hipStream_t s) { check(hipMemsetAsync(p, 0xff, bytes(), s)); }
};
struct Output {
    Buffer<float> h{cols * hidden}, gate{cols}, y{cols * width};
    void poison(hipStream_t s) { h.poison(s); gate.poison(s); y.poison(s); }
    void read() { h.read(); gate.read(); y.read(); }
};
struct Counts {
    size_t bad = 0, diff = 0, total = 0;
    void compare(const Buffer<float>& a, const Buffer<float>& b, int n) {
        for (int i = 0; i < n; ++i) {
            bad += !std::isfinite(a.host[i]) || !std::isfinite(b.host[i]);
            diff += std::memcmp(&a.host[i], &b.host[i], sizeof(float)) != 0;
            ++total;
        }
    }
};
}  // namespace

int main(int argc, char** argv) {
    const bool expect_wmma = argc == 2 && std::strcmp(argv[1], "--wmma") == 0;
    require(expect_wmma || (argc == 2 && std::strcmp(argv[1], "--scalar") == 0), "--scalar or --wmma");
    hipStream_t s;
    check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    Buffer<W> wg(width * hidden / 32), wu(width * hidden / 32), wd(width * hidden / 32);
    Buffer<X> x(cols * width / 32);
    Buffer<float> xf(cols * width), logits(cols * 256), prob(cols * 8);
    Buffer<uint16_t> wgi(width);
    Buffer<int> ids(cols * 8), res(256), plan(8192);
    Buffer<uint8_t> cache(256);
    Buffer<uint32_t> err(1);
    Output ref, got;
    std::mt19937 rand(53);
    for (int k = 0; k < 256; ++k) res.host[k] = k;
    res.upload();
    for (int k = 0; k < cols * 256; ++k) logits.host[k] = (k % 256) / 128.f;
    logits.upload();
    for (auto& v : wgi.host) v = (rand() & 1) ? 0x3a80 : 0xba80;
    wgi.upload();
    for (auto& v : xf.host) v = (int(rand() % 256) - 128) / 128.f;
    xf.upload();
    for (auto* mat : {&wg, &wu, &wd}) {
        for (W& w : mat->host) {
            w.d = static_cast<_Float16>((1 + rand() % 10) * 0.00003f);
            for (auto& v : w.q) v = int(rand() % 255) - 127;
        }
        mat->upload();
    }
    for (X& b : x.host) {
        b.d = static_cast<_Float16>(0.01f);
        b.sum = 0;
        for (auto& v : b.q) v = int(rand() % 255) - 127;
    }
    bool ok = true;
    for (int test = 0; test < 4; ++test) {
        // Last case deliberately exercises the finite-range limit of both packed types.
        // It is a synthetic boundary case, not a claim about model weight magnitudes.
        if (test == 1) for (auto& b : x.host) b.d = 256;
        if (test == 2) for (auto& b : x.host) b.d = 0;
        if (test == 3) {
            for (auto* mat : {&wg, &wu, &wd}) {
                for (W& w : mat->host) { w.d = 65504; std::fill_n(w.q, 32, 127); }
                mat->upload();
            }
            for (auto& b : x.host) { b.d = b.sum = 65504; std::fill_n(b.q, 32, 127); }
        }
        x.upload();
        Counts h, y, g;
        for (bool scale : {false, true}) for (int n = 1; n <= cols; ++n) {
            RouterPlanArgs pa{ids.p, n * 8, 8, res.p, 256, cache.p, nullptr, 1, plan.p,
                                    cols * 8, nullptr, 0, err.p, false};
            auto run = [&](Output& o, bool fused) {
                if (fused) require(q4_shared_capture(true), "capture");
                require(q4_shared_q80(n, x.p, wg.p, wu.p, wd.p, o.h.p, o.gate.p, o.y.p, width,
                                      hidden, scale, xf.p, wgi.p, s), "shared");
                if (fused) {
                    require(q4_route_shared_launch(logits.p, n, ids.p, prob.p, &pa, s), "route");
                    q4_shared_flush(s);
                }
            };
            // Check that enabling WMMA actually selects it. A no-op switch would
            // otherwise compare the reference against a second scalar launch.
            if (test == 0) {
                auto check_grid = [&](bool wmma) {
                    hipGraph_t graph;
                    check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
                    run(got, true);
                    check(hipStreamEndCapture(s, &graph));
                    size_t count = 0;
                    check(hipGraphGetNodes(graph, nullptr, &count));
                    require(count == 1, "one fused node");
                    hipGraphNode_t node;
                    check(hipGraphGetNodes(graph, &node, &count));
                    hipKernelNodeParams args{};
                    check(hipGraphKernelNodeGetParams(node, &args));
                    const char* cmp_env = std::getenv("STRATA_Q4_RSHARED_COMPACT");
                    const bool compact = cmp_env ? (cmp_env[0] != '0') : (n <= 3);
                    const unsigned grid = n + (scale ? 1 : 0) + (wmma ? 32 + 128 : compact ? 64 + 128 : 128 + 256);
                    if (args.gridDim.x != grid)
                        std::fprintf(stderr, "N=%d grid=%u expected=%u\n", n, args.gridDim.x, grid);
                    require(args.gridDim.x == grid && args.blockDim.x == 256, "dispatch");
                    check(hipGraphDestroy(graph));
                };
                const char* wmin_env = std::getenv("STRATA_Q4_RSHARED_WMMA_MIN");
                const int wmin = wmin_env ? std::max(1, std::min(9, std::atoi(wmin_env))) : 9;
                check_grid(expect_wmma && n >= wmin);
                // Inspect only. Neither stub plan has a live peer.
                pa.partial = true;
                check_grid(false);
                pa.partial = false;
                pa.xsend = xf.p;
                check_grid(false);
                pa.xsend = nullptr;
            }
            ref.poison(s);
            run(ref, false);
            check(hipStreamSynchronize(s));
            ref.read();
            for (int repeat = 0; repeat < 4; ++repeat) {
                got.poison(s);
                err.upload();
                run(got, true);
                check(hipStreamSynchronize(s));
                got.read();
                err.read();
                require(!err.host[0], "resident plan");
                ids.read(); prob.read();
                for (int i = 0; i < n * 8; ++i)
                    require(ids.host[i] == 255 - i % 8 && std::isfinite(prob.host[i]), "routing");
                h.compare(ref.h, got.h, n * hidden);
                y.compare(ref.y, got.y, n * width);
                if (scale) g.compare(ref.gate, got.gate, n);
            }
            if (test == 0 && scale && std::getenv("Q4S_BENCH")) {
                hipEvent_t begin, end;
                check(hipEventCreate(&begin)); check(hipEventCreate(&end));
                constexpr int iters = 1000;
                for (int i = 0; i < 50; ++i) run(got, true);
                std::array<float, 5> us;
                for (auto& time : us) {
                    check(hipEventRecord(begin, s));
                    for (int i = 0; i < iters; ++i) run(got, true);
                    check(hipEventRecord(end, s));
                    check(hipEventSynchronize(end));
                    float ms;
                    check(hipEventElapsedTime(&ms, begin, end));
                    time = ms * 1000 / iters;
                }
                std::sort(us.begin(), us.end());
                std::printf("N=%d %.3f us (%.3f .. %.3f)\n", n, us[2], us[0], us[4]);
                check(hipEventDestroy(begin)); check(hipEventDestroy(end));
            }
        }
        std::printf("case=%d finite_fail=%zu mismatch h=%zu/%zu gate=%zu/%zu out=%zu/%zu\n",
                    test, h.bad + g.bad + y.bad, h.diff, h.total, g.diff, g.total, y.diff, y.total);
        ok &= !(h.bad || g.bad || y.bad || h.diff || g.diff || y.diff);
    }
    check(hipStreamDestroy(s));
    return ok ? 0 : 1;
}
