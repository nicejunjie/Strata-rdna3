// [claude 12-13] q8pf parity: fused::experts_native_f16 (STRATA_PF_F16=2 pair kernels) for Q8_0 gate/up + Q8_0 down at
// the q4_lite geometry (n_embd 2048, n_ff 512) against a CPU FP64 reference of the same math
// (H = silu(gate x) * up x, out = down H).  Random Q8_0 blobs, N tokens, top-K over E experts.
//   hip_pf_q8_parity [N=512] [E=32] [K=8]     exit 0 when every row's relative error is < 2e-2
#include <cuda_runtime.h>
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace f = strata::prefill::fused;
constexpr int EMB = 2048, FF = 512, QK = 32, BB = 34;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -v : v;
}
static uint16_t f2h(float x) {   // normal range only (the test's values)
    uint32_t u; std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000; int e = (int) ((u >> 23) & 255) - 127 + 15; uint32_t m = (u >> 13) & 1023;
    if (e <= 0) return (uint16_t) s;
    return (uint16_t) (s | (e << 10) | m);
}
// row of `cols` Q8_0 values at p -> float
static void deq_row(const uint8_t* p, int cols, float* out) {
    for (int b = 0; b < cols / QK; ++b) {
        const uint8_t* bp = p + b * BB;
        const float d = h2f((uint16_t) (bp[0] | (bp[1] << 8)));
        for (int i = 0; i < QK; ++i) out[b * QK + i] = d * (float) (int8_t) bp[2 + i];
    }
}

int main(int argc, char** argv) {
    const int64_t N = argc > 1 ? std::atoll(argv[1]) : 512;
    const int E = argc > 2 ? std::atoi(argv[2]) : 32, K = argc > 3 ? std::atoi(argv[3]) : 8;
    if (!getenv("STRATA_PF_F16")) setenv("STRATA_PF_F16", "2", 1);
    setenv("STRATA_PF_FUSED_KQ", "1", 0);
    if (!f::f16_on()) { std::fprintf(stderr, "FP16 expert path not available here\n"); return 77; }
    if (E > f::kMaxBatch || K > E) { std::fprintf(stderr, "E must be <= %d and K <= E\n", f::kMaxBatch); return 2; }
    std::printf("native_supported(8,8) = %d\n", (int) f::native_supported(8, 8));
    f::NativeGeom g;
    g.gu_type = 8; g.d_type = 8;
    g.gu_row = (size_t) (EMB / QK) * BB;
    g.d_row = (size_t) (FF / QK) * BB;
    g.up_off = (size_t) FF * g.gu_row;
    g.down_off = 2 * (size_t) FF * g.gu_row;
    const size_t blob = g.down_off + (size_t) EMB * g.d_row;
    std::vector<uint8_t> hb(blob * E);
    std::mt19937 rb(11);
    for (auto& v : hb) v = (uint8_t) rb();
    auto fix = [&](size_t off, size_t rows, size_t row_bytes, float scale) {   // block scales ~ scale / 127
        for (int e = 0; e < E; ++e)
            for (size_t r = 0; r < rows; ++r)
                for (size_t o = 0; o + BB <= row_bytes; o += BB) {
                    uint8_t* p = hb.data() + (size_t) e * blob + off + r * row_bytes + o;
                    const uint16_t h = f2h(scale / 127.0f * (0.5f + (float) (rb() % 1000) / 1000.0f));
                    p[0] = (uint8_t) h; p[1] = (uint8_t) (h >> 8);
                }
    };
    fix(0, 2 * FF, g.gu_row, 0.05f);
    fix(g.down_off, EMB, g.d_row, 0.05f);
    uint8_t* blobs = nullptr;
    CK(cudaMalloc(&blobs, blob * E));
    CK(cudaMemcpy(blobs, hb.data(), hb.size(), cudaMemcpyHostToDevice));
    f::Batch b;
    b.e0 = 0; b.e1 = E;
    for (int e = 0; e < E; ++e) b.blob[e] = blobs + (size_t) e * blob;
    std::vector<int32_t> ids((size_t) N * K);
    std::mt19937 rng(7);
    for (int64_t t = 0; t < N; ++t)
        for (int j = 0; j < K; ++j) {
            int e; bool dup;
            do { e = (int) (rng() % (unsigned) E); dup = false; for (int i = 0; i < j; ++i) dup |= ids[t * K + i] == e; } while (dup);
            ids[t * K + j] = e;
        }
    const int64_t n = N * K;
    int32_t *dids, *slot, *src;
    void* scratch;
    CK(cudaMalloc(&dids, n * 4)); CK(cudaMalloc(&slot, n * 4)); CK(cudaMalloc(&src, n * 4));
    CK(cudaMalloc(&scratch, f::group_bytes(n, E)));
    CK(cudaMemcpy(dids, ids.data(), n * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    f::group(dids, n, K, E, scratch, slot, src, s);
    std::vector<float> x((size_t) N * EMB);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = nd(rng);
    float *dx, *dm; void *dxh, *dh;
    CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dxh, x.size() * 2));
    CK(cudaMalloc(&dh, (size_t) n * FF * 2)); CK(cudaMalloc(&dm, (size_t) n * EMB * 4));
    CK(cudaMemset(dm, 0, (size_t) n * EMB * 4));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    f::act_f16(dx, N, EMB, dxh, s);
    f::experts_native_f16(b, g, E, n, scratch, dxh, src, dh, dm, s);
    CK(cudaStreamSynchronize(s));
    std::vector<float> out((size_t) n * EMB);
    std::vector<int32_t> hslot(n), hsrc(n);
    CK(cudaMemcpy(out.data(), dm, out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hslot.data(), slot, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hsrc.data(), src, n * 4, cudaMemcpyDeviceToHost));
    std::vector<uint16_t> hh((size_t) n * FF);
    CK(cudaMemcpy(hh.data(), dh, hh.size() * 2, cudaMemcpyDeviceToHost));
    double hworst = 0;
    // FP64 reference on a sample of (token, k) pairs; the activations rounded to FP16 as act_f16 does
    std::vector<float> wg(EMB), wd(FF);
    double worst = 0; int64_t checked = 0, bad = 0;
    for (int64_t i = 0; i < n; i += std::max<int64_t>(1, n / 64)) {
        const int64_t t = i / K; const int e = ids[i];
        const int64_t row = hslot[i];
        if (row < 0 || row >= n || hsrc[row] != (int32_t) t) { std::printf("pair %lld: slot %lld src %d (token %lld)\n", (long long) i, (long long) row, row >= 0 && row < n ? hsrc[row] : -1, (long long) t); ++bad; continue; }
        const uint8_t* be = hb.data() + (size_t) e * blob;
        std::vector<double> h(FF);
        for (int r = 0; r < FF; ++r) {
            double gs = 0, us = 0;
            deq_row(be + (size_t) r * g.gu_row, EMB, wg.data());
            for (int c = 0; c < EMB; ++c) gs += (double) wg[c] * h2f(f2h(x[t * EMB + c]));
            deq_row(be + g.up_off + (size_t) r * g.gu_row, EMB, wg.data());
            for (int c = 0; c < EMB; ++c) us += (double) wg[c] * h2f(f2h(x[t * EMB + c]));
            h[r] = gs / (1.0 + std::exp(-gs)) * us;
        }
        {
            double hn = 0, hd = 0;
            for (int c = 0; c < FF; ++c) { const double dl = h2f(hh[(size_t) row * FF + c]) - h[c]; hn += dl * dl; hd += h[c] * h[c]; }
            const double hr = std::sqrt(hn / std::max(hd, 1e-30));
            if (hr > hworst) hworst = hr;
            if (checked < 3) std::printf("pair %lld H rel err %.3e (H[0..2] gpu %.4f %.4f %.4f ref %.4f %.4f %.4f)\n", (long long) i, hr,
                h2f(hh[(size_t) row * FF]), h2f(hh[(size_t) row * FF + 1]), h2f(hh[(size_t) row * FF + 2]), h[0], h[1], h[2]);
        }
        double num = 0, den = 0;
        for (int r = 0; r < EMB; ++r) {
            deq_row(be + g.down_off + (size_t) r * g.d_row, FF, wd.data());
            double o = 0;
            for (int c = 0; c < FF; ++c) o += (double) wd[c] * h[c];
            const double dlt = out[(size_t) row * EMB + r] - o;
            num += dlt * dlt; den += o * o;
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        if (rel > worst) worst = rel;
        if (rel > 2e-2) { if (bad < 5) std::printf("pair %lld (token %lld expert %d row %lld): rel err %.3e\n", (long long) i, (long long) t, e, (long long) row, rel); ++bad; }
        ++checked;
    }
    std::printf("H worst rel err %.3e\n", hworst);
    std::printf("checked %lld pairs, worst rel err %.3e, bad %lld -> %s\n", (long long) checked, worst, (long long) bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
