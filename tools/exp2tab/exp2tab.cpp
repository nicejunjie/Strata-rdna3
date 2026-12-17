// tools/exp2tab: writes the exp2 exception table that one-card Q8 CPU miss rows need to match the GPU bit for bit
// (q8_gpu_order.cpp).  Run once per GPU architecture, on the card; about 1-2 minutes.
//   build: hipcc -O2 -std=c++20 -ffp-contract=off --offload-arch=<arch> tools/exp2tab/exp2tab.cpp -o exp2tab
//   run:   ./exp2tab [OUT]   (default $XDG_CACHE_HOME/strata/exp2-<arch>.bin, else ~/.cache/strata/exp2-<arch>.bin)
// Exit 0 only when every exception is +-1 ulp and the exhaustive SwiGLU check has zero mismatches.
// (1) exhaustive v_exp_f32 vs exp2f_ref (gpu_exp2.hpp): exceptions after the subnormal flush, each
// must be exactly +-1 ulp -> sorted table (x bits, delta) in exp2tab.bin; (2) Fable gate: all 2^32 g through the
// GPU's silu quotient q = g / (1 + __expf(-g)) (the swiglu kernel's expression, contract off) vs the CPU with the
// table: t = g * 0xbfb8aa3b, e = flush(ref(t)) corrected by the table, q = g / (1 + e) - zero mismatches required.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include "../../src/kernels/cpu/gpu_exp2.hpp"
#include <cstdlib>
#include <string>
using namespace strata::kernels::cpu;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP %s at %d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

__global__ void k_exp(uint32_t base, uint32_t* o) { const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; o[i] = __float_as_uint(__builtin_amdgcn_exp2f(__uint_as_float(base + i))); }
__global__ void k_silu(uint32_t base, uint32_t* o) {
#pragma clang fp contract(off)
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; const float g = __uint_as_float(base + i);
    o[i] = __float_as_uint(g / (1.0f + __expf(-g)));
}
static float fb(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t bf(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

int main(int argc, char** argv) {
    hipDeviceProp_t prop{}; CK(hipGetDeviceProperties(&prop, 0));
    std::string arch = prop.gcnArchName; arch = arch.substr(0, arch.find(':'));
    std::string out;
    if (argc > 1) out = argv[1];
    else { const char* x = std::getenv("XDG_CACHE_HOME"); const char* hm = std::getenv("HOME");
           out = std::string(x && *x ? x : (std::string(hm ? hm : ".") + "/.cache").c_str()) + "/strata";
           (void) std::system(("mkdir -p '" + out + "'").c_str()); out += "/exp2-" + arch + ".bin"; }
    const uint32_t CH = 1u << 26; const int NT = 30;
    uint32_t* d; CK(hipMalloc(&d, (size_t) CH * 4)); std::vector<uint32_t> h(CH);
    std::vector<std::vector<std::pair<uint32_t, int8_t>>> exc(NT);
    std::atomic<long> bad{0}, sub_nonzero{0}, plus{0}, minus{0};
    for (uint64_t b = 0; b < (1ull << 32); b += CH) {
        k_exp<<<CH / 256, 256>>>((uint32_t) b, d); CK(hipMemcpy(h.data(), d, (size_t) CH * 4, hipMemcpyDeviceToHost));
        std::vector<std::thread> th;
        for (int t = 0; t < NT; ++t) th.emplace_back([&, t] {
            for (uint32_t i = t; i < CH; i += NT) {
                const uint32_t xb = (uint32_t) b + i; const float x = fb(xb); if (x != x) continue;
                const float r = exp2f_ref(x), rf = gpu_exp2_flush(r); const uint32_t g = h[i];
                if (g == bf(rf)) continue;
                if ((bf(r) & 0x7F800000u) == 0 && r != 0.0f) { ++sub_nonzero; ++bad; continue; }   // GPU did not flush a subnormal
                const int64_t dlt = (int64_t) g - (int64_t) bf(rf);
                if (rf == 0.0f && g == 0x00800000u) { exc[t].push_back({xb, 1}); ++plus; continue; }   // 0 -> smallest normal
                if (dlt == 1 || dlt == -1) { exc[t].push_back({xb, (int8_t) dlt}); (dlt > 0 ? plus : minus)++; }
                else ++bad;
            }
        });
        for (auto& x : th) x.join();
    }
    std::vector<std::pair<uint32_t, int8_t>> all;
    for (auto& v : exc) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end());
    printf("exp2 table: %zu exceptions (+1 %ld, -1 %ld), not +-1 ulp: %ld (unflushed subnormals %ld)\n", all.size(), plus.load(), minus.load(), bad.load(), sub_nonzero.load());
    FILE* f = fopen(out.c_str(), "wb");
    if (f == nullptr) { printf("cannot write %s\n", out.c_str()); return 1; }
    printf("writing %s\n", out.c_str());
    for (auto& [x, dl] : all) { fwrite(&x, 4, 1, f); fwrite(&dl, 1, 1, f); } fclose(f);
    std::vector<uint32_t> keys(all.size()); std::vector<int8_t> dl(all.size());
    for (size_t i = 0; i < all.size(); ++i) { keys[i] = all[i].first; dl[i] = all[i].second; }
    auto gexp = [&](float t) -> float {
        const float rf = gpu_exp2_flush(exp2f_ref(t)); const uint32_t tb = bf(t);
        auto it = std::lower_bound(keys.begin(), keys.end(), tb);
        if (it != keys.end() && *it == tb) { const int8_t dd = dl[it - keys.begin()]; return rf == 0.0f && dd == 1 ? fb(0x00800000u) : fb(bf(rf) + dd); }
        return rf;
    };
    std::atomic<long> sbad{0}, n{0}; std::atomic<uint32_t> first{0};
    for (uint64_t b = 0; b < (1ull << 32); b += CH) {
        k_silu<<<CH / 256, 256>>>((uint32_t) b, d); CK(hipMemcpy(h.data(), d, (size_t) CH * 4, hipMemcpyDeviceToHost));
        std::vector<std::thread> th;
        for (int t = 0; t < NT; ++t) th.emplace_back([&, t] {
            for (uint32_t i = t; i < CH; i += NT) {
                const float g = fb((uint32_t) b + i); if (g != g) continue;
                const float tt = g * fb(0xbfb8aa3bu);
                const float q = g / (1.0f + gexp(tt));
                ++n;
                if (bf(q) != h[i] && !(q != q && fb(h[i]) != fb(h[i]))) { if (sbad++ == 0) first = (uint32_t) b + i; }
            }
        });
        for (auto& x : th) x.join();
    }
    printf("silu gate: %ld inputs, %ld mismatches (first g bits %08x)\n", n.load(), sbad.load(), first.load());
    return (bad || sbad) ? 1 : 0;
}
