// [claude 12-13] q8cpu: the decode-time CPU expert step as the engine runs it - ExpertPool::run_split_multi_native on a
// handful of fresh (DRAM, not cache) Q8_0 experts with 1-2 tokens each, one call per "layer" - to find why the engine's
// CPU misses stream at ~22 GB/s when kq_cpu_bench's long per-thread walks reach 55-65 GB/s.  Compiled geometry (q4_lite:
// n_embd 2048, n_ff 512).  No GPU.
//   q8_layer_bench [--experts-per-layer 3] [--nt 1] [--layers 4000] [--mb 8192] [--workers 15] [--tasks 0]
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

static uint16_t f2h(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000; int e = (int) ((u >> 23) & 255) - 127 + 15; uint32_t m = (u >> 13) & 1023;
    if (e <= 0) return (uint16_t) s;
    return (uint16_t) (s | (e << 10) | m);
}

int main(int argc, char** argv) {
    int epl = 3, nt = 1, layers = 4000, workers = 15, tasks = 0;
    int64_t mb = 8192;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--experts-per-layer") epl = std::atoi(argv[i + 1]);
        else if (a == "--nt") nt = std::atoi(argv[i + 1]);
        else if (a == "--layers") layers = std::atoi(argv[i + 1]);
        else if (a == "--mb") mb = std::atoll(argv[i + 1]);
        else if (a == "--workers") workers = std::atoi(argv[i + 1]);
        else if (a == "--tasks") tasks = std::atoi(argv[i + 1]);
    }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(8, 8, cpu::H, cpu::FF, f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); return 1; }
    const int64_t n_exp = (mb << 20) / (int64_t) f.bytes;
    std::printf("q8_layer_bench: geometry %d x %d, expert %.3f MB, %lld experts (%.1f GB), %d per layer, nt %d, workers %d, tasks %d\n",
                cpu::H, cpu::FF, f.bytes / 1e6, (long long) n_exp, n_exp * (double) f.bytes / 1e9, epl, nt, workers, tasks);
    std::vector<uint8_t> blobs((size_t) n_exp * f.bytes);
    std::mt19937 rng(5);
    for (size_t i = 0; i < blobs.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&blobs[i], &r, std::min<size_t>(4, blobs.size() - i)); }
    // every Q8_0 block's scale a small half (34-byte blocks laid out row after row in each projection)
    for (int64_t e = 0; e < n_exp; ++e)
        for (size_t o = 0; o + 34 <= f.bytes; o += 34) {
            const uint16_t h = f2h(0.01f * (0.5f + (float) (rng() % 100) / 100.f));
            std::memcpy(&blobs[(size_t) e * f.bytes + o], &h, 2);
        }
    std::vector<float> x((size_t) cpu::MAXT * cpu::H);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    std::vector<std::vector<uint8_t>> act(cpu::MAXT, std::vector<uint8_t>(f.act_bytes));
    for (int t = 0; t < cpu::MAXT; ++t) cpu::native_quant_act(f, x.data() + (size_t) t * cpu::H, act[t].data());
    std::vector<float> out((size_t) 64 * cpu::MAXT * cpu::H);
    cpu::ExpertPool pool(workers, /*pin=*/true, /*host_works=*/true, cpu::PoolAffinity::All, tasks);
    std::vector<cpu::ExpertJobMulti> jobs((size_t) epl);
    auto layer = [&](int64_t base) {
        for (int j = 0; j < epl; ++j) {
            cpu::ExpertJobMulti& jb = jobs[(size_t) j];
            jb = cpu::ExpertJobMulti{};
            jb.blob = blobs.data() + (size_t) ((base + j) % n_exp) * f.bytes;
            jb.nt = nt;
            for (int t = 0; t < nt; ++t) { jb.nact[t] = act[(size_t) t].data(); jb.out[t] = out.data() + ((size_t) j * cpu::MAXT + t) * cpu::H; }
        }
        pool.run_split_multi_native(f, jobs.data(), epl);
    };
    for (int l = 0; l < 200; ++l) layer((int64_t) l * epl);   // warm the threads
    const auto t0 = std::chrono::steady_clock::now();
    int64_t base = 200 * epl;
    for (int l = 0; l < layers; ++l, base += epl) layer(base);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double bytes = (double) layers * epl * f.bytes;
    std::printf("  %.3f ms per layer, %.1f GB/s of weights\n", s * 1e3 / layers, bytes / s / 1e9);
    return 0;
}
