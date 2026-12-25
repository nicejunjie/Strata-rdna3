// The mixer's read has several forms (rdna_gr.cu): the usual one with a grid barrier, and the ones a card without room for that barrier takes,
// chosen per row count.  Every form must give a row the same bytes, or a reply would depend on how many others run beside it.
//   hip_gr_room_parity        1..8 rows in each form, compared byte for byte (synthetic weights, no model)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
using namespace strata::kernels;
namespace {
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr, MT = 8;
std::mt19937 rng(3);
void* up(const void* h, size_t bytes) {
    void* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess || hipMemcpy(p, h, bytes, hipMemcpyHostToDevice) != hipSuccess) { std::fprintf(stderr, "no GPU memory\n"); std::exit(2); }
    return p;
}
float* normal(size_t n, float scale) {
    std::normal_distribution<float> nd;
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng) * scale;
    return (float*) up(v.data(), n * 4);
}
int8_t* q8_matrix() {   // int8 [rows][cols], the fp16 scales behind it at the next multiple of 256 bytes
    const size_t n = (size_t) LR * D, at = (n + 255) / 256 * 256;
    std::vector<uint8_t> v(at + n / 32 * 2);
    for (size_t i = 0; i < n; ++i) { v[i] = (uint8_t) rng(); if (v[i] == 0x80) v[i] = 0x81; }
    for (size_t i = 0; i < n / 32; ++i) { const uint16_t s = (uint16_t) (0x0c00 + (rng() & 0x7ff)); std::memcpy(&v[at + 2 * i], &s, 2); }
    return (int8_t*) up(v.data(), v.size());
}
int child(const char* path) {
    if (!rdna_r8_scratch_init((long long) LR * D)) { std::fprintf(stderr, "scratch\n"); return 2; }
    std::vector<uint16_t> bf((size_t) HC * D);
    std::normal_distribution<float> nd;
    for (auto& x : bf) { const float f = nd(rng) * 0.02f; uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
    const uint16_t* inject = (uint16_t*) up(bf.data(), bf.size() * 2);
    const float* norm = normal(D, 1.0f);
    int8_t *down = q8_matrix(), *upm = q8_matrix();
    std::vector<uint16_t> zero((size_t) LR * D);
    const uint16_t* unused = (uint16_t*) up(zero.data(), zero.size() * 2);
    float* scratch = (float*) up(std::vector<float>((size_t) MT * D * 2).data(), (size_t) MT * D * 8);
    const size_t row = (size_t) D + N + LR + 2 * HC;
    std::vector<float> h(MT * row, 0.0f);
    float* out = (float*) up(h.data(), h.size() * 4);
    FusedGrArgs a[MT];
    for (int t = 0; t < MT; ++t) {
        FusedGrArgs& x = a[t];
        x.R = normal(D, 1.0f); x.apply = t % 5 != 3; x.bo_prev = normal(N, 0.5f); x.inj_prev = normal(HC, 1.0f);
        x.w_norm = norm; x.w_inject = inject; x.w_down = x.w_up = unused; x.r8_down = down; x.r8_up = upm;
        x.R_out = out + t * row; x.mixed = x.R_out + D; x.lo = x.mixed + N; x.rs = x.lo + LR; x.inject_out = x.rs + HC;
    }
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return 2;
    hipStream_t s = nullptr;
    hipStreamCreate(&s);
    for (int T = 1; T <= MT; ++T) {
        hipMemset(out, 0, h.size() * 4);
        fused_gr_read_multi(a, T, scratch, s);
        if (hipStreamSynchronize(s) != hipSuccess || hipMemcpy(h.data(), out, h.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) return 2;
        std::fwrite(h.data(), 4, h.size(), f);
    }
    return std::fclose(f) == 0 ? 0 : 2;
}
std::vector<float> run(const char* self, const char* env) {
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/gr_room_parity." + std::to_string((long long) rng());
    const std::string cmd = "env STRATA_GR_RDNA=1 STRATA_GR_RDNA_Q8=1 STRATA_GR_RDNA_A8=1 STRATA_GR_INJ_UP=1 STRATA_GR_FUSED=1 " + std::string(env) + " '" + self + "' '" + path + "'";
    std::vector<float> v;
    if (std::system(cmd.c_str()) == 0)
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            v.resize((size_t) MT * MT * (D + N + LR + 2 * HC));
            if (std::fread(v.data(), 4, v.size(), f) != v.size()) v.clear();
            std::fclose(f);
        }
    std::remove(path.c_str());
    return v;
}
}  // namespace
int main(int argc, char** argv) {
    if (argc > 1) return child(argv[1]);
    rng.seed(std::random_device{}());
    const size_t row = (size_t) D + N + LR + 2 * HC;
    const std::vector<float> want = run(argv[0], "STRATA_TEST_GR_WGPS=0");
    int bad = want.empty();
    if (bad) std::printf("the usual form did not run\n");
    for (int T = 2; T <= MT && !want.empty(); ++T)
        for (int t = 0; t < T; ++t)   // row t among T against row t of the full window
            if (std::memcmp(&want[((size_t) (T - 1) * MT + t) * row], &want[((size_t) (MT - 1) * MT + t) * row], row * 4) != 0) { std::printf("usual form: row %d of %d differs\n", t, T); ++bad; }
    for (const char* env : {"STRATA_TEST_GR_WGPS=1", "STRATA_Q4_GR2=0"}) {   // no grid barrier at all; the one-launch form before the present one
        const std::vector<float> got = run(argv[0], env);
        size_t diff = got.size() == want.size() ? 0 : 1;
        for (size_t i = 0; i < got.size() && got.size() == want.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
        std::printf("%s: %s (%zu values differ)\n", env, diff ? "DIFFERENT" : "the same bytes", diff);
        bad += diff != 0;
    }
    return bad ? 1 : 0;
}
