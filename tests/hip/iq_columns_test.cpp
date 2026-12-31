// Compare a token alone, with neighbours and shifted through a group of 1..8 tokens.
// Usage: hip_iq_columns_test <directory containing trunk.gguf and pack/native_experts.txt> <layer> [expert count].
// Use a Qwen4 pack with the expert bytes in one trunk file. The default probes experts 0, 7, 53 and 127.
// Inputs are random Q8_1 blocks. Test the intermediates too: quantizing h may hide a difference in gate/up.
#include "strata/kernels/iq_kernels.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <string>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

using namespace strata::kernels;
namespace {
struct X {
    _Float16 d, sum;
    int8_t q[32];
};
static_assert(sizeof(X) == 36);
void check(hipError_t s) {
    if (s != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(s));
        std::exit(2);
    }
}
template <class T> struct Buf {
    T* p = nullptr;
    std::vector<T> v;
    explicit Buf(size_t n) : v(n) { check(hipMalloc(&p, size())); }
    ~Buf() { (void)hipFree(p); }
    size_t size() const { return v.size() * sizeof(T); }
    void put() { check(hipMemcpy(p, v.data(), size(), hipMemcpyHostToDevice)); }
};
} // namespace
int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s pack-root layer [expert-count]\n", argv[0]);
        return 2;
    }
    auto number = [](const char* s, int lo, int hi) {
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!*s || *end || v < lo || v > hi) std::exit(2);
        return int(v);
    };
    const int layer = number(argv[2], 0, 39);
    std::vector<int> experts{0, 7, 53, 127};
    if (argc == 4) {
        experts.clear();
        const int count = number(argv[3], 1, 256);
        for (int i = 0; i < count; ++i)
            experts.push_back(i);
    }
    std::string dir = argv[1], line;
    std::ifstream index(dir + "/pack/native_experts.txt"), file(dir + "/trunk.gguf", std::ios::binary);
    if (!file || !index) {
        std::fprintf(stderr, "expected trunk.gguf and pack/native_experts.txt\n");
        return 2;
    }
    int l, gu, down;
    size_t off, bytes, go, uo, dwo;
    bool found = false;
    while (std::getline(index, line)) {
        std::istringstream is(line);
        if (is >> l >> gu >> down >> off >> bytes >> go >> uo >> dwo && l == layer) {
            found = true;
            break;
        }
    }
    if (!found) {
        std::fprintf(stderr, "missing layer %d\n", layer);
        return 2;
    }
    constexpr int W = 2048, F = 512;
    auto L = native_expert_layout(gu, down, W, F);
    if (bytes != L.bytes || L.up_off * 2 != L.down_off) {
        std::fprintf(stderr, "unsupported layout\n");
        return 2;
    }
    Buf<uint8_t> blob(bytes), scratch(native_expert_scratch_bytes(64, F));
    Buf<int> starts(65), groups(1), dst(64), tok(64);
    Buf<float> out(64 * W);
    Buf<unsigned long long> ptr(64);
    Buf<X> input(8 * W / 32);
    ptr.v[0] = reinterpret_cast<uintptr_t>(blob.p);
    ptr.put();
    groups.v[0] = 1;
    groups.put();
    for (int i = 0; i < 64; ++i)
        dst.v[i] = i;
    dst.put();
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::mt19937 rand(53);
    std::array<size_t, 4> diff{}, total{};
    size_t nonfinite = 0;
    std::array<std::vector<float>, 4> refs;
    for (int expert : experts) {
        auto read = [&](size_t pos, size_t dst0, size_t len) {
            file.seekg(pos + expert * len);
            if (!file.read(reinterpret_cast<char*>(blob.v.data() + dst0), len)) std::exit(2);
        };
        read(go, 0, L.up_off);
        read(uo, L.up_off, L.up_off);
        read(dwo, L.down_off, bytes - L.down_off);
        blob.put();
        for (auto& x : input.v) {
            float d = (1 + rand() % 15) * 0.0009f;
            int sum = 0;
            for (auto& v : x.q) {
                v = int(rand() % 255) - 127;
                sum += v;
            }
            x.d = static_cast<_Float16>(d);
            x.sum = static_cast<_Float16>(d * sum);
        }
        input.put();
        for (int n = 1; n <= 8; ++n)
            for (int pos = 0; pos < n; ++pos) {
                int cap = 8 * n;
                starts.v[1] = n;
                starts.put();
                for (int i = 0; i < n; ++i)
                    tok.v[i] = (i + n - pos) % n;
                tok.put();
                check(hipMemsetAsync(scratch.p, 0xff, scratch.size(), stream));
                check(hipMemsetAsync(out.p, 0xff, out.size(), stream));
                auto run = [&] {
                    native_expert_grouped(L, ptr.p, starts.p, groups.p, dst.p, tok.p, cap, cap, input.p, scratch.p,
                                          out.p, stream);
                };
                if (expert == experts.front() && pos == 0 && ((gu == 21 && down == 23) || (gu == 18 && down == 21))) {
                    // Require the one-launch path on the IQ3 pairs used for the regression.
                    hipGraph_t graph;
                    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                    run();
                    check(hipStreamEndCapture(stream, &graph));
                    size_t count = 0;
                    check(hipGraphGetNodes(graph, nullptr, &count));
                    check(hipGraphDestroy(graph));
                    if (count != 1) {
                        std::fprintf(stderr, "expected one fused node, got %zu at N=%d\n", count, n);
                        return 2;
                    }
                }
                run();
                check(hipStreamSynchronize(stream));
                // The grouped kernel stores gate/up/h consecutively, each padded to 256 bytes;
                // here cap*F floats is already aligned. ent_dst maps outputs to the same positions.
                for (int k = 0; k < 4; ++k) {
                    float* p = k == 3 ? out.p + W * pos : reinterpret_cast<float*>(scratch.p) + F * (cap * k + pos);
                    std::vector<float> v(k == 3 ? W : F);
                    check(hipMemcpy(v.data(), p, v.size() * sizeof(float), hipMemcpyDeviceToHost));
                    if (n == 1) refs[k] = v;
                    for (size_t j = 0; j < v.size(); ++j) {
                        if (!std::isfinite(v[j])) ++nonfinite;
                        if (n > 1) {
                            diff[k] += std::memcmp(&refs[k][j], &v[j], 4) != 0;
                            ++total[k];
                        }
                    }
                }
            }
    }
    std::printf("experts=%zu layer=%d gu=%d down=%d nonfinite=%zu diff gate=%zu/%zu up=%zu/%zu h=%zu/%zu out=%zu/%zu\n",
                experts.size(), layer, gu, down, nonfinite, diff[0], total[0], diff[1], total[1], diff[2], total[2],
                diff[3], total[3]);
    check(hipStreamDestroy(stream));
    return nonfinite || diff[0] || diff[1] || diff[2] || diff[3];
}
