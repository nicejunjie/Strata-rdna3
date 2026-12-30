// Compare the actual HIP filter and host merge with full-vocabulary sampling.
#include "nc_logit_screen.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace strata::nemochonk;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    constexpr int width = 131072, rows = 6;
    float* dev = nullptr;
    NcLogitPacket* dst = nullptr;
    CHECK(cudaMalloc((void**)&dev, sizeof(float) * rows * width) == cudaSuccess);
    CHECK(cudaMalloc((void**)&dst, sizeof(NcLogitPacket) * rows) == cudaSuccess);
    std::vector<NcLogitPacket> packets(2 * rows);
    std::vector<float> logits(2 * rows * width);
    std::mt19937 rnd(35);
    CHECK(!nc_screen_supported({1, 0.95f, 0, 0}));
    CHECK(!nc_screen_supported({1, 0.95f, 0.01f, 10}));
    CHECK(!nc_screen_supported({0, 0.95f, 0.01f, 0}));
    for (const auto& sp : {NcSamplingParams{1, .95f, .005f, 0},
                           NcSamplingParams{.73f, 1, .03f, 0},
                           NcSamplingParams{.1f, .65f, .2f, 0}}) {
        CHECK(nc_screen_supported(sp));
        std::fill(logits.begin(), logits.end(), -80.f);
        for (int i = 0; i < rows; ++i) {
            float* x = logits.data() + 2 * width * i;
            // Many equal scores on both sides, a different local maximum
            // and entries within one float of the global min-p cutoff.
            for (int j = 0; j < 380; ++j) x[rnd() % (2 * width)] = 9.f - .01f * (rnd() % 35);
            x[width-1] = x[width] = 9.75f;
            x[(i & 1) ? 0 : 2 * width - 1] = 10;
            const float cut = 10 + sp.temp * std::log(sp.min_p);
            x[13] = cut;
            x[width+7] = std::nextafter(cut, -INFINITY);
            x[width+11] = std::nextafter(cut, INFINITY);
            if (i == 3) std::fill(x, x + width, 0.f); // overflow
            if (i == 4) x[width+41] = NAN;
            if (i == 5) std::fill(x, x + width, -INFINITY);
        }
        for (int rank = 0; rank < 2; ++rank) {
            CHECK(cudaMemcpy2DAsync(dev, width * sizeof(float), logits.data() + rank * width,
                               2 * width * sizeof(float), width * sizeof(float), rows,
                               cudaMemcpyHostToDevice, nullptr) == cudaSuccess);
            nc_screen_launch(dev, width, rows, sp, dst, nullptr);
            CHECK(cudaMemcpy(packets.data() + rank * rows, dst, sizeof(*dst) * rows,
                             cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        for (int i = 0; i < rows; ++i) {
            auto& a = packets[i];
            auto& b = packets[i+rows];
            if (i >= 3) {
                CHECK(!nc_screen_valid(a) || !nc_screen_valid(b));
                continue;
            }
            CHECK(nc_screen_valid(a) && nc_screen_valid(b));
            NcSamplingDist got, ref;
            nc_sampling_dist(logits.data()+2*width*i, 2*width, sp, ref);
            nc_screen_dist(a, b, width, sp, got);
            CHECK(got.ids == ref.ids && got.w == ref.w && got.total == ref.total);
            CHECK(!got.greedy && !ref.greedy);
        }
    }
    CHECK(cudaFree(dev) == cudaSuccess);
    CHECK(cudaFree(dst) == cudaSuccess);
    std::puts("nc_logit_screen_test PASS");
}
