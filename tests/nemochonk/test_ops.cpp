// tests/nemochonk/test_ops.cpp - scalar forward primitives.
#include "strata/nemochonk/ops.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)
static bool close(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

int main() {
    CHECK(close(silu(0.0f), 0.0f));
    CHECK(close(sigmoid(0.0f), 0.5f));
    CHECK(close(softplus(0.0f), std::log(2.0f)));
    CHECK(close(relu_sqr(-2.0f), 0.0f));
    CHECK(close(relu_sqr(3.0f), 9.0f));
    CHECK(close(relu_sqr(20.0f), 256.0f));   // clamped at 16 before squaring

    const float x[2] = {3.0f, 4.0f}, w[2] = {1.0f, 2.0f};
    float y[2];
    rmsnorm(x, w, 2, 0.0f, y);
    const float scale = 1.0f / std::sqrt(12.5f);
    CHECK(close(y[0], 3.0f * scale));
    CHECK(close(y[1], 4.0f * scale * 2.0f));

    // F32 2x3 matrix (GGUF shape [3,2,1,1]).
    const float W[6] = {1, 2, 3, 4, 5, 6};
    TensorView tv;
    tv.data = (const uint8_t*)W; tv.bytes = sizeof(W); tv.type = 0; tv.shape = {3, 2, 1, 1};
    const float xv[3] = {1.0f, -1.0f, 2.0f};
    float mv[2];
    matvec(tv, xv, mv, 2);
    CHECK(close(mv[0], 5.0f));
    CHECK(close(mv[1], 11.0f));

    std::vector<std::vector<float>> streams = {{1, 2}, {3, 4}, {5, 6}};
    const float read[3] = {1.0f, 0.5f, -1.0f};
    std::vector<float> cur, scratch;
    const float ones[2] = {1.0f, 1.0f};
    hc_read(streams, read, ones, 0.0f, cur, scratch);
    const float s = 1.0f / std::sqrt((2.5f * 2.5f + 2.0f * 2.0f) / 2.0f);
    CHECK(close(cur[0], -2.5f * s));
    CHECK(close(cur[1], -2.0f * s));

    const float mix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float write[3] = {0.5f, -1.0f, 2.0f};
    const std::vector<float> update = {10.0f, 20.0f};
    hc_write(streams, mix, write, update);
    CHECK(close(streams[0][0], 6.0f) && close(streams[0][1], 12.0f));
    CHECK(close(streams[1][0], -7.0f) && close(streams[1][1], -16.0f));
    CHECK(close(streams[2][0], 25.0f) && close(streams[2][1], 46.0f));

    // Non-identity mix: new_s0 = 0.5*s0 + 0.5*s1 + 0.25*update.
    const float mix2[9] = {0.5f, 0.5f, 0, 0, 1, 0, 0, 0, 1};
    const float write2[3] = {0.25f, 0, 0};
    std::vector<std::vector<float>> s2 = {{2, 4}, {6, 8}, {1, 1}};
    hc_write(s2, mix2, write2, update);
    CHECK(close(s2[0][0], 0.5f * 2 + 0.5f * 6 + 2.5f));
    CHECK(close(s2[0][1], 0.5f * 4 + 0.5f * 8 + 5.0f));
    CHECK(close(s2[1][0], 6.0f) && close(s2[2][1], 1.0f));

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("ops reference: PASS");
    return 0;
}
