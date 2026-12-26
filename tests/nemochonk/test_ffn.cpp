// tests/nemochonk/test_ffn.cpp - reference dense squared-ReLU FFN.
#include "strata/nemochonk/ffn.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)
static bool close(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

int main() {
    // E=3, FF=2. Up rows: [1,2,3], [4,5,6]. Down rows: [1,0], [0,1], [1,-1].
    const float up_data[6] = {1, 2, 3, 4, 5, 6};
    const float down_data[6] = {1, 0, 0, 1, 1, -1};
    TensorView up, down;
    up.data = (const uint8_t*)up_data; up.bytes = sizeof(up_data); up.type = 0; up.shape = {3, 2, 1, 1};
    down.data = (const uint8_t*)down_data; down.bytes = sizeof(down_data); down.type = 0; down.shape = {2, 3, 1, 1};
    const std::vector<float> x = {1.0f, -1.0f, 2.0f};
    std::vector<float> out, hidden;
    dense_ffn(up, down, x, out, hidden);
    CHECK(hidden.size() == 2);
    CHECK(close(hidden[0], 25.0f) && close(hidden[1], 121.0f));
    CHECK(out.size() == 3);
    CHECK(close(out[0], 25.0f));
    CHECK(close(out[1], 121.0f));
    CHECK(close(out[2], -96.0f));

    // Squared-ReLU zeroes negatives before the down projection.
    const float up_neg[6] = {-1, 0, 0, 0, 0, 0};
    up.data = (const uint8_t*)up_neg;
    dense_ffn(up, down, x, out, hidden);
    CHECK(hidden[0] == 0.0f && hidden[1] == 0.0f);
    CHECK(out[0] == 0.0f && out[1] == 0.0f && out[2] == 0.0f);

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("ffn reference: PASS");
    return 0;
}
