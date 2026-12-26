// tests/nemochonk/test_attention.cpp - reference dense causal MQA.
#include "strata/nemochonk/attention.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)
static bool close(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }
static TensorView f32(const float* p, size_t n, std::vector<uint64_t> shape) {
    TensorView v; v.data = (const uint8_t*)p; v.bytes = n * sizeof(float); v.type = 0;
    for (size_t i = 0; i < shape.size(); ++i) v.shape[i] = shape[i];
    return v;
}

int main() {
    const float qw[8] = {1, 0, 0, 1, 1, 0, 0, 1}; // 4 rows (2 heads * D2), width E2
    const float kw[4] = {1, 0, 0, 1};             // D2 rows, width E2
    const float vw[4] = {1, 0, 0, 1};
    const float ow[8] = {0.5f, 0, 0.5f, 0, 0, 0.5f, 0, 0.5f}; // E2 rows, width H*D=4
    AttentionViews w;
    w.q = f32(qw, 8, {2, 4, 1, 1});
    w.k = f32(kw, 4, {2, 2, 1, 1});
    w.v = f32(vw, 4, {2, 2, 1, 1});
    w.out = f32(ow, 8, {4, 2, 1, 1});
    AttentionState st; st.init(2, 2, 4);
    std::vector<float> y;
    attention_step(w, st, {1, 2}, y);
    CHECK(y.size() == 2 && close(y[0], 1.0f) && close(y[1], 2.0f));
    attention_step(w, st, {2, 0}, y);
    const float s0 = 2.0f / std::sqrt(2.0f), s1 = 4.0f / std::sqrt(2.0f);
    const float e0 = std::exp(s0 - s1), e1 = 1.0f, den = e0 + e1;
    const float w0 = e0 / den, w1 = e1 / den;
    CHECK(close(y[0], w0 * 1.0f + w1 * 2.0f));
    CHECK(close(y[1], w0 * 2.0f));
    CHECK(st.len == 2);
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("attention reference: PASS");
    return 0;
}
