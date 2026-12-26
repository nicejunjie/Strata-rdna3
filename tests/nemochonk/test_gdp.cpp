// tests/nemochonk/test_gdp.cpp - reference gated delta-net recurrence core.
#include "strata/nemochonk/gdp.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::nemochonk;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)
static bool close(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol; }

int main() {
    GdpState st; st.init(2, 1, 3);
    const float q[6] = {0, 0, 0, 0, 1, 1};
    const float k[6] = {1, 0, 0, 1, 0, 0};
    const float v[6] = {2, 0, 0, 3, 0, 0};
    const float g[3] = {-0.69314718f, 0, 0};
    const float beta[3] = {1, 1, 1};
    std::vector<float> out;
    gdp_step(st, q, k, v, g, beta, out);
    CHECK(close(out[0], 2.0f / std::sqrt(2.0f)));
    CHECK(close(out[1], 3.0f / std::sqrt(2.0f)));

    // Second token: decay 0.5 applies to the stored state; zero k/v leaves it unchanged.
    const float q2[6] = {0, 0, 0, 0, 1, 1};
    const float kz[6] = {0, 0, 0, 0, 0, 0};
    const float vz[6] = {0, 0, 0, 0, 0, 0};
    gdp_step(st, q2, kz, vz, g, beta, out);
    CHECK(close(out[0], 1.0f / std::sqrt(2.0f)));
    CHECK(close(out[1], 1.5f / std::sqrt(2.0f)));

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("gdp recurrence: PASS");
    return 0;
}
