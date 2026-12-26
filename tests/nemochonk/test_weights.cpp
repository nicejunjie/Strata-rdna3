// tests/nemochonk/test_weights.cpp - reference dequantizers for the four NemoChonk encodings.
#include "strata/nemochonk/weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

int main() {
    // IEEE half -> float: normal, negative, zero and subnormal.
    CHECK(f16_to_f32(0x3c00) == 1.0f);
    CHECK(f16_to_f32(0xbc00) == -1.0f);
    CHECK(f16_to_f32(0x3800) == 0.5f);
    CHECK(f16_to_f32(0x0000) == 0.0f);
    CHECK(std::fabs(f16_to_f32(0x0001) - 5.960464477539063e-8f) < 1e-12f);

    // Q8_0: fp16 scale 0.5, quants -16..15.
    std::vector<uint8_t> q8(34);
    const uint16_t half = 0x3800;
    std::memcpy(q8.data(), &half, 2);
    for (int i = 0; i < 32; ++i) q8[2 + i] = (uint8_t)(int8_t)(i - 16);
    TensorView qv;
    qv.data = q8.data(); qv.bytes = q8.size(); qv.type = 8; qv.shape = {32, 1, 1, 1};
    float out[32];
    dequant_row(qv, 0, out, 32);
    for (int i = 0; i < 32; ++i) CHECK(std::fabs(out[i] - 0.5f * (float)(i - 16)) < 1e-6f);

    // MXFP4: E8M0=129 -> scale 2. Low nibbles encode 0..15; high nibbles encode reversed.
    std::vector<uint8_t> mx(17);
    mx[0] = 129;
    for (int j = 0; j < 16; ++j) mx[1 + j] = (uint8_t)(j | ((15 - j) << 4));
    TensorView mv;
    mv.data = mx.data(); mv.bytes = mx.size(); mv.type = 39; mv.shape = {32, 1, 1, 1};
    dequant_row(mv, 0, out, 32);
    for (int j = 0; j < 16; ++j) {
        CHECK(std::fabs(out[j] - 2.0f * kMxfp4Values[j]) < 1e-6f);
        CHECK(std::fabs(out[j + 16] - 2.0f * kMxfp4Values[15 - j]) < 1e-6f);
    }

    // F16 row.
    uint16_t hrow[3] = {0x3c00, 0xbc00, 0x3800};
    TensorView hv;
    hv.data = (const uint8_t*)hrow; hv.bytes = sizeof(hrow); hv.type = 1; hv.shape = {3, 1, 1, 1};
    dequant_row(hv, 0, out, 3);
    CHECK(out[0] == 1.0f && out[1] == -1.0f && out[2] == 0.5f);

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("weights reference: PASS");
    return 0;
}
