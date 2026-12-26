// include/strata/nemochonk/weights.hpp - typed weight views and reference row dequantization
// for the four encodings in the NemoChonk MXFP4_MOE artifacts: F32, F16, Q8_0 and MXFP4.
//
// Row-major GGUF layout: dim 0 varies fastest. `dequant_row` reads one dim-0 row to F32;
// it is deliberately scalar and exact (same arithmetic as ggml's reference), used to bring up
// the native backend and as the oracle for the later HIP kernels.
#pragma once

#include "strata/nemochonk/model.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::nemochonk {

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: normalize
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | (uint32_t)(e + 127) << 23 | m << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | mant << 13;
    } else {
        bits = sign | (exp + 112u) << 23 | mant << 13;
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// E8M0 scale divided by two (ggml_e8m0_to_fp32_half): value = 2^(e - 128).
inline float e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) bits = 0x00200000u << x;
    else bits = (uint32_t)(x - 1) << 23;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// E2M1 codebook doubled; MXFP4 block bytes hold two codes each: low nibble -> value j,
// high nibble -> value j + 16.
inline constexpr int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

struct TensorView {
    const uint8_t* data = nullptr;
    uint64_t bytes = 0;
    uint32_t type = 0;
    std::array<uint64_t, 4> shape{1, 1, 1, 1};

    uint64_t row_elements() const { return shape[0]; }
    uint64_t rows() const { return shape[1] * shape[2] * shape[3]; }
    uint64_t elements() const { return row_elements() * rows(); }
    const char* type_name() const { return ggml_type_name(type); }
};

inline bool tensor_view(const GgufModel& model, const std::string& name, TensorView& out, std::string& err) {
    size_t shard = 0;
    const TensorInfo* t = model.find(name, &shard);
    if (!t) { err = "missing tensor " + name; return false; }
    if (!model.in_bounds(*t, shard)) { err = name + ": payload outside its shard"; return false; }
    out.data = model.shard(shard).tensor_data(*t);
    out.bytes = tensor_payload_bytes(*t);
    out.type = t->type;
    out.shape = {1, 1, 1, 1};
    for (size_t i = 0; i < t->shape.size() && i < 4; ++i) out.shape[i] = t->shape[i];
    return true;
}

inline void row_geometry(const TensorView& v, uint64_t row, uint64_t& offset, uint64_t& in_bytes) {
    if (row >= v.rows()) throw std::out_of_range("row out of range");
    const uint64_t n = v.row_elements();
    switch (v.type) {
    case 0: in_bytes = n * 4; break;
    case 1: in_bytes = n * 2; break;
    case 8:
        if (n % 32) throw std::invalid_argument("Q8_0 row not a multiple of 32");
        in_bytes = (n / 32) * 34;
        break;
    case 39:
        if (n % 32) throw std::invalid_argument("MXFP4 row not a multiple of 32");
        in_bytes = (n / 32) * 17;
        break;
    default: throw std::invalid_argument(std::string("unsupported weight type ") + v.type_name());
    }
    offset = row * in_bytes;
    if (offset > v.bytes || in_bytes > v.bytes - offset) throw std::out_of_range("row outside tensor payload");
}

// Decode `n` elements (n <= row_elements) of one row to F32.
inline void dequant_row(const TensorView& v, uint64_t row, float* out, uint64_t n) {
    uint64_t offset = 0, in_bytes = 0;
    row_geometry(v, row, offset, in_bytes);
    if (n > v.row_elements()) throw std::out_of_range("more elements than row width");
    const uint8_t* src = v.data + offset;
    switch (v.type) {
    case 0: {
        std::memcpy(out, src, (size_t)n * 4);
        return;
    }
    case 1: {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + i * 2, 2);
            out[i] = f16_to_f32(h);
        }
        return;
    }
    case 8: {
        const uint64_t blocks = (n + 31) / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = src + b * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (uint64_t j = 0; j < 32 && b * 32 + j < n; ++j) {
                const int8_t q = (int8_t)blk[2 + j];
                out[b * 32 + j] = d * (float)q;
            }
        }
        return;
    }
    case 39: {
        const uint64_t blocks = (n + 31) / 32;
        for (uint64_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = src + b * 17;
            const float d = e8m0_to_f32_half(blk[0]);
            for (uint64_t j = 0; j < 16; ++j) {
                const float lo = (float)kMxfp4Values[blk[1 + j] & 0x0f] * d;
                const float hi = (float)kMxfp4Values[blk[1 + j] >> 4] * d;
                if (b * 32 + j < n) out[b * 32 + j] = lo;
                if (b * 32 + j + 16 < n) out[b * 32 + j + 16] = hi;
            }
        }
        return;
    }
    default:
        throw std::invalid_argument(std::string("unsupported weight type ") + v.type_name());
    }
}

} // namespace strata::nemochonk
