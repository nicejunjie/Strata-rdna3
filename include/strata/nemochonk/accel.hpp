// include/strata/nemochonk/accel.hpp - optional accelerator hook for matvec.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

// Signature: weight base, ggml type, row width, output rows, first output row, x, y.
// Returns true when the accelerator handled the call; false falls back to the CPU loop.
using MatvecAccelFn = bool (*)(const uint8_t*, uint32_t, uint64_t, uint64_t, uint64_t, const float*, float*);
inline MatvecAccelFn g_matvec_accel = nullptr;

// Fused routed-expert accumulator: MXFP4 up/down tensors, latent width L, expert FF width FF,
// K selected expert ids and router weights, output acc[L] (weighted sum, zero-initialized here).
using MoeExpertsAccelFn = bool (*)(const uint8_t* up, const uint8_t* down, const float* latent,
                                   int64_t L, int64_t FF, const int* ids, const float* weights, int K, float* acc);
inline MoeExpertsAccelFn g_moe_experts_accel = nullptr;

struct MatvecBatchJob {
    const uint8_t* W;
    uint32_t type;
    uint64_t n, rows;
    float* y;
};
// All jobs consume the same input x; each y is written in full.
using MatvecBatchFn = bool (*)(const MatvecBatchJob* jobs, int count, const float* x);
inline MatvecBatchFn g_matvec_batch_accel = nullptr;

} // namespace strata::nemochonk
