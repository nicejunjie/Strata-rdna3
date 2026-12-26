// include/strata/nemochonk/accel.hpp - optional accelerator hook for matvec.
#pragma once

#include <cstdint>

namespace strata::nemochonk {

// Signature: weight base, ggml type, row width, output rows, first output row, x, y.
// Returns true when the accelerator handled the call; false falls back to the CPU loop.
using MatvecAccelFn = bool (*)(const uint8_t*, uint32_t, uint64_t, uint64_t, uint64_t, const float*, float*);
inline MatvecAccelFn g_matvec_accel = nullptr;

} // namespace strata::nemochonk
