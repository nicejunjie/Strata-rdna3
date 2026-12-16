// src/kernels/cpu/gpu_exp2.hpp - [claude 12-16] the CPU's own exp2f, the reference the GPU exception table is built
// against (gfx1100's v_exp_f32 is faithful, not correctly rounded: 0.74% of inputs are 1 ulp off and subnormal results
// flush to 0 - results/ms-20261214 harness/exp2x).  No libm: a library update must not move the table's reference.
// Plain double arithmetic, no FMA, no contraction - the same bits on every x86-64 compiler and flag set.
#pragma once
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu {

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
/// 2^x rounded once from a double good to ~1e-16 relative (so it equals the correctly rounded float except for x
/// whose true 2^x lies within ~1e-16 of a float rounding midpoint - the table is relative to THIS function, so that
/// does not matter).  Subnormal results are returned as the float conversion gives them (the GPU flushes; callers
/// that mirror the GPU apply gpu_exp2_flush).
inline float exp2f_ref(const float xf) {
    if (xf != xf) return xf;
    if (xf >= 128.0f) return __builtin_inff();
    if (xf < -160.0f) return 0.0f;
    const double x = (double) xf;
    double n = (double) (int64_t) x;                  // truncation, then floor
    if (n > x) n -= 1.0;
    const double f = x - n;                           // exact: [0, 1)
    const double u = f * 0.69314718055994530942;      // f ln 2 in [0, 0.694)
    // e^u Taylor to degree 18 (error < 1e-19 relative on [0, 0.694)), Horner, separately rounded
    double p = 1.0 / 6402373705728000.0;
    static constexpr double kInvFact[18] = {1.0 / 355687428096000.0, 1.0 / 20922789888000.0, 1.0 / 1307674368000.0,
        1.0 / 87178291200.0, 1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0,
        1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0, 1.0, 1.0};
    for (int i = 0; i < 18; ++i) p = p * u + kInvFact[i];
    // scale by 2^n exactly (n in [-160, 127]): build the double's exponent directly, in two steps below 2^-1022
    const int64_t ni = (int64_t) n;
    auto pow2 = [](int64_t e) { const uint64_t b = (uint64_t) (e + 1023) << 52; double d; std::memcpy(&d, &b, 8); return d; };
    const double r = ni >= -1000 ? p * pow2(ni) : p * pow2(ni + 100) * pow2(-100);
    return (float) r;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/// the GPU flushes subnormal exp2 results to +0
inline float gpu_exp2_flush(const float v) {
    uint32_t b; std::memcpy(&b, &v, 4);
    return (b & 0x7F800000u) == 0 ? 0.0f : v;
}

}  // namespace strata::kernels::cpu
