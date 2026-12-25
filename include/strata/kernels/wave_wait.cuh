// include/strata/kernels/wave_wait.cuh - wait for a flag word in device memory with one whole wave: every lane loads it and the wave
// decides on lane 0's value, so the loop has no lane-divergent branch (an atomic under `if (lane 0)` in a spin loop has hung gfx1100 with
// clang 22 in a persistent kernel).  Call it from every thread of the block; the caller synchronizes.
#pragma once
#include "strata/kernels/dp4a.hpp"

#if __has_include("strata/core/geometry_selected.hpp") && defined(__HIP_PLATFORM_AMD__)
#define STRATA_WAVE_WAIT 1
namespace strata::kernels {
/// Until *flag >= want.  SYS: the word is another device's to write (system scope), else this card's (agent scope).
template <bool SYS>
__device__ __forceinline__ void wave_wait_ge(const uint32_t* flag, const uint32_t want) {
    if (threadIdx.x >= 32) return;
    for (;;) {
        uint32_t v;
        if constexpr (SYS) v = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        else v = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (__builtin_amdgcn_readfirstlane(v) >= want) return;
        if constexpr (SYS) strata_spin_pause();
        else __builtin_amdgcn_s_sleep(1);
    }
}
}  // namespace strata::kernels
#endif
