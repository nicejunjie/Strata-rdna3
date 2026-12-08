// include/strata/kernels/kacq.cuh - [claude] q4aql-20261207: STRATA_KACQ(), the in-kernel agent acquire of the own-packet
// verify window (strata/core/own_dispatch.hpp).
//
// The first statement of every kernel the decode window runs.  Selected-geometry builds on gfx11: every wave invalidates
// its CU's L0 and the GL1 (an agent-scope acquire fence: buffer_gl1_inv, buffer_gl0_inv) and the GL1 + scalar data cache
// by hand (s_gl1_inv; s_dcache_inv - an agent fence does not empty the scalar cache, and on gfx10/11 stale scalar reads
// through the GL1 were measured without s_gl1_inv).  Unconditional: no record or flag is read first.  With it the window's
// AQL packets need no acquire fence of their own; launched any other way (hipGraphLaunch, STRATA_OWN_DISPATCH=0, a
// prefill or draft launch) the kernel only pays the extra invalidation (~0.3 us).  Every other build (the Flash-Next shape,
// CUDA, other GPUs, the host pass): nothing.  own_dispatch.hpp drops a packet's acquire only for a kernel whose code it
// has read and found to begin with these four instructions.
//
// The scalar-cache / GL1 handling follows Radiance core/device/chain_kernel.h (Copyright 2026 Deadcode and the radiance
// contributors, Apache-2.0), via results/qwen4-20261206/aqlreal/aqlr_pro_acq.h; modified: unconditional, no chain record.
#pragma once

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && defined(__HIP_DEVICE_COMPILE__) && \
    defined(__GFX11__)
#define STRATA_KACQ()                                                 \
    do {                                                              \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");            \
        asm volatile("s_gl1_inv\n\ts_dcache_inv" ::: "memory");       \
    } while (0)
// STRATA_KACQ_IF(c): the same for the template instances where the compile-time condition c holds (the others keep the
// packet's acquire: own_dispatch.hpp reads every kernel's first instructions) - for kernels whose many waves make the
// per-wave invalidation dearer than the command processor's one acquire (measured per instance, results/qwen4-20261206/q4aql).
#define STRATA_KACQ_IF(...)                    \
    do {                                       \
        if constexpr (__VA_ARGS__) STRATA_KACQ(); \
    } while (0)
#else
#define STRATA_KACQ_IF(...)
#define STRATA_KACQ()   // nothing at all: "STRATA_KACQ();" is then an empty statement (an empty do-while moved registers in one Flash-Next kernel)
#endif
