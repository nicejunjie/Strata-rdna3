// include/strata/kernels/tp_tail.cuh - [claude] q4tp2: a TP exchange fused into the kernel that produces its data.
// Device code: include it only from .cu files, and only inside `#if __has_include("strata/core/geometry_selected.hpp")`.
//
// The producer stores each of its outputs twice - into `mine` (its own buffer) and the same index of the peer's inbox -
// and then every block calls tp_fused_tail.  The blocks count themselves on `cnt` (the card's publishing blocks of the
// window, as tp_exchange counts); the block that brings the count to `pub` raises the peer's flag to epoch + k and, for an
// all-reduce, waits for its own flag and writes mine = partial(rank 0) + partial(rank 1) for all n floats - the same
// order, so the same bits, as tp_exchange's mode 0.  The other blocks exit at once: no block ever waits for a block
// that is not running (no co-residency condition).
#pragma once
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/dp4a.hpp"

namespace strata::kernels {

// [claude] tpslot4 12-12: STRATA_TP_RACE_TEST builds only (never a release): card 1 sleeps before it reads its inbox, by
// epoch_d[1] x ~8 us (host: STRATA_TP_RACE_DELAY), which widens the inbox-reuse race window so a 2-slot rotation shows it.
__device__ __forceinline__ void tp_race_delay(const uint32_t* epoch_d, int rank) {
#if defined(STRATA_TP_RACE_TEST)
    if (rank != 1) return;
    const uint32_t n = ((const volatile uint32_t*) epoch_d)[1];
    for (uint32_t i = 0; i < n; ++i) __builtin_amdgcn_s_sleep(127);
#else
    (void) epoch_d; (void) rank;
#endif
}
__device__ __forceinline__ unsigned long long tp_now_ns() { return wall_clock64() * 10ull; }   // gfx11: 100 MHz
__device__ __forceinline__ void tp_fused_tail(float* mine, int64_t n, const TpXArgs& x) {
    __shared__ int s_last;
    __threadfence_system();   // this block's stores into the peer's inbox and into mine
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t want = *x.epoch_d + x.k;
        const unsigned done = atomicAdd(x.cnt, 1u) + 1u;
        s_last = done == x.pub;
        if (done == x.pub) {
            if (x.trace) x.trace[x.k * 4 + 0] = tp_now_ns();
            __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__)
            if (x.vram) __hip_atomic_store(x.peer_flag, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            else
#endif
            *(volatile uint32_t*) x.peer_flag = want;
            __threadfence_system();
            if (x.trace) x.trace[x.k * 4 + 1] = tp_now_ns();
            if (x.mode == 0) {
#if defined(__HIP_PLATFORM_AMD__)
                if (x.vram) { while (__hip_atomic_load(x.my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) strata_spin_pause(); }
                else
#endif
                while (*(const volatile uint32_t*) x.my_flag < want) strata_spin_pause();
                __threadfence_system();
                if (x.trace) x.trace[x.k * 4 + 2] = tp_now_ns();
            }
        }
    }
    __syncthreads();
    if (!s_last || x.mode != 0) return;
    tp_race_delay(x.epoch_d, x.rank);
    __threadfence_system();   // every wave's acquire: the peer's inbox and the other blocks' outputs
    const int64_t n4 = n / 4;
    float4* m4 = (float4*) mine;
    const float4* i4 = (const float4*) x.my_inbox;
    for (int64_t i0 = threadIdx.x; i0 < n4; i0 += 4 * (int64_t) blockDim.x) {   // four loads in flight a thread
        float4 a[4], b[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i = i0 + u * (int64_t) blockDim.x;
            if (i < n4) { a[u] = m4[i]; b[u] = i4[i]; }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t i = i0 + u * (int64_t) blockDim.x;
            if (i >= n4) continue;
            float4 r;
            if (x.rank == 0) { r.x = a[u].x + b[u].x; r.y = a[u].y + b[u].y; r.z = a[u].z + b[u].z; r.w = a[u].w + b[u].w; }
            else { r.x = b[u].x + a[u].x; r.y = b[u].y + a[u].y; r.z = b[u].z + a[u].z; r.w = b[u].w + a[u].w; }
            m4[i] = r;
        }
    }
    if (x.trace) {
        __syncthreads();
        if (threadIdx.x == 0) x.trace[x.k * 4 + 3] = tp_now_ns();
    }
}

/// Every block waits: the producer's blocks count themselves, the last raises the peer's flag, and every block returns
/// once the peer's flag is up (thread 0 spins; a grid of a few dozen blocks, all resident).  For mode 0 the caller then
/// adds its own outputs: tp_add(mine_value, inbox value) - partial(rank 0) + partial(rank 1) as tp_exchange.
__device__ __forceinline__ void tp_fused_wait_all(const TpXArgs& x) {
    __threadfence_system();   // this block's stores into the peer's inbox
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t want = *x.epoch_d + x.k;
        const unsigned done = atomicAdd(x.cnt, 1u) + 1u;
        if (done == x.pub) {
            if (x.trace) x.trace[x.k * 4 + 0] = tp_now_ns();
            __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__)
            if (x.vram) __hip_atomic_store(x.peer_flag, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            else
#endif
            *(volatile uint32_t*) x.peer_flag = want;
            __threadfence_system();
            if (x.trace) x.trace[x.k * 4 + 1] = tp_now_ns();
        }
        if (x.mode == 0) {
#if defined(__HIP_PLATFORM_AMD__)
            if (x.vram) { while (__hip_atomic_load(x.my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) strata_spin_pause(); }
            else
#endif
            while (*(const volatile uint32_t*) x.my_flag < want) strata_spin_pause();
            __threadfence_system();
            if (x.trace && done == x.pub) x.trace[x.k * 4 + 2] = tp_now_ns();
        }
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire
}
__device__ __forceinline__ float tp_add(float mine, float peer, int rank) { return rank == 0 ? mine + peer : peer + mine; }

}  // namespace strata::kernels
