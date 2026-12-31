// engine/src/nemochonk/nc_tp_allreduce.cuh - CUDA kernel implementations for NcTpAllReduce
// Included by nc_kernels.cu (compiled with nvcc for sm_75+).
#pragma once

#include "nc_tp_allreduce.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk {

// ---- PTX system-scope memory primitives (CUDA sm_70+; portable fallback for sm_61 / HIP) ----
__device__ __forceinline__ uint32_t nc_ar_ld_acq_sys(const uint32_t* ptr) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *reinterpret_cast<const volatile uint32_t*>(ptr);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void nc_ar_st_rel_sys(uint32_t* ptr, uint32_t v) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint4 nc_ar_ld_cv_u4(const uint4* ptr) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(ptr);
    return make_uint4(p[0], p[1], p[2], p[3]);
#endif
}

__device__ __forceinline__ void nc_ar_st_cg_u4(uint4* ptr, uint4 v) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(ptr);
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
#endif
}

// Wait until (*flag_ptr) reaches >= target_seq (wrap-safe signed diff).
// Only called by thread 0. Uses nanosleep to avoid saturating PCIe when polling mapped host RAM.
__device__ __forceinline__ bool nc_ar_wait_flag(const uint32_t* flag_ptr, uint32_t target_seq,
                                                bool is_host_flag, uint32_t* err_out) {
    uint32_t iters = 0;
    unsigned long long t0 = 0;
    while ((int32_t)(nc_ar_ld_acq_sys(flag_ptr) - target_seq) < 0) {
        if (is_host_flag) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            asm volatile("nanosleep.u32 32;");
#endif
        }
        if ((++iters & 4095u) == 0u) {
            if (t0 == 0) t0 = clock64();
            else if (clock64() - t0 > 6000000000ULL) { // ~3.5s safety watchdog
                if (err_out) atomicAdd(err_out, 1u);
                return false;
            }
        }
    }
    return true;
}

// Vectorized 8x bf16 addition in FP32 precision
__device__ __forceinline__ uint4 nc_ar_add_bf16x8(uint4 a, uint4 b) {
    auto add_pair = [](uint32_t pa, uint32_t pb) -> uint32_t {
        __nv_bfloat162 ha, hb;
        memcpy(&ha, &pa, 4);
        memcpy(&hb, &pb, 4);
        float2 fa = __bfloat1622float2(ha);
        float2 fb = __bfloat1622float2(hb);
#if defined(STRATA_USE_HIP)
        __nv_bfloat162 hr = __halves2bfloat162(__float2bfloat16_rn(fa.x + fb.x), __float2bfloat16_rn(fa.y + fb.y));
#else
        __nv_bfloat162 hr = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
#endif
        uint32_t out;
        memcpy(&out, &hr, 4);
        return out;
    };
    uint4 r;
    r.x = add_pair(a.x, b.x);
    r.y = add_pair(a.y, b.y);
    r.z = add_pair(a.z, b.z);
    r.w = add_pair(a.w, b.w);
    return r;
}

// Vectorized 4x f32 addition
__device__ __forceinline__ uint4 nc_ar_add_f32x4(uint4 a, uint4 b) {
    float4 fa, fb, fr;
    memcpy(&fa, &a, 16);
    memcpy(&fb, &b, 16);
    fr.x = fa.x + fb.x;
    fr.y = fa.y + fb.y;
    fr.z = fa.z + fb.z;
    fr.w = fa.w + fb.w;
    uint4 r;
    memcpy(&r, &fr, 16);
    return r;
}

// Pack helpers for [f32_buf (n_f32_v4 x 16B) | bf16_buf (n_bf16_v4 x 16B)]
__device__ __forceinline__ uint4 nc_ar_load_local_v4(const float* f32_buf, int n_f32_v4,
                                                     const __nv_bfloat16* bf16_buf, int idx) {
    if (idx < n_f32_v4) return reinterpret_cast<const uint4*>(f32_buf)[idx];
    return reinterpret_cast<const uint4*>(bf16_buf)[idx - n_f32_v4];
}

__device__ __forceinline__ void nc_ar_store_local_v4(float* f32_buf, int n_f32_v4,
                                                     __nv_bfloat16* bf16_buf, int idx, uint4 v) {
    if (idx < n_f32_v4) reinterpret_cast<uint4*>(f32_buf)[idx] = v;
    else reinterpret_cast<uint4*>(bf16_buf)[idx - n_f32_v4] = v;
}

__device__ __forceinline__ uint4 nc_ar_add_v4(uint4 a, uint4 b, int n_f32_v4, int idx) {
    return (idx < n_f32_v4) ? nc_ar_add_f32x4(a, b) : nc_ar_add_bf16x8(a, b);
}

// Producer-fused 2-GPU mapped-host all-reduce. The producer kernel calls this
// after writing its local output. Every CTA publishes its writes and bumps a
// device counter; the last CTA performs the same host-ring exchange as
// k_ar_fast_2gpu_host, so no separate all-reduce kernel launch is needed and
// the arithmetic order is unchanged.
__device__ __forceinline__ void nc_tp_producer_epilogue(const NcTpProducerAr& ar) {
    if (!ar.enabled) return;
    __syncthreads();
    // Producer output lives in device memory; only device-scope ordering is
    // needed before the completion counter. The last CTA does the system-scope
    // fence after copying to the mapped host ring.
    __threadfence();
    __shared__ int s_last;
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        const uint32_t old = atomicAdd(ar.d_counter, 1u);
        s_last = (old == gridDim.x - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x == 0) {
        *ar.d_counter = 0u;
        const uint32_t s = (*ar.d_seq) + 1u;
        *ar.d_seq = s;
        s_seq = s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & (NcTpAllReduce::FAST_SLOTS - 1)) * NcTpAllReduce::FAST_MAX_BYTES;
    uint4* dst_my = reinterpret_cast<uint4*>(ar.my_host_buf + slot_off);
    const int nf = ar.n_f32_v4;
    for (int i = threadIdx.x; i < ar.total_v4; i += blockDim.x) {
        uint4 v;
        if (i < nf) v = reinterpret_cast<const uint4*>(ar.local_f32)[i];
        else        v = reinterpret_cast<const uint4*>(ar.local_bf16)[i - nf];
        dst_my[i] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(ar.my_flag, seq);
        nc_ar_wait_flag(ar.peer_flag, seq, true, ar.d_err);
    }
    __syncthreads();
    const uint4* src_peer = reinterpret_cast<const uint4*>(ar.peer_host_buf + slot_off);
#if defined(STRATA_USE_HIP) && defined(__clang__)
    // Keep the volatile mapped-host access and the existing publication
    // protocol. A Clang vector load fetches all four words together.
    if (ar.vector_peer_read) {
        using Words = uint32_t __attribute__((ext_vector_type(4), may_alias));
        static_assert(sizeof(Words) == sizeof(uint4));
        const auto* src = reinterpret_cast<const volatile Words*>(src_peer);
        auto reduce = [&](int i, Words peer) {
            const uint4 b = make_uint4(peer.x, peer.y, peer.z, peer.w);
            const uint4 a = nc_ar_load_local_v4(ar.local_f32, nf, ar.local_bf16, i);
            nc_ar_store_local_v4(ar.local_f32, nf, ar.local_bf16, i, nc_ar_add_v4(a, b, nf, i));
        };
        int i = threadIdx.x;
        if (ar.vector_peer_read == 2) {
            // Issue independent PCIe reads before consuming either value.
            const int step = blockDim.x;
            for (; i + step < ar.total_v4; i += 2 * step) {
                const Words p0 = src[i];
                const Words p1 = src[i + step];
                reduce(i, p0);
                reduce(i + step, p1);
            }
        }
        for (; i < ar.total_v4; i += blockDim.x) reduce(i, src[i]);
        return;
    }
#endif
    for (int i = threadIdx.x; i < ar.total_v4; i += blockDim.x) {
        uint4 a;
        if (i < nf) a = reinterpret_cast<const uint4*>(ar.local_f32)[i];
        else        a = reinterpret_cast<const uint4*>(ar.local_bf16)[i - nf];
        const uint4 b = nc_ar_ld_cv_u4(src_peer + i);
        const uint4 r = nc_ar_add_v4(a, b, nf, i);
        if (i < nf) reinterpret_cast<uint4*>(ar.local_f32)[i] = r;
        else        reinterpret_cast<uint4*>(ar.local_bf16)[i - nf] = r;
    }
}

// ============================================================================
// Fast Kernel 1: 2-GPU Direct NVLink P2P AllReduce (1 CTA x 512 threads)
// ============================================================================
__global__ void __launch_bounds__(512, 1)
k_ar_fast_2gpu(float* __restrict__ f32_buf, int n_f32_v4,
               __nv_bfloat16* __restrict__ bf16_buf, int n_bf16_v4,
               uint8_t* __restrict__ my_peer_in,
               uint8_t* __restrict__ remote_peer_in,
               uint32_t* __restrict__ my_in_flag,
               uint32_t* __restrict__ remote_in_flag,
               uint32_t* __restrict__ d_seq,
               uint32_t* __restrict__ d_err) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t s = (*d_seq) + 1u;
        *d_seq = s;
        s_seq = s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & (NcTpAllReduce::FAST_SLOTS - 1)) * NcTpAllReduce::FAST_MAX_BYTES;
    const int total_v4 = n_f32_v4 + n_bf16_v4;

    uint4* dst_remote = reinterpret_cast<uint4*>(remote_peer_in + slot_off);
    const uint4* src_local_in = reinterpret_cast<const uint4*>(my_peer_in + slot_off);

    // Push local data directly into peer VRAM over NVLink
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        nc_ar_st_cg_u4(dst_remote + i, nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i));
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(remote_in_flag, seq);
        nc_ar_wait_flag(my_in_flag, seq, false, d_err);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i);
        uint4 b = nc_ar_ld_cv_u4(src_local_in + i);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, i, nc_ar_add_v4(a, b, n_f32_v4, i));
    }
}

#if defined(STRATA_USE_HIP)
// HIP 2-GPU all-reduce through mapped pinned host buffers. The CUDA prototype relies on
// peer VRAM system-scope stores/loads; on gfx1100 those are neither reliably coherent nor fast
// through the generic ISA shim. Mapped host memory is coherent on both cards and uses the same
// PCIe path as the 4-GPU cross-pair bridge.
__global__ void __launch_bounds__(512, 1)
k_ar_fast_2gpu_host(float* __restrict__ f32_buf, int n_f32_v4,
                    __nv_bfloat16* __restrict__ bf16_buf, int n_bf16_v4,
                    uint8_t* __restrict__ my_host_buf,
                    uint8_t* __restrict__ peer_host_buf,
                    uint32_t* __restrict__ my_flag,
                    uint32_t* __restrict__ peer_flag,
                    uint32_t* __restrict__ d_seq,
                    uint32_t* __restrict__ d_err) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t s = (*d_seq) + 1u;
        *d_seq = s;
        s_seq = s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & (NcTpAllReduce::FAST_SLOTS - 1)) * NcTpAllReduce::FAST_MAX_BYTES;
    const int total_v4 = n_f32_v4 + n_bf16_v4;
    uint4* dst_my = reinterpret_cast<uint4*>(my_host_buf + slot_off);
    const uint4* src_peer = reinterpret_cast<const uint4*>(peer_host_buf + slot_off);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        dst_my[i] = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(my_flag, seq);
        nc_ar_wait_flag(peer_flag, seq, true, d_err);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i);
        uint4 b = nc_ar_ld_cv_u4(src_peer + i);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, i, nc_ar_add_v4(a, b, n_f32_v4, i));
    }
}
#endif

// ============================================================================
// Fast Kernel 2 (Mode 1): 4-GPU Pair-Master Hierarchical AllReduce
//   - Peers (ranks 1, 3): NVLink push to master -> wait master final -> local copy
//   - Masters (ranks 0, 2): wait peer -> sum(pair) -> write mapped host bridge ->
//     wait remote master -> sum(all 4) -> store local + NVLink push to peer
//   Zero PEX switch contention (only 1 GPU per PEX switch touches PCIe!).
// ============================================================================
__global__ void __launch_bounds__(512, 1)
k_ar_fast_4gpu_master(bool is_master,
                      float* __restrict__ f32_buf, int n_f32_v4,
                      __nv_bfloat16* __restrict__ bf16_buf, int n_bf16_v4,
                      uint8_t* __restrict__ my_peer_in,
                      uint8_t* __restrict__ remote_peer_in,
                      uint8_t* __restrict__ my_peer_out,
                      uint8_t* __restrict__ remote_peer_out,
                      uint32_t* __restrict__ my_in_flag,
                      uint32_t* __restrict__ remote_in_flag,
                      uint32_t* __restrict__ my_out_flag,
                      uint32_t* __restrict__ remote_out_flag,
                      uint8_t* __restrict__ my_host_bridge,
                      uint8_t* __restrict__ partner_host_bridge,
                      uint32_t* __restrict__ my_host_flag,
                      uint32_t* __restrict__ partner_host_flag,
                      uint32_t* __restrict__ d_seq,
                      uint32_t* __restrict__ d_err) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t s = (*d_seq) + 1u;
        *d_seq = s;
        s_seq = s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & (NcTpAllReduce::FAST_SLOTS - 1)) * NcTpAllReduce::FAST_MAX_BYTES;
    const int total_v4 = n_f32_v4 + n_bf16_v4;

    if (!is_master) {
        // Peer rank (1 or 3): push local -> master's peer_in over NVLink
        uint4* dst = reinterpret_cast<uint4*>(remote_peer_in + slot_off);
        for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
            nc_ar_st_cg_u4(dst + i, nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i));
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            nc_ar_st_rel_sys(remote_in_flag, seq);
            nc_ar_wait_flag(my_out_flag, seq, false, d_err);
        }
        __syncthreads();
        // Copy final result from local my_peer_out (written by master over NVLink)
        const uint4* src = reinterpret_cast<const uint4*>(my_peer_out + slot_off);
        for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
            nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, i, nc_ar_ld_cv_u4(src + i));
        }
        return;
    }

    // Pair Master rank (0 or 2)
    // 1. Wait for intra-pair peer's NVLink push (local VRAM poll!)
    if (threadIdx.x == 0) {
        nc_ar_wait_flag(my_in_flag, seq, false, d_err);
    }
    __syncthreads();

    // 2. Sum local + peer_in -> store to local buffer AND mapped host bridge
    const uint4* peer_src = reinterpret_cast<const uint4*>(my_peer_in + slot_off);
    uint4* host_dst = reinterpret_cast<uint4*>(my_host_bridge + slot_off);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i);
        uint4 b = nc_ar_ld_cv_u4(peer_src + i);
        uint4 pair_sum = nc_ar_add_v4(a, b, n_f32_v4, i);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, i, pair_sum);
        nc_ar_st_cg_u4(host_dst + i, pair_sum);
    }
    __threadfence_system();
    __syncthreads();

    // 3. Publish to host flag and wait for remote master's host flag
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(my_host_flag, seq);
        nc_ar_wait_flag(partner_host_flag, seq, true, d_err);
    }
    __syncthreads();

    // 4. Read remote pair sum from mapped host RAM, compute total, write to local AND peer over NVLink
    const uint4* host_src = reinterpret_cast<const uint4*>(partner_host_bridge + slot_off);
    uint4* peer_dst = reinterpret_cast<uint4*>(remote_peer_out + slot_off);
    for (int i = threadIdx.x; i < total_v4; i += blockDim.x) {
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, i);
        uint4 b = nc_ar_ld_cv_u4(host_src + i);
        uint4 tot = nc_ar_add_v4(a, b, n_f32_v4, i);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, i, tot);
        nc_ar_st_cg_u4(peer_dst + i, tot);
    }
    __threadfence_system();
    __syncthreads();

    // 5. Release intra-pair peer
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(remote_out_flag, seq);
    }
}

// ============================================================================
// Fast Kernel 3 (Mode 0): 4-GPU Symmetric 2-Half Butterfly AllReduce
//   - Ranks 0,2 own [0 .. half), Ranks 1,3 own [half .. total_v4)
//   - Half NVLink bytes per hop, full-duplex NVLink in both steps, symmetric work
// ============================================================================
__global__ void __launch_bounds__(512, 1)
k_ar_fast_4gpu_butterfly(int side, // 0 for ranks 0,2; 1 for ranks 1,3
                         float* __restrict__ f32_buf, int n_f32_v4,
                         __nv_bfloat16* __restrict__ bf16_buf, int n_bf16_v4,
                         uint8_t* __restrict__ my_peer_in,
                         uint8_t* __restrict__ remote_peer_in,
                         uint8_t* __restrict__ my_peer_out,
                         uint8_t* __restrict__ remote_peer_out,
                         uint32_t* __restrict__ my_in_flag,
                         uint32_t* __restrict__ remote_in_flag,
                         uint32_t* __restrict__ my_out_flag,
                         uint32_t* __restrict__ remote_out_flag,
                         uint8_t* __restrict__ my_host_bridge,
                         uint8_t* __restrict__ partner_host_bridge,
                         uint32_t* __restrict__ my_host_flag,
                         uint32_t* __restrict__ partner_host_flag,
                         uint32_t* __restrict__ d_seq,
                         uint32_t* __restrict__ d_err) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        uint32_t s = (*d_seq) + 1u;
        *d_seq = s;
        s_seq = s;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const size_t slot_off = (size_t)(seq & (NcTpAllReduce::FAST_SLOTS - 1)) * NcTpAllReduce::FAST_MAX_BYTES;
    const int total_v4 = n_f32_v4 + n_bf16_v4;
    const int mid = total_v4 >> 1;

    const int my_beg   = (side == 0) ? 0   : mid;
    const int my_end   = (side == 0) ? mid : total_v4;
    const int peer_beg = (side == 0) ? mid : 0;
    const int peer_end = (side == 0) ? total_v4 : mid;
    const int my_cnt   = my_end - my_beg;
    const int peer_cnt = peer_end - peer_beg;

    // 1. Push peer's half directly into peer's peer_in over full-duplex NVLink
    uint4* dst_in = reinterpret_cast<uint4*>(remote_peer_in + slot_off);
    for (int k = threadIdx.x; k < peer_cnt; k += blockDim.x) {
        nc_ar_st_cg_u4(dst_in + k, nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, peer_beg + k));
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(remote_in_flag, seq);
        nc_ar_wait_flag(my_in_flag, seq, false, d_err);
    }
    __syncthreads();

    // 2. Sum MY half (local + peer_in) -> store to local AND mapped host bridge
    const uint4* src_in = reinterpret_cast<const uint4*>(my_peer_in + slot_off);
    uint4* host_dst = reinterpret_cast<uint4*>(my_host_bridge + slot_off);
    for (int k = threadIdx.x; k < my_cnt; k += blockDim.x) {
        const int idx = my_beg + k;
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, idx);
        uint4 b = nc_ar_ld_cv_u4(src_in + k);
        uint4 ps = nc_ar_add_v4(a, b, n_f32_v4, idx);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, idx, ps);
        nc_ar_st_cg_u4(host_dst + k, ps);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(my_host_flag, seq);
        nc_ar_wait_flag(partner_host_flag, seq, true, d_err);
    }
    __syncthreads();

    // 3. Final sum of MY half (local + partner host bridge) -> store local AND peer's peer_out over NVLink
    const uint4* host_src = reinterpret_cast<const uint4*>(partner_host_bridge + slot_off);
    uint4* dst_out = reinterpret_cast<uint4*>(remote_peer_out + slot_off);
    for (int k = threadIdx.x; k < my_cnt; k += blockDim.x) {
        const int idx = my_beg + k;
        uint4 a = nc_ar_load_local_v4(f32_buf, n_f32_v4, bf16_buf, idx);
        uint4 b = nc_ar_ld_cv_u4(host_src + k);
        uint4 tot = nc_ar_add_v4(a, b, n_f32_v4, idx);
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, idx, tot);
        nc_ar_st_cg_u4(dst_out + k, tot);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        nc_ar_st_rel_sys(remote_out_flag, seq);
        nc_ar_wait_flag(my_out_flag, seq, false, d_err);
    }
    __syncthreads();

    // 4. Copy peer's final half from local my_peer_out -> local buffer
    const uint4* src_out = reinterpret_cast<const uint4*>(my_peer_out + slot_off);
    for (int k = threadIdx.x; k < peer_cnt; k += blockDim.x) {
        nc_ar_store_local_v4(f32_buf, n_f32_v4, bf16_buf, peer_beg + k, nc_ar_ld_cv_u4(src_out + k));
    }
}

// ============================================================================
// Vectorized in-place add kernels for Large-Payload DMA-pipelined AllReduce
// ============================================================================
__global__ void k_ar_add_bf16_inplace(__nv_bfloat16* __restrict__ dst,
                                      const __nv_bfloat16* __restrict__ src,
                                      int64_t n_elems) {
    const int64_t n_v4 = n_elems >> 3;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = tid; i < n_v4; i += stride) {
        d4[i] = nc_ar_add_bf16x8(d4[i], nc_ar_ld_cv_u4(s4 + i));
    }
    const int64_t tail_start = n_v4 << 3;
    for (int64_t i = tail_start + tid; i < n_elems; i += stride) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void k_ar_add_bf16_bcast(__nv_bfloat16* __restrict__ dst,
                                    __nv_bfloat16* __restrict__ peer_dst,
                                    const __nv_bfloat16* __restrict__ src,
                                    int64_t n_elems) {
    const int64_t n_v4 = n_elems >> 3;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    uint4* p4 = reinterpret_cast<uint4*>(peer_dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = tid; i < n_v4; i += stride) {
        uint4 v = nc_ar_add_bf16x8(d4[i], s4[i]);
        d4[i] = v;
        nc_ar_st_cg_u4(p4 + i, v);
    }
    const int64_t tail_start = n_v4 << 3;
    for (int64_t i = tail_start + tid; i < n_elems; i += stride) {
        __nv_bfloat16 v = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        dst[i] = v;
        peer_dst[i] = v;
    }
}

__global__ void k_ar_add_f32_inplace(float* __restrict__ dst,
                                     const float* __restrict__ src,
                                     int64_t n_elems) {
    const int64_t n_v4 = n_elems >> 2;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = tid; i < n_v4; i += stride) {
        d4[i] = nc_ar_add_f32x4(d4[i], nc_ar_ld_cv_u4(s4 + i));
    }
    const int64_t tail_start = n_v4 << 2;
    for (int64_t i = tail_start + tid; i < n_elems; i += stride) {
        dst[i] += src[i];
    }
}

__global__ void k_ar_add_f32_bcast(float* __restrict__ dst,
                                   float* __restrict__ peer_dst,
                                   const float* __restrict__ src,
                                   int64_t n_elems) {
    const int64_t n_v4 = n_elems >> 2;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    uint4* p4 = reinterpret_cast<uint4*>(peer_dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = tid; i < n_v4; i += stride) {
        uint4 v = nc_ar_add_f32x4(d4[i], s4[i]);
        d4[i] = v;
        nc_ar_st_cg_u4(p4 + i, v);
    }
    const int64_t tail_start = n_v4 << 2;
    for (int64_t i = tail_start + tid; i < n_elems; i += stride) {
        float v = dst[i] + src[i];
        dst[i] = v;
        peer_dst[i] = v;
    }
}

// ============================================================================
// Host Management Methods
// ============================================================================
bool NcTpAllReduce::init(const std::vector<int>& gpus, std::string& err, size_t max_payload_bytes) {
    destroy();
    const int n = (int)gpus.size();
    if (n != 2 && n != 4) {
        err = "NcTpAllReduce supports tp_size 2 or 4 (got " + std::to_string(n) + ")";
        return false;
    }
    // TP2 transfers a single BF16 or F32 tensor at a time. Larger requests
    // are sliced below. TP4 also has host staging and keeps the full buffer.
    large_buf_bytes = n == 2 ? std::min(LARGE_BUF_BYTES, std::max<size_t>(1u << 20, max_payload_bytes))
                             : LARGE_BUF_BYTES;
    tp_size = n;
    for (int r = 0; r < n; ++r) dev_ids[r] = gpus[r];

    if (const char* env = std::getenv("STRATA_NC_AR_MODE")) {
        fast_mode = std::atoi(env);
    } else {
        fast_mode = 0; // default Symmetric 2-Half Butterfly (fastest across T=1..16)
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    // 1. Validate and enable bidirectional P2P within each pair: (0,1) and (2,3)
    const int n_pairs = n / 2;
    for (int p = 0; p < n_pairs; ++p) {
        const int a = dev_ids[p * 2];
        const int b = dev_ids[p * 2 + 1];
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, a, b);
        cudaDeviceCanAccessPeer(&can_ba, b, a);
        if (!can_ab || !can_ba) {
            cudaSetDevice(prev_dev);
            err = "NcTpAllReduce requires P2P/NVLink between GPU " + std::to_string(a) + " and GPU " + std::to_string(b);
            return false;
        }
        cudaSetDevice(a);
        cudaError_t ce = cudaDeviceEnablePeerAccess(b, 0);
        if (ce == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else if (ce != cudaSuccess) {
            cudaSetDevice(prev_dev);
            err = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaSetDevice(b);
        ce = cudaDeviceEnablePeerAccess(a, 0);
        if (ce == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else if (ce != cudaSuccess) {
            cudaSetDevice(prev_dev);
            err = std::string("cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }

    // 2. Allocate per-rank fast P2P staging buffers & sequence/flag counters
    const size_t fast_total = (size_t)FAST_SLOTS * FAST_MAX_BYTES;
    for (int r = 0; r < n; ++r) {
        cudaSetDevice(dev_ids[r]);
        if (cudaMalloc(&d_peer_in[r], fast_total) != cudaSuccess ||
            cudaMalloc(&d_peer_out[r], fast_total) != cudaSuccess ||
            cudaMalloc(&d_peer_in_flag[r], 64) != cudaSuccess ||
            cudaMalloc(&d_peer_out_flag[r], 64) != cudaSuccess ||
            cudaMalloc(&d_seq[r], 64) != cudaSuccess ||
            cudaMalloc(&d_prod_counter[r], 64) != cudaSuccess ||
            cudaMalloc(&d_timeout_err[r], 64) != cudaSuccess) {
            cudaSetDevice(prev_dev);
            destroy();
            err = "NcTpAllReduce: cudaMalloc fast P2P buffers failed on GPU " + std::to_string(dev_ids[r]);
            return false;
        }
        cudaMemset(d_peer_in_flag[r], 0, 64);
        cudaMemset(d_peer_out_flag[r], 0, 64);
        cudaMemset(d_seq[r], 0, 64);
        cudaMemset(d_prod_counter[r], 0, 64);
        cudaMemset(d_timeout_err[r], 0, 64);
        cudaEventCreateWithFlags(&ev_ready[r], cudaEventDisableTiming);
    }

    // 3. Allocate zero-copy mapped host bridge buffers for CUDA 4-GPU cross-pair exchange and HIP 2-GPU allreduce
    if (n == 4 || (n == 2
#if defined(STRATA_USE_HIP)
                   || true
#endif
                  )) {
        cudaSetDevice(dev_ids[0]);
        if (cudaHostAlloc(&h_bridge_flag, 256, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaSetDevice(prev_dev);
            destroy();
            err = "NcTpAllReduce: cudaHostAlloc bridge flags failed";
            return false;
        }
        std::memset(h_bridge_flag, 0, 256);

        for (int r = 0; r < n; ++r) {
            if (cudaHostAlloc(&h_bridge_buf[r], fast_total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                destroy();
                err = "NcTpAllReduce: cudaHostAlloc bridge buf failed";
                return false;
            }
            std::memset(h_bridge_buf[r], 0, fast_total);
        }

        // Register mapped device pointers on every GPU
        for (int r = 0; r < n; ++r) {
            cudaSetDevice(dev_ids[r]);
            if (cudaHostGetDevicePointer(&d_bridge_flag[r], h_bridge_flag, 0) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                destroy();
                err = "NcTpAllReduce: cudaHostGetDevicePointer bridge flags failed";
                return false;
            }
            for (int owner = 0; owner < n; ++owner) {
                if (cudaHostGetDevicePointer(&d_bridge_buf[r][owner], h_bridge_buf[owner], 0) != cudaSuccess) {
                    cudaSetDevice(prev_dev);
                    destroy();
                    err = "NcTpAllReduce: cudaHostGetDevicePointer bridge buf failed";
                    return false;
                }
            }
        }
    }

    // 4. Allocate Large-Payload (Prefill DMA-pipelined) resources
    if (n == 2) {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(dev_ids[r]);
            if (cudaMalloc(&d_large_peer[r], large_buf_bytes) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_copy_done[r], cudaEventDisableTiming) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                destroy();
                err = "NcTpAllReduce: alloc TP2 large peer buffer/event failed";
                return false;
            }
        }
    } else { // n == 4
        for (int p = 0; p < 2; ++p) {
            const int m_rank = p * 2;
            cudaSetDevice(dev_ids[m_rank]);
            if (cudaMalloc(&d_large_peer[m_rank], LARGE_BUF_BYTES) != cudaSuccess ||
                cudaHostAlloc(&h_large_buf[p], LARGE_BUF_BYTES, cudaHostAllocPortable) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                destroy();
                err = "NcTpAllReduce: alloc large DMA buffers failed";
                return false;
            }
            cudaStreamCreateWithFlags(&dma_d2h[p], cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&dma_h2d[p], cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&ar_in_stream[p], cudaStreamNonBlocking);
            cudaStreamCreateWithFlags(&reduce_stream[p], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ev_done[p], cudaEventDisableTiming);
            for (int k = 0; k < LARGE_MAX_CHUNKS; ++k) {
                cudaEventCreateWithFlags(&ev_pair_done[p][k], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_d2h[p][k], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_h2d[p][k], cudaEventDisableTiming);
            }
        }
    }

    cudaSetDevice(prev_dev);
    initialized = true;
    return true;
}

void NcTpAllReduce::destroy() {
    if (!initialized && !h_bridge_flag && !d_peer_in[0]) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    for (int r = 0; r < MAX_RANKS; ++r) {
        if (d_peer_in[r] || d_large_peer[r] || ev_ready[r]) {
            cudaSetDevice(dev_ids[r]);
            if (d_peer_in[r])       { cudaFree(d_peer_in[r]);       d_peer_in[r] = nullptr; }
            if (d_peer_out[r])      { cudaFree(d_peer_out[r]);      d_peer_out[r] = nullptr; }
            if (d_peer_in_flag[r])  { cudaFree(d_peer_in_flag[r]);  d_peer_in_flag[r] = nullptr; }
            if (d_peer_out_flag[r]) { cudaFree(d_peer_out_flag[r]); d_peer_out_flag[r] = nullptr; }
            if (d_seq[r])           { cudaFree(d_seq[r]);           d_seq[r] = nullptr; }
            if (d_prod_counter[r])  { cudaFree(d_prod_counter[r]);  d_prod_counter[r] = nullptr; }
            if (d_timeout_err[r])   { cudaFree(d_timeout_err[r]);   d_timeout_err[r] = nullptr; }
            if (d_large_peer[r])    { cudaFree(d_large_peer[r]);    d_large_peer[r] = nullptr; }
            if (ev_copy_done[r])    { cudaEventDestroy(ev_copy_done[r]); ev_copy_done[r] = nullptr; }
            if (ev_ready[r])        { cudaEventDestroy(ev_ready[r]); ev_ready[r] = nullptr; }
        }
        if (h_bridge_buf[r]) { cudaFreeHost(h_bridge_buf[r]); h_bridge_buf[r] = nullptr; }
        d_bridge_flag[r] = nullptr;
        for (int o = 0; o < MAX_RANKS; ++o) d_bridge_buf[r][o] = nullptr;
    }
    if (h_bridge_flag) { cudaFreeHost(h_bridge_flag); h_bridge_flag = nullptr; }

    for (int p = 0; p < 2; ++p) {
        if (dma_d2h[p] || ev_done[p]) {
            cudaSetDevice(dev_ids[p * 2]);
            if (dma_d2h[p])       { cudaStreamDestroy(dma_d2h[p]);       dma_d2h[p] = nullptr; }
            if (dma_h2d[p])       { cudaStreamDestroy(dma_h2d[p]);       dma_h2d[p] = nullptr; }
            if (ar_in_stream[p])  { cudaStreamDestroy(ar_in_stream[p]);  ar_in_stream[p] = nullptr; }
            if (reduce_stream[p]) { cudaStreamDestroy(reduce_stream[p]); reduce_stream[p] = nullptr; }
            if (ev_done[p])       { cudaEventDestroy(ev_done[p]);        ev_done[p] = nullptr; }
            for (int k = 0; k < LARGE_MAX_CHUNKS; ++k) {
                if (ev_pair_done[p][k]) { cudaEventDestroy(ev_pair_done[p][k]); ev_pair_done[p][k] = nullptr; }
                if (ev_d2h[p][k])       { cudaEventDestroy(ev_d2h[p][k]);       ev_d2h[p][k] = nullptr; }
                if (ev_h2d[p][k])       { cudaEventDestroy(ev_h2d[p][k]);       ev_h2d[p][k] = nullptr; }
            }
        }
        if (h_large_buf[p]) { cudaFreeHost(h_large_buf[p]); h_large_buf[p] = nullptr; }
    }

    cudaSetDevice(prev_dev);
    initialized = false;
}

void NcTpAllReduce::launch_fast_bf16(int rank, __nv_bfloat16* buf, int64_t n_bf16,
                                     cudaStream_t stream, int mode_override) const {
    launch_fast_f32_bf16(rank, nullptr, 0, buf, n_bf16, stream, mode_override);
}

void NcTpAllReduce::launch_fast_f32_bf16(int rank, float* f32_buf, int64_t n_f32,
                                         __nv_bfloat16* bf16_buf, int64_t n_bf16,
                                         cudaStream_t stream, int mode_override) const {
    if (!initialized || tp_size <= 1) return;
    // All NemoChonk dims are multiples of 16 bytes (n_f32 % 4 == 0, n_bf16 % 8 == 0)
    const int n_f32_v4  = (int)(n_f32 >> 2);
    const int n_bf16_v4 = (int)(n_bf16 >> 3);
    if (n_f32_v4 + n_bf16_v4 == 0) return;

    const int peer = rank ^ 1;
    if (tp_size == 2) {
#if defined(STRATA_USE_HIP)
        k_ar_fast_2gpu_host<<<1, 512, 0, stream>>>(
            f32_buf, n_f32_v4, bf16_buf, n_bf16_v4,
            d_bridge_buf[rank][rank], d_bridge_buf[rank][peer],
            d_bridge_flag[rank] + rank * 16, d_bridge_flag[rank] + peer * 16,
            d_seq[rank], d_timeout_err[rank]);
#else
        k_ar_fast_2gpu<<<1, 512, 0, stream>>>(
            f32_buf, n_f32_v4, bf16_buf, n_bf16_v4,
            d_peer_in[rank], d_peer_in[peer],
            d_peer_in_flag[rank], d_peer_in_flag[peer],
            d_seq[rank], d_timeout_err[rank]);
#endif
        return;
    }

    const int mode = (mode_override >= 0) ? mode_override : fast_mode;
    const int partner = rank ^ 2;
    // Cache-line separated flags in mapped host memory (stride 16 u32s = 64 bytes)
    uint32_t* my_hflag      = d_bridge_flag[rank] + rank * 16;
    uint32_t* partner_hflag = d_bridge_flag[rank] + partner * 16;

    if (mode == 0) {
        // Symmetric 2-Half Butterfly
        k_ar_fast_4gpu_butterfly<<<1, 512, 0, stream>>>(
            rank & 1,
            f32_buf, n_f32_v4, bf16_buf, n_bf16_v4,
            d_peer_in[rank], d_peer_in[peer],
            d_peer_out[rank], d_peer_out[peer],
            d_peer_in_flag[rank], d_peer_in_flag[peer],
            d_peer_out_flag[rank], d_peer_out_flag[peer],
            d_bridge_buf[rank][rank], d_bridge_buf[rank][partner],
            my_hflag, partner_hflag,
            d_seq[rank], d_timeout_err[rank]);
    } else {
        // Pair-Master Hierarchical
        k_ar_fast_4gpu_master<<<1, 512, 0, stream>>>(
            (rank & 1) == 0,
            f32_buf, n_f32_v4, bf16_buf, n_bf16_v4,
            d_peer_in[rank], d_peer_in[peer],
            d_peer_out[rank], d_peer_out[peer],
            d_peer_in_flag[rank], d_peer_in_flag[peer],
            d_peer_out_flag[rank], d_peer_out_flag[peer],
            d_bridge_buf[rank][rank], d_bridge_buf[rank][partner],
            my_hflag, partner_hflag,
            d_seq[rank], d_timeout_err[rank]);
    }
}

namespace {
template <typename T>
void nc_ar_launch_add(T* dst, const T* src, int64_t n_elems, cudaStream_t stream);
template <typename T>
void nc_ar_launch_add_bcast(T* dst, T* peer_dst, const T* src, int64_t n_elems, cudaStream_t stream);

template <>
void nc_ar_launch_add<__nv_bfloat16>(__nv_bfloat16* dst, const __nv_bfloat16* src,
                                     int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    const int64_t n_v4 = (n_elems + 7) >> 3;
    const int grid = (int)std::min<int64_t>((n_v4 + 255) / 256, 512);
    k_ar_add_bf16_inplace<<<grid, 256, 0, stream>>>(dst, src, n_elems);
}

template <>
void nc_ar_launch_add_bcast<__nv_bfloat16>(__nv_bfloat16* dst, __nv_bfloat16* peer_dst,
                                           const __nv_bfloat16* src, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    const int64_t n_v4 = (n_elems + 7) >> 3;
    const int grid = (int)std::min<int64_t>((n_v4 + 255) / 256, 512);
    k_ar_add_bf16_bcast<<<grid, 256, 0, stream>>>(dst, peer_dst, src, n_elems);
}

template <>
void nc_ar_launch_add<float>(float* dst, const float* src, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    const int64_t n_v4 = (n_elems + 3) >> 2;
    const int grid = (int)std::min<int64_t>((n_v4 + 255) / 256, 512);
    k_ar_add_f32_inplace<<<grid, 256, 0, stream>>>(dst, src, n_elems);
}

template <>
void nc_ar_launch_add_bcast<float>(float* dst, float* peer_dst,
                                   const float* src, int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    const int64_t n_v4 = (n_elems + 3) >> 2;
    const int grid = (int)std::min<int64_t>((n_v4 + 255) / 256, 512);
    k_ar_add_f32_bcast<<<grid, 256, 0, stream>>>(dst, peer_dst, src, n_elems);
}

template <typename T>
void nc_ar_large_impl(const NcTpAllReduce& ar, T* const* ptrs, int64_t n_elems,
                      const cudaStream_t* streams, bool wait_at_end) {
    if (!ar.initialized || ar.tp_size <= 1 || n_elems <= 0) return;

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    const int64_t max_slice_elems = (int64_t)(ar.large_buf_bytes / sizeof(T)) & ~int64_t(15);

    for (int64_t slice_off = 0; slice_off < n_elems; slice_off += max_slice_elems) {
        const int64_t slice_cnt = std::min(max_slice_elems, n_elems - slice_off);
        const bool is_last_slice = (slice_off + slice_cnt >= n_elems);
        const size_t slice_bytes = (size_t)slice_cnt * sizeof(T);

        // Record completion of compute streams on every GPU
        for (int r = 0; r < ar.tp_size; ++r) {
            cudaSetDevice(ar.dev_ids[r]);
            cudaEventRecord(ar.ev_ready[r], streams[r]);
        }

        if (ar.tp_size == 2) {
            // 2-GPU direct peer copy + add (both GPUs pull in parallel). Each rank's
            // in-place add writes the same source buffer that the peer's copy reads,
            // so the add MUST wait for the peer copy-completion event. The Phase 2
            // code only synchronised under DETERMINISTIC_VALIDATE, which masked a
            // normal-mode read/write race. Event dependencies make normal and
            // validation executions use the same ordering without host blocking.
            const bool det_ar = [] {
                const char* de = std::getenv("STRATA_NC_DETERMINISTIC_VALIDATE");
                const char* ae = std::getenv("STRATA_NC_AR_SYNC");
                return (de && *de && std::atoi(de) != 0) ||
                       (ae && *ae && std::atoi(ae) != 0);
            }();
            for (int r = 0; r < 2; ++r) {
                const int peer = r ^ 1;
                cudaSetDevice(ar.dev_ids[r]);
                cudaStreamWaitEvent(streams[r], ar.ev_ready[peer], 0);
                cudaMemcpyPeerAsync(ar.d_large_peer[r], ar.dev_ids[r],
                                    ptrs[peer] + slice_off, ar.dev_ids[peer], slice_bytes, streams[r]);
                cudaEventRecord(ar.ev_copy_done[r], streams[r]);
            }
            if (det_ar) {
                for (int r = 0; r < 2; ++r) {
                    cudaSetDevice(ar.dev_ids[r]);
                    (void)cudaStreamSynchronize(streams[r]);
                }
            }
            for (int r = 0; r < 2; ++r) {
                const int peer = r ^ 1;
                cudaSetDevice(ar.dev_ids[r]);
                // ptrs[r] is the source of the peer's copy: wait for that copy before overwriting it.
                cudaStreamWaitEvent(streams[r], ar.ev_copy_done[peer], 0);
                nc_ar_launch_add<T>(ptrs[r] + slice_off,
                                    reinterpret_cast<const T*>(ar.d_large_peer[r]),
                                    slice_cnt, streams[r]);
            }
            if (det_ar) {
                for (int r = 0; r < 2; ++r) {
                    cudaSetDevice(ar.dev_ids[r]);
                    (void)cudaStreamSynchronize(streams[r]);
                }
            }
            continue;
        }

        // 4-GPU Full-Duplex Pipelined NVLink + Dual-PEX DMA AllReduce on dedicated streams (overlaps with SM compute!)
        int S = (int)((slice_bytes + (2 * 1024 * 1024 - 1)) / (2 * 1024 * 1024));
        if (S < 1) S = 1;
        if (S > NcTpAllReduce::LARGE_MAX_CHUNKS) S = NcTpAllReduce::LARGE_MAX_CHUNKS;
        if (slice_bytes < 512 * 1024) S = 1;

        const int64_t chunk_elems = (((slice_cnt + S - 1) / S) + 15) & ~int64_t(15);

        // Dedicated ar_in_stream waits for both GPUs of its pair to finish producing ptrs[]
        for (int p = 0; p < 2; ++p) {
            const int m = p * 2;
            cudaSetDevice(ar.dev_ids[m]);
            cudaStreamWaitEvent(ar.ar_in_stream[p], ar.ev_ready[m], 0);
            cudaStreamWaitEvent(ar.ar_in_stream[p], ar.ev_ready[m + 1], 0);
            // Also ensure previous AllReduce finished reading h_large_buf[0/1]
            cudaStreamWaitEvent(ar.ar_in_stream[p], ar.ev_done[0], 0);
            cudaStreamWaitEvent(ar.ar_in_stream[p], ar.ev_done[1], 0);
        }

        // Stage 1 + 2: NVLink intra-pair reduce + D2H to pinned host RAM (chunked)
        int actual_S = 0;
        for (int k = 0; k < S; ++k) {
            const int64_t c_off = (int64_t)k * chunk_elems;
            if (c_off >= slice_cnt) break;
            actual_S = k + 1;
            const int64_t c_cnt = std::min(chunk_elems, slice_cnt - c_off);
            const size_t  c_bytes = (size_t)c_cnt * sizeof(T);
            const size_t  b_off = (size_t)c_off * sizeof(T);

            for (int p = 0; p < 2; ++p) {
                const int m = p * 2;
                const int peer = m + 1;
                cudaSetDevice(ar.dev_ids[m]);
                nc_ar_launch_add<T>(ptrs[m] + slice_off + c_off,
                                    ptrs[peer] + slice_off + c_off,
                                    c_cnt, ar.ar_in_stream[p]);
                cudaEventRecord(ar.ev_pair_done[p][k], ar.ar_in_stream[p]);

                cudaStreamWaitEvent(ar.dma_d2h[p], ar.ev_pair_done[p][k], 0);
                cudaMemcpyAsync(ar.h_large_buf[p] + b_off, ptrs[m] + slice_off + c_off,
                                c_bytes, cudaMemcpyDeviceToHost, ar.dma_d2h[p]);
                cudaEventRecord(ar.ev_d2h[p][k], ar.dma_d2h[p]);
            }
        }

        // Stage 3 + 4: Full-duplex H2D (from OTHER pair's host buffer) + Fused Final Sum & NVLink Broadcast
        for (int k = 0; k < actual_S; ++k) {
            const int64_t c_off = (int64_t)k * chunk_elems;
            const int64_t c_cnt = std::min(chunk_elems, slice_cnt - c_off);
            const size_t  c_bytes = (size_t)c_cnt * sizeof(T);
            const size_t  b_off = (size_t)c_off * sizeof(T);

            for (int p = 0; p < 2; ++p) {
                const int m = p * 2;
                const int peer = m + 1;
                const int other_p = p ^ 1;
                cudaSetDevice(ar.dev_ids[m]);

                cudaStreamWaitEvent(ar.dma_h2d[p], ar.ev_d2h[other_p][k], 0);
                cudaMemcpyAsync(ar.d_large_peer[m] + b_off, ar.h_large_buf[other_p] + b_off,
                                c_bytes, cudaMemcpyHostToDevice, ar.dma_h2d[p]);
                cudaEventRecord(ar.ev_h2d[p][k], ar.dma_h2d[p]);

                cudaStreamWaitEvent(ar.reduce_stream[p], ar.ev_h2d[p][k], 0);
                cudaStreamWaitEvent(ar.reduce_stream[p], ar.ev_d2h[p][k], 0);
                nc_ar_launch_add_bcast<T>(ptrs[m] + slice_off + c_off,
                                          ptrs[peer] + slice_off + c_off,
                                          reinterpret_cast<const T*>(ar.d_large_peer[m] + b_off),
                                          c_cnt, ar.reduce_stream[p]);
            }
        }

        for (int p = 0; p < 2; ++p) {
            cudaSetDevice(ar.dev_ids[p * 2]);
            cudaEventRecord(ar.ev_done[p], ar.reduce_stream[p]);
        }
        if (wait_at_end || !is_last_slice) {
            for (int r = 0; r < 4; ++r) {
                cudaSetDevice(ar.dev_ids[r]);
                cudaStreamWaitEvent(streams[r], ar.ev_done[0], 0);
                cudaStreamWaitEvent(streams[r], ar.ev_done[1], 0);
            }
        }
    }

    cudaSetDevice(prev_dev);
}
} // anonymous namespace

void NcTpAllReduce::allreduce_large_bf16(__nv_bfloat16* const* ptrs, int64_t n_bf16,
                                         const cudaStream_t* streams) const {
    nc_ar_large_impl<__nv_bfloat16>(*this, ptrs, n_bf16, streams, true);
}

void NcTpAllReduce::allreduce_large_f32(float* const* ptrs, int64_t n_f32,
                                        const cudaStream_t* streams) const {
    nc_ar_large_impl<float>(*this, ptrs, n_f32, streams, true);
}

void NcTpAllReduce::allreduce_large_f32_bf16(float* const* f32_ptrs, int64_t n_f32,
                                             __nv_bfloat16* const* bf16_ptrs, int64_t n_bf16,
                                             const cudaStream_t* streams) const {
    if (n_f32 > 0 && f32_ptrs) nc_ar_large_impl<float>(*this, f32_ptrs, n_f32, streams, true);
    if (n_bf16 > 0 && bf16_ptrs) nc_ar_large_impl<__nv_bfloat16>(*this, bf16_ptrs, n_bf16, streams, true);
}

void NcTpAllReduce::allreduce_large_bf16_begin(__nv_bfloat16* const* ptrs, int64_t n_bf16,
                                               const cudaStream_t* streams) const {
    nc_ar_large_impl<__nv_bfloat16>(*this, ptrs, n_bf16, streams, false);
}

void NcTpAllReduce::allreduce_large_f32_begin(float* const* ptrs, int64_t n_f32,
                                              const cudaStream_t* streams) const {
    nc_ar_large_impl<float>(*this, ptrs, n_f32, streams, false);
}

void NcTpAllReduce::allreduce_large_wait(const cudaStream_t* streams) const {
    if (!initialized || tp_size != 4) return;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (int r = 0; r < 4; ++r) {
        cudaSetDevice(dev_ids[r]);
        cudaStreamWaitEvent(streams[r], ev_done[0], 0);
        cudaStreamWaitEvent(streams[r], ev_done[1], 0);
    }
    cudaSetDevice(prev_dev);
}

uint32_t NcTpAllReduce::check_timeouts() const {
    if (!initialized) return 0;
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    uint32_t total = 0;
    for (int r = 0; r < tp_size; ++r) {
        cudaSetDevice(dev_ids[r]);
        uint32_t v = 0;
        cudaMemcpy(&v, d_timeout_err[r], sizeof(uint32_t), cudaMemcpyDeviceToHost);
        total += v;
    }
    cudaSetDevice(prev_dev);
    return total;
}

} // namespace strata::nemochonk
