// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/launch_fail.hpp"
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
#include <cstring>
#include "strata/kernels/megakernel.hpp"   // [claude 12-15] MkMat (q80_wmma.cuh)
#endif
#include "strata/kernels/wave_wait.cuh"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/sm75_series.hpp"
#include "s26_tsum.cuh"
#include "prod.cuh"
#if !defined(__HIPCC__)
#include "q8_1_il.cuh"
#endif
#include "strata/kernels/pdl.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/bf16_bits.hpp"   // [claude] q4lat: the shared gate in q4s_gu_kernel
#if __has_include("strata/core/geometry_selected.hpp") && defined(__HIPCC__)
#include "q4_route_bodies.cuh"   // [claude] q4topk: the routing bodies in q4_route_shared_kernel
#include <mutex>
#endif
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* x_, Q81Block* y_, int n_in) { STRATA_KACQ();
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    Q81Block* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) { STRATA_KACQ();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d = __fmaf_rn(d8[i], (float) (dot1 * sc[i]), sumf_d);
        sumf_m = __fmaf_rn(d8[i], (float) (dot2 * m[i]), sumf_m);
    }
    const float2 dm5f = __half22float2(dm5);
    return __fmaf_rn(dm5f.x, sumf_d, -(dm5f.y * sumf_m));
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ Prod q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return Prod{d2 * d8, (float) sumi};
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ Prod q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf = __fmaf_rn(d8[i], (float) (STRATA_DP4A(vi, u[i], 0) * sc), sumf);
    }
    return Prod{d3, sumf};
}

__device__ __forceinline__ auto q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
#if defined(STRATA_HIP_GFX906)
    // AMD: llama.cpp's HIP lookup (see iq_kernels.cu get_int_from_table_16): 4 v_perm_b32 per 8 values
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ Prod iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x, u0, sumi);
        sumi = STRATA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return Prod{d, (float) sumi};
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d = __fmaf_rn(d8[i], (float) (dot1 * sc[i]), sumf_d);
        sumf_m = __fmaf_rn(d8[i], (float) (dot2 * m[i]), sumf_m);
    }
    const float2 dm4f = __half22float2(dm4);
    return __fmaf_rn(dm4f.x, sumf_d, -(dm4f.y * sumf_m));
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ Prod q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf = __fmaf_rn(d8[i], (float) (STRATA_DP4A(vi, u[i], 0) * sc), sumf);
    }
    return Prod{d, sumf};
}

__device__ __forceinline__ auto q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ Prod small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return Prod{d, sumi * ds.x - 4 * ds.y};
}

__device__ __forceinline__ Prod small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return Prod{d, sumi * ds.x - 8 * ds.y};
}

__device__ __forceinline__ Prod small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return Prod{d0 * d1, float(sumi)};
}

__device__ __forceinline__ Prod small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = STRATA_DP4A(v.x, q8[i], sumi);
        sumi = STRATA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return Prod{d, (float) sumi};
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) { STRATA_KACQ();
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_W16 1   // [claude 12-15] W16: 9..16-column launches (the q4_lite build's 16-row batch windows)
#else
#define STRATA_W16 0
#endif
constexpr int MAX_NCOLS = STRATA_W16 ? 16 : 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return Prod{r.d2 * d8, (float) sumi};
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static auto apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static auto apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return Prod{d, (float) sumi};
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return Prod{r.d, sumi * ds.x - 4 * ds.y};
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return Prod{r.d, sumi * ds.x - 8 * ds.y};
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return Prod{r.d0 * d1, float(sumi)};
    }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
    __device__ static int dot(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* u = reinterpret_cast<const int*>(x->qs) + iqs;
        return STRATA_DP4A(r.v[1], u[1], STRATA_DP4A(r.v[0], u[0], 0));
    }
#endif
};
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(STRATA_Q80_SUM8)
// [claude 12-23] Q8_0 in the selected shapes: the 32 products of a block summed as integers over its four lanes, one conversion a block, a chain over
// the blocks k = b, b + 8, ... for each place b = lane / 4, then ((0+1)+(2+3)) + ((4+5)+(6+7)) - the order q80_wmma.cuh's matrix-core kernel takes, at
// every column count and in every form of the product (-DSTRATA_Q80_SUM8: the order before, 8 values a conversion)
#define STRATA_Q80_SUM32 1
__device__ __forceinline__ float q80s_acc(float acc, int s, float d) {
    s += __builtin_amdgcn_update_dpp(0, s, 0x161, 0xf, 0xf, false);
    s += __builtin_amdgcn_update_dpp(0, s, 0x162, 0xf, 0xf, false);
    return __fmaf_rn(d, (float) s, acc);
}
__device__ __forceinline__ float q80s_tree(float v) {   // every lane ends with the sum
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    return v;
}
// [dense-shared] q80pf: the interleaved SUM32 chain `for (kbx = lane / 4; kbx < bpr; kbx += 8) { load; dot }` taken U
// steps at a time: all U steps' weight loads (100% coalesced 272B/pass across 32 lanes, optional NT slc+dlc) issued
// first, then per-u L0/L1 activation loads + exact q80s_acc chain.  Same dots, same order, same d1*d0: BIT-EXACT.
typedef uint32_t q80_u2_a2 __attribute__((ext_vector_type(2), aligned(2)));
template<int NC, int U = 4, bool NT = true>
__device__ __forceinline__ void q80s_row_pf(const Q80Block* __restrict__ wr, const Q81Block* __restrict__ x, int x_stride,
                                            int bpr, int lane, float (&acc)[NC]) {
    const int kqs = 2 * (lane % 4);
    struct Wr { int v0, v1; unsigned short dh; };
    for (int k0 = lane / 4; k0 < bpr; k0 += 8 * U) {
        Wr w[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = k0 + 8 * u < bpr ? k0 + 8 * u : k0;
            const Q80Block* b = wr + k;
            if constexpr (NT) {
                const auto* qp = reinterpret_cast<const q80_u2_a2 __attribute__((address_space(1)))*>(
                    reinterpret_cast<uintptr_t>(b->qs + 4 * kqs));
                const auto* dp = reinterpret_cast<const unsigned short __attribute__((address_space(1)))*>(
                    reinterpret_cast<uintptr_t>(&b->d));
                const q80_u2_a2 qv = __builtin_nontemporal_load(qp);
                w[u] = Wr{(int) qv[0], (int) qv[1], __builtin_nontemporal_load(dp)};
            } else {
                w[u] = Wr{load_int_b2(b->qs, kqs), load_int_b2(b->qs, kqs + 1),
                          *reinterpret_cast<const unsigned short*>(&b->d)};
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            // a select, not a branch: a branch lets the compiler sink step u's loads under it, behind step u - 1's wait
            const bool in = u == 0 || k0 + 8 * u < bpr;
            const int k = in ? (k0 + 8 * u) : k0;
            const float d0 = __half2float(__ushort_as_half(w[u].dh));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + k;
                const int* q = reinterpret_cast<const int*>(xb->qs) + kqs;
                const float n = q80s_acc(acc[j], STRATA_DP4A(w[u].v1, q[1], STRATA_DP4A(w[u].v0, q[0], 0)),
                                         __low2float(xb->ds) * d0);
                acc[j] = in ? n : acc[j];
            }
        }
    }
}
// STRATA_Q80_PF=1: opt-in U-step prefetch (default 0: legacy 47V loop beats 100V PF on Q3_K_XL); STRATA_Q80_NT=0: cached loads
static bool q80_pf_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q80_PF"); return v != nullptr && v[0] != '0'; }();
    return on;
}
static bool q80_nt_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q80_NT"); return v == nullptr || v[0] != '0'; }();
    return on;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// [claude] q4split-20261207 (not compiled into the Flash-Next shape): the split-load GEMV body.  A wave issues ALL of its
// row's weight loads (every virtual warp g, every iteration it: <= IT x (2 dwords + scale) a lane) before the first dot
// product, instead of the interleaved `for (kbx) { load; apply; }`, so the whole row's bytes are in flight at once (pdl
// harness: -6.5..-6.8% on the 30-layer Q8_0 GDN dense chain at T1/T3).  The apply adds each (column, virtual warp)
// partial over the same kbx in the same order with the same F::apply, so every output is bitwise the interleaved one's.
// STRATA_Q4_SPLIT=0: the interleaved bodies.
#define STRATA_Q4_SPLIT_BODY 1
// column limits (ph.cpp, DRAM-resident weights, gfx1100): the split body wins at 1-6 columns (-4..-25%) and loses at 7-8
// (+5..+20%; the shared expert from 5 columns, the 4096-wide multi-row kernel only at 8)
constexpr int kSplitMaxNc = 6, kSplitMaxNcMulti = 7, kSplitMaxNcShared = 4;
static bool q4_split_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_SPLIT"); return v == nullptr || v[0] != '0'; }();
    return on;
}
// the per-block weight registers: F's own, except Q8_0, whose W converts the fp16 scale to f32 inside load - that
// conversion waits for the scale load right after issuing it (s_waitcnt vmcnt after every block), which serializes the
// row's loads again; SplitF<Q8_0> keeps the raw fp16 bits and converts them in apply (the same f32 value: bitwise)
template<typename F> struct SplitF { using T = F; };
struct Q80SplitF {
    using Block = Q80Block;
    using Base = SmallTraits<Q80Block, 8>;
    static constexpr int DIV = Base::DIV, T = Base::T, KBY = Base::KBY, BPI = Base::BPI;
    __device__ static int kqs(int tid) { return Base::kqs(tid); }
    struct W { int v[2]; unsigned short dh; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.dh = *reinterpret_cast<const unsigned short*>(&w->d);
        return r;
    }
    __device__ static auto apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        typename Base::W b;
        b.v[0] = r.v[0];
        b.v[1] = r.v[1];
        b.d0 = __half2float(__ushort_as_half(r.dh));
        return Base::apply(b, x, iqs);
    }
};
template<> struct SplitF<SmallTraits<Q80Block, 8>> { using T = Q80SplitF; };
// BPR (the row's weight blocks) is a template constant: every bounds check below folds at compile time, so the loads are
// one straight-line run (a runtime check puts each block's loads in its own branch, and the compiler then waits inside it)
template<typename F, int BPR> struct SplitW {
    static_assert(BPR % (WARP / F::T) == 0, "split: a virtual warp's blocks are whole lane groups");
    static constexpr int IT = (BPR + F::BPI - 1) / F::BPI;
    typename SplitF<F>::T::W w[WARPS][IT];
};
// the virtual-warp (g) form of native_mmvq_wave_exact_kernel: tid = lane + 32 g, kbx = tid / T + it * BPI
template<typename F, int BPR>
__device__ __forceinline__ constexpr bool split_has(int g, int it) { return (g * WARP) / F::T + it * F::BPI < BPR; }
template<typename F, int BPR>
__device__ __forceinline__ void split_load(SplitW<F, BPR>& r, const typename F::Block* __restrict__ wr, int lane) {
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int it = 0; it < SplitW<F, BPR>::IT; ++it) {
            const int kbx = tid / F::T + it * F::BPI;
            if (split_has<F, BPR>(g, it)) r.w[g][it] = SplitF<F>::T::load(wr + kbx, kqs);
        }
    }
}
template<typename F, int NC, int BPR>
__device__ __forceinline__ void split_apply(const SplitW<F, BPR>& r, const Q81Block* __restrict__ x, int x_stride, int lane,
                                            float (&tmp)[NC][WARPS]) {
#if defined(STRATA_Q80_SUM32)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {   // the chain in tmp[j][0]; q80s_tree finishes it
#pragma unroll
        for (int it = 0; it < SplitW<F, BPR>::IT; ++it)
#pragma unroll
            for (int g = 0; g < WARPS; ++g)
                if (split_has<F, BPR>(g, it)) {
                    const int tid = lane + g * WARP, kqs = F::kqs(tid), kbx = tid / F::T + it * F::BPI;
                    typename F::W b;
                    b.v[0] = r.w[g][it].v[0]; b.v[1] = r.w[g][it].v[1];
                    const float d0 = __half2float(__ushort_as_half(r.w[g][it].dh));
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
                        tmp[j][0] = q80s_acc(tmp[j][0], F::dot(b, xb, kqs), __low2float(xb->ds) * d0);
                    }
                }
        return;
    }
#endif
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int it = 0; it < SplitW<F, BPR>::IT; ++it) {
            const int kbx = tid / F::T + it * F::BPI;
            if (split_has<F, BPR>(g, it)) {
#pragma unroll
                for (int j = 0; j < NC; ++j) tmp[j][g] += SplitF<F>::T::apply(r.w[g][it], x + std::size_t(j) * x_stride + kbx * F::KBY, kqs);
            }
        }
    }
}

#endif

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static Prod apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.v[i].x, q8[i], sumi);
            sumi = STRATA_DP4A(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return Prod{d, (float) sumi};
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// B6 STRATA_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
// read at first use (not at load): a per-architecture default set at start (nv_defaults.hpp) must be seen
int g_b6_rows = -1;
int b6_rows_mode() { if (g_b6_rows < 0) { const char* v = std::getenv("STRATA_B6_MMVQ_ROWS"); g_b6_rows = v ? std::atoi(v) : 0; } return g_b6_rows; }

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                         int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) { STRATA_KACQ();
    const Q81Block* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// MODEL-UPDATE: the dense Q8_0 projections of Unsloth's files (all of attention, SSM and the shared expert are Q8_0
// there) take one row per block where that was measured faster - the same per-row sums and reduction as two rows per
// block (each row its own partials), so every output is the same bits.  q8_gemv_bench, 2-4 columns:
//   gfx1201 (R9700): n_in <= 4096 with n_out >= 4096 (qkv 2560->10240 73-79% -> 83-84% of the 644 GB/s, gate 2560->6144
//     51-68% -> 76-78%, q 2560->12288 74-80% -> 85-86%); 6144->2560 is slower there (79% -> 55-59%) and keeps two rows.
//   sm_86 (RTX A4000): every n_out >= 2048 (+1-4% at 2-4 columns, 6144->2560 at 6 columns 70% -> 76%).
// Other cards keep two rows until measured (STRATA_NO_MMVQ_ROWS2=1 forces one row everywhere; =0 keeps two everywhere).
int dev_class() {   // 1 = gfx12, 2 = sm_86, 0 = the rest; per device
    static int cls[16];   // 0 unknown, else class + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cls[dev] == 0) {
        int c = 0;
#if defined(__HIPCC__)
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
#else
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && minor == 6)
            c = 2;
#endif
        (void) cudaGetLastError();
        cls[dev] = c + 1;
    }
    return cls[dev] - 1;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        static const int env = [] {
            const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
            return v == nullptr || v[0] == '\0' ? -1 : v[0] != '0';
        }();
        if (env == 0) return false;
        const int c = dev_class();
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048);
    }
}

// ---- B6 STRATA_B6_MMVQ_ROWS (lab, opt-in): the exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block (the default kernel reloads it for every row
// it applies it to, and the K-quant scales once per column).  A thread keeps the same blocks (kbx = tid / T, stride
// BPI with WARPS warps), each (row, column) sum adds the same per-block values in the same order, and the cross-warp
// and warp reductions are the default kernel's: every output is bitwise the default exact layout's, so bitwise a
// single-column call.  Only the formats with a B6X below; the others keep the default kernel.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vl, vh, sc[2]; float d; };
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int off = 4 * (iqs / 16) + (iqs % 16) / 8;   // Q6KTraits::load's bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.u[i] = reinterpret_cast<const int*>(x[off + 2 * i].qs)[iqs % 8];
            r.d8[i] = __low2float(x[off + 2 * i].ds);
        }
        return r;
    }
    __device__ static W wload(const Q6KBlock* __restrict__ w, int iqs) {
        const Q6KTraits::W t = Q6KTraits::load(w, iqs);
        W r;
        r.vl = t.vl;
        r.vh = t.vh;
        r.sc[0] = t.scales[0];
        r.sc[1] = t.scales[4];
        r.d = t.d;
        return r;
    }
    __device__ static Prod dot(const W& w, const X& x) {   // q6_q8_dot_impl, the scales already in registers
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vil = (w.vl >> (4 * i)) & 0x0f0f0f0f;
            const int vih = ((w.vh >> (4 * i)) << 4) & 0x30303030;
            const int vi = __vsubss4(vil | vih, 0x20202020);
            sumf = __fmaf_rn(x.d8[i], (float) (STRATA_DP4A(vi, x.u[i], 0) * w.sc[i]), sumf);
        }
        return Prod{w.d, sumf};
    }
};
template<typename T, int KIND> struct B6XK {   // Q4_K (KIND 4) and Q5_K (KIND 5): the same activation fragment
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    __device__ static X xload(const Q81Block* bq8, int iqs) {
        X r;
        const int off = 2 * ((iqs / 2) / 4);   // the traits' bq8_offset
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + off + i;
            r.d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            r.u[2 * i] = q8[0];
            r.u[2 * i + 1] = q8[4];
        }
        return r;
    }
    __device__ static W wload(const typename T::Block* __restrict__ w, int iqs) { return T::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(w.aux);
        if constexpr (KIND == 4) return q4_q8_dot_impl(w.v, x.u, sc, sc + 2, w.dm, x.d8);
        else return q5_q8_dot_impl(w.vl, w.vh, x.u, sc, sc + 2, w.dm, x.d8);
    }
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.u0[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            r.u1[j] = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        }
        r.dx = __low2float(x[iqs / 4].ds);
        return r;
    }
    __device__ static W wload(const IQ4XSBlock* __restrict__ w, int iqs) { return IQ4XSTraits::load(w, iqs); }
    __device__ static Prod dot(const W& w, const X& x) {   // IQ4XSTraits::apply
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(w.v[j].x, x.u0[j], sumi);
            sumi = STRATA_DP4A(w.v[j].y, x.u1[j], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * x.dx;
        return Prod{d, (float) sumi};
    }
};

template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void b6_mmvq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                    float* __restrict__ y, int n_in, int n_out) {
    using XB = B6X<F>;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        typename XB::X xv[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const typename XB::W wv = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(wv, xv[j]);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// the B6 launch for a format that has a B6X: true when it ran.  g_b6_rows: 1 = 2 rows per block (the fastest on both
// cards in b6_mmvq_bench), else 2 / 4 / 8 rows.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        if (b6_rows_mode() <= 0 || !g_multi_exact || s26_tsum_on() || n_in / F::DIV < 1) return false;
        const int rows = b6_rows_mode() == 1 ? 2 : b6_rows_mode();
        const dim3 threads(WARP, WARPS);
        if (rows == 2)
            b6_mmvq_rows_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) / 2), threads, 0, s>>>(w, x, y, n_in, n_out);
        else if (rows == 8)
            b6_mmvq_rows_kernel<F, NCOLS, 8><<<unsigned((n_out + 7) / 8), threads, 0, s>>>(w, x, y, n_in, n_out);
        else
            b6_mmvq_rows_kernel<F, NCOLS, 4><<<unsigned((n_out + 3) / 4), threads, 0, s>>>(w, x, y, n_in, n_out);
        return true;
    }
}

#if defined(STRATA_Q4_SPLIT_BODY)
// [claude] q4split: native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false> (the exact multi-column layout, a
// 4-warp block of ROWS rows) with every (row, iteration) weight load issued before the first dot product; each (column,
// row) partial adds the same blocks in the same kbx order, the cross-warp and warp reductions are copied line for line
template<typename F, int NCOLS, int ROWS, int BPR>
__launch_bounds__(WARPS * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_split_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out) { STRATA_KACQ();
    constexpr int BPI = F::BPI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    constexpr int blocks_per_row = BPR;   // n_in / F::DIV, checked at launch
    constexpr int IT = (BPR + BPI - 1) / BPI;
    static_assert(BPR % (WARPS * WARP / F::T) == 0, "multi split: whole lane rounds");
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    using SF = typename SplitF<F>::T;   // raw fp16 scale (see SplitF)
    typename SF::W wv[IT][ROWS];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kbx = tid / F::T + it * BPI;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            wv[it][i] = SF::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
    }
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kbx = tid / F::T + it * BPI;
        {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += SF::apply(wv[it][i], x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}
template<typename F, int NCOLS, int ROWS>
bool multi_split_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, unsigned blocks, cudaStream_t s) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        return false;
    } else {
        if (!q4_split_on()) return false;
        const dim3 threads(WARP, WARPS);
        if (NCOLS > kSplitMaxNcMulti || n_in % F::DIV != 0 || n_out % ROWS != 0) return false;   // whole blocks of rows: no row check in the kernel
        switch (n_in / F::DIV) {   // the row lengths carried (n_in 1024 / 2048 / 4096)
            case 32: native_mmvq_multi_split_kernel<F, NCOLS, ROWS, 32><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); return true;
            case 64: native_mmvq_multi_split_kernel<F, NCOLS, ROWS, 64><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); return true;
            case 128: native_mmvq_multi_split_kernel<F, NCOLS, ROWS, 128><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); return true;
            default: return false;
        }
    }
}
#endif

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
#if defined(STRATA_Q4_SPLIT_BODY)
    if (!s26_tsum_on() && multi_split_launch<F, NCOLS, ROWS>(w, x, y, n_in, n_out, blocks, s)) return;
#endif
    if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_W16
        case 9: launch_multi_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 10: launch_multi_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 11: launch_multi_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 12: launch_multi_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 13: launch_multi_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 14: launch_multi_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 15: launch_multi_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 16: launch_multi_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); break;
#endif
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

#if !defined(__HIPCC__)   // CUDA only: the HIP paths keep native_mmvq's kernels
// ============================ ncols = 2..4 from interleaved activations (fork F4, Eddoursul) ============================
//
// `native_quantize_q8_1_il` also writes the columns interleaved (native_mmvq.hpp), so one load reads the same int of
// every column. A warp takes R rows and walks their blocks in the chunks of the exact layout above - its lane l's chunk
// m is what thread 32 (m % 4) + l does in iteration m / 4 - with a sum per virtual warp, added in warp order before the
// xor tree; each weight block is decoded once (the traits' `load`) and every column takes the single-column dot's own
// expression (the same *_q8_dot_impl calls), so each value is bitwise the multi-column kernel's. K-quants read the
// block-major copy; IQ4_XS, whose lanes read the same int of consecutive blocks, the position-major one.
struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
};
struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
// Q3_K (143-dense): the Q2_0 pack's dense projections are mostly Q3_K, which only had the exact layout's kernel. The
// dot is q3_q8_dot_impl, the multi-column kernel's own call, on the same four blocks' ints and scales.
struct IlQ3K {
    using F = Q3KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[4][NC];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, iqs % 8, u[i]);
            x.scales(b, d8[i]);
        }
        // q3_q8_dot_impl's arithmetic with the column-independent part done once: the four scales, and the four sets of
        // signed values (vil - vih, vih = 4 where the high bit is set, is vil | 0xFC in that byte: vil is 0..3, so nothing
        // saturates and it is __vsubss4's result)
        int vi[4], sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = r.scale_offset + 2 * i;
            const int isc_low = isc % 8;
            const int sc_shift_low = 4 * (isc / 8);
            const int sc_low = (r.scales[isc_low] >> sc_shift_low) & 0xf;
            const int isc_high = isc % 4;
            const int sc_shift_high = 2 * (isc / 4);
            const int sc_high = ((r.scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
            sc[i] = (sc_low | sc_high) - 32;
            vi[i] = ((r.vl >> (2 * i)) & 0x03030303) | (((r.vh >> i) & 0x01010101) * 252);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sumf = __fmaf_rn(d8[i][c], (float) (STRATA_DP4A(vi[i], u[i][c], 0) * sc[i]), sumf);
            out[c] = r.d * sumf;
        }
    }
};
struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_impl(r.vl, r.vh, uc, r.scales, r.d, dc);
        }
    }
};

template <typename I, int NC, int R>
__launch_bounds__(4 * WARP)
__global__ void native_mmvq_il_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                      const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    // A grid-stride loop over the row groups, though the grid gives each warp one: without it ptxas gives several
    // instances fewer registers (the fork measured Q6_K's at 3 columns 10-50% slower).
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float acc[4][R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        for (int m0 = 0; m0 < nm; m0 += 4) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = SUB * (m0 + v) + lane / F::T;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                        const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                        float o[NC];
                        I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
                s += acc[1][i][c];
                s += acc[2][i][c];
                s += acc[3][i][c];
                s = warp_sum(s);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

template <typename I, int R>
void launch_il(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {   // 143-dense: one column reads the plain q8_1 blocks (x_il is then the caller's x_q8_1)
        native_mmvq_il_kernel<I, 1, R><<<blocks, 4 * WARP, 0, s>>>(w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define STRATA_IL_CASE(N) case N: native_mmvq_il_kernel<I, N, R><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); break;
        STRATA_IL_CASE(2) STRATA_IL_CASE(3) STRATA_IL_CASE(4)
#undef STRATA_IL_CASE
        // 147-verify: 5..8 columns (the cp = 8 copy) at 1 or 2 rows a warp; launch_il_rows maps 4 rows to 2 there
#define STRATA_IL_CASE(N) case N: if constexpr (R <= 2) native_mmvq_il_kernel<I, N, R><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); break;
        STRATA_IL_CASE(5) STRATA_IL_CASE(6) STRATA_IL_CASE(7) STRATA_IL_CASE(8)
#undef STRATA_IL_CASE
        default: throw std::invalid_argument("native_mmvq_il requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ncols > 4 && r == 4) r = 2;   // 5..8 columns: 1 or 2 rows a warp
    switch (r) {
    case 1: launch_il<I, 1>(weights, x_il, y, n_in, n_out, ncols, s); break;
    case 4: launch_il<I, 4>(weights, x_il, y, n_in, n_out, ncols, s); break;
    default: launch_il<I, 2>(weights, x_il, y, n_in, n_out, ncols, s); break;
    }
}

// The interleaved copy (native_mmvq.hpp) of columns already quantized into plain q8_1 blocks, whoever wrote them (the
// quantizer, a fused norm): the same bytes, one int of a block a thread.
__global__ void native_q8_1_interleave_kernel(const Q81Block* __restrict__ y, int* __restrict__ bm, int* __restrict__ pm,
                                              float* __restrict__ dl, int nb, int n_total, int cp) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_total) return;
    const int c = i / (nb * 8), r = i - c * nb * 8, b = r / 8, p = r % 8;
    const Q81Block& blk = y[std::size_t(c) * nb + b];
    const int q = reinterpret_cast<const int*>(blk.qs)[p];
    bm[(std::size_t(b) * 8 + p) * cp + c] = q;
    pm[(std::size_t(p) * nb + b) * cp + c] = q;
    if (p == 0) dl[std::size_t(b) * cp + c] = __low2float(blk.ds);
}

// native_quantize_q8_1_kernel and native_q8_1_interleave_kernel in one launch: the same q8_1 blocks, and the
// interleaved copy's ints and scales (an int is four codes, gathered from lanes 4p..4p+3 with two shuffles).
__global__ void native_quantize_q8_1_il_kernel(const float* __restrict__ x, Q81Block* __restrict__ y,
                                               int* __restrict__ bm, int* __restrict__ pm, float* __restrict__ dl,
                                               int n_in, int n_total, int cp) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_total) return;   // n_total is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    const auto ds = q8_1_ds(d, sum);
    if (i % Q8K == 0) y[i / Q8K].ds = ds;
    const int lane = int(threadIdx.x) & 31;
    unsigned v = unsigned(uint8_t(q)) << (8 * (lane & 3));
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    const int nb = n_in / Q8K, c = i / n_in, b = (i - c * n_in) / Q8K, pp = lane >> 2;
    if ((lane & 3) == 0) {
        bm[(std::size_t(b) * 8 + pp) * cp + c] = int(v);
        pm[(std::size_t(pp) * nb + b) * cp + c] = int(v);
    }
    if (lane == 0) dl[std::size_t(b) * cp + c] = __low2float(ds);
}

#endif  // !__HIPCC__

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
}
// the rows of a quantize (one vector of ncols * n_in elements: any count) - a batch window's, up to 32
#if STRATA_W16
void validate_rows(int n_in, int ncols) { validate_shape(n_in, ncols > MAX_NCOLS && ncols <= 32 ? MAX_NCOLS : ncols); }
#else
#define validate_rows validate_shape   // flash_next: the very same calls (its build stays byte-identical)
#endif
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


#if defined(STRATA_HIP_GFX906) || defined(STRATA_USE_HIP)
// One wave per row: four wave64 groups on gfx906 or eight wave32 groups on RDNA.
// The wave reduces its row without cross-wave LDS partials or a block barrier.
// All column counts 1..8 use the same summation order, preserving multi-token
// versus single-token consistency within this layout. Rounding can differ from
// the generic layout. gfx906 retains its existing STRATA_MMVQ_WAVE switch;
// RDNA uses STRATA_RDNA_MMVQ_WAVE=1 (all shapes) or 2 (measured small-format shapes).
#if defined(STRATA_HIP_GFX906)
constexpr int NATIVE_WAVE = 64;
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";
#else
// RDNA wave32 prototype, opt-in until measured and checked on the target card.
constexpr int NATIVE_WAVE = 32;
// [claude] 2026-11-11: read at first use, not at static initialisation, so the gfx1100 table of
// strata/core/arch_defaults (applied in main, after the device is known) can set STRATA_RDNA_MMVQ_WAVE=3
struct RdnaWaveMode { bool exact, shapes, off; };
static const RdnaWaveMode& rdna_wave_mode() {
    static const RdnaWaveMode m = [] {
        const char* e = std::getenv("STRATA_RDNA_MMVQ_WAVE");
        RdnaWaveMode r{};
        r.exact = e && std::string(e) == "3";
        r.shapes = r.exact || (e && std::string(e) == "2");
        r.off = !(r.exact || r.shapes || (e && std::string(e) == "1"));
        return r;
    }();
    return m;
}
#define g_wave_exact (rdna_wave_mode().exact)
#define g_wave_shapes (rdna_wave_mode().shapes)
#define g_wave_off (rdna_wave_mode().off)
#endif
constexpr int NATIVE_WAVES_PER_BLOCK = 256 / NATIVE_WAVE;
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPIW = NATIVE_WAVE / F::T;
    static_assert(NATIVE_WAVE % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) % NATIVE_WAVE;
    const int row0 = (int(blockIdx.x) * NATIVE_WAVES_PER_BLOCK + int(threadIdx.x) / NATIVE_WAVE) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = NATIVE_WAVE / 2; off > 0; off >>= 1) v += __shfl_xor(v, off, NATIVE_WAVE);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// Emulate the generic four-warp partial sums inside one wave's registers.
// The partial and lane reduction order stays the same, without the LDS exchange
// and block barrier. Mode 3 is experimental until bitwise and timing checks pass.
#if defined(STRATA_Q80_SUM32)
template<typename F, int NCOLS, bool PF = false, bool NT = false>
#else   // [maintainers 12-31] the Flash-Next build keeps the kernel's name (and code) as it was
template<typename F, int NCOLS>
#endif
__launch_bounds__(256)
__global__ void native_mmvq_wave_exact_kernel(const typename F::Block* __restrict__ w,
                                             const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out) { STRATA_KACQ_IF(NCOLS < 7);   // [claude] q4aql: 7-8 columns keep the packet acquire (+1.4 us in-kernel)
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][WARPS] = {};
#if defined(STRATA_Q80_SUM32)
    if constexpr (PF && std::is_same_v<F, SmallTraits<Q80Block, 8>>) {   // [dense-shared] q80pf (bitwise)
        float a[NCOLS] = {};
        q80s_row_pf<NCOLS, 4, NT>(w + std::size_t(row) * blocks_per_row, x, x_stride, blocks_per_row, lane, a);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) tmp[j][0] = a[j];
    } else
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        const int kqs = F::kqs(lane);
        for (int kbx = lane / 4; kbx < blocks_per_row; kbx += 8) {
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
                tmp[j][0] = q80s_acc(tmp[j][0], F::dot(wv, xb, kqs), __low2float(xb->ds) * wv.d0);
            }
        }
    } else
#endif
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
        for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
                tmp[j][g] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * F::KBY, kqs);
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#if defined(STRATA_Q80_SUM32)
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            const float v = q80s_tree(tmp[j][0]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
            continue;
        }
#endif
        float v = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) v += tmp[j][g];
        v = warp_sum(v);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}
#endif

#if defined(STRATA_Q4_SPLIT_BODY)
template<typename F, int NCOLS, int BPR>
__launch_bounds__(256)
__global__ void native_mmvq_wave_split_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) { STRATA_KACQ();
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    SplitW<F, BPR> r;   // BPR == blocks_per_row (launch)
    split_load<F, BPR>(r, w + std::size_t(row) * blocks_per_row, lane);
    float tmp[NCOLS][WARPS] = {};
    split_apply<F, NCOLS, BPR>(r, x, x_stride, lane, tmp);
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#if defined(STRATA_Q80_SUM32)
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            const float v = q80s_tree(tmp[j][0]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
            continue;
        }
#endif
        float v = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) v += tmp[j][g];
        v = warp_sum(v);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}
// native_mmvq_wave_exact_kernel's launch in the split form (Q8_0 only: Qwen4's dense projections): true when it ran
template<typename F, int NCOLS>
bool wave_split_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, unsigned blocks, cudaStream_t s) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        return false;
    } else {
        if (!q4_split_on() || NCOLS > kSplitMaxNc) return false;
        if (n_in % F::DIV != 0) return false;
        switch (n_in / F::DIV) {   // the row lengths carried (n_in 512 / 1024 / 2048)
            case 16: native_mmvq_wave_split_kernel<F, NCOLS, 16><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); return true;
            case 32: native_mmvq_wave_split_kernel<F, NCOLS, 32><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); return true;
            case 64: native_mmvq_wave_split_kernel<F, NCOLS, 64><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out); return true;
            default: return false;
        }
    }
}
#endif

template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    constexpr int R = 1;
    const unsigned blocks = unsigned((std::size_t(n_out) + NATIVE_WAVES_PER_BLOCK * R - 1) / (NATIVE_WAVES_PER_BLOCK * R));
    // STRATA_MMVQ_R=2/4 (multi-column calls only): rows per wave, the activation loads shared across them
    static const int rr = [] { const char* v = std::getenv("STRATA_MMVQ_R"); return v ? std::atoi(v) : 1; }();
    if (NCOLS > 1 && rr == 2) {
        native_mmvq_wave_kernel<F, NCOLS, 2><<<unsigned((std::size_t(n_out) + NATIVE_WAVES_PER_BLOCK * 2 - 1) / (NATIVE_WAVES_PER_BLOCK * 2)), 256, 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
    if (NCOLS > 1 && rr == 4) {
        native_mmvq_wave_kernel<F, NCOLS, 4><<<unsigned((std::size_t(n_out) + NATIVE_WAVES_PER_BLOCK * 4 - 1) / (NATIVE_WAVES_PER_BLOCK * 4)), 256, 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#if defined(STRATA_Q80_SUM32)
    if (g_wave_exact || std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
#else
    if (g_wave_exact) {
#endif
#if defined(STRATA_Q4_SPLIT_BODY)
        if (wave_split_launch<F, NCOLS>(w, x, y, n_in, n_out, blocks, s)) return;
#endif
#if defined(STRATA_Q80_SUM32)
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            if (q80_pf_on()) {
                if (q80_nt_on()) native_mmvq_wave_exact_kernel<F, NCOLS, true, true><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
                else             native_mmvq_wave_exact_kernel<F, NCOLS, true, false><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
                return;
            }
        }
#endif
        native_mmvq_wave_exact_kernel<F, NCOLS><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
        return;
    }
#endif
    native_mmvq_wave_kernel<F, NCOLS, R><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_W16
        case 9: wave_launch_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 10: wave_launch_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 11: wave_launch_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 12: wave_launch_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 13: wave_launch_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 14: wave_launch_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 15: wave_launch_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 16: wave_launch_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); break;
#endif
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= 8");
    }
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
#else
#define STRATA_WAVE_MMVQ(...)
#endif

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#if defined(STRATA_Q80_SUM32)
    if constexpr (std::is_same_v<Weight, Q80Block>) {   // one order for every shape: the wave kernels only
        wave_launch<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
#endif
    // gfx1100 screen: short output matrices lose occupancy with one wave/row;
    // 6144-wide projections were tied. Keep their existing layout in mode 2.
    // Selection depends only on shape, never on the number of verify tokens.
    if (!g_wave_shapes || n_in <= 1024 || (n_in <= 2560 && n_out >= 1024)) {
        STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    }
#else
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
#endif
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// STRATA_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
#if defined(__HIPCC__)
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_SM60");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (STRATA_Q8_SM60=1)\n");
        return yes;
    }();
    return on;
#endif
}
#if !defined(__HIPCC__)
#include "q8_sm60.cuh"
#endif

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#if defined(__HIPCC__)
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
#else
#define STRATA_Q8P_LOAD(p) __ldcs(p)
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {   // the shapes native_q8_0_packed_kernel was measured on
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
#if !defined(__HIPCC__)
    if (q8_sm60_on() && !registry.empty()) {
        const auto found = registry.find(weights);
        if (found != registry.end() && found->second.n_in == n_in && found->second.n_out == n_out) {
            validate_pointer(x_q8_1);
            validate_pointer(y);
            validate_stream(stream);
            if (q8sm60::launch(found->second.qs, found->second.d, static_cast<const Q81Block*>(x_q8_1), y, n_in,
                               n_out, ncols, static_cast<cudaStream_t>(stream))) {
                launch_check();
                return true;
            }
            // a shape the Pascal kernel declines: the exact packed kernel only where it was measured, else the GGUF layout
            if (!q8_packed_shape(n_in, n_out)) return false;
        }
    }
#endif
    if (registry.empty() || (ncols > 1 && !g_multi_exact)) return false;   // packed = the EXACT layout only
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_W16
        case 9: q8_packed_launch<9>(found->second, x, y, s); break;
        case 10: q8_packed_launch<10>(found->second, x, y, s); break;
        case 11: q8_packed_launch<11>(found->second, x, y, s); break;
        case 12: q8_packed_launch<12>(found->second, x, y, s); break;
        case 13: q8_packed_launch<13>(found->second, x, y, s); break;
        case 14: q8_packed_launch<14>(found->second, x, y, s); break;
        case 15: q8_packed_launch<15>(found->second, x, y, s); break;
        case 16: q8_packed_launch<16>(found->second, x, y, s); break;
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}


// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = __low2float(xb[bq8_offset + 2 * i].ds);
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (owned: allocated by native_q6_k_pack, freed by native_q6_k_unpack)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_W16
        case 9: q6_packed_launch<9>(found->second, x, y, s); break;
        case 10: q6_packed_launch<10>(found->second, x, y, s); break;
        case 11: q6_packed_launch<11>(found->second, x, y, s); break;
        case 12: q6_packed_launch<12>(found->second, x, y, s); break;
        case 13: q6_packed_launch<13>(found->second, x, y, s); break;
        case 14: q6_packed_launch<14>(found->second, x, y, s); break;
        case 15: q6_packed_launch<15>(found->second, x, y, s); break;
        case 16: q6_packed_launch<16>(found->second, x, y, s); break;
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
    launch_check();
    return true;
}
} // namespace

bool native_q8_0_packed_enabled() {
#if defined(STRATA_Q80_SUM32)
    // this build sums a Q8_0 row in 32-value blocks; the packed kernel sums 8, so its last bit would depend on how many rows share a launch
    static const bool said = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        if (v && v[0] == '1') std::fprintf(stderr, "strata: STRATA_Q8_PACKED is not available in this build (it would round differently)\n");
        return true;
    }();
    (void) said;
    return q8_sm60_on();
#endif
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled || q8_sm60_on();
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    return q8_packed_shape(n_in, n_out);
}

namespace {
std::unordered_map<const void*, void*>& q8_sm60_owned() {   // packed copies made here (the head), freed by release
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    q8sm60::pack_kernel<<<unsigned((count + 255) / 256), 256>>>(static_cast<const Q80Block*>(weights), qs, d, count);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        std::fprintf(stderr, "strata q8 sm60: packing the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
    q8_sm60_owned()[weights] = packed;
    std::fprintf(stderr, "strata q8 sm60: packed %s (%d x %d, %.0f MiB more VRAM)\n", what, n_out, n_in,
                 double(bytes) / 1048576.0);
    return true;
#endif
}

void native_q8_0_sm60_release(const void* weights) {
    auto& owned = q8_sm60_owned();
    const auto it = owned.find(weights);
    if (it == owned.end()) return;
    q8_packed_registry().erase(weights);
    cudaFree(it->second);
    owned.erase(it);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(Q81Block));
        cudaMalloc(&ya, std::size_t(4) * n_out * 4);
        cudaMalloc(&yb, std::size_t(4) * n_out * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        cudaStreamDestroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    cudaFree(found->second.base);
    registry.erase(found);
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return b6_rows_mode(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_rows(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_rows(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_rows(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                         static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q20Traits)
#if !defined(__HIPCC__)
    // one column always (bitwise the single-column kernel); two to four only where the exact layout is the one in use
    if (ncols <= 4 && (ncols == 1 || g_multi_exact) && q2_0_warp_rows_on()) {
        const auto* w = static_cast<const Q20Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int warps = (n_out + kQ20WarpRows - 1) / kQ20WarpRows;
        const unsigned blocks = unsigned((warps + WARPS - 1) / WARPS);
        switch (ncols) {
            case 1: q2_0_warp_rows_kernel<1><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 2: q2_0_warp_rows_kernel<2><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 3: q2_0_warp_rows_kernel<3><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            default: q2_0_warp_rows_kernel<4><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
        }
        launch_check();
        return;
    }
#endif
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
    else
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_Q80_SUM32)
    return false;   // (that kernel's order; two calls)
#endif
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    if (ggml_type != 8 || !g_multi_exact || ncols < 2 || ncols > 8 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
#include "q80_wmma.cuh"   // (inside namespace strata::kernels: its Q80Block / Q81Block)
#endif
void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
    if (!q8_packed_registry().count(weights) &&
        q80w::launch(weights, (const MkMat*) nullptr, x_q8_1, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream)))
        return;   // [claude 12-15] W1: exact, matrix cores
#endif
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
#if __has_include("strata/core/geometry_selected.hpp")
    case 30: block_elems = 2; block_bytes = 4; break;   // [claude] q8xl: BF16 rows (the TP slices' byte count)
#endif
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
#if STRATA_W16
    // [claude 12-23] 17..32 columns in one pass over the weights (kq_wmma.cuh: every column's bits as at any other count)
    if (ncols > MAX_NCOLS && ncols <= 32 && rdna_q6k_enabled() &&
        ((ggml_type == 14 && rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) ||
#if defined(STRATA_Q80_SUM32)
         (ggml_type == 8 && !q8_packed_registry().count(weights) &&
          q80w::launch(weights, (const MkMat*) nullptr, x_q8_1, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream))) ||
#endif
         ((ggml_type == 12 || ggml_type == 13 || ggml_type == 23) && rdna_kq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)))) return;
    if (ncols > MAX_NCOLS) {   // [claude 12-15] W32: 17..32-column windows in 16-column launches (each column as before)
        for (int c0 = 0; c0 < ncols; c0 += MAX_NCOLS)
            native_mmvq(ggml_type, weights, (const uint8_t*) x_q8_1 + (size_t) c0 * (size_t) (n_in / 32) * 36, y + (size_t) c0 * (size_t) n_out,
                        n_in, n_out, ncols - c0 < MAX_NCOLS ? ncols - c0 : MAX_NCOLS, stream);
        return;
    }
#endif
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12:
        if (rdna_q6k_enabled() && rdna_kq_mmvq(12, weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13:
        if (rdna_q6k_enabled() && rdna_kq_mmvq(13, weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14:
        if (rdna_q6k_enabled() && rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23:
        if (rdna_q6k_enabled() && rdna_kq_mmvq(23, weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21:   // IQ3_S: the RDNA multi-column kernel under STRATA_RDNA_IQ3S=1 (the Huihui IQ3 dense projections)
        {
            static const bool iq3s = [] { const char* v = std::getenv("STRATA_RDNA_IQ3S"); return v != nullptr && v[0] == '1'; }();
            if (iq3s && rdna_q6k_enabled() && rdna_kq_mmvq(21, weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        }
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

#if !defined(__HIPCC__)
std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = n_in * ncols;
    native_quantize_q8_1_il_kernel<<<unsigned((n_total + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), n_in, n_total, cp);
    launch_check();
}

void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 8) throw std::invalid_argument("native_q8_1_interleave requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = nb * 8 * ncols;
    native_q8_1_interleave_kernel<<<unsigned((n_total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), nb, n_total, cp);
    launch_check();
}

namespace {
// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has none yet: nobody measured it (we have no such card), so
// it takes the shared table, which sits between the measured sm_86 and sm_120.  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_89[]` and add {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: STRATA_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean), the same rule - per cell the
// rows count whose every measured shape takes at least 3% off native_mmvq's time (e.g. the Q5_K head at 3 columns
// 1094 -> 821 us, Q6_K 12288 rows 68.9 -> 47.9 us), else 0; unmeasured classes take a neighbour's value (PR 1401)
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 2, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 1}, {0, 2, 2, 2, 2}, {0, 2, 2, 4, 2}}},   // Q6_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
// RTX 30-series (sm_86), 143-dense: read off mmvq_il_parity --bench --emit-table on an RTX A4000 with the engine's real
// shapes (the output projections have 6144 inputs, not 4096), per cell the rows count whose worst measured shape is under
// 0.97 of native_mmvq's time. The four older rows are the shared table's; Q3_K (the Q2_0 pack's main dense type) is new.
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
};
// RTX PRO 5000 Blackwell (sm_120), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 0, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 0, 2, 1, 1}, {0, 0, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  STRATA_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr Il58Arch kIl58Arch[] = {
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // a 12.0 card with 80+ SMs (il_cc)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels (STRATA_MMVQ_IL_T1=0 turns this off).
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
};
bool il_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}
bool il_t1_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_T1"); return on; }
bool il_q3k_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_Q3K"); return on; }
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // 143-dense: RTX A4000 with the real shapes (Q3_K added)
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  Only 12.0 cards with 80+ SMs (il_cc's 1201) take it: the shared table
    // was measured on an RTX 5070 (48 SMs) and stays that card's
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
};
// STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 2-4, r* = rows a warp 0/1/2/4 for the five n_out classes).  Parsed once.
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
const std::vector<IlEnvRow>& il_env_rows() {
    static const std::vector<IlEnvRow> v = [] {
        std::vector<IlEnvRow> out;
        const char* e = std::getenv("STRATA_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                            &r[4], &used) >= 7 && n >= 1 && n <= 4) {
                IlEnvRow x{t, n, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) { ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4); x.r[i] = (uint8_t) r[i]; }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: rows must be 0/1/2/4 - entry ignored\n");
            } else {
                std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: cannot read '%s' (type:ncols:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}
}  // namespace
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
int native_mmvq_il_rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table
        static const bool wide = il_env_on("STRATA_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc)
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
        return 0;
    }
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return e.r[cls];
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); STRATA_MMVQ_IL_T1=0 turns it off
        if (!il_t1_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc)
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // STRATA_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    static const bool own120 = il_env_on("STRATA_MMVQ_IL_120");   // 147-verify: =0 gives a big 12.0 card the shared table again
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr && (cc != 1201 || own120)) { t = a.t; n = a.n; }
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}
namespace {
int il_cc() {
    static int cc[16] = {};   // by device ordinal, 0 unknown
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { cudaGetLastError(); return 0; }
        cc[dev] = maj * 10 + mnr;
        // 147-verify: a 12.0 card with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) answers 1201, its own table's key;
        // a smaller one (RTX 5070: 48 SMs) keeps 120 and the shared table it was measured into
        int sms = 0;
        if (cc[dev] == 120 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= 80)
            cc[dev] = 1201;
        cudaGetLastError();
    }
    return cc[dev];
}
int il_rows(int type, int ncols, int n_out) { return native_mmvq_il_rows_for(il_cc(), type, ncols, n_out); }
int g_tune_rows = 0;   // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table)
}  // namespace
void native_mmvq_il_tune(int rows) { g_tune_rows = rows; }

namespace {
// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing keeps native_mmvq's kernels unless STRATA_SM75_PERF=1 (kIlRows_75)
// Volta (PR 1401): opt-in with STRATA_SM70_TABLE=1 until the author confirms on a V100 with the final code
bool sm70_opt_in() { const char* v = std::getenv("STRATA_SM70_TABLE"); return v != nullptr && std::atoi(v) != 0; }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  STRATA_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// STRATA_SM75_IL=0 / 1 forces the table off / on; unset it follows STRATA_SM75_PERF=1 (Turing only)
bool sm75_il_on(int major, int minor) { return strata::sm75_switch("STRATA_SM75_IL", major, minor); }
bool sm60_table_on() { const char* v = std::getenv("STRATA_SM60_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  STRATA_SM61_TABLE=0 keeps native_mmvq's kernels.
bool sm61_table_on() { const char* v = std::getenv("STRATA_SM61_TABLE"); return v == nullptr || std::atoi(v) != 0; }
bool il_arch_ok() {
    static int ok[16] = {};   // 0 unknown, 1 yes, -1 no, by device ordinal
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   (major >= 8 || (major == 7 && minor == 0 && sm70_opt_in()) || (major == 7 && minor == 5 && sm75_il_on(major, minor)) ||
                    (major == 6 && minor == 0 && sm60_table_on()) || (major == 6 && minor == 1 && sm61_table_on()))) ? 1 : -1;
    }
    return ok[dev] > 0;
}
}  // namespace

bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8 || !g_multi_exact || !il_arch_ok()) return false;
    return (g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out)) != 0 &&
           (ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 11);
}

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
    if (!native_mmvq_il_supported(ggml_type, ncols, n_out)) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const int r = g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out);
    validate_shape(n_in, ncols, QK);
    validate_pointer(weights);
    if (ncols == 1) x_il = x_q8_1;   // one column: the plain blocks, no interleaved copy
    validate_pointer(x_il);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
    case 23: launch_il_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 12: launch_il_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 13: launch_il_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 14: launch_il_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 11: launch_il_rows<IlQ3K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    }
    launch_check();
}

#else  // HIP: no interleaved path
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
#endif  // !__HIPCC__

bool rdna_mmvq_pair(int type, const void* w1, const void* w2, const void* xq, float* y1, float* y2, int n_in,
                    int n_out1, int n_out2, int ncols, void* stream) {
#if __has_include("strata/core/geometry_selected.hpp")   // [claude 12-24] on (13.60 -> 13.45 ms a window at 16 streams; the matrix-core kernel takes both in one launch)
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_PAIR"); return v == nullptr || v[0] != '0'; }();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_PAIR"); return v != nullptr && v[0] == '1'; }();
#endif
    if (!on || !rdna_q6k_enabled() || !w1 || !w2 || !xq || !y1 || !y2) return false;
    // only where each matrix's own native_mmvq call would take these same rdna kernels
    switch (type) {
        case 14: return rdna_q6k_mmvq2(w1, xq, y1, n_in, n_out1, ncols, stream, w2, y2, n_out2);
        case 12: case 13: case 23: return rdna_kq_mmvq2(type, w1, xq, y1, n_in, n_out1, ncols, stream, w2, y2, n_out2);
        default: return false;
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4lat-20261206 (not compiled into the Flash-Next shape): Qwen4-35B-A3B's shared expert (Q8_0 gate / up / down,
// n_embd 2048, n_ff 512) in two launches instead of five: shared_expert_multi ran gate and up as two small_mmvq calls
// (512 rows each), the SwiGLU + q8_1 pass, the down GEMV (the wave-exact kernel) and the sigmoid row scale - each a
// launch of a few microseconds on a tiny grid.  Here
//   q4s_gu_kernel:   a wave a (gate or up) row, its sum in native_mmvq_multi_kernel's order (four virtual warps'
//                    partials added in warp order, then warp_sum); the block's 4 gate and 4 up rows meet in LDS and
//                    native_swiglu_quantize_q8_1_kernel's SwiGLU expression writes h (floats);
//   q4s_down_kernel: every block quantizes h as native_swiglu_quantize_q8_1_kernel does (a wave a 32-value block:
//                    warp_max, warp_sum, q8_1_finite, q8_1_quant, q8_1_ds) into LDS, a wave a down row in
//                    native_mmvq_wave_exact_kernel's order, and sigmoid_scale_rows's expression on the result.
// Same expressions on the same values in the same order: every output is bitwise the five launches' (harness q4s).
namespace {
using Q4sF = SmallTraits<Q80Block, 8>;
__device__ __forceinline__ void q4rs_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ void q4rs_store_release_wg() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
    q4rs_lds_barrier();
#else
    __threadfence();
    __syncthreads();
#endif
}
__device__ __forceinline__ uint32_t q4rs_ld_gl2_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint32_t v;
    const auto* gp = reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
    // glc dlc bypasses BOTH GL0 (vL1D) and GL1 (SA L1) to read fresh GL2 coherently with ZERO buffer_gl1_inv!
    asm volatile("global_load_b32 %0, %1, off glc dlc\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(v) : "v"(gp) : "memory");
    return v;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
}
__device__ __forceinline__ float q4rs_ld_gl2_f32(const float* p) {
    return __uint_as_float(q4rs_ld_gl2_u32(reinterpret_cast<const uint32_t*>(p)));
}
__device__ __forceinline__ void q4rs_wave_wait_ge(const uint32_t* flag, const uint32_t want) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if (threadIdx.x < 32) {
        for (;;) {
            const uint32_t v = q4rs_ld_gl2_u32(flag);
            if (__builtin_amdgcn_readfirstlane(v) >= want) break;
            __builtin_amdgcn_s_sleep(1);
        }
    }
    q4rs_lds_barrier();
#else
    wave_wait_ge<false>(flag, want);
    __syncthreads();
#endif
}
// Coalesced NT (slc dlc) split_load for Q8_0 (32 lanes read contiguous 272B per pass -> 100% coalesced, 0 L2 pollution).
template<int BPR, bool NT>
__device__ __forceinline__ void q4s_split_load_q80(SplitW<Q4sF, BPR>& r, const Q80Block* __restrict__ wr, int lane) {
    if constexpr (!NT) {
        split_load<Q4sF, BPR>(r, wr, lane);
    } else {
#pragma unroll
        for (int g = 0; g < WARPS; ++g) {
            const int tid = lane + g * WARP;
            const int kqs = Q4sF::kqs(tid);
#pragma unroll
            for (int it = 0; it < SplitW<Q4sF, BPR>::IT; ++it) {
                const int kbx = tid / Q4sF::T + it * Q4sF::BPI;
                if (split_has<Q4sF, BPR>(g, it)) {
                    const Q80Block* b = wr + kbx;
                    const auto* qp = reinterpret_cast<const q80_u2_a2 __attribute__((address_space(1)))*>(
                        reinterpret_cast<uintptr_t>(b->qs + 4 * kqs));
                    const auto* dp = reinterpret_cast<const unsigned short __attribute__((address_space(1)))*>(
                        reinterpret_cast<uintptr_t>(&b->d));
                    const q80_u2_a2 qv = __builtin_nontemporal_load(qp);
                    r.w[g][it].v[0] = (int) qv[0];
                    r.w[g][it].v[1] = (int) qv[1];
                    r.w[g][it].dh   = __builtin_nontemporal_load(dp);
                }
            }
        }
    }
}
// [claude] q4split: BPR > 0 (== bpr) = the split-load body (every weight load of the row first; pre: already loaded by the
// caller)
template<int NC, int BPR = 0>
__device__ __forceinline__ void q4s_row(const Q80Block* __restrict__ wr, const Q81Block* __restrict__ x, int x_stride,
                                        int bpr, int lane, float (&v)[NC], const SplitW<Q4sF, (BPR > 0 ? BPR : 16)>* pre = nullptr) {
    float tmp[NC][WARPS] = {};
#if defined(STRATA_Q80_SUM32)
    if constexpr (BPR < 0) {   // [dense-shared] q80pf: the interleaved chain one step ahead (bitwise)
        float a[NC] = {};
        q80s_row_pf<NC>(wr, x, x_stride, bpr, lane, a);
#pragma unroll
        for (int j = 0; j < NC; ++j) v[j] = q80s_tree(a[j]);
        return;
    }
#endif
    if constexpr (BPR > 0) {
        if (pre != nullptr) {
            split_apply<Q4sF, NC, BPR>(*pre, x, x_stride, lane, tmp);
        } else {
            SplitW<Q4sF, BPR> r;
            split_load<Q4sF, BPR>(r, wr, lane);
            split_apply<Q4sF, NC, BPR>(r, x, x_stride, lane, tmp);
        }
    } else {
#if defined(STRATA_Q80_SUM32)
    if constexpr (std::is_same_v<Q4sF, SmallTraits<Q80Block, 8>>) {
        const int kqs = Q4sF::kqs(lane);
        for (int kbx = lane / 4; kbx < bpr; kbx += 8) {
            const typename Q4sF::W wv = Q4sF::load(wr + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
                tmp[j][0] = q80s_acc(tmp[j][0], Q4sF::dot(wv, xb, kqs), __low2float(xb->ds) * wv.d0);
            }
        }
    } else
#endif
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = Q4sF::kqs(tid);
        for (int kbx = tid / Q4sF::T; kbx < bpr; kbx += Q4sF::BPI) {
            const Q4sF::W wv = Q4sF::load(wr + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NC; ++j) tmp[j][g] += Q4sF::apply(wv, x + std::size_t(j) * x_stride + kbx * Q4sF::KBY, kqs);
        }
    }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
#if defined(STRATA_Q80_SUM32)
        v[j] = q80s_tree(tmp[j][0]);
        continue;
#endif
        float s = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) s += tmp[j][g];
        v[j] = warp_sum(s);
    }
}
template<int NC>
__device__ __forceinline__ void q4s_gate_body(int n_embd, const float* __restrict__ xf, const uint16_t* __restrict__ wgi,
                                              float* __restrict__ g, float (&partials)[NC][32], int k0, int k1) {
    // the scalar gate's dot (raw; the down kernel takes its sigmoid): bf16_f32_mmvf_multi_kernel<256, NC> / the
    // single-row bf16_f32_mmvf_kernel<256> (the block size mmvf_block_size picks at n_embd 1024..): pairs, two ordered
    // FMAs, the warp sum, the 8 warps' partials (the rest zero) summed by one warp
    const int t = int(threadIdx.x);
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NC; ++k) partials[k][t] = 0.0f;
    }
    q4rs_lds_barrier();
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(wgi);
    float acc[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_embd / 2; pair += 256) {
        const uint32_t weight = weights2[pair];
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            if (k < k0 || k >= k1) continue;
            const float2 input = reinterpret_cast<const float2*>(xf + std::size_t(k) * n_embd)[pair];
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NC; ++k) acc[k] = warp_sum(acc[k]);
    if ((t & 31) == 0) {
#pragma unroll
        for (int k = 0; k < NC; ++k) partials[k][t / 32] = acc[k];
    }
    q4rs_lds_barrier();
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NC; ++k) acc[k] = warp_sum(partials[k][t]);
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < NC; ++k) if (k >= k0 && k < k1) g[k] = acc[k];
    }
}
template<int NC, bool SPLIT = false, bool PF = false>
__device__ __forceinline__ void q4s_gu_rows_body(const int bid, const Q80Block* __restrict__ wg, const Q80Block* __restrict__ wu,
                                                 const Q81Block* __restrict__ x, float* __restrict__ h, int n_embd, int n_ff,
                                                 float (&s_v)[2][4][NC]) {
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int bpr = n_embd / 32;
    const bool is_up = w >= 4;
    const int r = bid * 4 + (w & 3);
    float v[NC];
    q4s_row<NC, SPLIT ? 64 : PF ? -1 : 0>((is_up ? wu : wg) + std::size_t(r) * bpr, x, n_embd / Q8K, bpr, lane, v);   // SPLIT: n_embd 2048
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j) s_v[is_up][w & 3][j] = v[j];
    }
    __syncthreads();
    const int t = int(threadIdx.x);
    if (t < 4 * NC) {
        const int ri = t & 3, j = t >> 2;
        const float gi = s_v[0][ri][j], ui = s_v[1][ri][j];
        h[std::size_t(j) * n_ff + bid * 4 + ri] = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), ui);
    }
}
template<int NC, bool SPLIT = false>
__device__ __forceinline__ void q4s_gu_body(const int bid, const Q80Block* __restrict__ wg, const Q80Block* __restrict__ wu,
                                            const Q81Block* __restrict__ x, float* __restrict__ h, int n_embd, int n_ff,
                                            const float* __restrict__ xf, const uint16_t* __restrict__ wgi,
                                            float* __restrict__ g, int gcpb = 0) {
    if (bid >= n_ff / 4) {
        // [claude 12-15] gcpb > 0 (STRATA_Q4S_GCPB): gate block (bid - n_ff / 4) takes columns [k0, k0 + gcpb) only - each
        // column's FMAs, warp sums and partial sum exactly as below (bitwise); 0: one block, every column
        const int k0 = gcpb > 0 ? (bid - n_ff / 4) * gcpb : 0, k1 = gcpb > 0 ? (k0 + gcpb < NC ? k0 + gcpb : NC) : NC;
        __shared__ float partials[NC][32];
        q4s_gate_body<NC>(n_embd, xf, wgi, g, partials, k0, k1);
        return;
    }
    __shared__ float s_v[2][4][NC];
    q4s_gu_rows_body<NC, SPLIT>(bid, wg, wu, x, h, n_embd, n_ff, s_v);
}
template<int NC, bool SPLIT = false>
__global__ void __launch_bounds__(256) q4s_gu_kernel(const Q80Block* __restrict__ wg, const Q80Block* __restrict__ wu,
                                                     const Q81Block* __restrict__ x, float* __restrict__ h, int n_embd, int n_ff,
                                                     const float* __restrict__ xf, const uint16_t* __restrict__ wgi,
                                                     float* __restrict__ g, int gcpb) { STRATA_KACQ();
    q4s_gu_body<NC, SPLIT>(int(blockIdx.x), wg, wu, x, h, n_embd, n_ff, xf, wgi, g, gcpb);
}
template<int NC>
__device__ __forceinline__ void q4s_quant_hidden(const float* h, Q81Block* s_x, int hb, int lane, int w) {
    constexpr int PB = (NC * 16 + 7) / 8;   // q8_1 blocks a wave (n_ff 512), their values loaded first
    float hv[PB];
#pragma unroll
    for (int i = 0; i < PB; ++i) {
        const int b = w + 8 * i;
        hv[i] = b < NC * hb ? h[std::size_t(b) * Q8K + lane] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < PB; ++i) {
        const int b = w + 8 * i;
        if (b >= NC * hb) break;
        const float xi = hv[i];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        s_x[b].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) s_x[b].ds = q8_1_ds(d, sum);
    }
    __syncthreads();
}
// SPLIT (n_ff 512: one iteration): the row's weights are loaded before h is read and quantized (pre: or by the caller,
// before its wait)
template<int NC, bool SPLIT = false, int RPW = 1>
__device__ __forceinline__ void q4s_down_body(const int bid, const Q80Block* __restrict__ wd, const float* __restrict__ h,
                                              const float* __restrict__ g, float* __restrict__ out, int n_embd,
                                              int n_ff, int scale, const SplitW<Q4sF, 16>* pre = nullptr) {
    __shared__ Q81Block s_x[NC * 16];   // n_ff 512: 16 q8_1 blocks a column
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int hb = n_ff / Q8K;
    SplitW<Q4sF, 16> wpre;
    if constexpr (SPLIT) {
        if (pre != nullptr) wpre = *pre;
        else split_load<Q4sF, 16>(wpre, wd + std::size_t(bid * 8 + w) * hb, lane);
    }
    q4s_quant_hidden<NC>(h, s_x, hb, lane, w);
    // [claude 12-15] RPW > 1 (not SPLIT): a wave takes RPW consecutive rows - the block's h quantization above (the same
    // values in every block) is shared by 8 x RPW rows instead of 8; each row's dot is unchanged (bitwise)
#pragma unroll
    for (int rr = 0; rr < RPW; ++rr) {
    const int row = (bid * 8 + w) * RPW + rr;
    float v[NC];
    if constexpr (SPLIT) q4s_row<NC, 16>(wd + std::size_t(row) * hb, s_x, hb, hb, lane, v, &wpre);
    else q4s_row<NC>(wd + std::size_t(row) * hb, s_x, hb, hb, lane, v);
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (lane == j) {
            float o = v[j];
            if (scale) {
                const float gt = __fdividef(1.0f, 1.0f + __expf(-g[j]));
                o *= gt;
            }
            out[std::size_t(j) * n_embd + row] = o;
        }
    }
}
template<int NC, bool SPLIT = false, int RPW = 1>
__global__ void __launch_bounds__(256) q4s_down_kernel(const Q80Block* __restrict__ wd, const float* __restrict__ h,
                                                       const float* __restrict__ g, float* __restrict__ out, int n_embd,
                                                       int n_ff, int scale) { STRATA_KACQ();
    q4s_down_body<NC, SPLIT, RPW>(int(blockIdx.x), wd, h, g, out, n_embd, n_ff, scale);
}
template<int NC, bool SPLIT>
void q4s_launch_t(const void* xq, const void* wg, const void* wu, const void* wd, float* h, float* g, float* out,
                  int n_embd, int n_ff, bool scale, const float* xf, const uint16_t* wgi, cudaStream_t s) {
    static const int gcpb_env = [] { const char* v = std::getenv("STRATA_Q4S_GCPB"); return v ? std::atoi(v) : 0; }();
    const int gcpb = gcpb_env > 0 && gcpb_env < NC ? gcpb_env : 0, ngb = xf == nullptr ? 0 : gcpb > 0 ? (NC + gcpb - 1) / gcpb : 1;
    q4s_gu_kernel<NC, SPLIT><<<unsigned(n_ff / 4 + ngb), 256, 0, s>>>(
        static_cast<const Q80Block*>(wg), static_cast<const Q80Block*>(wu), static_cast<const Q81Block*>(xq), h, n_embd, n_ff,
        xf, wgi, g, gcpb);
    // [claude 12-15] STRATA_Q4S_DRPW (default 1; 2 / 4 opt-in): down rows a wave (not SPLIT)
    // harness shexp_rows (bitwise every width): 2 at 6+ columns: 8 cols 21.4 -> 18.7 us, 16 cols 42.6 -> 36.5; <= 4 even
    static const int drpw_env = [] { const char* v = std::getenv("STRATA_Q4S_DRPW"); return v ? std::atoi(v) : 0; }();
    const int drpw = drpw_env > 0 ? drpw_env : 1;   // engine A/B (sx-c8 / sx-c4): no gain - the shared expert overlaps on its side stream
    if (!SPLIT && drpw == 4 && n_embd % 32 == 0)
        q4s_down_kernel<NC, false, 4><<<unsigned(n_embd / 32), 256, 0, s>>>(static_cast<const Q80Block*>(wd), h, g, out, n_embd, n_ff, scale ? 1 : 0);
    else if (!SPLIT && drpw == 2 && n_embd % 16 == 0)
        q4s_down_kernel<NC, false, 2><<<unsigned(n_embd / 16), 256, 0, s>>>(static_cast<const Q80Block*>(wd), h, g, out, n_embd, n_ff, scale ? 1 : 0);
    else
    q4s_down_kernel<NC, SPLIT><<<unsigned(n_embd / 8), 256, 0, s>>>(static_cast<const Q80Block*>(wd), h, g, out, n_embd, n_ff, scale ? 1 : 0);
}
// [claude] q4split: the split bodies where their iteration counts hold (n_embd 2048: 2, n_ff 512: 1)
static bool q4s_split(int n_embd, int n_ff, int nc) { return q4_split_on() && nc <= kSplitMaxNcShared && n_embd == 2048 && n_ff == 512; }
template<int NC>
void q4s_launch(const void* xq, const void* wg, const void* wu, const void* wd, float* h, float* g, float* out,
                int n_embd, int n_ff, bool scale, const float* xf, const uint16_t* wgi, cudaStream_t s) {
    if (q4s_split(n_embd, n_ff, NC)) q4s_launch_t<NC, true>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s);
    else q4s_launch_t<NC, false>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s);
}

// [claude] q4topk: the window's routing (top-k rows, the device plan) and the shared expert (q4s_gu / q4s_down tiles) as the
// blocks of ONE grid.  A block's role is its ticket (one atomic at its start): [0, NC) a top-k row (q4_topk_rank_kernel's
// body; the row block with the last of the NC row tickets then builds the plan with resident_plan_kernel's body), then the
// sgu gate/up tiles (q4s_gu_kernel's blocks, the scalar gate's block included), then the sdn down tiles (q4s_down_kernel's
// blocks), which wait until every gate/up tile has counted itself in.  A down tile only waits on smaller tickets, all held
// by blocks already running that never wait, so nothing depends on co-residency.  Every output is the separate launches'
// body on the same inputs: bitwise.  The block that counts itself out last resets the counters for the next launch.
struct Q4sJob {
    int nc = 0;
    const void *xq = nullptr, *wg = nullptr, *wu = nullptr, *wd = nullptr;
    float *h = nullptr, *g = nullptr, *out = nullptr;
    int n_embd = 0, n_ff = 0;
    bool scale = false;
    const float* xf = nullptr;
    const uint16_t* wgi = nullptr;
};
struct alignas(128) Q4rsCtr {
    unsigned ticket, rows, gu, done;
    unsigned pair[16];
    alignas(128) Q81Block hq[16 * 16];   // up to 16 cols x 16 Q8_1 blocks (n_ff = 512), quantized once by GU CTAs
};
constexpr int kQ4rsSlots = 64;
__device__ Q4rsCtr g_q4rs_ctr[kQ4rsSlots];

// Unioned shared memory across the mutually-exclusive router/plan/gate/GU/Down roles in q4_route_shared_kernel
// (cuts LDS from 25.2 KB at NC=8 down to ~5.5 KB so all CTAs fit with high CU occupancy).
struct alignas(16) Q4rsTopkSmem {
    double s_ex[256];
    double s_dred[8];
    float s_red[8];
    float s_p[256];
    float s_w[32];
    int s_wi[32];
    float s_cp[256];
    int s_ci[256];
    float s_inv;
};
struct Q4rsPlanSmem {
    int32_t s_ids[kQ4PlanMax];
    int32_t s_excl[kQ4PlanMax];
    int32_t s_wsum[kQ4PlanMax / 32];
    int32_t s_excl2[kQ4PlanMax];
    int32_t s_wsum2[kQ4PlanMax / 32];
    int s_bad;
};
template<int NC>
union Q4rsSmem {
    Q4rsTopkSmem topk;
    Q4rsPlanSmem plan;
    float gate_partials[NC][32];
    float gu_scalar[2][4][NC];
    float wmma_gu[2][4][16][NC];   // 4 waves wg + 4 waves wu (P=2): 4 KB at NC=8
    float wmma_dn[8][16][NC];      // 8 waves wd: 4 KB at NC=8
};

// Exact mirror of q4_topk_rank_body<256, 8> and q4_plan_body<kQ4PlanMax> (q4_route_bodies.cuh) backed by unioned smem.
__device__ __forceinline__ void q4rs_topk_rank_body(const float* __restrict__ logits, int n_tokens,
                                                    int* __restrict__ ids, float* __restrict__ weights,
                                                    const int t, Q4rsTopkSmem& S) {
    constexpr int NE = 256, k = 8, nw = NE / 32;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* l = logits + (size_t) t * NE;
    const float lv = l[tid];
    float mx = lv;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) S.s_red[warp] = mx;
    q4rs_lds_barrier();
    mx = S.s_red[0];
#pragma unroll
    for (int w = 1; w < nw; ++w) mx = fmaxf(mx, S.s_red[w]);
    const double x = exp((double) lv - (double) mx);
    S.s_ex[tid] = x;
    double part = x;
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) S.s_dred[warp] = part;
    q4rs_lds_barrier();
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < nw; ++w) tot += S.s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < NE; ++e) sum += S.s_ex[e];
            S.s_inv = (float) (1.0 / sum);
        }
        q4rs_lds_barrier();
        inv = S.s_inv;
    }
    const float p = (float) (x * inv);
    S.s_p[tid] = p;
    q4rs_lds_barrier();
    const bool nan_row = __syncthreads_or(p != p);
    if (!nan_row) {
        int c = 0;
        const float4* p4 = reinterpret_cast<const float4*>(S.s_p + warp * 32);
#pragma unroll
        for (int j4 = 0; j4 < 8; ++j4) {
            const float4 q = p4[j4];
            const int j = 4 * j4;
            c += (q.x > p || (q.x == p && j < lane)) ? 1 : 0;
            c += (q.y > p || (q.y == p && j + 1 < lane)) ? 1 : 0;
            c += (q.z > p || (q.z == p && j + 2 < lane)) ? 1 : 0;
            c += (q.w > p || (q.w == p && j + 3 < lane)) ? 1 : 0;
        }
        constexpr int kc = k;
        if (c < kc) { S.s_cp[warp * kc + c] = p; S.s_ci[warp * kc + c] = tid; }
        q4rs_lds_barrier();
        constexpr int nc = nw * kc;
        if (tid < nc) {
            const float cp = S.s_cp[tid];
            int r = 0;
            const float4* c4 = reinterpret_cast<const float4*>(S.s_cp);
#pragma unroll
            for (int j4 = 0; j4 < nc / 4; ++j4) {
                const float4 q = c4[j4];
                const int j = 4 * j4;
                r += (q.x > cp || (q.x == cp && j < tid)) ? 1 : 0;
                r += (q.y > cp || (q.y == cp && j + 1 < tid)) ? 1 : 0;
                r += (q.z > cp || (q.z == cp && j + 2 < tid)) ? 1 : 0;
                r += (q.w > cp || (q.w == cp && j + 3 < tid)) ? 1 : 0;
            }
            if (r < k) { S.s_w[r] = cp; S.s_wi[r] = S.s_ci[tid]; }
        }
        q4rs_lds_barrier();
        if (tid < k) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) S.s_w[i];
            const double sc = fmax(s, 6.103515625e-05);
            ids[(size_t) t * k + tid] = S.s_wi[tid];
            weights[(size_t) t * k + tid] = (float) ((double) S.s_w[tid] / sc);
        }
        return;
    }
    if (warp != 0) return;
    constexpr int PER = NE / 32;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) { pv[j] = S.s_p[lane + 32 * j]; live |= 1u << j; }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = NE;
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= NE) break;
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) __shfl_sync(0xffffffffu, my_w, i);
        const double sc = fmax(s, 6.103515625e-05);
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = (float) ((double) my_w / sc);
        }
    } else {
        if (lane < nsel) { ids[(size_t) t * k + lane] = my_id; weights[(size_t) t * k + lane] = my_w; }
        __threadfence();
        if (lane == 0) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
            const double sc = fmax(s, 6.103515625e-05);
            for (int i = 0; i < k; ++i)
                weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
        }
    }
}
__device__ __forceinline__ void q4rs_plan_body(const RouterPlanArgs& pa, Q4rsPlanSmem& S) {
    constexpr int PM = kQ4PlanMax;
    const int32_t* __restrict__ ids = pa.ids;
    const int n = pa.n, k = pa.k;
    const int32_t* __restrict__ res = pa.res;
    const int n_expert = pa.n_expert;
    const uint8_t* cache_base = pa.cache_base;
    const unsigned long long* slot_off = pa.slot_off;
    const long long blob = pa.blob;
    int32_t* __restrict__ pl = pa.pl;
    const long long capx = pa.capx;
    uint32_t* skip = pa.skip;
    const uint32_t ring = pa.ring;
    volatile uint32_t* plan_err = pa.plan_err;
    const bool partial = pa.partial;
    const int tid = threadIdx.x;
    const bool act = tid < PM;
    if (tid == 0) S.s_bad = 0;
    q4rs_lds_barrier();
    int32_t eid = -1, slot = -1;
    if (tid < n) {
        eid = ids[tid];
        S.s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0 && !(partial && eid >= 0 && eid < n_expert)) atomicOr(&S.s_bad, 1);
        if (pa.usage != nullptr && eid >= 0 && eid < n_expert) atomicAdd(pa.usage + eid, 1u);
    }
    q4rs_lds_barrier();
    if (S.s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int first_j = tid, rank_in_group = 0, count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (S.s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool split = pa.cold_from > 0, cold = split && slot >= pa.cold_from;
    const bool first_any = (tid < n && first_j == tid && slot >= 0);
    const bool is_first = first_any && !cold;
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31, warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    if (act) S.s_excl[tid] = pref - my_pack;
    if (act && lane == 31) S.s_wsum[warp] = pref;
    if (split) {
        const int pack2 = first_any && cold ? (count_same << 16) | 1 : 0;
        int pref2 = pack2;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref2, d);
            if (lane >= d) pref2 += up;
        }
        if (act) S.s_excl2[tid] = pref2 - pack2;
        if (act && lane == 31) S.s_wsum2[warp] = pref2;
    }
    q4rs_lds_barrier();
    if (!act) return;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (is_first) {
        int tot = S.s_excl[tid];
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) if (w < warp) tot += S.s_wsum[w];
        const int grp_idx = tot & 0xffff, ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    int res_sum = 0, cold_sum = 0;
    if (split) {
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) { res_sum += S.s_wsum[w]; cold_sum += S.s_wsum2[w]; }
    }
    if (cold && tid < n) {
        int tot = S.s_excl2[first_j];
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) if (w < (first_j >> 5)) tot += S.s_wsum2[w];
        const int c = tot & 0xffff, e0 = (res_sum >> 16) + (tot >> 16);
        dst[e0 + rank_in_group] = tid;
        tok[e0 + rank_in_group] = tid / k;
        if (first_j == tid) {
            const unsigned long long from = (unsigned long long) (cache_base + (size_t) slot_off[slot]);
            ptr[capx + c] = c < pa.stage_n ? pa.stage + (unsigned long long) c * (unsigned long long) pa.stage_stride : from;
            if (c < pa.stage_n) ptr[capx - 1 - c] = from;
            start2[c] = e0;
        }
    }
    if (tid < n && slot >= 0 && !cold) {
        const int fj_warp = first_j >> 5;
        int fj_tot = S.s_excl[first_j];
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) if (w < fj_warp) fj_tot += S.s_wsum[w];
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) sum += S.s_wsum[w];
        const int groups = sum & 0xffff, entries = split ? (res_sum >> 16) + (cold_sum >> 16) : partial ? (sum >> 16) : n;
        start[groups] = split ? res_sum >> 16 : entries;
        start2[split ? cold_sum & 0xffff : 0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = split ? cold_sum & 0xffff : 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}

__device__ __forceinline__ void q4rs_agent_acquire() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_gl1_inv\n\ts_dcache_inv" ::: "memory");
#else
    __threadfence();
#endif
}

// Quantize one 32-element block p (0..15) of h[0..NC-1, 512] into c->hq once across the grid (exact q8_1_finite/quant/ds).
// Reads j.h via glc (GL2 coherent) so zero buffer_gl1_inv fires during the GU phase!
template<int NC>
__device__ __forceinline__ void q4s_quant_block_to_hq(const float* __restrict__ h, Q81Block* __restrict__ hq, int p) {
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
#pragma unroll
    for (int c_idx = w; c_idx < NC; c_idx += 8) {
        const float xi = q4rs_ld_gl2_f32(&h[std::size_t(c_idx) * 512 + std::size_t(p) * 32 + lane]);
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        hq[c_idx * 16 + p].qs[lane] = q8_1_quant(xi, d, amax);
        if (lane == 0) hq[c_idx * 16 + p].ds = q8_1_ds(d, sum);
    }
}

// [dense-shared] Compact GU (64 blocks for n_ff=512, 8 rows/block): each wave computes 1 gate + 1 up row sharing x loads
// (halves x traffic!), U=4 batched coalesced NT weight loads (only 2 DRAM trips for n_embd=2048), zero SwiGLU LDS/barrier.
// Bit-exact STRATA_Q80_SUM32 order.
template<int NC, bool NT>
__device__ __forceinline__ void q4s_gu_compact_body(const int bid, const Q80Block* __restrict__ wg,
                                                    const Q80Block* __restrict__ wu, const Q81Block* __restrict__ x,
                                                    float* __restrict__ h, int n_embd, int n_ff) {
#if defined(STRATA_Q80_SUM32)
    const int lane = int(threadIdx.x) & 31, w = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5));
    const int bpr = n_embd / 32, kqs = 2 * (lane % 4);
    const int r = bid * 8 + w;
    const Q80Block* __restrict__ wrg = wg + std::size_t(r) * bpr;
    const Q80Block* __restrict__ wru = wu + std::size_t(r) * bpr;
    float ga[NC] = {}, ua[NC] = {};
    struct Wr { int v0, v1; unsigned short dh; };
    auto ldw = [&](const Q80Block* wr, int k) -> Wr {
        const Q80Block* b = wr + k;
        if constexpr (NT) {
            const auto* qp = reinterpret_cast<const q80_u2_a2 __attribute__((address_space(1)))*>(
                reinterpret_cast<uintptr_t>(b->qs + 4 * kqs));
            const auto* dp = reinterpret_cast<const unsigned short __attribute__((address_space(1)))*>(
                reinterpret_cast<uintptr_t>(&b->d));
            const q80_u2_a2 qv = __builtin_nontemporal_load(qp);
            return Wr{(int) qv[0], (int) qv[1], __builtin_nontemporal_load(dp)};
        } else {
            return Wr{load_int_b2(b->qs, kqs), load_int_b2(b->qs, kqs + 1),
                      *reinterpret_cast<const unsigned short*>(&b->d)};
        }
    };
    constexpr int U = (NC <= 4 ? 4 : 2);
    for (int k0 = lane / 4; k0 < bpr; k0 += 8 * U) {
        Wr rg[U], ru[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k = k0 + 8 * u < bpr ? k0 + 8 * u : k0;
            rg[u] = ldw(wrg, k);
            ru[u] = ldw(wru, k);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const bool in = u == 0 || k0 + 8 * u < bpr;
            const int k = in ? (k0 + 8 * u) : k0;
            const float dg = __half2float(__ushort_as_half(rg[u].dh));
            const float du = __half2float(__ushort_as_half(ru[u].dh));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const Q81Block* xb = x + std::size_t(j) * bpr + k;
                const int* q = reinterpret_cast<const int*>(xb->qs) + kqs;
                const int q0 = q[0], q1 = q[1];
                const float d1 = __low2float(xb->ds);
                const float ng = q80s_acc(ga[j], STRATA_DP4A(rg[u].v1, q1, STRATA_DP4A(rg[u].v0, q0, 0)), d1 * dg);
                const float nu = q80s_acc(ua[j], STRATA_DP4A(ru[u].v1, q1, STRATA_DP4A(ru[u].v0, q0, 0)), d1 * du);
                ga[j] = in ? ng : ga[j];
                ua[j] = in ? nu : ua[j];
            }
            // Prevent LLVM from hoisting u+1's NC*3 activation loads on top of u's (keeps <=96V = 4 CTAs/CU at N=5..8!).
            if constexpr (NC > 4) asm volatile("" : "+v"(ga[0]), "+v"(ua[0]) :: "memory");
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float gv = q80s_tree(ga[j]);
        const float uv = q80s_tree(ua[j]);
        if (lane == j)
            h[std::size_t(j) * n_ff + r] = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
    }
#endif
}

// [dense-shared] Compact Down (128 blocks for n_embd=2048, 16 rows/block): each wave handles 2 rows using 100%-preloaded
// wd registers (loaded before wait!) sharing c->hq loads across both rows (halves hq loads!). Bit-exact.
template<int NC>
__device__ __forceinline__ void q4s_down_compact_body(const int bid, const SplitW<Q4sF, 16>& pre0,
                                                      const SplitW<Q4sF, 16>& pre1, const Q81Block* __restrict__ hq,
                                                      const float* __restrict__ g, float* __restrict__ out,
                                                      int n_embd, int scale) {
#if defined(STRATA_Q80_SUM32)
    const int lane = int(threadIdx.x) & 31, w = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5));
    const int r0 = bid * 16 + w, r1 = bid * 16 + 8 + w;
    float a0[NC] = {}, a1[NC] = {};
#pragma unroll
    for (int g_idx = 0; g_idx < 2; ++g_idx) {   // n_ff = 512 -> 16 blocks -> 2 virtual warps (kbx = lane/4 and lane/4 + 8)
        const int tid = lane + g_idx * WARP;
        const int kqs = Q4sF::kqs(tid), kbx = tid / Q4sF::T;
        const auto& w0 = pre0.w[g_idx][0];
        const auto& w1 = pre1.w[g_idx][0];
        const float d0 = __half2float(__ushort_as_half(w0.dh));
        const float d1 = __half2float(__ushort_as_half(w1.dh));
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const Q81Block* xb = hq + std::size_t(j) * 16 + kbx;
            const int* q = reinterpret_cast<const int*>(xb->qs) + kqs;
            const int q0 = q[0], q1 = q[1];
            const float dx = __low2float(xb->ds);
            a0[j] = q80s_acc(a0[j], STRATA_DP4A(w0.v[1], q1, STRATA_DP4A(w0.v[0], q0, 0)), dx * d0);
            a1[j] = q80s_acc(a1[j], STRATA_DP4A(w1.v[1], q1, STRATA_DP4A(w1.v[0], q0, 0)), dx * d1);
        }
        // Prevent LLVM from hoisting g_idx=1's NC*3 hq loads on top of g_idx=0's (keeps <=96V = 4 CTAs/CU at N=5..8!).
        if constexpr (NC > 4) asm volatile("" : "+v"(a0[0]), "+v"(a1[0]) :: "memory");
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float v0 = q80s_tree(a0[j]);
        const float v1 = q80s_tree(a1[j]);
        if (lane == j) {
            float o0 = v0, o1 = v1;
            if (scale) {
                const float sc = __fdividef(1.0f, 1.0f + __expf(-g[j]));
                o0 *= sc;
                o1 *= sc;
            }
            out[std::size_t(j) * n_embd + r0] = o0;
            out[std::size_t(j) * n_embd + r1] = o1;
        }
    }
#endif
}

template<int NC, bool SPLIT = false, bool PF = false>
__device__ __forceinline__ void q4s_down_hq_body(const int bid, const Q80Block* __restrict__ wd,
                                                 const Q81Block* __restrict__ hq, const float* __restrict__ g,
                                                 float* __restrict__ out, int n_embd, int n_ff, int scale,
                                                 const SplitW<Q4sF, 16>* pre = nullptr) {
    const int lane = int(threadIdx.x) & 31, w = int(threadIdx.x) >> 5;
    const int hb = n_ff / Q8K;
    const int row = bid * 8 + w;
    float v[NC];
    if constexpr (SPLIT) q4s_row<NC, 16>(wd + std::size_t(row) * hb, hq, hb, hb, lane, v, pre);
    else q4s_row<NC, PF ? -1 : 0>(wd + std::size_t(row) * hb, hq, hb, hb, lane, v);
#pragma unroll
    for (int j = 0; j < NC; ++j)
        if (lane == j) {
            float o = v[j];
            if (scale) o *= __fdividef(1.0f, 1.0f + __expf(-g[j]));
            out[std::size_t(j) * n_embd + row] = o;
        }
}

#if defined(STRATA_Q80_SUM32)
// Optimized 16-row GU WMMA tile (4 waves wg + 4 waves wu, contiguous P=2 with k0+8 prefetch, DPP row-share, 4 KB LDS,
// and pairwise 1x Q8_1 quantization of h -> c->hq). Bit-identical to q4s_gu_body + q4s_quant_hidden.
template<int NC>
__device__ __forceinline__ void q4s_wmma_gu(int tile, Q4sJob j, Q4rsCtr* __restrict__ c,
                                            float (&sums)[2][4][16][NC], unsigned& s_win) {
#if defined(__gfx1100__)
    using q80w::i4;
    using q80w::i8;
    typedef i4 unaligned4 __attribute__((aligned(2)));
    typedef i4 aligned4 __attribute__((aligned(4)));
    struct WRaw { i4 a, b; uint16_t dh; };
    struct ARaw { i4 a, b; uint16_t dh; };
    const int tid = int(threadIdx.x), lane = tid & 31, wv = tid >> 5;
    const int m = wv >> 2, part = wv & 3, jb = part * 2, col = lane & 15, hi = lane >> 4;
    const int row = 16 * tile + col;
    const Q80Block* __restrict__ wrow = static_cast<const Q80Block*>(m == 0 ? j.wg : j.wu) + std::size_t(row) * 64;
    const Q81Block* __restrict__ x = static_cast<const Q81Block*>(j.xq);
    auto load_w = [&](int k) -> WRaw {
        const Q80Block& wb = wrow[k];
        return WRaw{*reinterpret_cast<const unaligned4*>(wb.qs), *reinterpret_cast<const unaligned4*>(wb.qs + 16),
                    *reinterpret_cast<const uint16_t*>(&wb.d)};
    };
    auto load_a = [&](int k) -> ARaw {
        if (col < NC) {
            const Q81Block& xb = x[col * 64 + k];
            return ARaw{*reinterpret_cast<const aligned4*>(xb.qs), *reinterpret_cast<const aligned4*>(xb.qs + 16),
                        *reinterpret_cast<const uint16_t*>(&xb.ds)};
        }
        return ARaw{i4{0, 0, 0, 0}, i4{0, 0, 0, 0}, 0u};
    };
    auto compute_one = [&](const WRaw& rw, const ARaw& ra, float (&ac)[8]) {
        float d0[8];
        q80w::share8(q80w::turn(__half2float(__ushort_as_half(rw.dh)), hi), d0);
        const float dx = __half2float(__ushort_as_half(ra.dh));
        const i8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, rw.b, true, ra.b,
                       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, rw.a, true, ra.a, i8{}, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) ac[i] = __fmaf_rn(d0[i] * dx, float(dot[i]), ac[i]);
    };
    float acc[2][8] = {};
    WRaw rw0 = load_w(jb), rw1 = load_w(jb + 1);
    ARaw ra0 = load_a(jb), ra1 = load_a(jb + 1);
    for (int k0 = 0; k0 < 64; k0 += 8) {
        const bool has_next = (k0 + 8 < 64);
        WRaw nrw0, nrw1;
        if (has_next) {
            nrw0 = load_w(k0 + 8 + jb);
            nrw1 = load_w(k0 + 8 + jb + 1);
        }
        compute_one(rw0, ra0, acc[0]);
        if (has_next) ra0 = load_a(k0 + 8 + jb);
        compute_one(rw1, ra1, acc[1]);
        if (has_next) {
            ra1 = load_a(k0 + 8 + jb + 1);
            rw0 = nrw0;
            rw1 = nrw1;
        }
    }
    if (col < NC) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sums[m][part][2 * i + hi][col] = acc[0][i] + acc[1][i];
    }
    __syncthreads();
    if (tid < 16 * NC) {
        const int r = tid / NC, n = tid % NC;
        const auto& pg = sums[0];
        const auto& pu = sums[1];
        const float gv = (pg[0][r][n] + pg[1][r][n]) + (pg[2][r][n] + pg[3][r][n]);
        const float uv = (pu[0][r][n] + pu[1][r][n]) + (pu[2][r][n] + pu[3][r][n]);
        j.h[n * 512 + 16 * tile + r] = __fmul_rn(__fdividef(gv, __fadd_rn(1.0f, __expf(-gv))), uv);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&c->pair[tile >> 1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_win = prev == 1u ? 1u : 0u;
    }
    __syncthreads();
    if (s_win) {
        q4s_quant_block_to_hq<NC>(j.h, c->hq, tile >> 1);
        if (tid == 0) __hip_atomic_store(&c->pair[tile >> 1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        __syncthreads();
    }
#endif
}

// Optimized 16-row Down WMMA tile: preloads 100% of wd (blocks b and b+8) BEFORE wave_wait_ge, reads pre-quantized
// c->hq directly from coherent L2 (zero 128x redundant quant, zero hidden LDS), uses DPP row-share. Bit-identical.
template<int NC>
__device__ __forceinline__ void q4s_wmma_down(int tile, Q4sJob j, Q4rsCtr* __restrict__ c, int sgu,
                                              float (&sums)[8][16][NC]) {
#if defined(__gfx1100__)
    using q80w::i4;
    using q80w::i8;
    typedef i4 unaligned4 __attribute__((aligned(2)));
    typedef i4 aligned4 __attribute__((aligned(4)));
    const int tid = int(threadIdx.x), lane = tid & 31, b = tid >> 5, col = lane & 15, hi = lane >> 4;
    const int row = 16 * tile + col;
    const Q80Block* __restrict__ wrow = static_cast<const Q80Block*>(j.wd) + std::size_t(row) * 16;
    // Preload ALL of wd (only 2 blocks per wave: b and b+8) BEFORE spinning on c->gu so wd overlaps with GU!
    const Q80Block& wb0 = wrow[b];
    const Q80Block& wb1 = wrow[b + 8];
    const i4 a0 = *reinterpret_cast<const unaligned4*>(wb0.qs);
    const i4 z0 = *reinterpret_cast<const unaligned4*>(wb0.qs + 16);
    const uint16_t dh0 = *reinterpret_cast<const uint16_t*>(&wb0.d);
    const i4 a1 = *reinterpret_cast<const unaligned4*>(wb1.qs);
    const i4 z1 = *reinterpret_cast<const unaligned4*>(wb1.qs + 16);
    const uint16_t dh1 = *reinterpret_cast<const uint16_t*>(&wb1.d);
    wave_wait_ge<false>(&c->gu, unsigned(sgu));
    __syncthreads();
    q4rs_agent_acquire();
    i4 lo0 = {}, up0 = {}, lo1 = {}, up1 = {};
    uint16_t dxh0 = 0u, dxh1 = 0u;
    if (col < NC) {
        const Q81Block& xb0 = c->hq[col * 16 + b];
        lo0 = *reinterpret_cast<const aligned4*>(xb0.qs);
        up0 = *reinterpret_cast<const aligned4*>(xb0.qs + 16);
        dxh0 = *reinterpret_cast<const uint16_t*>(&xb0.ds);
        const Q81Block& xb1 = c->hq[col * 16 + b + 8];
        lo1 = *reinterpret_cast<const aligned4*>(xb1.qs);
        up1 = *reinterpret_cast<const aligned4*>(xb1.qs + 16);
        dxh1 = *reinterpret_cast<const uint16_t*>(&xb1.ds);
    }
    float acc[8] = {};
    {
        float d0[8];
        q80w::share8(q80w::turn(__half2float(__ushort_as_half(dh0)), hi), d0);
        const float dx = __half2float(__ushort_as_half(dxh0));
        const i8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, z0, true, up0,
                       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, lo0, i8{}, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(d0[i] * dx, float(dot[i]), acc[i]);
    }
    {
        float d0[8];
        q80w::share8(q80w::turn(__half2float(__ushort_as_half(dh1)), hi), d0);
        const float dx = __half2float(__ushort_as_half(dxh1));
        const i8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, z1, true, up1,
                       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, lo1, i8{}, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(d0[i] * dx, float(dot[i]), acc[i]);
    }
    if (col < NC) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sums[b][2 * i + hi][col] = acc[i];
    }
    __syncthreads();
    if (tid < 16 * NC) {
        const int r = tid / NC, n = tid % NC;
        float v = ((sums[0][r][n] + sums[1][r][n]) + (sums[2][r][n] + sums[3][r][n])) +
                  ((sums[4][r][n] + sums[5][r][n]) + (sums[6][r][n] + sums[7][r][n]));
        if (j.scale) v *= __fdividef(1.0f, 1.0f + __expf(-j.g[n]));
        j.out[n * 2048 + 16 * tile + r] = v;
    }
#endif
}

// Do not infer the number of devices from the router plan. TP may route on
// just one rank. Leave the multi-device path unchanged, even with the opt-in.
static bool q4s_wmma_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q4_RSHARED_WMMA");
        if (!v || std::strcmp(v, "1") != 0 || !q80w::on()) return false;
        int count = 0;
        hipDeviceProp_t p{};
        if (hipGetDeviceCount(&count) != hipSuccess || count != 1 ||
            hipGetDeviceProperties(&p, 0) != hipSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx1100", 7) == 0 &&
               (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':');
    }();
    return enabled;
}
static int q4s_wmma_min() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q4_RSHARED_WMMA_MIN");
        const int n = e ? std::atoi(e) : 9;
        return n < 1 ? 1 : n > 9 ? 9 : n;   // 9 = never: the hq scalar path beats WMMA at every N on gfx1100
    }();
    return v;
}
#endif
template<int NC, bool SPLIT = false, bool WMMA = false, bool PF = false, bool COMPACT = false, bool NT = false>
__global__ void __launch_bounds__(256) q4_route_shared_kernel(const float* __restrict__ logits, int* __restrict__ ids,
                                                              float* __restrict__ weights, RouterPlanArgs pa, Q4sJob j,
                                                              Q4rsCtr* __restrict__ c, int sgu) { STRATA_KACQ();
    __shared__ unsigned s_tk, s_last;
    __shared__ Q4rsSmem<NC> smem;
    const int tid = int(threadIdx.x);
    if (tid == 0) s_tk = atomicAdd(&c->ticket, 1u);
    q4rs_lds_barrier();
    const int t = int(s_tk);
    if (t < NC) {
        q4rs_topk_rank_body(logits, NC, ids, weights, t, smem.topk);
        q4rs_store_release_wg();
        if (tid == 0) s_last = atomicAdd(&c->rows, 1u) == unsigned(NC - 1) ? 1u : 0u;
        q4rs_lds_barrier();
        if (s_last) {
            q4rs_agent_acquire();   // every wave: the other rows' ids
            q4rs_plan_body(pa, smem.plan);
        }
    } else if (t < NC + sgu) {
#if defined(STRATA_Q80_SUM32)
        if constexpr (WMMA) {
            if (t - NC < 32) {
                q4s_wmma_gu<NC>(t - NC, j, c, smem.wmma_gu, s_last);
            } else {
                // The last block computes the scalar gate, exactly as in the dot launch.
                q4s_gate_body<NC>(j.n_embd, j.xf, j.wgi, j.g, smem.gate_partials, 0, NC);
                q4rs_store_release_wg();
            }
        } else if constexpr (COMPACT) {
            const int bid = t - NC;
            if (bid < 64) {
                q4s_gu_compact_body<NC, NT>(bid, static_cast<const Q80Block*>(j.wg), static_cast<const Q80Block*>(j.wu),
                                            static_cast<const Q81Block*>(j.xq), j.h, j.n_embd, j.n_ff);
                q4rs_store_release_wg();
                if (tid == 0) {
                    const unsigned prev = __hip_atomic_fetch_add(&c->pair[bid >> 2], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    s_last = prev == 3u ? 1u : 0u;
                }
                q4rs_lds_barrier();
                if (s_last) {
                    q4s_quant_block_to_hq<NC>(j.h, c->hq, bid >> 2);
                    if (tid == 0) __hip_atomic_store(&c->pair[bid >> 2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    q4rs_store_release_wg();
                }
            } else {
                q4s_gate_body<NC>(j.n_embd, j.xf, j.wgi, j.g, smem.gate_partials, 0, NC);
                q4rs_store_release_wg();
            }
        } else
#endif
        {
            const int bid = t - NC;
            if (bid < j.n_ff / 4) {
                q4s_gu_rows_body<NC, SPLIT, PF>(bid, static_cast<const Q80Block*>(j.wg), static_cast<const Q80Block*>(j.wu),
                                            static_cast<const Q81Block*>(j.xq), j.h, j.n_embd, j.n_ff, smem.gu_scalar);
                q4rs_store_release_wg();
                if (tid == 0) {
                    const unsigned prev = __hip_atomic_fetch_add(&c->pair[bid >> 3], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    s_last = prev == 7u ? 1u : 0u;
                }
                q4rs_lds_barrier();
                if (s_last) {
                    q4s_quant_block_to_hq<NC>(j.h, c->hq, bid >> 3);
                    if (tid == 0) __hip_atomic_store(&c->pair[bid >> 3], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    q4rs_store_release_wg();
                }
            } else {
                q4s_gate_body<NC>(j.n_embd, j.xf, j.wgi, j.g, smem.gate_partials, 0, NC);
                q4rs_store_release_wg();
            }
        }
        if (tid == 0) __hip_atomic_fetch_add(&c->gu, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
#if defined(STRATA_Q80_SUM32)
        if constexpr (WMMA) q4s_wmma_down<NC>(t - NC - sgu, j, c, sgu, smem.wmma_dn);
        else if constexpr (COMPACT) {
            const int bid = t - NC - sgu;
            const int lane = tid & 31, w = __builtin_amdgcn_readfirstlane(tid >> 5);
            const Q80Block* __restrict__ wd = static_cast<const Q80Block*>(j.wd);
            SplitW<Q4sF, 16> wpre0, wpre1;
            q4s_split_load_q80<16, NT>(wpre0, wd + std::size_t(bid * 16 + w) * 16, lane);
            q4s_split_load_q80<16, NT>(wpre1, wd + std::size_t(bid * 16 + 8 + w) * 16, lane);
            q4rs_wave_wait_ge(&c->gu, unsigned(sgu));
            q4rs_agent_acquire();   // every wave: c->hq (and g) as the gate/up tiles wrote them
            q4s_down_compact_body<NC>(bid, wpre0, wpre1, c->hq, j.g, j.out, j.n_embd, j.scale ? 1 : 0);
        } else
#endif
        {
            // Preload wd (SplitW<16>, only 6 VGPRs!) before waiting for GU at ALL N (even when SPLIT==false for N=5..8!).
            const bool pre_wd = (j.n_ff == 512);
            SplitW<Q4sF, 16> wpre;
            if (pre_wd) q4s_split_load_q80<16, NT>(wpre, static_cast<const Q80Block*>(j.wd) + std::size_t((t - NC - sgu) * 8 + (tid >> 5)) * 16, tid & 31);
            q4rs_wave_wait_ge(&c->gu, unsigned(sgu));
            q4rs_agent_acquire();   // every wave: c->hq (and g) as the gate/up tiles wrote them
            if (pre_wd) q4s_down_hq_body<NC, true, false>(t - NC - sgu, static_cast<const Q80Block*>(j.wd), c->hq, j.g, j.out, j.n_embd, j.n_ff,
                                                          j.scale ? 1 : 0, &wpre);
            else q4s_down_hq_body<NC, SPLIT, PF>(t - NC - sgu, static_cast<const Q80Block*>(j.wd), c->hq, j.g, j.out, j.n_embd, j.n_ff,
                                                 j.scale ? 1 : 0, nullptr);
        }
    }
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#else
        __threadfence();
#endif
        if (atomicAdd(&c->done, 1u) == gridDim.x - 1) {   // every block has its ticket and is past its counters
            atomicExch(&c->ticket, 0u);
            atomicExch(&c->rows, 0u);
            atomicExch(&c->gu, 0u);
            atomicExch(&c->done, 0u);
        }
    }
}
thread_local bool t_q4s_capture = false, t_q4s_have = false;
thread_local Q4sJob t_q4s_job;
}  // namespace

bool q4_shared_q80(int ncols, const void* xq, const void* wg, const void* wu, const void* wd, float* h, float* g,
                   float* out, int n_embd, int n_ff, bool scale, const float* xf, const uint16_t* wgi, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_SHEXP"); return v == nullptr || v[0] != '0'; }();
    if (!on || ncols < 1 || ncols > (STRATA_W16 ? 16 : 8) || n_ff != 512 || n_embd % 1024 != 0) return false;
#if defined(STRATA_Q80_SUM32)
    // [claude 12-23] from 9 rows the five launches on matrix cores (q80_wmma.cuh, the same bits) beat the two dot launches: 16 rows 15.20 -> 14.82 ms a window
    // [claude 12-25] and at 8 rows (2 streams): 9.04 -> 8.82 ms a window (d1138); a lone stream's narrower windows keep the two dot launches,
    // and so does a call that rides in the top-k + plan launch (one card).  STRATA_Q4_SHEXP_ROWS: the most rows of the two launches
    static const int most = [] { const char* v = std::getenv("STRATA_Q4_SHEXP_ROWS"); return v ? std::atoi(v) : 7; }();
    if (ncols > (t_q4s_capture ? 8 : most) && q80w::on()) return false;
#endif
    if (out == nullptr) return true;   // the query form: applicable, nothing launched
    if (!xq || !wg || !wu || !wd || !h || (scale && (!g || !xf || !wgi)) || !stream) return false;
    if (!scale) xf = nullptr, wgi = nullptr;
    if (t_q4s_capture) {   // [claude] q4topk: recorded for q4_route_shared_launch / q4_shared_flush
        t_q4s_job = Q4sJob{ncols, xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi};
        t_q4s_have = true;
        t_q4s_capture = false;
        return true;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q4s_launch<1>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 2: q4s_launch<2>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 3: q4s_launch<3>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 4: q4s_launch<4>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 5: q4s_launch<5>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 6: q4s_launch<6>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 7: q4s_launch<7>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
#if STRATA_W16
        case 8: q4s_launch<8>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 9: q4s_launch<9>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 10: q4s_launch<10>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 11: q4s_launch<11>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 12: q4s_launch<12>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 13: q4s_launch<13>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 14: q4s_launch<14>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 15: q4s_launch<15>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
        case 16: q4s_launch<16>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
#endif
        default: q4s_launch<8>(xq, wg, wu, wd, h, g, out, n_embd, n_ff, scale, xf, wgi, s); break;
    }
    launch_check();
    return true;
}

bool q4_shared_capture(bool on) {
    static const bool en = [] { const char* v = std::getenv("STRATA_Q4_RSHARED"); return v == nullptr || v[0] != '0'; }();
    t_q4s_capture = on && en;
    t_q4s_have = false;
    return t_q4s_capture;
}
bool q4_route_shared_launch(const float* logits, int n_tokens, int* ids, float* weights, const RouterPlanArgs* plan, void* stream) {
    // [claude 12-19] STRATA_Q4_RSHARED16 (default on, W16): 9..16 rows in the fused launch too (plan 16 x 8 = kQ4PlanMax; the
    // bodies are q4s_launch<NC>'s: bitwise) - one card's C9+ windows ran the routing and the shared expert as separate launches
    static const bool w16 = [] { const char* v = std::getenv("STRATA_Q4_RSHARED16"); return STRATA_W16 && !(v && v[0] == '0'); }();
    if (!t_q4s_have || plan == nullptr || t_q4s_job.nc != n_tokens || n_tokens < 1 || n_tokens > (w16 ? 16 : 8)) return false;
    static std::mutex mu;
    static std::unordered_map<const int32_t*, int> slot[64];
    static int next[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    Q4rsCtr* base = nullptr;
    if (hipGetSymbolAddress((void**) &base, HIP_SYMBOL(g_q4rs_ctr)) != hipSuccess) { (void) cudaGetLastError(); return false; }
    int sl;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = slot[dev].find(plan->pl);   // one counter a plan buffer: launches sharing it would race on the plan anyway
        if (it == slot[dev].end()) {
            if (next[dev] >= kQ4rsSlots) return false;
            it = slot[dev].emplace(plan->pl, next[dev]++).first;
        }
        sl = it->second;
    }
    const Q4sJob& j = t_q4s_job;
    const int sgu = j.n_ff / 4 + (j.xf != nullptr ? 1 : 0), sdn = j.n_embd / 8;
    const unsigned nb = unsigned(n_tokens + sgu + sdn);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(STRATA_Q80_SUM32)
    // Optimized 16-row WMMA tiles (5.5 KB unioned LDS, 1x hq quant, wd preload): only from STRATA_Q4_RSHARED_WMMA_MIN
    // (default 9 = never; the scalar hq path won at every N on gfx1100).
    if (n_tokens >= q4s_wmma_min() && n_tokens <= 8 && j.n_embd == 2048 && j.n_ff == 512 &&
        !plan->partial && !plan->xsend && q4s_wmma_enabled()) {
        const int tiles = 32 + (j.xf != nullptr ? 1 : 0);
        const unsigned grid = unsigned(n_tokens + tiles + 128);
        switch (n_tokens) {
#define Q4RSW(NC) case NC: q4_route_shared_kernel<NC, false, true><<<grid, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, tiles); break;
            Q4RSW(1) Q4RSW(2) Q4RSW(3) Q4RSW(4) Q4RSW(5) Q4RSW(6) Q4RSW(7) Q4RSW(8)
#undef Q4RSW
        }
        t_q4s_have = false;
        launch_check();
        return true;
    }
    // Compact grid (64 GU + 128 Down = 194..196 blocks <= 384 CU slots): wins N=1..3 (-12..-30 us);
    // standard 92V grid with glc+dlc wait + Down SplitW<16> NT preload wins N=4..8 on gfx1100.
    // Override via STRATA_Q4_RSHARED_COMPACT=0 (off) or =1 (all N<=8).
    static const int compact_max = [] { const char* e = std::getenv("STRATA_Q4_RSHARED_COMPACT"); return !e ? 3 : (e[0] == '0' ? 0 : 8); }();
    static const bool rnt        = [] { const char* e = std::getenv("STRATA_Q4_RSHARED_NT");      return !(e != nullptr && e[0] == '0'); }();
    if (n_tokens <= compact_max && n_tokens <= 8 && j.n_embd == 2048 && j.n_ff == 512) {
        const int csgu = 64 + (j.xf != nullptr ? 1 : 0);
        const unsigned cgrid = unsigned(n_tokens + csgu + 128);
        switch (n_tokens) {
#define Q4RSC(NC) case NC: \
            if (rnt) q4_route_shared_kernel<NC, false, false, false, true, true><<<cgrid, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, csgu); \
            else     q4_route_shared_kernel<NC, false, false, false, true, false><<<cgrid, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, csgu); \
            break;
            Q4RSC(1) Q4RSC(2) Q4RSC(3) Q4RSC(4) Q4RSC(5) Q4RSC(6) Q4RSC(7) Q4RSC(8)
#undef Q4RSC
        }
        t_q4s_have = false;
        launch_check();
        return true;
    }
#endif
    static const bool rnt_fb = [] { const char* e = std::getenv("STRATA_Q4_RSHARED_NT"); return !(e != nullptr && e[0] == '0'); }();
    switch (n_tokens) {
#define Q4RS(NC) case NC: \
        if (q4s_split(j.n_embd, j.n_ff, NC)) { \
            if (rnt_fb) q4_route_shared_kernel<NC, true, false, false, false, true><<<nb, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, sgu); \
            else        q4_route_shared_kernel<NC, true, false, false, false, false><<<nb, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, sgu); \
        } else { \
            if (rnt_fb) q4_route_shared_kernel<NC, false, false, false, false, true><<<nb, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, sgu); \
            else        q4_route_shared_kernel<NC, false, false, false, false, false><<<nb, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, sgu); \
        } \
        break;
        Q4RS(1) Q4RS(2) Q4RS(3) Q4RS(4) Q4RS(5) Q4RS(6) Q4RS(7) Q4RS(8)
#undef Q4RS
#if STRATA_W16
#define Q4RS16(NC) case NC: \
        q4_route_shared_kernel<NC, false, false, false, false, true><<<nb, 256, 0, s>>>(logits, ids, weights, *plan, j, base + sl, sgu); \
        break;
        Q4RS16(9) Q4RS16(10) Q4RS16(11) Q4RS16(12) Q4RS16(13) Q4RS16(14) Q4RS16(15) Q4RS16(16)
#undef Q4RS16
#endif
    }
    t_q4s_have = false;
    launch_check();
    return true;
}
void q4_shared_flush(void* stream) {
    t_q4s_capture = false;
    if (!t_q4s_have) return;
    t_q4s_have = false;
    const Q4sJob j = t_q4s_job;
    const auto s = static_cast<cudaStream_t>(stream);
    switch (j.nc) {
#define Q4SF(NC) case NC: q4s_launch<NC>(j.xq, j.wg, j.wu, j.wd, j.h, j.g, j.out, j.n_embd, j.n_ff, j.scale, j.xf, j.wgi, s); break;
        Q4SF(1) Q4SF(2) Q4SF(3) Q4SF(4) Q4SF(5) Q4SF(6) Q4SF(7) Q4SF(8)
#if STRATA_W16
        // [claude 12-19] the capture takes 9..16 columns (W16) but q4_route_shared_launch only 1..8: these flushed into no
        // case - the shared expert was never computed (ONE card with a 9..16-row batch window replied garbage since 12-15;
        // the TP pair never captures)
        Q4SF(9) Q4SF(10) Q4SF(11) Q4SF(12) Q4SF(13) Q4SF(14) Q4SF(15) Q4SF(16)
#endif
#undef Q4SF
        default:
            strata::kernels::launch_failed("q4_shared_flush: %d columns\n", j.nc);   // never silently skip the shared expert again
    }
    launch_check();
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): two Q8_0 matrices that read the same q8_1 input
// (the GDN layer's qkv and z projections) in one launch of native_mmvq_wave_exact_kernel's layout: blocks [0, b1) are
// the first matrix's rows, the rest the second's, and every row runs that kernel's body line for line (the same loads,
// the same four virtual-warp partials, the same warp_sum) - so each output is bitwise its own native_mmvq call's.
namespace {
template<int NCOLS, int BPR, bool NT = false, bool KACQ = false>
__launch_bounds__(256)
__global__ void q4f_wave_exact_pair_kernel(const Q80Block* __restrict__ w1, const Q80Block* __restrict__ w2,
                                           const Q81Block* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                                           int n_in, int n1, int n2, int b1) { STRATA_KACQ_IF(NCOLS < 7 || KACQ);
    using F = SmallTraits<Q80Block, 8>;
    const bool second = int(blockIdx.x) >= b1;
    const Q80Block* __restrict__ w = second ? w2 : w1;
    float* __restrict__ y = second ? y2 : y1;
    const int n_out = second ? n2 : n1;
    const int lane = int(threadIdx.x) & 31;
    const int row = (second ? int(blockIdx.x) - b1 : int(blockIdx.x)) * 8 + int(threadIdx.x) / 32;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][WARPS] = {};
    if constexpr (BPR < 0) {   // [dense-shared] q80pf: U=4 coalesced weight prefetch + optional NT slc+dlc, bitwise
        float a[NCOLS] = {};
        q80s_row_pf<NCOLS, 4, NT>(w + std::size_t(row) * blocks_per_row, x, x_stride, blocks_per_row, lane, a);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) tmp[j][0] = a[j];
    } else if constexpr (BPR > 0) {   // [claude] q4split: the split-load body (STRATA_Q4_SPLIT; BPR == blocks_per_row), same sums, same order
        SplitW<F, BPR> r;
        split_load<F, BPR>(r, w + std::size_t(row) * blocks_per_row, lane);
        split_apply<F, NCOLS, BPR>(r, x, x_stride, lane, tmp);
    } else {
#if defined(STRATA_Q80_SUM32)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        const int kqs = F::kqs(lane);
        for (int kbx = lane / 4; kbx < blocks_per_row; kbx += 8) {
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
                tmp[j][0] = q80s_acc(tmp[j][0], F::dot(wv, xb, kqs), __low2float(xb->ds) * wv.d0);
            }
        }
    } else
#endif
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
        for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
                tmp[j][g] += F::apply(wv, x + std::size_t(j) * x_stride + kbx * F::KBY, kqs);
        }
    }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#if defined(STRATA_Q80_SUM32)
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            const float v = q80s_tree(tmp[j][0]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
            continue;
        }
#endif
        float v = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) v += tmp[j][g];
        v = warp_sum(v);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}
template<int BPR, bool NT = false, bool KACQ = false>
void q4_pair_launch(const Q80Block* a, const Q80Block* b, const Q81Block* x, float* y1, float* y2, int n_in, int n1, int n2,
                    int b1, int ncols, unsigned grid, cudaStream_t s) {
    switch (ncols) {
        case 1: q4f_wave_exact_pair_kernel<1, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 2: q4f_wave_exact_pair_kernel<2, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 3: q4f_wave_exact_pair_kernel<3, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 4: q4f_wave_exact_pair_kernel<4, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 5: q4f_wave_exact_pair_kernel<5, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 6: q4f_wave_exact_pair_kernel<6, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        case 7: q4f_wave_exact_pair_kernel<7, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
        default: q4f_wave_exact_pair_kernel<8, BPR, NT, KACQ><<<grid, 256, 0, s>>>(a, b, x, y1, y2, n_in, n1, n2, b1); break;
    }
}
}  // namespace

bool q4_q80_wave_pair(const void* w1, const void* w2, const void* xq, float* y1, float* y2, int n_in, int n1, int n2,
                      int ncols, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_PAIR"); return v == nullptr || v[0] != '0'; }();
    static const int rr = [] { const char* v = std::getenv("STRATA_MMVQ_R"); return v ? std::atoi(v) : 1; }();
    static const bool pkacq = [] { const char* v = std::getenv("STRATA_Q80_PAIR_KACQ"); return v == nullptr || v[0] != '0'; }();
    static const bool pwmma = [] { const char* v = std::getenv("STRATA_Q80_PAIR_WMMA"); return v == nullptr || v[0] != '0'; }();
    static const int pwmma_min = [] { const char* v = std::getenv("STRATA_Q80_PAIR_WMMA_MIN"); return v ? std::atoi(v) : 5; }();
    // only where both native_mmvq calls would run native_mmvq_wave_exact_kernel (small_mmvq's wave rule, not packed)
    auto wave_rows = [](int ni, int no) { return !g_wave_shapes || ni <= 1024 || (ni <= 2560 && no >= 1024); };
    if (!on || g_wave_off || !g_wave_exact || (ncols > 1 && (rr == 2 || rr == 4)) || ncols < 1 || ncols > 8 ||
        n_in <= 0 || n_in % 32 != 0 || n1 <= 0 || n2 <= 0 || !wave_rows(n_in, n1) || !wave_rows(n_in, n2) ||
        !w1 || !w2 || !xq || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(STRATA_Q80_SUM32)
    if (pwmma && ncols >= pwmma_min && q80w::on()) {
        const unsigned wg = unsigned((n1 + 15) / 16 + (n2 + 15) / 16);
        if (q80_nt_on()) q80w::kern32c<1, true, true><<<wg, 256, 0, s>>>(a, x, y1, n_in, n1, ncols, b, y2, n2);
        else             q80w::kern32c<1, false, true><<<wg, 256, 0, s>>>(a, x, y1, n_in, n1, ncols, b, y2, n2);
        launch_check();
        return true;
    }
#endif
    const int b1 = (n1 + 7) / 8, b2 = (n2 + 7) / 8;
    const unsigned grid = unsigned(b1 + b2);
    switch (q4_split_on() && ncols <= kSplitMaxNc ? n_in / 32 : 0) {   // [claude] q4split: the row lengths carried (n_in 1024 / 2048)
        case 32: q4_pair_launch<32>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s); break;
        case 64: q4_pair_launch<64>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s); break;
        default:
            if (q80_pf_on()) {
                if (q80_nt_on()) {
                    if (pkacq) q4_pair_launch<-1, true, true>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
                    else       q4_pair_launch<-1, true, false>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
                } else {
                    if (pkacq) q4_pair_launch<-1, false, true>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
                    else       q4_pair_launch<-1, false, false>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
                }
            } else {
                if (pkacq) q4_pair_launch<0, false, true>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
                else       q4_pair_launch<0, false, false>(a, b, x, y1, y2, n_in, n1, n2, b1, ncols, grid, s);
            }
            break;
    }
    launch_check();
    return true;
}
#else
bool q4_q80_wave_pair(const void*, const void*, const void*, float*, float*, int, int, int, int, void*) { return false; }
#endif

// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): the QSA output gate (native_qsa_gate_apply's
// `attn * (1 / (1 + expf(-raw)))`) and native_quantize_q8_1_kernel's quantization of its result in ONE launch: thread i
// computes element i as the gate kernel does, stores it (the f32 copy the separate path left behind) and quantizes it
// with the quantize kernel's code - every byte equal to the two launches'.
namespace {
__launch_bounds__(QUANT_THREADS, 1)
__global__ void q4f_gate_quantize_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                         float* __restrict__ out, Q81Block* __restrict__ y, int head_dim, int n_total) { STRATA_KACQ();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_total) return;   // n_total is a multiple of 32: only whole warps return
    const std::size_t head = std::size_t(i) / head_dim, channel = std::size_t(i) % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    const float xi = attn[i] * sigmoid;
    out[i] = xi;
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}
}  // namespace

bool q4_gate_quantize_q8_1(const float* attn, const float* q_full, float* out, void* x_q8_1, int n_head_rows, int head_dim,
                           void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_GQ"); return v == nullptr || v[0] != '0'; }();
    if (!on) return false;
    if (attn == nullptr) return true;   // the query form
    if (!q_full || !out || !x_q8_1 || !stream || n_head_rows < 1 || head_dim < 32 || head_dim % 32 != 0) return false;
    const int n_total = n_head_rows * head_dim;
    q4f_gate_quantize_kernel<<<unsigned((n_total + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0,
                               static_cast<cudaStream_t>(stream)>>>(attn, q_full, out, static_cast<Q81Block*>(x_q8_1), head_dim,
                                                                    n_total);
    launch_check();
    return true;
}
#endif

} // namespace strata::kernels
