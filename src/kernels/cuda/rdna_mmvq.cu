// src/kernels/cuda/rdna_mmvq.cu - gfx1100 multi-column Q6_K x q8_1 decode GEMV (STRATA_RDNA_Q6K=1, opt-in).
// One wave per output row; per superblock every lane takes 8 consecutive weights (half n, quadrant qd, 8 l's), decodes
// them once (ql nibble | qh 2 bits, -32) and applies them to every column with two dp4a.  The same products and
// per-16 scales as ggml's vec_dot_q6_K_q8_1, another summation order (not bitwise the reference kernel).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"   // iq3s_grid (IQ3_S)
#include "strata/kernels/kacq.cuh"

namespace strata::kernels {
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
namespace {
struct Q81 { half2 ds; int8_t qs[32]; };
constexpr int QK = 256, BB = 210;   // Q6_K: ql[128] qh[64] scales[16] d(2)

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(v, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161); v += STRATA_DPP6(v, 0x162); v += STRATA_DPP6(v, 0x164); v += STRATA_DPP6(v, 0x168);
    int x16 = __builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false);
#if !defined(__clang_major__) || __clang_major__ != 22   // [claude 12-20] #45: clang 22 (our SDK) verified unaffected; the pin costs TP decode 0.7 %
    asm volatile("" : "+v"(x16));   // [claude 12-20] #45: pinned - clang 20 (ROCm 7.1.1) sank v_permlanex16 into a later lane-0 branch (wrong sums)
#endif
    v += __int_as_float(x16);
    return v;
}
__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {   // gfx11: unaligned dword loads are fine
    return *reinterpret_cast<const uint32_t*>(p);
}

// [claude 12-21] NC 8: unroll 1 - with 2 the compiler drops the unroll at 8 columns (49 VGPRs vs 91 at 7) and the kernel runs
// latency-bound, 2.5x the 4-column time on a 248320-row head (1975 -> 813 us; 8192 rows 112 -> 55 us; eh/rk.cu, rkb).  The
// per-column sum order is unchanged (bitwise: 0 differ vs 4 + 4).  5-7 columns stay at 2 (1 is 0-5 % slower there)
template <int NC, int UNR = (NC == 8 ? 1 : NC == 1 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {   // STRATA_RDNA_PAIR: rows past the first matrix are the second's
        row -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l, qh_off = 128 + n * 32 + l, sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;     // the q8_1 block of these 8 weights inside the superblock, int index
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        // 8 six-bit weights as two packed int8x4, minus 32 (signed saturating like ggml's __vsubss4)
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        // per-byte x - 32 for x in 0..63 without a borrow across bytes: set each byte's top bit, subtract, flip it back
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = __builtin_amdgcn_sudot4(true, w0, true, q[0], 0, false);
            s = __builtin_amdgcn_sudot4(true, w1, true, q[1], s, false);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// ---- Q4_K / Q5_K / IQ4_XS: lane = (sub-block j = lane / 4, 8 weights l0 = 8 (lane % 4)); weights decoded once per
// superblock; K-quants take the min term from the lane's own activation sum (dot with ones) - same products,
// another summation order than ggml's vec_dot.
__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = __builtin_amdgcn_sudot4(true, w0, true, q[0], acc, false);
    return __builtin_amdgcn_sudot4(true, w1, true, q[1], acc, false);
}
__device__ __forceinline__ void kq_scale(const uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
    else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {   // 4 nibble indices (one per byte) -> 4 int8 table values
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;   // -127..-10 | 1..113
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}
template <int FMT> struct KFmt;   // 12 Q4_K, 13 Q5_K, 23 IQ4_XS
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]

// [claude 12-21] NC 8: unroll 1, as rdna_q6k_kernel (IQ4_XS 248320 rows 1521 -> 857 us, bitwise the same)
template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : NC == 8 ? 1 : (NC == 1 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    // IQ3_S: the 512-entry grid staged in LDS (2 KB) before any early return
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {   // STRATA_RDNA_PAIR: rows past the first matrix are the second's
        row -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;   // acc += d8 * (f1 * dot(w, q) - f2 * dot(1, q))
        if constexpr (FMT == 21) {
            // IQ3_S: lane (j, l) owns values 8l..8l+7 of 32-block j: two grid entries (high bit from qh[j]), signs
            // byte 4j + l, scale 1 + 2 * nibble j of scales[j / 2] (vec_dot_iq3_s_q8_1's decode, per lane)
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const int sg = b[74 + 4 * j + l];
            const int g1 = (int) s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const int g2 = (int) s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            const int sg0 = __vcmpne4(((sg & 0x03) << 7) | ((sg & 0x0C) << 21), 0x00000000);
            const int sg1 = __vcmpne4(((sg & 0x30) << 3) | ((sg & 0xC0) << 17), 0x00000000);
            w0 = __vsub4(g1 ^ sg0, sg0);
            w1 = __vsub4(g2 ^ sg1, sg1);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0; w1 = (int) v1;
            // the 12 scale bytes as three dwords (the same for every lane), bytes picked arithmetically, no branches
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((w >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc; f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            else {
                if constexpr (FMT == 12 || FMT == 13) {
                    acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
                    if ((lane & 3) == 0) acc[c] = fmaf(-f2, __high2float(xb8->ds), acc[c]);
                } else {
                    const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                    acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}
// gfx11 WMMA Q5_K & Q6_K kernels (256 threads = 8 waves, 16 rows/block, up to 8 cols).
// Each wave handles one 32-element sub-block j=0..7 across all superblocks; Q5_K min term uses xb->ds.y.
#if defined(STRATA_USE_HIP)
typedef int rdna_i4 __attribute__((ext_vector_type(4)));
typedef int rdna_i8 __attribute__((ext_vector_type(8)));
typedef unsigned int rdna_u4 __attribute__((ext_vector_type(4)));
typedef rdna_u4 rdna_u4a2 __attribute__((aligned(2)));

template <int UNR = 2>
__global__ void __launch_bounds__(256) rdna_q4k_wmma_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float V[8][16][8];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    const int r16 = lane & 15, hi = lane >> 4, col = lane & 7;
    const bool valid_col = r16 < ncols;
    int row0 = (int) blockIdx.x * 16;
    if (w2 != nullptr && row0 >= n_out) {
        row0 -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row0 >= n_out) return;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int qo = 16 + (j >> 1) * 32, ns = 4 * (j & 1);
    const uint8_t* wrow = w + (size_t) row * nsb * 144;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wrow + (size_t) sb * 144;
        const rdna_u4 qlo = *reinterpret_cast<const rdna_u4a2*>(b + qo);
        const rdna_u4 qhi = *reinterpret_cast<const rdna_u4a2*>(b + qo + 16);
        const rdna_u4 hdr = *reinterpret_cast<const rdna_u4a2*>(b);
        auto dec4 = [&](uint32_t qv) -> int { return (int) ((qv >> ns) & 0x0f0f0f0fu); };
        const rdna_i4 A1 = rdna_i4{dec4(qlo.x), dec4(qlo.y), dec4(qlo.z), dec4(qlo.w)};
        const rdna_i4 A2 = rdna_i4{dec4(qhi.x), dec4(qhi.y), dec4(qhi.z), dec4(qhi.w)};
        const uint32_t dm_u = hdr.x, sc0 = hdr.y, sc1 = hdr.z, sc2 = hdr.w;
        auto sb8 = [&](int k) -> int {
            const uint32_t wd = k < 4 ? sc0 : (k < 8 ? sc1 : sc2);
            return (int) ((wd >> (8 * (k & 3))) & 0xffu);
        };
        int sc, m;
        if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
        else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&dm_u));
        const float f1_me = dm.x * (float) sc, f2_me = dm.y * (float) m;

        rdna_i4 B1 = rdna_i4{0, 0, 0, 0}, B2 = rdna_i4{0, 0, 0, 0};
        float d1 = 0.0f, s1_act = 0.0f;
        if (valid_col) {
            const Q81* xb = x + (size_t) col * xs + sb * 8 + j;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = rdna_i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = rdna_i4{xq[4], xq[5], xq[6], xq[7]};
            const float2 ds = __half22float2(xb->ds);
            d1 = ds.x; s1_act = ds.y;
        }
        const rdna_i8 z = rdna_i8{0, 0, 0, 0, 0, 0, 0, 0};
        const rdna_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2,
                          __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f1 = __shfl(f1_me, 2 * i + hi, 32);
            const float f2 = __shfl(f2_me, 2 * i + hi, 32);
            acc[i] = fmaf(f1 * d1, (float) D[i], fmaf(-f2, s1_act, acc[i]));
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[j][2 * i + hi][col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        if (row0 + mr >= n_out) continue;
        float s = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) s += V[jj][mr][c];
        y[(size_t) c * n_out + row0 + mr] = s;
    }
#endif
}

template <int UNR = 2>
__global__ void __launch_bounds__(256) rdna_iq4xs_wmma_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    typedef unsigned int rdna_u2 __attribute__((ext_vector_type(2)));
    typedef rdna_u2 rdna_u2a2 __attribute__((aligned(2)));
    __shared__ float V[8][16][8];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    const int r16 = lane & 15, hi = lane >> 4, col = lane & 7;
    const bool valid_col = r16 < ncols;
    int row0 = (int) blockIdx.x * 16;
    if (w2 != nullptr && row0 >= n_out) {
        row0 -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row0 >= n_out) return;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    const int nsb = n_in / QK, xs = n_in / 32;
    const uint8_t* wrow = w + (size_t) row * nsb * 136;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wrow + (size_t) sb * 136;
        const rdna_u4 qv = *reinterpret_cast<const rdna_u4a2*>(b + 8 + 16 * j);
        const rdna_u2 hdr = *reinterpret_cast<const rdna_u2a2*>(b);
        const rdna_i4 A1 = rdna_i4{(int) iq4_lut4(qv.x & 0x0f0f0f0fu), (int) iq4_lut4(qv.y & 0x0f0f0f0fu),
                                   (int) iq4_lut4(qv.z & 0x0f0f0f0fu), (int) iq4_lut4(qv.w & 0x0f0f0f0fu)};
        const rdna_i4 A2 = rdna_i4{(int) iq4_lut4((qv.x >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((qv.y >> 4) & 0x0f0f0f0fu),
                                   (int) iq4_lut4((qv.z >> 4) & 0x0f0f0f0fu), (int) iq4_lut4((qv.w >> 4) & 0x0f0f0f0fu)};
        const int sl = (int) ((hdr.y >> (8 * (j >> 1))) & 0xffu);
        const int sh = (int) (hdr.x >> 16);
        const int ls = ((sl >> (4 * (j & 1))) & 0x0F) | (((sh >> (2 * j)) & 0x03) << 4);
        const float f1_me = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu))) * (float) (ls - 32);

        rdna_i4 B1 = rdna_i4{0, 0, 0, 0}, B2 = rdna_i4{0, 0, 0, 0};
        float d1 = 0.0f;
        if (valid_col) {
            const Q81* xb = x + (size_t) col * xs + sb * 8 + j;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = rdna_i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = rdna_i4{xq[4], xq[5], xq[6], xq[7]};
            d1 = __low2float(xb->ds);
        }
        const rdna_i8 z = rdna_i8{0, 0, 0, 0, 0, 0, 0, 0};
        const rdna_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2,
                          __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f1 = __shfl(f1_me, 2 * i + hi, 32);
            acc[i] = fmaf(f1 * d1, (float) D[i], acc[i]);
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[j][2 * i + hi][col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        if (row0 + mr >= n_out) continue;
        float s = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) s += V[jj][mr][c];
        y[(size_t) c * n_out + row0 + mr] = s;
    }
#endif
}

template <int UNR = 2>
__global__ void __launch_bounds__(256) rdna_q5k_wmma_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float V[8][16][8];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    const int r16 = lane & 15, hi = lane >> 4, col = lane & 7;
    const bool valid_col = r16 < ncols;
    int row0 = (int) blockIdx.x * 16;
    if (w2 != nullptr && row0 >= n_out) {
        row0 -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row0 >= n_out) return;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int qo = 48 + (j >> 1) * 32, ns = 4 * (j & 1);
    const uint8_t* wrow = w + (size_t) row * nsb * 176;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wrow + (size_t) sb * 176;
        const rdna_u4 qlo = *reinterpret_cast<const rdna_u4a2*>(b + qo);
        const rdna_u4 qhi = *reinterpret_cast<const rdna_u4a2*>(b + qo + 16);
        const rdna_u4 hlo = *reinterpret_cast<const rdna_u4a2*>(b + 16);
        const rdna_u4 hhi = *reinterpret_cast<const rdna_u4a2*>(b + 32);
        const rdna_u4 hdr = *reinterpret_cast<const rdna_u4a2*>(b);
        auto dec4 = [&](uint32_t qv, uint32_t hv) -> int {
            return (int) (((qv >> ns) & 0x0f0f0f0fu) | (((hv >> j) & 0x01010101u) << 4));
        };
        const rdna_i4 A1 = rdna_i4{dec4(qlo.x, hlo.x), dec4(qlo.y, hlo.y), dec4(qlo.z, hlo.z), dec4(qlo.w, hlo.w)};
        const rdna_i4 A2 = rdna_i4{dec4(qhi.x, hhi.x), dec4(qhi.y, hhi.y), dec4(qhi.z, hhi.z), dec4(qhi.w, hhi.w)};
        const uint32_t dm_u = hdr.x, sc0 = hdr.y, sc1 = hdr.z, sc2 = hdr.w;
        auto sb8 = [&](int k) -> int {
            const uint32_t wd = k < 4 ? sc0 : (k < 8 ? sc1 : sc2);
            return (int) ((wd >> (8 * (k & 3))) & 0xffu);
        };
        int sc, m;
        if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
        else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&dm_u));
        const float f1_me = dm.x * (float) sc, f2_me = dm.y * (float) m;

        rdna_i4 B1 = rdna_i4{0, 0, 0, 0}, B2 = rdna_i4{0, 0, 0, 0};
        float d1 = 0.0f, s1_act = 0.0f;
        if (valid_col) {
            const Q81* xb = x + (size_t) col * xs + sb * 8 + j;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = rdna_i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = rdna_i4{xq[4], xq[5], xq[6], xq[7]};
            const float2 ds = __half22float2(xb->ds);
            d1 = ds.x; s1_act = ds.y;
        }
        const rdna_i8 z = rdna_i8{0, 0, 0, 0, 0, 0, 0, 0};
        const rdna_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2,
                          __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float f1 = __shfl(f1_me, 2 * i + hi, 32);
            const float f2 = __shfl(f2_me, 2 * i + hi, 32);
            acc[i] = fmaf(f1 * d1, (float) D[i], fmaf(-f2, s1_act, acc[i]));
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[j][2 * i + hi][col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        if (row0 + mr >= n_out) continue;
        float s = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) s += V[jj][mr][c];
        y[(size_t) c * n_out + row0 + mr] = s;
    }
#endif
}

template <int UNR = 2>
__global__ void __launch_bounds__(256) rdna_q6k_wmma_kernel(
    const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
    int n_in, int n_out, int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float V[8][16][8];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5;
    const int r16 = lane & 15, hi = lane >> 4, col = lane & 7;
    const bool valid_col = r16 < ncols;
    int row0 = (int) blockIdx.x * 16;
    if (w2 != nullptr && row0 >= n_out) {
        row0 -= n_out; w = w2; y = y2; n_out = n_out2;
    }
    if (row0 >= n_out) return;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = j >> 2, qd = j & 3;
    const int ql_off = n * 64 + (qd & 1) * 32, qh_off = 128 + n * 32, sc_off = 192 + n * 8 + 2 * qd;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    const uint8_t* wrow = w + (size_t) row * nsb * BB;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wrow + (size_t) sb * BB;
        const rdna_u4 qlo = *reinterpret_cast<const rdna_u4a2*>(b + ql_off);
        const rdna_u4 qhi = *reinterpret_cast<const rdna_u4a2*>(b + ql_off + 16);
        const rdna_u4 hlo = *reinterpret_cast<const rdna_u4a2*>(b + qh_off);
        const rdna_u4 hhi = *reinterpret_cast<const rdna_u4a2*>(b + qh_off + 16);
        auto dec4 = [&](uint32_t lv, uint32_t hv) -> int {
            const uint32_t lo = (lv >> ns) & 0x0f0f0f0fu;
            const uint32_t hi4 = ((hv >> hs) & 0x03030303u) << 4;
            return (int) ((((lo | hi4) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        const rdna_i4 A1 = rdna_i4{dec4(qlo.x, hlo.x), dec4(qlo.y, hlo.y), dec4(qlo.z, hlo.z), dec4(qlo.w, hlo.w)};
        const rdna_i4 A2 = rdna_i4{dec4(qhi.x, hhi.x), dec4(qhi.y, hhi.y), dec4(qhi.z, hhi.z), dec4(qhi.w, hhi.w)};
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint16_t sc16 = *reinterpret_cast<const uint16_t*>(b + sc_off);
        const float ds0_me = d * (float) (int8_t) (sc16 & 0xff);
        const float ds1_me = d * (float) (int8_t) (sc16 >> 8);

        rdna_i4 B1 = rdna_i4{0, 0, 0, 0}, B2 = rdna_i4{0, 0, 0, 0};
        float d1 = 0.0f;
        if (valid_col) {
            const Q81* xb = x + (size_t) col * xs + sb * 8 + j;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = rdna_i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = rdna_i4{xq[4], xq[5], xq[6], xq[7]};
            d1 = __low2float(xb->ds);
        }
        const rdna_i8 z = rdna_i8{0, 0, 0, 0, 0, 0, 0, 0};
        const rdna_i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false);
        const rdna_i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2, z, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float ds0 = __shfl(ds0_me, 2 * i + hi, 32);
            const float ds1 = __shfl(ds1_me, 2 * i + hi, 32);
            acc[i] = fmaf(ds0 * d1, (float) D1[i], fmaf(ds1 * d1, (float) D2[i], acc[i]));
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[j][2 * i + hi][col] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        if (row0 + mr >= n_out) continue;
        float s = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) s += V[jj][mr][c];
        y[(size_t) c * n_out + row0 + mr] = s;
    }
#endif
}

static bool rdna_kq_wmma_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_RDNA_KQ_WMMA");
        if (e != nullptr && e[0] == '0') return false;
        int dev = 0;
        hipDeviceProp_t p;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return v;
}
#endif

template <int FMT>
void kq_launch(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
               const uint8_t* w2 = nullptr, float* y2 = nullptr, int n_out2 = 0) {
#if defined(STRATA_USE_HIP)
    if constexpr (FMT == 12) {
        if (rdna_kq_wmma_on() && (w2 == nullptr || n_out % 16 == 0)) {
            const unsigned blocks = (unsigned) ((n_out + 15) / 16 + (w2 ? (n_out2 + 15) / 16 : 0));
            rdna_q4k_wmma_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
            return;
        }
    } else if constexpr (FMT == 13) {
        if (rdna_kq_wmma_on() && (w2 == nullptr || n_out % 16 == 0)) {
            const unsigned blocks = (unsigned) ((n_out + 15) / 16 + (w2 ? (n_out2 + 15) / 16 : 0));
            rdna_q5k_wmma_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
            return;
        }
    } else if constexpr (FMT == 23) {
        static const bool iq4xs_wmma = [] { const char* e = std::getenv("STRATA_RDNA_IQ4XS_WMMA"); return e != nullptr && e[0] == '1'; }();
        if (iq4xs_wmma && rdna_kq_wmma_on() && (w2 == nullptr || n_out % 16 == 0)) {
            const unsigned blocks = (unsigned) ((n_out + 15) / 16 + (w2 ? (n_out2 + 15) / 16 : 0));
            rdna_iq4xs_wmma_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
            return;
        }
    }
#endif
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}
}  // namespace

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
#if __has_include("strata/core/geometry_selected.hpp")
    constexpr bool kExactCols = true;   // [claude 12-19] Q4_K/Q5_K: THIS kernel at every column count (1-3 took the wave kernel: solo != batched)
#else
    constexpr bool kExactCols = false;
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-19] exact batching: more than 8 columns as chunks of <= 8 of this same kernel (each column's sum order is
    // the same at any NC); a 9+ column window used to fall to another kernel and drift from solo (Qwen4 IQ quants, C9+)
    if (ncols > 8 && ncols <= 64 && n_in % QK == 0) {
        const size_t xs8 = (size_t) (n_in / 32);
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
            if (!rdna_kq_mmvq2(type, w, static_cast<const Q81*>(xq) + (size_t) c0 * xs8, y + (size_t) c0 * n_out, n_in, n_out, nc, stream, w2v, y2 != nullptr ? y2 + (size_t) c0 * n_out2 : nullptr, n_out2)) return false;
        }
        return true;
    }
#endif
    if (n_in % QK != 0 || ncols < 1 || ncols > 8) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        // Q4_K / Q5_K: measured slower than the native wave kernels on gfx1100 - not taken (kept for the bench)
        case 12: if (!kExactCols && ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;   // faster than the wave kernel from 4 columns
            kq_launch<12>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 13: if (!kExactCols && ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr) return false;
            kq_launch<13>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 23: kq_launch<23>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        case 21: kq_launch<21>(wb, x, y, n_in, n_out, ncols, s, w2, y2, n_out2); return true;
        default: return false;
    }
}
namespace {
}  // namespace

bool rdna_q6k_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RDNA_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-19] exact batching: more than 8 columns as chunks of <= 8 of this same kernel (each column's sum order is
    // the same at any NC); a 9+ column window used to fall to another kernel and drift from solo (Qwen4 IQ quants, C9+)
    if (ncols > 8 && ncols <= 64 && n_in % QK == 0) {
        const size_t xs8 = (size_t) (n_in / 32);
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
            if (!rdna_q6k_mmvq2(w, static_cast<const Q81*>(xq) + (size_t) c0 * xs8, y + (size_t) c0 * n_out, n_in, n_out, nc, stream, w2v, y2 != nullptr ? y2 + (size_t) c0 * n_out2 : nullptr, n_out2)) return false;
        }
        return true;
    }
#endif
    if (n_in % QK != 0 || ncols < 1 || ncols > 8) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;   // the second matrix starts on a block boundary
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
#if defined(STRATA_USE_HIP)
    // Scalar rdna_q6k_kernel hits 665-802 GB/s across T=1..6 on gfx1100 vs 517-576 GB/s for WMMA;
    // keep one consistent path across T=1..8 (never switch at ncols==8) to preserve strict T-invariance.
    static const bool q6k_wmma = [] { const char* e = std::getenv("STRATA_RDNA_Q6K_WMMA"); return e != nullptr && e[0] == '1'; }();
    if (q6k_wmma && rdna_kq_wmma_on() && (w2 == nullptr || n_out % 16 == 0)) {
        const unsigned wblocks = (unsigned) ((n_out + 15) / 16 + (w2 ? (n_out2 + 15) / 16 : 0));
        rdna_q6k_wmma_kernel<2><<<wblocks, 256, 0, s>>>(wb, x, y, n_in, n_out, ncols, w2, y2, n_out2);
        return true;
    }
#endif
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
    return true;
}
}  // namespace strata::kernels
