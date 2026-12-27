// src/kernels/cuda/megakernel_gdn.cu - prototype 1 of the per-layer persistent kernel (megakernel.hpp).
//
// The bodies below are the window's kernels' (native_mmvq.cu: native_quantize_q8_1_kernel, SmallTraits<Q80Block, 8>,
// native_mmvq_wave_exact_kernel; verify_kernels.cu: gdn_conv_l2_body, gdn_ab_body, gdn_step_norm_multi_kernel<true,
// true>) with blockIdx / threadIdx replaced by the virtual block and thread the persistent block lends them, and the
// conv body's conditional __syncthreads made unconditional (four 128-thread virtual blocks share one 512-thread block,
// and a block straddling the q/k heads and the v heads would otherwise diverge at the barrier; every element's
// arithmetic is unchanged).  mk_gdn_parity checks every output against the library's kernels bit for bit.
#include "strata/kernels/launch_fail.hpp"
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/tp_tail.cuh"
#endif
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace strata::kernels {
namespace {

#ifndef MK_TH
#define MK_TH 512
#endif
constexpr int TH = MK_TH;        // the persistent block
constexpr int S = 128;           // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;
constexpr int WARP = 32;
constexpr int WARPS = 4;
constexpr int Q8K = 32;
constexpr int QUANT_THREADS = 256;

struct Q81Block { half2 ds; int8_t qs[32]; };
struct Q80Block { half d; int8_t qs[32]; };
static_assert(sizeof(Q81Block) == 36 && sizeof(Q80Block) == 34);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    return x;
}
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

// ---- native_quantize_q8_1_kernel (one 256-thread virtual block over 256 elements)
__device__ __forceinline__ void quant_body(const float* __restrict__ x, Q81Block* __restrict__ y, int n_in, int vb, int vtid) {
    const int i = vb * QUANT_THREADS + vtid;
    if (i >= n_in) return;   // n_in is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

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
#endif
// ---- SmallTraits<Q80Block, 8> + native_mmvq_wave_exact_kernel (one 256-thread virtual block = 8 rows, a wave each)
struct Q80Traits {
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Q80Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};
template <int NCOLS, bool MAP = false>
__device__ __forceinline__ void gemv_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out, int vb, int vtid, int xs_zero = 0,
                                              const MkMat* __restrict__ mm = nullptr) {
    using F = Q80Traits;
    const int lane = vtid & 31;
    const int row = vb * 8 + vtid / 32;
    if (row >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    // [claude] MAP (the TP alias map, a separate instantiation: the plain one is the code as before): this row's place
    // in the full matrix, its pitch, and the block columns' offsets (equal ranges of a power-of-two width)
    int pitch = blocks_per_row, prow = row, cshift = 30, cgap = 0, cadd = 0;
    if (MAP && mm->pitch > 0) {
        pitch = mm->pitch;
        int add = mm->radd[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (k < mm->nr && row >= mm->rlo[k]) add = mm->radd[k];
        prow = row + add;
        cadd = mm->cadd;
        if (mm->cw > 0) { cshift = __ffs(mm->cw) - 1; cgap = mm->cgap; }
    }
    const Q80Block* __restrict__ wrow = w + std::size_t(prow) * pitch;
    const int x_stride = xs_zero ? 0 : n_in / Q8K;
    float tmp[NCOLS][WARPS] = {};
#if defined(STRATA_Q80_SUM32)
    {
        const int kqs = F::kqs(lane);
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        for (int kbx = lane / 4; kbx < blocks_per_row; kbx += 8) {
            const F::W wv = F::load(MAP ? wrow + kbx + cadd + (kbx >> cshift) * cgap : w + std::size_t(row) * blocks_per_row + kbx, kqs);
            int u[NCOLS][2];
            float d1[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
#pragma unroll
                for (int i = 0; i < 2; ++i) u[j][i] = reinterpret_cast<const int*>(xb->qs)[kqs + i];
                d1[j] = __low2float(xb->ds);
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] = q80s_acc(acc[j], STRATA_DP4A(wv.v[1], u[j][1], STRATA_DP4A(wv.v[0], u[j][0], 0)), d1[j] * wv.d0);
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = q80s_tree(acc[j]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
        }
        return;
    }
#endif
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
        for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
            const F::W wv = F::load(MAP ? wrow + kbx + cadd + (kbx >> cshift) * cgap : w + std::size_t(row) * blocks_per_row + kbx, kqs);
            // every column's activation loads are issued before the first dot product: inside the persistent kernel the
            // compiler otherwise serializes them (one load, s_waitcnt vmcnt(0), one dot4 ... - 2x slower at NCOLS 8);
            // the arithmetic per column is unchanged (same operands, same order)
            int u[NCOLS][2];
            float d1[NCOLS];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kbx * F::KBY;
#pragma unroll
                for (int i = 0; i < 2; ++i) u[j][i] = reinterpret_cast<const int*>(xb->qs)[kqs + i];
                d1[j] = __low2float(xb->ds);
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                int sumi = 0;
#pragma unroll
                for (int i = 0; i < 2; ++i) sumi = STRATA_DP4A(wv.v[i], u[j][i], sumi);
                tmp[j][g] += wv.d0 * d1[j] * float(sumi);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) v += tmp[j][g];
        v = warp_sum(v);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}

// ---- gdn_conv_l2_body (one 128-thread virtual block: channel block bx of token by); `part` per virtual block
__device__ __forceinline__ void conv_body(float* part, int bx, int by, const float* hist, const float* __restrict__ qkv,
                                          const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads, float eps,
                                          int vtid) {
    const int t = by;
    const int c = bx * S + vtid;
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    // the L2 norm of the q/k heads: every virtual block takes the barrier (the v heads discard the sum)
    float sq = y * y;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((vtid & 31) == 0) part[vtid >> 5] = sq;
    __syncthreads();
    if (bx < qk_heads) {
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// ---- gdn_ab_body (one 64-thread virtual block: rows bx * 2, bx * 2 + 1 of [alpha rows | beta rows])
template <int MAX_T>
__device__ __forceinline__ void ab_body(int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                        const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                        const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                        int n, int h_v, int vtid) {
    const int row = bx * 2 + (vtid >> 5), lane = vtid & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

// ---- gdn_q8_1_store + gdn_step_norm_multi_kernel<ALL_OUT = true, Q = true> (one block per v-head; TH threads)
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
#pragma clang fp contract(off)
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}
struct StepShared { float sk[2][S], sq[2][S], red_kv[RG][S], red_o[RG][S], wsum[S / 32]; };
__device__ __forceinline__ void step_body(StepShared& sh, int head, const float* __restrict__ state,
                                          const float* __restrict__ hbuf, int C, const float* __restrict__ gate,
                                          const float* __restrict__ beta, const float* __restrict__ z,
                                          const float* __restrict__ gamma, float eps, float* __restrict__ y, int h_k, int h_v,
                                          int T, GdnQ81* __restrict__ xq, int tid) {
    // The 512-thread kernel's RG = 4 row groups of RPG state rows; with TH threads a thread carries RPT = RG / (TH / S)
    // of them (rg0, rg0 + RGT, ...), each with the kernel's own fmaf chain, and the cross-group sums keep their order.
    constexpr int RGT = TH / S, RPT = RG / RGT;
    static_assert(RG % RGT == 0, "the row groups must tile the block");
    const int col = tid % S;
    const int rg0 = tid / S;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = T;
    if (n > 0) {
        if (rg0 == 0) sh.sk[0][col] = hbuf[qk + qh * S + col];
        else if (rg0 == 1) sh.sq[0][col] = hbuf[qh * S + col];
    }
    const float gam = (rg0 == 0) ? gamma[col] : 0.0f;
    float s[RPT][RPG];
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int j = 0; j < RPT; ++j) {
        const int rg = rg0 + j * RGT;
        const float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = __ldg(&base[r * row_stride]);
    }
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            if (rg0 == 0) sh.sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg0 == 1) sh.sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int rg = rg0 + j * RGT;
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(s[j][r], sh.sk[cur][rg * RPG + r], kv);
            sh.red_kv[rg][col] = kv;
        }
        __syncthreads();
        const float kv_col = sh.red_kv[0][col] + sh.red_kv[1][col] + sh.red_kv[2][col] + sh.red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int j = 0; j < RPT; ++j) {
            const int rg = rg0 + j * RGT;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[j][r] = fmaf(g, s[j][r], sh.sk[cur][rg * RPG + r] * delta);
                o = fmaf(s[j][r], sh.sq[cur][rg * RPG + r], o);
            }
            sh.red_o[rg][col] = o;
        }
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg0 == 0) {
            oc = (sh.red_o[0][col] + sh.red_o[1][col] + sh.red_o[2][col] + sh.red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg0 == 0 && (col & 31) == 0) sh.wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg0 == 0) {
            const float ss = sh.wsum[0] + sh.wsum[1] + sh.wsum[2] + sh.wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + col, yv);
        }
    }
}

// ---- the persistent kernel: phases of work items pulled with an atomic, a counter per phase
// counters: [0..4] items done per phase, [8..12] next item per phase
// The scheduler's atomics are issued by the WHOLE first wave (lane 0 adds 1, the others 0) and broadcast with
// readfirstlane, never under `if (threadIdx.x == 0)`: with a lane-0 branch clang 22 (ROCm 7.2) jump-threads lanes
// 1..31 from the item's end straight back to grab's barrier + LDS load, so the wave loops there with lane 0 masked
// off - and lane 0 holds the atomic they wait on (a SIMT forward-progress deadlock, even with one wave).  A wave-
// uniform branch leaves no lane masked off while its wave loops.
__device__ __forceinline__ bool wave0() { return threadIdx.x < WARP; }
__device__ __forceinline__ unsigned one0() { return threadIdx.x == 0 ? 1u : 0u; }

__device__ __forceinline__ int grab(unsigned* next, int* slot, unsigned k) {
    // wave 0 pulls the block's next chunk of k items
    if (wave0()) *slot = (int) __builtin_amdgcn_readfirstlane(atomicAdd(next, threadIdx.x == 0 ? k : 0u));
    __syncthreads();
    const int it = __builtin_amdgcn_readfirstlane(*slot);
    __syncthreads();
    return it;
}
// (bounded: a phase that never completes sets counters[15] to the phase and the kernel goes on, so the host can read
// the counters instead of hanging - a diagnostic, not a recovery)
__device__ __forceinline__ void phase_wait(unsigned* done, unsigned items, unsigned* diag, unsigned phase, unsigned* stall) {
    if (wave0()) {
        long spins = 0;
        while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) < items) {
            __builtin_amdgcn_s_sleep(1);
            // [claude] review M7: a phase already reported stalled: the window is lost - no further 1-2 s spins.  Checked once
            // every 4096 spins only: the word is mapped host memory, and a load each spin (a PCIe read) slowed every
            // megakernel window 20-45% (UD-IQ4_XS / UD-Q4_K_XL 2-GPU, 2026-11-10); a healthy phase never reaches the first check
            if ((spins & 4095) == 4095 && stall != nullptr &&
                __builtin_amdgcn_readfirstlane(__hip_atomic_load(stall, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) != 0) break;
            if (++spins > (1l << 24)) {   // ~1-2 s: not every block is resident (see run_phase) - say so, never silently
                atomicMax(diag, phase + 1);
                if (stall != nullptr) __hip_atomic_store(stall, phase + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                break;
            }
        }
    }
    __syncthreads();
    __threadfence();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");   // every wave: invalidate its L0/L1 lines of the producers' outputs
}
__device__ __forceinline__ void items_done(unsigned* done, unsigned n, bool all_fence = true) {
    __syncthreads();   // (workgroup release: every wave's stores are out before wave 0 publishes)
    if (all_fence) __threadfence();
    if (wave0()) __hip_atomic_fetch_add(done, threadIdx.x == 0 ? n : 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
// Phase k over n items.  Default: static block-striding (block b takes items b, b + grid, ...) - every block must be
// co-resident (the grid is the occupancy count of this NCOLS' instantiation; with 144 blocks launched and 96 resident
// the conv once read the rows of blocks that had not started).  A wait that never completes writes `stall` (the
// verifier fails the window) instead of producing a wrong one.  The done counters count ITEMS.  diag & 256 (or a
// chunk): the dynamic scheduler - chunks pulled with one atomic each, safe on any residency, but 25-35% slower
// (GEMV phase 47 vs 37 us at T=4: the per-chunk barriers and atomics).  `sync_between`: a barrier between items that
// reuse LDS.
template <class Body>
__device__ __forceinline__ void run_phase(const MkGdnArgs& a, int k, unsigned n, unsigned chunk, int* slot, bool sync_between, Body body) {
    unsigned* done = a.counters + k;
    unsigned* next = a.counters + 8 + k;
    if (a.diag & 1) chunk = 1;
    if (a.chunk > 0) chunk = (unsigned) a.chunk;
    if (!(a.diag & (256 | 1)) && a.chunk == 0) {   // the default: static block-striding, items counted
        unsigned mine = 0;
        for (int it = (int) blockIdx.x; it < (int) n; it += (int) gridDim.x) {
            body(it);
            if (sync_between) __syncthreads();
            ++mine;
        }
        items_done(done, mine, !(a.diag & 128));
        return;
    }
    for (;;) {
        const int it0 = grab(next, slot, chunk);
        if (it0 >= (int) n) break;
        const int e = min(it0 + (int) chunk, (int) n);
        for (int it = it0; it < e; ++it) {
            body(it);
            if (sync_between) __syncthreads();
        }
        items_done(done, (unsigned) (e - it0), !(a.diag & 128));   // diag & 128: no all-wave fence
    }
}

// The last block out zeroes the counters for the next launch (stream order puts that before the next kernel), so
// a launch needs no memset node.  counters[14] counts the blocks out; [5..7] are diagnostics and are cleared too; [15] (a stalled phase) stays.
#if __has_include("strata/core/geometry_selected.hpp")
__device__ __forceinline__ int& mk_last_sh() { __shared__ int s; return s; }
#endif
__device__ __forceinline__ void mk_exit(const MkGdnArgs& a) {
    __syncthreads();
    __threadfence();
    if (wave0()) {
        const unsigned out = __builtin_amdgcn_readfirstlane(atomicAdd(a.counters + 14, one0()));
        if (out + 1 == gridDim.x) {
            __threadfence();
            if (threadIdx.x < 15) __hip_atomic_store(a.counters + threadIdx.x, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if (a.tx.cnt != nullptr && threadIdx.x == 0) mk_last_sh() = out + 1 == gridDim.x;
#endif
    }
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4tp2: the TP all-reduce of bo in the last block out (every other block's out-projection rows are written:
    // they counted themselves out after a fence) - its copy into the peer's inbox, then tp_fused_tail as one publishing block
    if (a.tx.cnt != nullptr) {
        __syncthreads();
        if (mk_last_sh()) {
            __threadfence();
            const int64_t n4 = (int64_t) a.tx_n / 4;
            const volatile float4* b4 = (const volatile float4*) a.bo;
            float4* p4 = (float4*) a.tx.peer_inbox;
            for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) p4[i] = const_cast<const float4*>(b4)[i];
            tp_fused_tail(a.bo, a.tx_n, a.tx);
        }
    }
#endif
}

#ifndef MK_WAVES_PER_EU
#define MK_WAVES_PER_EU 0
#endif
#if MK_WAVES_PER_EU > 0
#define MK_WAVES_ATTR __attribute__((amdgpu_waves_per_eu(MK_WAVES_PER_EU, MK_WAVES_PER_EU)))
#else
#define MK_WAVES_ATTR
#endif
template <int NCOLS, bool MAP>
__global__ void __launch_bounds__(TH) MK_WAVES_ATTR mk_gdn_kernel(MkGdnArgs a) {
    __shared__ int slot;
    __shared__ float conv_part[TH / S][S / 32];
    __shared__ StepShared step_sh;
    const int tid = (int) threadIdx.x;
    const int N = a.n_embd, C = a.conv_channels, ZV = a.value_dim, HK = a.h_k, HV = a.h_v;
    const int T = NCOLS;
    unsigned* done = a.counters;
    unsigned* next = a.counters + 8;
    const Q81Block* xq = (const Q81Block*) a.xq;
    const Q81Block* yq = (const Q81Block*) a.yq;
    if (wave0()) atomicAdd(a.counters + 6, one0());   // blocks that entered the kernel
    if (a.phases <= 0) { mk_exit(a); return; }
    // phase 0: the input's q8_1 image (256-thread virtual blocks, two per block)
    const unsigned n0 = (unsigned) ((T * N + (TH / QUANT_THREADS) * QUANT_THREADS - 1) / ((TH / QUANT_THREADS) * QUANT_THREADS));
    if (!(a.diag & 32)) run_phase(a, 0, n0, 1, &slot, false, [&](int it) {   // diag & 32 (STRATA_QFUSE): xq already holds the input's q8_1
        quant_body(a.x, (Q81Block*) a.xq, T * N, it * (TH / QUANT_THREADS) + tid / QUANT_THREADS, tid % QUANT_THREADS);
    });
    if (blockIdx.x == 0 && wave0()) atomicMax(a.counters + 5, 1u);
    if (a.phases <= 1) { mk_exit(a); return; }
    // phase 1: the qkv and z projections (8 rows a wave group, two groups per block) and the a/b rows (64-thread
    // virtual blocks, eight per block)
    const unsigned n_qkv = (unsigned) ((C / 8 + TH / 256 - 1) / (TH / 256)), n_z = (unsigned) ((ZV / 8 + TH / 256 - 1) / (TH / 256));
    const unsigned n_ab = (unsigned) (((2 * HV + 1) / 2 + TH / 64 - 1) / (TH / 64));
    const unsigned n1 = n_qkv + n_z + n_ab;
    if (!(a.diag & 32)) phase_wait(done + 0, n0, a.counters + 15, 0, a.stall);
    // diag & 4: a barrier between the GEMV items (the waves re-align on x); diag & 8: the qkv rows only
    run_phase(a, 1, (a.diag & 8) ? n_qkv : n1, 8, &slot, (a.diag & 4) != 0, [&](int it) {
        if (it < (int) n_qkv) {
            gemv_q80_body<NCOLS, MAP>((const Q80Block*) a.w_qkv, xq, a.qkv, N, C, it * (TH / 256) + tid / 256, tid % 256, a.diag & 16, &a.m_qkv);
        } else if (it < (int) (n_qkv + n_z)) {
            gemv_q80_body<NCOLS, MAP>((const Q80Block*) a.w_z, xq, a.z, N, ZV, (it - (int) n_qkv) * (TH / 256) + tid / 256, tid % 256, 0, &a.m_z);
        } else {
            ab_body<NCOLS>((it - (int) (n_qkv + n_z)) * (TH / 64) + tid / 64, a.x, a.w_alpha, a.w_beta, a.dt, a.ssm_a, a.gate, a.beta,
                           N, HV, tid % 64);
        }
    });
    if (blockIdx.x == 0 && wave0()) atomicMax(a.counters + 5, 2u);
    if (a.phases <= 2) { mk_exit(a); return; }
    // phase 2: the conv + L2 norm (128-thread virtual blocks: channel block x token, four per block)
    const unsigned n_conv_vb = (unsigned) ((C / S) * T), n2 = (n_conv_vb + TH / S - 1) / (TH / S);
    phase_wait(done + 1, (a.diag & 8) ? n_qkv : n1, a.counters + 15, 1, a.stall);
    run_phase(a, 2, n2, 2, &slot, true, [&](int it) {
        const int vb = it * (TH / S) + tid / S;
        if (vb < (int) n_conv_vb)
            conv_body(conv_part[tid / S], vb % (C / S), vb / (C / S), a.hist, a.qkv, a.w_conv, a.h, C, 2 * HK, a.eps, tid % S);
        else
            __syncthreads();   // (the body's barrier, so the block stays uniform)
    });
    if (blockIdx.x == 0 && wave0()) atomicMax(a.counters + 5, 3u);
    if (a.phases <= 3) { mk_exit(a); return; }
    // phase 3: the recurrence + output norm + q8_1 image, one block per v-head
    phase_wait(done + 2, n2, a.counters + 15, 2, a.stall);
    run_phase(a, 3, (unsigned) HV, 1, &slot, true, [&](int it) {
        step_body(step_sh, it, a.state, a.h, C, a.gate, a.beta, a.z, a.gamma, a.eps, a.y, HK, HV, T, (GdnQ81*) a.yq, tid);
    });
    if (blockIdx.x == 0 && wave0()) atomicMax(a.counters + 5, 4u);
    if (a.phases <= 4) { mk_exit(a); return; }
    // phase 4: the out projection
    const unsigned n4 = (unsigned) ((N / 8 + TH / 256 - 1) / (TH / 256));
    phase_wait(done + 3, (unsigned) HV, a.counters + 15, 3, a.stall);
    run_phase(a, 4, n4, 4, &slot, (a.diag & 4) != 0, [&](int it) {
        gemv_q80_body<NCOLS, MAP>((const Q80Block*) a.w_out, yq, a.bo, ZV, N, it * (TH / 256) + tid / 256, tid % 256, 0, &a.m_out);
    });
    mk_exit(a);
}

int g_grid[2][9] = {};   // per map / NCOLS: the register count (so the co-resident block count) differs per instantiation
template <int NCOLS, bool MAP>
void launch_m(const MkGdnArgs& a, cudaStream_t s) {
    int& g_grid_n = g_grid[MAP][NCOLS];
    if (g_grid_n == 0) {
        int dev = 0, cus = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev);
#if defined(STRATA_USE_HIP)
        (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, mk_gdn_kernel<NCOLS, MAP>, TH, 0);
#else
        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, mk_gdn_kernel<NCOLS, MAP>, TH, 0);
#endif
        g_grid_n = cus * (per > 0 ? per : 1);
        if (g_grid_n <= 0) g_grid_n = 64;
    }
    // (no memset: the kernel's last block zeroes the counters on the way out; mk_counters_alloc zeroes them once)
    mk_gdn_kernel<NCOLS, MAP><<<a.grid > 0 ? a.grid : g_grid_n, TH, 0, s>>>(a);   // (a.grid: diagnostics override)
}
template <int NCOLS>
void launch(const MkGdnArgs& a, cudaStream_t s) {
    if (a.m_qkv.pitch > 0 || a.m_z.pitch > 0 || a.m_out.pitch > 0) launch_m<NCOLS, true>(a, s);
    else launch_m<NCOLS, false>(a, s);
}
}  // namespace

// [claude 12-27] (#18) The persistent kernel's grid fills the card, so a kernel of another queue (the drafter, a refill) can keep its last
// groups out; its phases then never complete and the request is lost before the plain kernels take over.  It runs reliably on the full
// Navi 31 (48 WGPs), stalls on a 7900 XT (42), and no smaller grid is both safe and faster there.  So: only where every visible gfx1100 card has at
// least 48 (every one, so that both of a pair take the same path).  STRATA_MEGAKERNEL_ANY=1: on any card
bool mk_gdn_cards_ok() {
#if defined(STRATA_USE_HIP)
    static const bool ok = [] {
        const char* v = std::getenv("STRATA_MEGAKERNEL_ANY");
        if (v != nullptr && v[0] == '1') return true;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) return true;
        for (int d = 0; d < n; ++d) {
            hipDeviceProp_t pr;
            if (hipGetDeviceProperties(&pr, d) != hipSuccess || std::strncmp(pr.gcnArchName, "gfx1100", 7) != 0) continue;   // (the CPU's own GPU is not used)
            int cus = 0;
            if (cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, d) == cudaSuccess && cus > 0 && cus < 48) {
                std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL is not used: GPU %d has %d WGPs, the persistent kernel needs 48 (the plain kernels run, the same replies)\n", d, cus);
                return false;
            }
        }
        return true;
    }();
    return ok;
#else
    return true;
#endif
}

// [claude] the mapped Q8_0 GEMV outside the persistent kernel (8 rows a 256-thread block)
template <int NCOLS>
__global__ void __launch_bounds__(256) q80_mapped_kernel(const Q80Block* w, MkMat m, const Q81Block* x, float* y, int n_in, int n_out) { STRATA_KACQ();
    gemv_q80_body<NCOLS, true>(w, x, y, n_in, n_out, (int) blockIdx.x, (int) threadIdx.x, 0, &m);
}

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
// [claude] q4split-20261207 (not compiled into the Flash-Next shape): gemv_q80_body<NCOLS, true> (the mapped form, outside
// the persistent kernel only) with every weight load of the row (IT iterations per virtual warp) issued before the first
// dot product; per kbx the activation loads and the dot are gemv_q80_body's, so every (column, virtual warp) partial adds
// the same values in the same order: bitwise.  STRATA_Q4_SPLIT=0: the interleaved body.
#define STRATA_Q4_SPLIT_MAPPED 1
static bool q4_split_mapped_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_SPLIT"); return v == nullptr || v[0] != '0'; }();
    return on;
}
// the row lengths carried (n_in 1024 / 2048 / 4096), else 0: the interleaved body
// (n_in 4096 only up to 4 columns: from 5 columns the 128-block row spills, 7-203 VGPRs)
static int q4_split_mapped_bpr(int n_in, int ncols) {
    const int bpr = n_in / Q80Traits::DIV;
    // up to 6 columns (as native_mmvq's split, ph.cpp: 7-8 columns lose)
    return q4_split_mapped_on() && ncols <= 6 && n_in % Q80Traits::DIV == 0 && (bpr == 32 || bpr == 64 || (bpr == 128 && ncols <= 4)) ? bpr : 0;
}
// BPR (== n_in / 32) is a template constant so that the bounds checks fold and the loads are one straight-line run
template <int NCOLS, int BPR>
__device__ __forceinline__ void gemv_q80_split_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                    float* __restrict__ y, int n_in, int n_out, int vb, int vtid,
                                                    const MkMat* __restrict__ mm) {
    using F = Q80Traits;
    constexpr int blocks_per_row = BPR, IT = (BPR + F::BPI - 1) / F::BPI;
    static_assert(BPR % (WARP / F::T) == 0, "mapped split: a virtual warp's blocks are whole lane groups");
    const int lane = vtid & 31;
    const int row = vb * 8 + vtid / 32;
    if (row >= n_out) return;
    int pitch = blocks_per_row, prow = row, cshift = 30, cgap = 0, cadd = 0;
    if (mm->pitch > 0) {
        pitch = mm->pitch;
        int add = mm->radd[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (k < mm->nr && row >= mm->rlo[k]) add = mm->radd[k];
        prow = row + add;
        cadd = mm->cadd;
        if (mm->cw > 0) { cshift = __ffs(mm->cw) - 1; cgap = mm->cgap; }
    }
    const Q80Block* __restrict__ wrow = w + std::size_t(prow) * pitch;
    const int x_stride = n_in / Q8K;
    // the weights as Q80Traits::load reads them, but the fp16 scale kept raw (converted at its use, the same f32 value):
    // converting it inside the load loop makes the compiler wait for each scale load right after issuing it
    struct RawW { int v[2]; unsigned short dh; };
    RawW wv[WARPS][IT];
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const int kbx = tid / F::T + it * F::BPI;
            if ((g * WARP) / F::T + it * F::BPI < blocks_per_row) {   // compile-time after unrolling
                const Q80Block* b = wrow + kbx + cadd + (kbx >> cshift) * cgap;
#pragma unroll
                for (int i = 0; i < 2; ++i) wv[g][it].v[i] = load_int_b2(b->qs, kqs + i);
                wv[g][it].dh = *reinterpret_cast<const unsigned short*>(&b->d);
            }
        }
    }
#if defined(STRATA_Q80_SUM32)
    {
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
#pragma unroll
        for (int it = 0; it < IT; ++it)
#pragma unroll
            for (int g = 0; g < WARPS; ++g)
                if ((g * WARP) / F::T + it * F::BPI < blocks_per_row) {
                    const int tid = lane + g * WARP, kqs = F::kqs(tid), kbx = tid / F::T + it * F::BPI;
                    int u[NCOLS][2];
                    float d1[NCOLS];
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* xb = x + std::size_t(j) * x_stride + kbx;
#pragma unroll
                        for (int i = 0; i < 2; ++i) u[j][i] = reinterpret_cast<const int*>(xb->qs)[kqs + i];
                        d1[j] = __low2float(xb->ds);
                    }
                    const float d0 = __half2float(__ushort_as_half(wv[g][it].dh));
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        acc[j] = q80s_acc(acc[j], STRATA_DP4A(wv[g][it].v[1], u[j][1], STRATA_DP4A(wv[g][it].v[0], u[j][0], 0)), d1[j] * d0);
                }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = q80s_tree(acc[j]);
            if (lane == 0) y[std::size_t(j) * n_out + row] = v;
        }
        return;
    }
#endif
    float tmp[NCOLS][WARPS] = {};
#pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        const int tid = lane + g * WARP;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const int kbx = tid / F::T + it * F::BPI;
            if ((g * WARP) / F::T + it * F::BPI < blocks_per_row) {
                int u[NCOLS][2];
                float d1[NCOLS];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block* xb = x + std::size_t(j) * x_stride + kbx * F::KBY;
#pragma unroll
                    for (int i = 0; i < 2; ++i) u[j][i] = reinterpret_cast<const int*>(xb->qs)[kqs + i];
                    d1[j] = __low2float(xb->ds);
                }
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    int sumi = 0;
#pragma unroll
                    for (int i = 0; i < 2; ++i) sumi = STRATA_DP4A(wv[g][it].v[i], u[j][i], sumi);
                    tmp[j][g] += __half2float(__ushort_as_half(wv[g][it].dh)) * d1[j] * float(sumi);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = tmp[j][0];
#pragma unroll
        for (int g = 1; g < WARPS; ++g) v += tmp[j][g];
        v = warp_sum(v);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}
template <int NCOLS, int BPR>
__global__ void __launch_bounds__(256) q80_mapped_split_kernel(const Q80Block* w, MkMat m, const Q81Block* x, float* y, int n_in, int n_out) { STRATA_KACQ();
    gemv_q80_split_body<NCOLS, BPR>(w, x, y, n_in, n_out, (int) blockIdx.x, (int) threadIdx.x, &m);
}
template <int BPR>
static void q80_mapped_split_launch(const Q80Block* W, const MkMat& m, const Q81Block* X, float* y, int n_in, int n_out, int ncols,
                                    unsigned g, cudaStream_t s) {
    if constexpr (BPR == 128) {   // up to 4 columns only (q4_split_mapped_bpr)
        if (ncols > 4) { strata::kernels::launch_failed("q80 mapped split: %d columns at n_in 4096\n", ncols); }
    }
    switch (ncols) {
        case 1: q80_mapped_split_kernel<1, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 2: q80_mapped_split_kernel<2, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 3: q80_mapped_split_kernel<3, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 4: q80_mapped_split_kernel<4, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 5: q80_mapped_split_kernel<5, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 6: q80_mapped_split_kernel<6, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 7: q80_mapped_split_kernel<7, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 8: q80_mapped_split_kernel<8, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        default: strata::kernels::launch_failed("q80_mmvq_mapped: %d columns\n", ncols);
    }
}
#endif

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
#include "q80_wmma.cuh"   // (inside the kernels namespace: its Q80Block / Q81Block; std::strncmp: <cstring> via the HIP headers)
#endif
void q80_mmvq_mapped(const void* w, const MkMat& m, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
#if __has_include("strata/core/geometry_selected.hpp")
#if defined(STRATA_USE_HIP)
    if (q80w::launch(w, &m, xq, y, n_in, n_out, ncols, s)) return;   // [claude 12-15] W1: exact, matrix cores
#endif
    if (ncols > 8) {   // [claude 12-15] wide batch windows: 8 columns a launch (each column's arithmetic as before)
        for (int c0 = 0; c0 < ncols; c0 += 8)
            q80_mmvq_mapped(w, m, (const Q81Block*) xq + (size_t) c0 * (size_t) (n_in / 32), y + (size_t) c0 * (size_t) n_out, n_in, n_out,
                            ncols - c0 < 8 ? ncols - c0 : 8, stream);
        return;
    }
#endif
    const unsigned g = (unsigned) ((n_out + 7) / 8);
    const Q80Block* W = (const Q80Block*) w;
    const Q81Block* X = (const Q81Block*) xq;
#if defined(STRATA_Q4_SPLIT_MAPPED)
    switch (q4_split_mapped_bpr(n_in, ncols)) {
        case 32: q80_mapped_split_launch<32>(W, m, X, y, n_in, n_out, ncols, g, s); return;
        case 64: q80_mapped_split_launch<64>(W, m, X, y, n_in, n_out, ncols, g, s); return;
        case 128: q80_mapped_split_launch<128>(W, m, X, y, n_in, n_out, ncols, g, s); return;
        default: break;
    }
#endif
    switch (ncols) {
        case 1: q80_mapped_kernel<1><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 2: q80_mapped_kernel<2><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 3: q80_mapped_kernel<3><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 4: q80_mapped_kernel<4><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 5: q80_mapped_kernel<5><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 6: q80_mapped_kernel<6><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 7: q80_mapped_kernel<7><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        case 8: q80_mapped_kernel<8><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out); break;
        default: strata::kernels::launch_failed("q80_mmvq_mapped: %d columns\n", ncols);
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4tp2: q80_mapped_kernel with the TP exchange of its output fused (tp_tail.cuh): every block also stores its 8
// rows x NCOLS outputs into the peer's inbox
template <int NCOLS, int BPR = 0>
__global__ void __launch_bounds__(256) q80_mapped_xchg_kernel(const Q80Block* w, MkMat m, const Q81Block* x, float* y, int n_in, int n_out, TpXArgs tx) {
#if defined(STRATA_Q4_SPLIT_MAPPED)
    if constexpr (BPR > 0) gemv_q80_split_body<NCOLS, BPR>(w, x, y, n_in, n_out, (int) blockIdx.x, (int) threadIdx.x, &m);   // q4split
    else
#endif
    gemv_q80_body<NCOLS, true>(w, x, y, n_in, n_out, (int) blockIdx.x, (int) threadIdx.x, 0, &m);
    __syncthreads();
    if ((int) threadIdx.x < NCOLS * 8) {
        const int j = (int) threadIdx.x / 8, row = (int) blockIdx.x * 8 + (int) threadIdx.x % 8;
        if (row < n_out) tx.peer_inbox[(size_t) j * n_out + row] = y[(size_t) j * n_out + row];
    }
    tp_fused_tail(y, (int64_t) NCOLS * n_out, tx);
}

int q80_mmvq_mapped_xchg_blocks(int n_out) { return (n_out + 7) / 8; }

template <int BPR>
static void q80_mapped_xchg_launch(const Q80Block* W, const MkMat& m, const Q81Block* X, float* y, int n_in, int n_out, int ncols,
                                   const TpXArgs& tx, unsigned g, cudaStream_t s) {
    if constexpr (BPR == 128) {   // up to 4 columns only (q4_split_mapped_bpr)
        if (ncols > 4) { strata::kernels::launch_failed("q80 mapped split: %d columns at n_in 4096\n", ncols); }
    }
    switch (ncols) {
        case 1: q80_mapped_xchg_kernel<1, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 2: q80_mapped_xchg_kernel<2, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 3: q80_mapped_xchg_kernel<3, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 4: q80_mapped_xchg_kernel<4, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 5: q80_mapped_xchg_kernel<5, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 6: q80_mapped_xchg_kernel<6, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 7: q80_mapped_xchg_kernel<7, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 8: q80_mapped_xchg_kernel<8, BPR><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        default: strata::kernels::launch_failed("q80_mmvq_mapped_xchg: %d columns\n", ncols);
    }
}

void q80_mmvq_mapped_xchg(const void* w, const MkMat& m, const void* xq, float* y, int n_in, int n_out, int ncols, const TpXArgs& tx, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (n_out % 8 != 0) { strata::kernels::launch_failed("q80_mmvq_mapped_xchg: n_out %d is not a multiple of 8\n", n_out); }
    const unsigned g = (unsigned) q80_mmvq_mapped_xchg_blocks(n_out);
    const Q80Block* W = (const Q80Block*) w;
    const Q81Block* X = (const Q81Block*) xq;
    switch (q4_split_mapped_bpr(n_in, ncols)) {   // [claude] q4split
        case 32: q80_mapped_xchg_launch<32>(W, m, X, y, n_in, n_out, ncols, tx, g, s); return;
        case 64: q80_mapped_xchg_launch<64>(W, m, X, y, n_in, n_out, ncols, tx, g, s); return;
        case 128: q80_mapped_xchg_launch<128>(W, m, X, y, n_in, n_out, ncols, tx, g, s); return;
        default: break;
    }
    switch (ncols) {
        case 1: q80_mapped_xchg_kernel<1><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 2: q80_mapped_xchg_kernel<2><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 3: q80_mapped_xchg_kernel<3><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 4: q80_mapped_xchg_kernel<4><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 5: q80_mapped_xchg_kernel<5><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 6: q80_mapped_xchg_kernel<6><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 7: q80_mapped_xchg_kernel<7><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        case 8: q80_mapped_xchg_kernel<8><<<g, 256, 0, s>>>(W, m, X, y, n_in, n_out, tx); break;
        default: strata::kernels::launch_failed("q80_mmvq_mapped_xchg: %d columns\n", ncols);
    }
}
#endif

unsigned* mk_counters_alloc() {
    unsigned* p = nullptr;
    if (cudaMalloc((void**) &p, 64) != cudaSuccess) return nullptr;
    cudaMemset(p, 0, 64);
    return p;
}
int mk_gdn_grid(int n_tok) { return g_grid[0][n_tok < 1 ? 1 : n_tok > 8 ? 8 : n_tok]; }

void mk_gdn_dense(const MkGdnArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > 8 || a.counters == nullptr) { strata::kernels::launch_failed("mk_gdn_dense: invalid arguments\n"); }
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch<1>(a, s); break;
        case 2: launch<2>(a, s); break;
        case 3: launch<3>(a, s); break;
        case 4: launch<4>(a, s); break;
        case 5: launch<5>(a, s); break;
        case 6: launch<6>(a, s); break;
        case 7: launch<7>(a, s); break;
        default: launch<8>(a, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { strata::kernels::launch_failed("mk_gdn_dense: %s\n", cudaGetErrorString(e)); }
}

}  // namespace strata::kernels
