// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/launch_fail.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/wave_wait.cuh"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/own_dispatch_mark.hpp"
#endif
#include "strata/core/geometry.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { strata::kernels::launch_failed("%s: %s\n", what, cudaGetErrorString(e)); }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

#if __has_include("strata/core/geometry_selected.hpp")
#define GDN_AB_W const GdnAbW
// [claude 12-28] weights at .. at + 7 of an alpha / beta matrix: the load (Q8_0: the codes and their scale), then the numbers
__device__ __forceinline__ uint4 ab_raw(const GdnAbW& w, size_t at) {
    if (w.sc == nullptr) return __ldg(reinterpret_cast<const uint4*>(w.w + at));
    const uint2 c = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(w.w) + at));
    return make_uint4(c.x, c.y, w.sc[at >> 5], 0);
}
__device__ __forceinline__ void ab_open(const GdnAbW& w, const uint4 r, float (&v)[8]) {
    if (w.sc == nullptr) {
        const uint32_t x[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[2 * i] = __uint_as_float(x[i] << 16); v[2 * i + 1] = __uint_as_float(x[i] & 0xffff0000u); }
        return;
    }
    const float d = __half2float(__ushort_as_half((unsigned short) r.z));
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = d * (float) (int8_t) ((i < 4 ? r.x : r.y) >> (8 * (i & 3)));
}
#else
#define GDN_AB_W const uint16_t* __restrict__
#endif
template <int MAX_T = kVerifyMaxT, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, GDN_AB_W wa,
                                                          GDN_AB_W wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
#if __has_include("strata/core/geometry_selected.hpp")
    const GdnAbW wr = is_beta ? wb : wa;
#else
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
#endif
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
#if __has_include("strata/core/geometry_selected.hpp")
        float wf[8];
        ab_open(wr, ab_raw(wr, (size_t) r * n + 8 * (size_t) j), wf);
        const float w0 = wf[0], w1 = wf[1], w2 = wf[2], w3 = wf[3], w4f = wf[4], w5 = wf[5], w6 = wf[6], w7 = wf[7];
#else
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#endif
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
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
        if (!EXACT_T && t >= T) break;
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

template <int MAX_T = kVerifyMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, GDN_AB_W wa,
                                                          GDN_AB_W wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
}

// 143-amdk (STRATA_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.
template <int MAX_T, bool EXACT_T>
__global__ void __launch_bounds__(S) gdn_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        GDN_AB_W wa, GDN_AB_W wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T) { STRATA_KACQ();
    const int ab_blocks = (2 * h_v + 1) / 2;   // the a/b blocks first: their dot chain is the longer one, so it starts with the first wave
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
        gdn_ab_body<MAX_T, EXACT_T>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4dec3: gdn_ab_body for one token with the row length a template constant (N = n_embd): every weight and input
// load of the lane is issued before the first fmaf (the runtime-bounded loop waited on each iteration's loads in turn:
// 8 dependent round trips at n 2048).  The same fmaf sequence per accumulator and the same xor tree: bitwise.
template <int N>
__device__ __forceinline__ void gdn_ab_body_split1(const int bx, const float* __restrict__ x, GDN_AB_W wa,
                                                   GDN_AB_W wb, const float* __restrict__ dt,
                                                   const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                   float* __restrict__ beta, int h_v) {
    static_assert(N % 256 == 0, "gdn_ab_body_split1: whole lane rounds");
    constexpr int IT = N / 8 / 32;
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const GdnAbW wr = is_beta ? wb : wa;
    uint4 wv[IT];
    float4 xa[IT], xb[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) wv[i] = ab_raw(wr, (size_t) r * N + 8 * (lane + 32 * i));
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const int j = lane + 32 * i;
        xa[i] = __ldg(reinterpret_cast<const float4*>(x + j * 8));
        xb[i] = __ldg(reinterpret_cast<const float4*>(x + j * 8 + 4));
    }
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        float wf[8];
        ab_open(wr, wv[i], wf);
        const float w0 = wf[0], w1 = wf[1], w2 = wf[2], w3 = wf[3], w4f = wf[4], w5 = wf[5], w6 = wf[6], w7 = wf[7];
        a = fmaf(w0, xa[i].x, a); a = fmaf(w1, xa[i].y, a);
        a = fmaf(w2, xa[i].z, a); a = fmaf(w3, xa[i].w, a);
        a = fmaf(w4f, xb[i].x, a); a = fmaf(w5, xb[i].y, a);
        a = fmaf(w6, xb[i].z, a); a = fmaf(w7, xb[i].w, a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-a));
    } else {
        const float v = a + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[r] = sp * ssm_a[r];
    }
}
// gdn_conv_ab_kernel<1, true> with the split a/b body (n_embd == N)
template <int N>
__global__ void __launch_bounds__(S) q4f_conv_ab1_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                         const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                         float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                         GDN_AB_W wa, GDN_AB_W wb,
                                                         const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                         float* __restrict__ gate, float* __restrict__ beta, int h_v) { STRATA_KACQ();
    const int ab_blocks = (2 * h_v + 1) / 2;
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
        gdn_ab_body_split1<N>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, h_v);
    }
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): gdn_conv_ab_kernel for 2+ tokens with the a/b
// projections spread over the token rows too - the a/b blocks of grid row t compute token t alone (gdn_ab_body for one
// token on row t's input, gate and beta), where the original's blockIdx.y == 0 blocks walked all T tokens one after
// another (a 64-row GEMV whose chain grew with T).  A token's accumulator gets the same fmaf sequence and the same xor
// tree either way, so every gate / beta is bitwise the original's; the conv blocks are unchanged.
template <int SPLIT_N = 0>   // [claude] q4dec3: SPLIT_N = n_embd: gdn_ab_body_split1 (0: gdn_ab_body<1, true>)
__global__ void __launch_bounds__(S) q4f_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        GDN_AB_W wa, GDN_AB_W wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v) { STRATA_KACQ();
    const int ab_blocks = (2 * h_v + 1) / 2;
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (threadIdx.x < 64) {
        const size_t t = blockIdx.y;
        if constexpr (SPLIT_N > 0)
            gdn_ab_body_split1<SPLIT_N>((int) blockIdx.x, x + t * (size_t) SPLIT_N, wa, wb, dt, ssm_a, gate + t * (size_t) h_v,
                                        beta + t * (size_t) h_v, h_v);
        else
            gdn_ab_body<1, true>((int) blockIdx.x, x + t * (size_t) n, wa, wb, dt, ssm_a, gate + t * (size_t) h_v,
                                 beta + t * (size_t) h_v, n, h_v, 1);
    }
}
#endif

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (STRATA_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <bool DBG>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("strata DBG: gdn_step_commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n", n, n_max);
        return;
    }
    gdn_step_commit_body(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_layers_kernel(float* __restrict__ state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = blockIdx.z;
    gdn_step_commit_body(state + z * state_stride, hbuf + z * h_stride, C, gate + z * gb_stride, beta + z * gb_stride, h_k,
                         h_v, n);
}

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void gdn_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float* hist = hist0 + (long long) blockIdx.y * hist_stride;
    const float* qkv = qkv0 + (long long) blockIdx.y * qkv_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = head % h_k;
    const int qk = S * h_k;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

// S26 (STRATA_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#pragma clang fp contract(off)
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

template <bool ALL_OUT, bool Q>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {}) { STRATA_KACQ();
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (Q) xq += (size_t) f * S * h_v / 32;   // [claude 12-18] the group's rows of the window's q8_1 (xq points at row 0)
#endif
    }
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0) {
        if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin)) sq[0][col] = hbuf[qh * S + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template<bool OUT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if (!OUT) continue;
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}


#if __has_include("strata/core/geometry_selected.hpp")
// Lock-free last-block-arrives scratch for 128-block (h_v x 4 column blocks) single-launch GDN recurrence.
// Zero-initialized device BSS (per GPU): each of the 4 column sub-blocks b writes its own dedicated 128B cacheline
// wsum[head][b][t] and its own 128B-aligned 32-column slice of y; the 4th block to finish resets cnt[head] = 0
// and runs the 4-wave RMS norm + SiLU(z) + optional Q8_1 quantization epilogue in place (bit-exact with
// gdn_step_norm_multi_kernel).
constexpr int kGdnSplitMaxHeads = 64;
struct alignas(128) GdnHeadCnt {
    unsigned cnt;
    unsigned pad[31];
};
struct GdnSplitScratch {
    GdnHeadCnt head_cnt[kGdnSplitMaxHeads];
    float wsum[kGdnSplitMaxHeads][4][kVerifyMaxT];
};
static __device__ GdnSplitScratch g_gdn_split_scratch;

template <bool Q>
__device__ __forceinline__ void gdn_split_epilogue(int head, int lc, int rg, const float* __restrict__ z,
                                                   const float* __restrict__ gamma, float eps, float* __restrict__ y,
                                                   int h_v, int T, GdnQ81* __restrict__ xq) {
    __shared__ bool is_last;
    if (rg == 0) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
        __threadfence();
#endif
        if (lc == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
            const unsigned prev = __hip_atomic_fetch_add(&g_gdn_split_scratch.head_cnt[head].cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
            const unsigned prev = atomicAdd(&g_gdn_split_scratch.head_cnt[head].cnt, 1u);
#endif
            const bool last = (prev == 3u);
            is_last = last;
            if (last) {
#if defined(__HIP_DEVICE_COMPILE__)
                __hip_atomic_store(&g_gdn_split_scratch.head_cnt[head].cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
                g_gdn_split_scratch.head_cnt[head].cnt = 0u;
#endif
            }
        }
    }
    __syncthreads();
    if (!is_last) return;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_gl1_inv\n\ts_dcache_inv" ::: "memory");
#else
    __threadfence();
#endif
    const int value_dim = S * h_v;
    const int col_e = rg * GS_COLS + lc;
    const float gam_e = gamma[col_e];
    for (int t = 0; t < T; ++t) {
        const float ss = g_gdn_split_scratch.wsum[head][0][t] +
                         g_gdn_split_scratch.wsum[head][1][t] +
                         g_gdn_split_scratch.wsum[head][2][t] +
                         g_gdn_split_scratch.wsum[head][3][t];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float oc_e = y[(size_t) t * value_dim + head * S + col_e];
        const float zz = z[(size_t) t * value_dim + head * S + col_e];
        const float yv = oc_e * scale * gam_e * (1.0f / (1.0f + __expf(-zz)));
        y[(size_t) t * value_dim + head * S + col_e] = yv;
        if constexpr (Q) gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + col_e, yv);
    }
}

// Single-launch 128-block (h_v x 4) split-column verify recurrence + fused RMS norm + optional Q8_1 store.
// Saturates all 96 CUs on gfx1100 (4x the blocks of gdn_step_norm_multi_kernel) while keeping 1 launch,
// STRATA_KACQ(), and bit-exact arithmetic with gdn_step_norm_multi_kernel<true, Q>.
template <bool Q>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_fused_kernel(const float* __restrict__ state,
                                                                            const float* __restrict__ hbuf, int C,
                                                                            const float* __restrict__ gate,
                                                                            const float* __restrict__ beta,
                                                                            const float* __restrict__ z,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            float* __restrict__ y, int h_k, int h_v,
                                                                            int T, GdnQ81* __restrict__ xq) { STRATA_KACQ();
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][GS_COLS];
    __shared__ float red_o[RG][GS_COLS];
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int lc = threadIdx.x;
    const int col = b * GS_COLS + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    if (T > 0) {
        sk[0][tid] = hbuf[qk + qh * S + tid];
        sq[0][tid] = hbuf[qh * S + tid];
    }
    float s[RPG];
    const float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = __ldg(&base[r * row_stride]);
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (t + 1 < T) {
            const float* ht_next = ht + C;
            sk[nxt][tid] = ht_next[qk + qh * S + tid];
            sq[nxt][tid] = ht_next[qh * S + tid];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][lc] + red_kv[1][lc] + red_kv[2][lc] + red_kv[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][lc] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][lc] + red_o[1][lc] + red_o[2][lc] + red_o[3][lc]) * rsqrtf((float) S);
            sq_part = oc * oc;
            y[(size_t) t * value_dim + head * S + col] = oc;
        }
        // Keep shuffle unconditional across all waves (exact rounding match with gdn_step_norm_multi_kernel)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && lc == 0) g_gdn_split_scratch.wsum[head][b][t] = sq_part;
    }
    gdn_split_epilogue<Q>(head, lc, rg, z, gamma, eps, y, h_v, T, xq);
}

// LDS-only workgroup barrier on gfx1100: orders shared memory without draining VMEM loads (vmcnt(0))
// or invalidating the L0 vector cache (buffer_gl0_inv), so state DRAM loads stay in flight across
// Pass 1 -> Pass 2 barriers and the recurrence loop avoids 8x L0 cache flushes.
__device__ __forceinline__ void gdn_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Single-launch 32-block (h_v x 1, 512 thr = 16 waves) fused conv1d + L2 norm + 1-barrier-per-token recurrence
// + 4x-parallel RMS norm + SiLU(z) + Q8_1 store + hbuf persistence.
// Key properties:
// - Fast L2 conv/gate/beta/gamma loads enter the VMEM FIFO FIRST, followed immediately by all 32 state DRAM loads
//   (optionally NT via __builtin_nontemporal_load so 63 MB/window of read-once state does not thrash the 6 MB L2).
//   Pass 1 + gdn_lds_barrier() + Pass 2 + gdn_lds_barrier() all run 100% overlapped with the 32 state DRAM loads!
// - ZERO global loads, ZERO global stores, ZERO vscnt(0), and ZERO buffer_gl0_inv inside the recurrence loop.
// - Double-buffered red_kv/red_o overlap token t-1 oc reduction with token t red_kv -> ONLY 1 s_barrier per token!
// - z[t] prefetched before the final recurrence barrier; ZERO cross-block sync, ZERO global scratch, ZERO y reread.
template <bool Q, bool NT = true>
__global__ void __launch_bounds__(S * RG) gdn_conv_step_1blk_kernel(const float* __restrict__ state,
                                                                    const float* __restrict__ hist,
                                                                    const float* __restrict__ qkv,
                                                                    const float* __restrict__ conv_w,
                                                                    float ceps, float* __restrict__ hbuf, int C,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    const float* __restrict__ z,
                                                                    const float* __restrict__ gamma, float eps,
                                                                    float* __restrict__ y, int h_k, int h_v,
                                                                    int T, GdnQ81* __restrict__ xq) { STRATA_KACQ();
    __shared__ __align__(16) float hk[8][S];
    __shared__ __align__(16) float hq[8][S];
    __shared__ __align__(16) float hv[8][S];
    __shared__ __align__(16) float oc_lds[8][S];
    __shared__ float red_kv[2][RG][S];
    __shared__ float red_o[2][RG][S];
    __shared__ float cpart[16][S / 32];
    __shared__ float wsum[8][S / 32];
    __shared__ float g_lds[8];
    __shared__ float b_lds[8];

    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int ck = qk + qh * S + col;
    const int cq = qh * S + col;
    const int cv = 2 * qk + head * S + col;

    // 1. Issue ALL fast L2 loads FIRST so they sit at the front of the VMEM FIFO ahead of the 32 state DRAM loads.
    // All address selection is branchless (uniform/select) and conv_w + Pass 1 FMAs are anchored AFTER state[0..31]
    // so ZERO s_waitcnt vmcnt stalls ever occur before all 32 state DRAM loads are issued!
    float g_in = 0.0f, b_in = 0.0f;
    const bool load_gb = (rg == 0 && col < T);
    if (rg == 0) {
        const int tc = col < T ? col : 0;
        g_in = gate[(size_t) tc * h_v + head];
        b_in = beta[(size_t) tc * h_v + head];
    }
    const float gam = gamma[col];
    float k0_0 = 0.0f, k0_1 = 0.0f, k0_2 = 0.0f, k0_3 = 0.0f;
    float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
    float v0_0 = 0.0f, v0_1 = 0.0f, v0_2 = 0.0f, v0_3 = 0.0f;
    float k1_0 = 0.0f, k1_1 = 0.0f, k1_2 = 0.0f, k1_3 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    float v1_0 = 0.0f, v1_1 = 0.0f, v1_2 = 0.0f, v1_3 = 0.0f;
    const bool has0 = (rg < T);
    const bool has1 = (rg + RG < T);
    if (has0) {
        const bool h0 = (rg < 3), h1 = (rg < 2), h2 = (rg < 1);
        const float* const base0 = h0 ? (hist + rg)     : (qkv + (size_t) (h0 ? 0 : rg - 3) * C);
        const float* const base1 = h1 ? (hist + rg + 1) : (qkv + (size_t) (h1 ? 0 : rg - 2) * C);
        const float* const base2 = h2 ? (hist + rg + 2) : (qkv + (size_t) (h2 ? 0 : rg - 1) * C);
        const float* const base3 = qkv + (size_t) rg * C;
        const int st0 = h0 ? 3 : 1;
        const int st1 = h1 ? 3 : 1;
        const int st2 = h2 ? 3 : 1;

        k0_0 = base0[(size_t) ck * st0]; k0_1 = base1[(size_t) ck * st1];
        k0_2 = base2[(size_t) ck * st2]; k0_3 = base3[ck];
        q0_0 = base0[(size_t) cq * st0]; q0_1 = base1[(size_t) cq * st1];
        q0_2 = base2[(size_t) cq * st2]; q0_3 = base3[cq];
        v0_0 = base0[(size_t) cv * st0]; v0_1 = base1[(size_t) cv * st1];
        v0_2 = base2[(size_t) cv * st2]; v0_3 = base3[cv];
    }
    if (has1) {
        const int j1 = rg + RG;   // >= 4: always reads qkv[j1 - 3 .. j1], never hist
        const float* const b0 = qkv + (size_t) (j1 - 3) * C;
        const float* const b1 = qkv + (size_t) (j1 - 2) * C;
        const float* const b2 = qkv + (size_t) (j1 - 1) * C;
        const float* const b3 = qkv + (size_t) j1 * C;
        k1_0 = b0[ck]; k1_1 = b1[ck]; k1_2 = b2[ck]; k1_3 = b3[ck];
        q1_0 = b0[cq]; q1_1 = b1[cq]; q1_2 = b2[cq]; q1_3 = b3[cq];
        v1_0 = b0[cv]; v1_1 = b1[cv]; v1_2 = b2[cv]; v1_3 = b3[cv];
    }
    // Load conv_w (3x global_load_b128) right ahead of state[0..31] and outside if(has0) so LLVM cannot fold
    // has0 FMAs above state[0..31].
    float wk0 = conv_w[ck * 4], wk1 = conv_w[ck * 4 + 1], wk2 = conv_w[ck * 4 + 2], wk3 = conv_w[ck * 4 + 3];
    float wq0 = conv_w[cq * 4], wq1 = conv_w[cq * 4 + 1], wq2 = conv_w[cq * 4 + 2], wq3 = conv_w[cq * 4 + 3];
    float wv0 = conv_w[cv * 4], wv1 = conv_w[cv * 4 + 1], wv2 = conv_w[cv * 4 + 2], wv3 = conv_w[cv * 4 + 3];

    // 2. Issue all 32 state DRAM loads AFTER fast L2 loads so s[0..31] stream in parallel with Pass 1 + Pass 2!
    float s[RPG];
    const float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        if constexpr (NT) s[r] = __builtin_nontemporal_load(&base[r * row_stride]);
        else s[r] = __ldg(&base[r * row_stride]);
#else
        s[r] = __ldg(&base[r * row_stride]);
#endif
    }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // Anchor Pass 1 arithmetic AFTER all 32 state DRAM loads are issued (0 hardware instructions emitted).
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("" : "+v"(wk0), "+v"(wk1), "+v"(wk2), "+v"(wk3),
                      "+v"(wq0), "+v"(wq1), "+v"(wq2), "+v"(wq3),
                      "+v"(wv0), "+v"(wv1), "+v"(wv2), "+v"(wv3),
                      "+v"(g_in), "+v"(b_in));
#endif

    // 3. Pass 1 compute (overlaps 100% with the 32 state DRAM loads behind it in the VMEM FIFO!).
    if (load_gb) {
        g_lds[col] = __expf(g_in);
        b_lds[col] = b_in;
    }
    if (has0) {
        const float sumk = k0_0 * wk0 + k0_1 * wk1 + k0_2 * wk2 + k0_3 * wk3;
        const float yk = sumk / (1.0f + __expf(-sumk));
        float sqk = yk * yk;
        for (int o = 16; o > 0; o >>= 1) sqk += __shfl_xor_sync(0xffffffffu, sqk, o);
        if ((col & 31) == 0) cpart[2 * rg][col >> 5] = sqk;
        hk[rg][col] = yk;

        const float sumq = q0_0 * wq0 + q0_1 * wq1 + q0_2 * wq2 + q0_3 * wq3;
        const float yq = sumq / (1.0f + __expf(-sumq));
        float sqq = yq * yq;
        for (int o = 16; o > 0; o >>= 1) sqq += __shfl_xor_sync(0xffffffffu, sqq, o);
        if ((col & 31) == 0) cpart[2 * rg + 1][col >> 5] = sqq;
        hq[rg][col] = yq;

        const float sumv = v0_0 * wv0 + v0_1 * wv1 + v0_2 * wv2 + v0_3 * wv3;
        hv[rg][col] = sumv / (1.0f + __expf(-sumv));
    }
    if (has1) {
        const int j1 = rg + RG;
        const float sumk = k1_0 * wk0 + k1_1 * wk1 + k1_2 * wk2 + k1_3 * wk3;
        const float yk = sumk / (1.0f + __expf(-sumk));
        float sqk = yk * yk;
        for (int o = 16; o > 0; o >>= 1) sqk += __shfl_xor_sync(0xffffffffu, sqk, o);
        if ((col & 31) == 0) cpart[2 * j1][col >> 5] = sqk;
        hk[j1][col] = yk;

        const float sumq = q1_0 * wq0 + q1_1 * wq1 + q1_2 * wq2 + q1_3 * wq3;
        const float yq = sumq / (1.0f + __expf(-sumq));
        float sqq = yq * yq;
        for (int o = 16; o > 0; o >>= 1) sqq += __shfl_xor_sync(0xffffffffu, sqq, o);
        if ((col & 31) == 0) cpart[2 * j1 + 1][col >> 5] = sqq;
        hq[j1][col] = yq;

        const float sumv = v1_0 * wv0 + v1_1 * wv1 + v1_2 * wv2 + v1_3 * wv3;
        hv[j1][col] = sumv / (1.0f + __expf(-sumv));
    }
    gdn_lds_barrier();

    // 4. Pass 2: finish q/k L2 norm in LDS (still overlapped with state DRAM loads; zero vmcnt wait!).
    if (has0) {
        const float* const a = cpart[2 * rg];
        const float* const bp = cpart[2 * rg + 1];
        const float sa = a[0] + a[1] + a[2] + a[3];
        const float sb = bp[0] + bp[1] + bp[2] + bp[3];
        hk[rg][col] *= rsqrtf(sa + ceps);
        hq[rg][col] *= rsqrtf(sb + ceps);
    }
    if (has1) {
        const int j1 = rg + RG;
        const float* const a = cpart[2 * j1];
        const float* const bp = cpart[2 * j1 + 1];
        const float sa = a[0] + a[1] + a[2] + a[3];
        const float sb = bp[0] + bp[1] + bp[2] + bp[3];
        hk[j1][col] *= rsqrtf(sa + ceps);
        hq[j1][col] *= rsqrtf(sb + ceps);
    }
    gdn_lds_barrier();

    // 5. Recurrence: ONLY 1 LDS-only s_barrier per token, ZERO global loads/stores, ZERO buffer_gl0_inv!
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], hk[t][rg * RPG + r], kv);
        red_kv[cur][rg][col] = kv;
        gdn_lds_barrier();
        if (t > 0 && rg == 0) {
            const int prev = cur ^ 1;
            oc_lds[t - 1][col] = (red_o[prev][0][col] + red_o[prev][1][col] + red_o[prev][2][col] + red_o[prev][3][col]) * rsqrtf((float) S);
        }
        const float g = g_lds[t];
        const float kv_col = red_kv[cur][0][col] + red_kv[cur][1][col] + red_kv[cur][2][col] + red_kv[cur][3][col];
        const float delta = (hv[t][col] - g * kv_col) * b_lds[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], hk[t][rg * RPG + r] * delta);
            o = fmaf(s[r], hq[t][rg * RPG + r], o);
        }
        red_o[cur][rg][col] = o;
    }
    // Prefetch z[t] branchlessly BEFORE final recurrence barrier so L2 latency overlaps BOTH barriers + oc/sq_part reductions!
    // Row 0 of z is always in-bounds (T >= 1), so both loads issue back-to-back with ZERO vmcnt(0) stalls before barriers.
    const float zz0 = z[(size_t) (has0 ? rg : 0) * value_dim + head * S + col];
    const float zz1 = z[(size_t) (has1 ? (rg + RG) : 0) * value_dim + head * S + col];
    gdn_lds_barrier();

    // 6. 4x-parallel epilogue: all 4 row groups process t = rg, rg + 4 simultaneously; 1 LDS barrier for all wsum!
    float oc0 = 0.0f, oc1 = 0.0f;
    {
        float sq_part = 0.0f;
        if (has0) {
            if (rg < T - 1) oc0 = oc_lds[rg][col];
            else {
                const int last = (T - 1) & 1;
                oc0 = (red_o[last][0][col] + red_o[last][1][col] + red_o[last][2][col] + red_o[last][3][col]) * rsqrtf((float) S);
            }
            sq_part = oc0 * oc0;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (has0 && (col & 31) == 0) wsum[rg][col >> 5] = sq_part;
    }
    {
        const int t1 = rg + RG;
        float sq_part = 0.0f;
        if (has1) {
            if (t1 < T - 1) oc1 = oc_lds[t1][col];
            else {
                const int last = (T - 1) & 1;
                oc1 = (red_o[last][0][col] + red_o[last][1][col] + red_o[last][2][col] + red_o[last][3][col]) * rsqrtf((float) S);
            }
            sq_part = oc1 * oc1;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (has1 && (col & 31) == 0) wsum[t1][col >> 5] = sq_part;
    }
    gdn_lds_barrier();

    if (has0) {
        const float ss = wsum[rg][0] + wsum[rg][1] + wsum[rg][2] + wsum[rg][3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float yv = oc0 * scale * gam * (1.0f / (1.0f + __expf(-zz0)));
        y[(size_t) rg * value_dim + head * S + col] = yv;
        if constexpr (Q) gdn_q8_1_store(xq, (size_t) rg * value_dim + head * S + col, yv);
    }
    if (has1) {
        const int t1 = rg + RG;
        const float ss = wsum[t1][0] + wsum[t1][1] + wsum[t1][2] + wsum[t1][3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float yv = oc1 * scale * gam * (1.0f / (1.0f + __expf(-zz1)));
        y[(size_t) t1 * value_dim + head * S + col] = yv;
        if constexpr (Q) gdn_q8_1_store(xq, (size_t) t1 * value_dim + head * S + col, yv);
    }
    // Persist hbuf at the very end (zero duplicate stores, zero post-store barrier!).
    if (has0) {
        hbuf[(size_t) rg * C + cv] = hv[rg][col];
        if (head < h_k) {
            hbuf[(size_t) rg * C + ck] = hk[rg][col];
            hbuf[(size_t) rg * C + cq] = hq[rg][col];
        }
    }
    if (has1) {
        const int t1 = rg + RG;
        hbuf[(size_t) t1 * C + cv] = hv[t1][col];
        if (head < h_k) {
            hbuf[(size_t) t1 * C + ck] = hk[t1][col];
            hbuf[(size_t) t1 * C + cq] = hq[t1][col];
        }
    }
}

// Single-launch 64-block (h_v x 2, 256 thr = 8 waves, 1 block/CU on 64 of 96 CUs -> zero 2-block CU tail!)
// fused conv1d + L2 norm + 1-barrier-per-token recurrence + 1-shot post-loop 2-block RMS norm + Q8_1 + hbuf.
constexpr int GS2_COLS = 64;
template <bool Q>
__global__ void __launch_bounds__(GS2_COLS * RG) gdn_conv_step_2blk_kernel(const float* __restrict__ state,
                                                                           const float* __restrict__ hist,
                                                                           const float* __restrict__ qkv,
                                                                           const float* __restrict__ conv_w,
                                                                           float ceps, float* __restrict__ hbuf, int C,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           const float* __restrict__ z,
                                                                           const float* __restrict__ gamma, float eps,
                                                                           float* __restrict__ y, int h_k, int h_v,
                                                                           int T, GdnQ81* __restrict__ xq) { STRATA_KACQ();
    __shared__ __align__(16) float hk[8][S];
    __shared__ __align__(16) float hq[8][S];
    __shared__ __align__(16) float hv[8][GS2_COLS];
    __shared__ __align__(16) float oc_lds[8][GS2_COLS];
    __shared__ float red_kv[2][RG][GS2_COLS];
    __shared__ float red_o[2][RG][GS2_COLS];
    __shared__ float cpart[16][S / 32];
    __shared__ float g_lds[8];
    __shared__ float b_lds[8];
    __shared__ bool is_last;

    const int head = blockIdx.x;
    const int b = blockIdx.y;            // 0 or 1
    const int lc = threadIdx.x;          // 0..63
    const int col = b * GS2_COLS + lc;   // 0..127
    const int rg = threadIdx.y;          // 0..3
    const int tid = rg * GS2_COLS + lc;  // 0..255
    const int g2 = tid >> 7;             // 0 or 1 (2 groups of 128 threads)
    const int c128 = tid & 127;          // 0..127
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int ck = qk + qh * S + c128;
    const int cq = qh * S + c128;
    const int cv = 2 * qk + head * S + col;

    // Issue all 32 state loads FIRST so DRAM latency overlaps Pass 1 conv + SiLU.
    float s[RPG];
    const float* const base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = __ldg(&base[r * row_stride]);

    if (tid < T) {
        g_lds[tid] = __expf(gate[(size_t) tid * h_v + head]);
        b_lds[tid] = beta[(size_t) tid * h_v + head];
    }

    // Pass 1a: k and q conv (2 tokens in parallel across g2 = 0, 1; uniform per warp).
    if (g2 < T) {
        const float wk0 = conv_w[ck * 4], wk1 = conv_w[ck * 4 + 1], wk2 = conv_w[ck * 4 + 2], wk3 = conv_w[ck * 4 + 3];
        const float wq0 = conv_w[cq * 4], wq1 = conv_w[cq * 4 + 1], wq2 = conv_w[cq * 4 + 2], wq3 = conv_w[cq * 4 + 3];
#pragma unroll
        for (int j0 = 0; j0 < 4; ++j0) {
            const int j = j0 * 2 + g2;
            if (j >= T) break;
            float v0, v1, v2, xv, sum;
            v0 = j < 3 ? hist[ck * 3 + j] : qkv[(size_t) (j - 3) * C + ck];
            v1 = j + 1 < 3 ? hist[ck * 3 + j + 1] : qkv[(size_t) (j - 2) * C + ck];
            v2 = j + 2 < 3 ? hist[ck * 3 + j + 2] : qkv[(size_t) (j - 1) * C + ck];
            xv = qkv[(size_t) j * C + ck];
            sum = v0 * wk0 + v1 * wk1 + v2 * wk2 + xv * wk3;
            const float yk = sum / (1.0f + __expf(-sum));
            float sqk = yk * yk;
            for (int o = 16; o > 0; o >>= 1) sqk += __shfl_xor_sync(0xffffffffu, sqk, o);
            if ((c128 & 31) == 0) cpart[2 * j][c128 >> 5] = sqk;
            hk[j][c128] = yk;

            v0 = j < 3 ? hist[cq * 3 + j] : qkv[(size_t) (j - 3) * C + cq];
            v1 = j + 1 < 3 ? hist[cq * 3 + j + 1] : qkv[(size_t) (j - 2) * C + cq];
            v2 = j + 2 < 3 ? hist[cq * 3 + j + 2] : qkv[(size_t) (j - 1) * C + cq];
            xv = qkv[(size_t) j * C + cq];
            sum = v0 * wq0 + v1 * wq1 + v2 * wq2 + xv * wq3;
            const float yq = sum / (1.0f + __expf(-sum));
            float sqq = yq * yq;
            for (int o = 16; o > 0; o >>= 1) sqq += __shfl_xor_sync(0xffffffffu, sqq, o);
            if ((c128 & 31) == 0) cpart[2 * j + 1][c128 >> 5] = sqq;
            hq[j][c128] = yq;
        }
    }
    // Pass 1b: v conv (4 tokens in parallel across rg = 0..3).
    if (rg < T) {
        const float wv0 = conv_w[cv * 4], wv1 = conv_w[cv * 4 + 1], wv2 = conv_w[cv * 4 + 2], wv3 = conv_w[cv * 4 + 3];
#pragma unroll
        for (int j0 = 0; j0 < 2; ++j0) {
            const int j = j0 * RG + rg;
            if (j >= T) break;
            const float v0 = j < 3 ? hist[cv * 3 + j] : qkv[(size_t) (j - 3) * C + cv];
            const float v1 = j + 1 < 3 ? hist[cv * 3 + j + 1] : qkv[(size_t) (j - 2) * C + cv];
            const float v2 = j + 2 < 3 ? hist[cv * 3 + j + 2] : qkv[(size_t) (j - 1) * C + cv];
            const float xv = qkv[(size_t) j * C + cv];
            const float sum = v0 * wv0 + v1 * wv1 + v2 * wv2 + xv * wv3;
            hv[j][lc] = sum / (1.0f + __expf(-sum));
        }
    }
    __syncthreads();

    // Pass 2: finish q/k L2 norm in LDS (zero global stores yet).
#pragma unroll
    for (int j0 = 0; j0 < 4; ++j0) {
        const int j = j0 * 2 + g2;
        if (j >= T) break;
        const float* const a = cpart[2 * j];
        const float* const bp = cpart[2 * j + 1];
        const float sa = a[0] + a[1] + a[2] + a[3];
        const float sb = bp[0] + bp[1] + bp[2] + bp[3];
        hk[j][c128] *= rsqrtf(sa + ceps);
        hq[j][c128] *= rsqrtf(sb + ceps);
    }
    __syncthreads();

    // Recurrence: ONLY 1 __syncthreads() per token, ZERO global loads, ZERO global stores!
    for (int t = 0; t < T; ++t) {
        const int cur = t & 1;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], hk[t][rg * RPG + r], kv);
        red_kv[cur][rg][lc] = kv;
        __syncthreads();
        if (t > 0 && rg == 0) {
            const int prev = cur ^ 1;
            oc_lds[t - 1][lc] = (red_o[prev][0][lc] + red_o[prev][1][lc] + red_o[prev][2][lc] + red_o[prev][3][lc]) * rsqrtf((float) S);
        }
        const float g = g_lds[t];
        const float kv_col = red_kv[cur][0][lc] + red_kv[cur][1][lc] + red_kv[cur][2][lc] + red_kv[cur][3][lc];
        const float delta = (hv[t][lc] - g * kv_col) * b_lds[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], hk[t][rg * RPG + r] * delta);
            o = fmaf(s[r], hq[t][rg * RPG + r], o);
        }
        red_o[cur][rg][lc] = o;
    }
    __syncthreads();

    // 1-shot post-loop publish: all 4 RGs write this block's 64 cols of y and 2 warp sums per token in one burst.
#pragma unroll
    for (int j0 = 0; j0 < 2; ++j0) {
        const int t = j0 * RG + rg;
        float oc = 0.0f, sq_part = 0.0f;
        if (t < T) {
            if (t < T - 1) oc = oc_lds[t][lc];
            else {
                const int last = (T - 1) & 1;
                oc = (red_o[last][0][lc] + red_o[last][1][lc] + red_o[last][2][lc] + red_o[last][3][lc]) * rsqrtf((float) S);
                oc_lds[t][lc] = oc;
            }
            sq_part = oc * oc;
            y[(size_t) t * value_dim + head * S + col] = oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (t < T && (lc & 31) == 0) g_gdn_split_scratch.wsum[head][b * 2 + (lc >> 5)][t] = sq_part;
    }
    // Drain all 8 waves' stores to L2 (agent scope) before block arrival atomic.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
    __threadfence();
#endif
    __syncthreads();
    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        const unsigned prev = __hip_atomic_fetch_add(&g_gdn_split_scratch.head_cnt[head].cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (prev == 1u);
        is_last = last;
        if (last) __hip_atomic_store(&g_gdn_split_scratch.head_cnt[head].cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
        const unsigned prev = atomicAdd(&g_gdn_split_scratch.head_cnt[head].cnt, 1u);
        const bool last = (prev == 1u);
        is_last = last;
        if (last) g_gdn_split_scratch.head_cnt[head].cnt = 0u;
#endif
    }
    __syncthreads();
    if (!is_last) {
        // Persist hbuf off the critical path of the atomic fence and exit!
#pragma unroll
        for (int j0 = 0; j0 < 2; ++j0) {
            const int t = j0 * RG + rg;
            if (t < T) hbuf[(size_t) t * C + cv] = hv[t][lc];
        }
        if (b == 0 && head < h_k) {
#pragma unroll
            for (int j0 = 0; j0 < 4; ++j0) {
                const int t = j0 * 2 + g2;
                if (t < T) {
                    hbuf[(size_t) t * C + ck] = hk[t][c128];
                    hbuf[(size_t) t * C + cq] = hq[t][c128];
                }
            }
        }
        return;
    }

    // Last (2nd) block: acquire other block's y + wsum from L2, reuse own 64 cols straight from LDS!
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_gl1_inv\n\ts_dcache_inv" ::: "memory");
#else
    __threadfence();
#endif
    const float gam = gamma[c128];
    const bool mine = ((c128 >> 6) == b);
    float oc_e[4], zz_e[4], ss_e[4];
#pragma unroll
    for (int j0 = 0; j0 < 4; ++j0) {
        const int t = j0 * 2 + g2;
        if (t >= T) break;
        if (mine) oc_e[j0] = oc_lds[t][c128 & 63];
        else oc_e[j0] = y[(size_t) t * value_dim + head * S + c128];
        zz_e[j0] = z[(size_t) t * value_dim + head * S + c128];
        ss_e[j0] = g_gdn_split_scratch.wsum[head][0][t] +
                   g_gdn_split_scratch.wsum[head][1][t] +
                   g_gdn_split_scratch.wsum[head][2][t] +
                   g_gdn_split_scratch.wsum[head][3][t];
    }
#pragma unroll
    for (int j0 = 0; j0 < 4; ++j0) {
        const int t = j0 * 2 + g2;
        if (t >= T) break;
        const float scale = rsqrtf(ss_e[j0] / (float) S + eps);
        const float yv = oc_e[j0] * scale * gam * (1.0f / (1.0f + __expf(-zz_e[j0])));
        y[(size_t) t * value_dim + head * S + c128] = yv;
        if constexpr (Q) gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + c128, yv);
    }
#pragma unroll
    for (int j0 = 0; j0 < 2; ++j0) {
        const int t = j0 * RG + rg;
        if (t < T) hbuf[(size_t) t * C + cv] = hv[t][lc];
    }
    if (b == 0 && head < h_k) {
#pragma unroll
        for (int j0 = 0; j0 < 4; ++j0) {
            const int t = j0 * 2 + g2;
            if (t < T) {
                hbuf[(size_t) t * C + ck] = hk[t][c128];
                hbuf[(size_t) t * C + cq] = hq[t][c128];
            }
        }
    }
}
#endif

// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<int MAXT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_state_replay_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int n = n_keep ? *n_keep : T;
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f, qn = 0.0f;
    if (n > 0) { kn = hbuf[qk + qh * S + tid]; qn = hbuf[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        __syncthreads();
        sk[tid] = kn; sq[tid] = qn;
        __syncthreads();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid]; qn = hn[qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
        float o = 0.0f;   // unused: kept because the measured code had it (without it: 51 us instead of 39 at 1 row)
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        (void) o;
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                             float eps, float* __restrict__ y, int h_v, int T,
                                                             const int32_t* __restrict__ n_keep, int t_out_begin,
                                                             GdnQ81* __restrict__ xq) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) { STRATA_KACQ();
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-27] STRATA_ROUTE_LOG: the set of experts a layer's window routed to, 256 bits, into window `*count` of a host log
__global__ void route_log_kernel(const int32_t* __restrict__ ids, int n, uint32_t* log, int* count, int cap) {
    const int w = *(volatile int*) count, t = threadIdx.x;
    uint32_t bits = 0;
    if (t < 8) for (int i = 0; i < n; ++i) if ((ids[i] >> 5) == t) bits |= 1u << (ids[i] & 31);
    if (t < 8 && w < cap) log[(size_t) w * 8 + t] = bits;
    __syncthreads();
    if (t == 0) *(volatile int*) count = w + 1;
}
#endif

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) { STRATA_KACQ();
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[pairs[2 * k]] = pairs[2 * k + 1];
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) { STRATA_KACQ();
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4ctx-20261208: a PCIe share past the staging slots (pcie_frac 1: never the CPU's rows) - the first `cap` groups are
// staged, the rest keep their mapped host pointers and the expert kernel reads them over PCIe in place
__global__ void fetch_blobs_cap_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                       uint4* __restrict__ dst, long long per, int cap) { STRATA_KACQ();
    const long long total = (long long) (*n < cap ? *n : cap) * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}
__global__ void rebase_ptrs_cap_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes, int cap) { STRATA_KACQ();
    const int k = threadIdx.x;
    if (k < *n && k < cap) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}
#endif

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { strata::kernels::launch_failed("fetch_blobs: blob size must be a multiple of 16\n"); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}
#if __has_include("strata/core/geometry_selected.hpp")
void fetch_blobs_cap(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { strata::kernels::launch_failed("fetch_blobs: blob size must be a multiple of 16\n"); }
    fetch_blobs_cap_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16), cap);
    check("fetch_blobs_cap");
}
void rebase_ptrs_cap(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, int cap, void* stream) {
    rebase_ptrs_cap_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes, cap);
    check("rebase_ptrs_cap");
}
#endif

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { strata::kernels::launch_failed("ident_hits: n out of range\n"); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

// [claude] STRATA_MTP_TOP2 (diagnostic): the selected row's runner-up (the best token after the argmax, the argmax's tie
// rule: larger value, then smaller index), mapped through the draft vocabulary, to out[j] (host-mapped)
__global__ void __launch_bounds__(1024) mtp_top2_kernel(const float* __restrict__ logits, int64_t nv,
                                                        const int32_t* __restrict__ row_dev,
                                                        const int32_t* __restrict__ dvocab, int32_t* out, int j) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    const float* lg = logits + (size_t) (*row_dev) * nv;
    auto better = [](float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); };
    int b1 = -1;
    for (int pass = 0; pass < 2; ++pass) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int64_t i = threadIdx.x; i < nv; i += blockDim.x) {
            if ((int) i == b1) continue;
            const float v = lg[i];
            if (better(v, (int) i, bv, bi)) { bv = v; bi = (int) i; }
        }
        sv[threadIdx.x] = bv; si[threadIdx.x] = bi;
        __syncthreads();
        for (int o = blockDim.x / 2; o > 0; o >>= 1) {
            if ((int) threadIdx.x < o && better(sv[threadIdx.x + o], si[threadIdx.x + o], sv[threadIdx.x], si[threadIdx.x])) {
                sv[threadIdx.x] = sv[threadIdx.x + o]; si[threadIdx.x] = si[threadIdx.x + o];
            }
            __syncthreads();
        }
        b1 = si[0];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int id = b1 < 0 || b1 >= nv ? -1 : dvocab ? dvocab[b1] : b1;
        __threadfence_system();
        ((volatile int32_t*) out)[j] = id;
    }
}
void mtp_top2(const float* logits, int64_t nv, const int32_t* row_dev, const int32_t* dvocab, int32_t* out, int j,
              void* stream) {
    mtp_top2_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, nv, row_dev, dvocab, out, j);
    check("mtp_top2");
}
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-20] mtpport: the row copy (HC x n_embd floats) over up to 16 blocks instead of one (9 -> ~2 us a step); R_dst
    // is read only by later kernels on this stream, the host only the token block 0 writes after its own part - the same bytes
    const int nb = (int) std::min<int64_t>(16, std::max<int64_t>(1, R_stride / 1024));
#else
    const int nb = 1;
#endif
    mtp_select_kernel<<<nb, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                             probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    if (n > 64) strata::kernels::launch_failed("map_ids: %d rows, at most 64\n", n);   // (one block of 64 threads, a row each)
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {
#if __has_include("strata/core/geometry_selected.hpp") && defined(__HIPCC__)
// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): the 1-GPU window's greedy pick and its #879 finite flags
// in ONE launch over many blocks a row.  sampler_greedy_kernel (one 1024-thread block a row, ~59 us at T1 for 248,320 logits)
// answers the LOWEST index of the largest non-NaN value above -inf, else 0 - an order-free rule, so any partition picks
// the same token (argmax_rows' CUDA kernel rests on the same fact).  The flags: logits_nonfinite_kernel's chunks
// [b * per, +per) with per = ceil(n / kNonfiniteBlocks), each now scanned by kQ4Sub blocks whose OR the row's last block
// writes - the same word per chunk.  The last block (atomic counter, the scratch's, re-zeroed by it) merges the picks.
__device__ __forceinline__ void q4_arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
// argmax_rows' arg_block (the CUDA-only section above's), for this HIP kernel
__device__ __forceinline__ void q4_arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off, 32);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off, 32);
        q4_arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off, 32);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off, 32);
            q4_arg_take(ov, oi, bv, bi);
        }
    }
}
constexpr int kQ4Sub = 4, kQ4ArgBlocks = kNonfiniteBlocks * kQ4Sub, kQ4ArgThreads = 256;
struct Q4ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kQ4ArgBlocks];
    int i[kQ4ArgBlocks];
    int bad[kQ4ArgBlocks];
};
__global__ void __launch_bounds__(kQ4ArgThreads) q4f_argmax_nf_kernel(const float* __restrict__ logits, int n, Q4ArgRow* __restrict__ rows,
                                                                    int32_t* __restrict__ out, uint32_t* __restrict__ flags,
                                                                    float* __restrict__ vi, int base, int sentinel) { STRATA_KACQ();
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    Q4ArgRow* r = rows + row;
    const float* l = logits + (size_t) row * n;
    const int per = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks, sub = (per + kQ4Sub - 1) / kQ4Sub;
    const int c0 = (b / kQ4Sub) * per, cend = min(n, c0 + per);
    const int lo = min(cend, c0 + (b % kQ4Sub) * sub), hi = min(cend, lo + sub);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n, bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += kQ4ArgThreads) {
        const float s = l[v];
        bad |= (__float_as_uint(s) & 0x7f800000u) == 0x7f800000u;
        if (s > bv) { bv = s; bi = v; }
    }
    bad = __syncthreads_or(bad);
    q4_arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        r->v[b] = bv;
        r->i[b] = bi;
        r->bad[b] = bad;
        __threadfence();
        last = atomicAdd(&r->counter, 1u) == (unsigned) (kQ4ArgBlocks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < kQ4ArgBlocks) {
        bv = ((volatile const float*) r->v)[threadIdx.x];
        bi = ((volatile const int*) r->i)[threadIdx.x];
    }
    if (flags != nullptr && (int) threadIdx.x < kNonfiniteBlocks) {
        int any = 0;
        for (int k = 0; k < kQ4Sub; ++k) any |= ((volatile const int*) r->bad)[threadIdx.x * kQ4Sub + k];
        flags[row * kNonfiniteBlocks + threadIdx.x] = any ? 1u : 0u;
    }
    int anybad = 0;
    if (vi != nullptr && (int) threadIdx.x < kQ4ArgBlocks) anybad = ((volatile const int*) r->bad)[threadIdx.x];
    anybad = __syncthreads_or(anybad);
    q4_arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        if (vi != nullptr) {   // head_argmax_part_kernel's record: value, global id or the sentinel, any non-finite, 0
            vi[row * 4 + 0] = bv;
            vi[row * 4 + 1] = __int_as_float(bi < n ? bi + base : sentinel);
            vi[row * 4 + 2] = anybad ? 1.0f : 0.0f;
            vi[row * 4 + 3] = 0.0f;
        } else {
            out[row] = bi < n ? bi : 0;
        }
        r->counter = 0;
    }
}
}  // namespace

bool q4_argmax_nf(const float* logits, int n_rows, int n, void* scratch, int32_t* out, uint32_t* flags, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_ARGMAX"); return v == nullptr || v[0] != '0'; }();
    if (!on || n_rows <= 0 || n < kQ4ArgBlocks || !logits || !scratch || !out || !stream) return false;
    q4f_argmax_nf_kernel<<<dim3((unsigned) kQ4ArgBlocks, (unsigned) n_rows), kQ4ArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, (Q4ArgRow*) scratch, out, flags, nullptr, 0, 0);
    check("q4_argmax_nf");
    return true;
}
bool q4_head_argmax_part_nf(const float* logits, int n_rows, int n, int base, int sentinel, float* vi, uint32_t* flags,
                            void* scratch, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_ARGMAX"); return v == nullptr || v[0] != '0'; }();
    if (!on || n_rows <= 0 || n < kQ4ArgBlocks || !logits || !scratch || !vi || !stream) return false;
    q4f_argmax_nf_kernel<<<dim3((unsigned) kQ4ArgBlocks, (unsigned) n_rows), kQ4ArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, (Q4ArgRow*) scratch, nullptr, flags, vi, base, sentinel);
    check("q4_head_argmax_part_nf");
    return true;
}
// [claude 12-20] mtpport: q4f_argmax_nf's pick (bitwise: the same blocks, slices and merge) and row_top_prob's 1 / sum exp(l - max)
// in the same launch: each block also sums exp(l - its max) over its slice (still in cache) and leaves it in Q4ArgRow::bad;
// the last block merges sum_b s_b * exp(m_b - m).  Another summation order than the one-block row_top_prob (the drafter's
// min-p cut may round differently: exact, deterministic).
__device__ __forceinline__ float q4_block_sum0(float s) {   // the block's sum in thread 0
    __shared__ float ps[32];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) ps[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.0f;
    if (threadIdx.x == 0) for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += ps[w];
    return t;
}
__global__ void __launch_bounds__(kQ4ArgThreads) q4f_argmax_prob_kernel(const float* __restrict__ logits, int n, Q4ArgRow* __restrict__ rows,
                                                                      int32_t* __restrict__ out, float* __restrict__ probs) { STRATA_KACQ();
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    Q4ArgRow* r = rows + row;
    const float* l = logits + (size_t) row * n;
    const int per = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks, sub = (per + kQ4Sub - 1) / kQ4Sub;
    const int c0 = (b / kQ4Sub) * per, cend = min(n, c0 + per);
    const int lo = min(cend, c0 + (b % kQ4Sub) * sub), hi = min(cend, lo + sub);
    float bv = __int_as_float(0xff800000);
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += kQ4ArgThreads) {
        const float x = l[v];
        if (x > bv) { bv = x; bi = v; }
    }
    q4_arg_block(bv, bi, n);
    __shared__ float bm;
    if (threadIdx.x == 0) bm = bv;
    __syncthreads();
    const float m = bm;
    float se = 0.0f;
    if (m > __int_as_float(0xff800000))
        for (int v = lo + (int) threadIdx.x; v < hi; v += kQ4ArgThreads) se += __expf(l[v] - m);
    se = q4_block_sum0(se);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        r->v[b] = bv;
        r->i[b] = bi;
        r->bad[b] = __float_as_int(se);
        __threadfence();
        last = atomicAdd(&r->counter, 1u) == (unsigned) (kQ4ArgBlocks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    float vb = __int_as_float(0xff800000), sb = 0.0f;
    if ((int) threadIdx.x < kQ4ArgBlocks) {
        vb = bv = ((volatile const float*) r->v)[threadIdx.x];
        bi = ((volatile const int*) r->i)[threadIdx.x];
        sb = __int_as_float(((volatile const int*) r->bad)[threadIdx.x]);
    }
    q4_arg_block(bv, bi, n);
    __shared__ float gm;
    if (threadIdx.x == 0) gm = bv;
    __syncthreads();
    const float tot = q4_block_sum0(vb > __int_as_float(0xff800000) ? sb * __expf(vb - gm) : 0.0f);
    if (threadIdx.x == 0) {
        out[row] = bi < n ? bi : 0;
        probs[row] = 1.0f / tot;
        r->counter = 0;
    }
}
bool q4_argmax_prob_nf(const float* logits, int n_rows, int n, void* scratch, int32_t* out, float* probs, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_ARGPROB"); return v == nullptr || v[0] != '0'; }();
    if (!on || n_rows <= 0 || n < kQ4ArgBlocks || !logits || !scratch || !out || !probs || !stream) return false;
    q4f_argmax_prob_kernel<<<dim3((unsigned) kQ4ArgBlocks, (unsigned) n_rows), kQ4ArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, (Q4ArgRow*) scratch, out, probs);
    check("q4_argmax_prob_nf");
    return true;
}
namespace {
#endif
}  // namespace
#if !defined(__HIPCC__)   // warp-32 kernels: an AMD card keeps the one-block row_top_prob and sampler_greedy_kernel
namespace {

constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, ArgRow* __restrict__ rows,
                                   int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        out[row] = bi < n ? bi : 0;   // no value above -inf: 0, as the one-block kernel
        *counter = 0;
    }
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    __syncthreads();
    __shared__ bool last;
    if (threadIdx.x == 0) last = atomicAdd(&rows[row].counter, 1u) == (unsigned) (gridDim.x - 1);
    __syncthreads();
    if (!last || threadIdx.x != 0) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, (ArgRow*) scratch, out);
    check("argmax_rows");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
    check("row_top_prob_split");
}
#else
#if __has_include("strata/core/geometry_selected.hpp")
uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(Q4ArgRow); }   // [claude] q4fuse: q4_argmax_nf's
#else
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
#endif
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    strata::kernels::launch_failed("argmax_rows: not built for this backend\n");
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
#endif

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

namespace {
__global__ void __launch_bounds__(256) head_argmax_part_kernel(const float* __restrict__ logits, int n, int base, int sentinel,
                                                               float* __restrict__ vi) {
    const int t = (int) blockIdx.x;
    const float* l = logits + (size_t) t * n;
    float bv = __int_as_float(0xff800000);   // -inf
    int best = n;                            // "no candidate": loses every comparison
    int bad = 0;
    for (int v = (int) threadIdx.x; v < n; v += (int) blockDim.x) {
        const float s = l[v];
        bad |= (__float_as_uint(s) & 0x7f800000u) == 0x7f800000u;
        if (s > bv) { bv = s; best = v; }
    }
    __shared__ float sv[256 / 32];
    __shared__ int si[256 / 32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best, off);
        if (ov > bv || (ov == bv && oi < best)) { bv = ov; best = oi; }
    }
    bad = __syncthreads_or(bad);
    const int w = (int) threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { sv[w] = bv; si[w] = best; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int) (blockDim.x >> 5); ++k)
            if (sv[k] > bv || (sv[k] == bv && si[k] < best)) { bv = sv[k]; best = si[k]; }
        vi[t * 4 + 0] = bv;
        vi[t * 4 + 1] = __int_as_float(best < n ? best + base : sentinel);
        vi[t * 4 + 2] = bad ? 1.0f : 0.0f;
        vi[t * 4 + 3] = 0.0f;
    }
}
__global__ void head_argmax_combine_kernel(const float* __restrict__ own, const float* __restrict__ peer, int n_rows,
                                           int32_t* __restrict__ out, uint32_t* __restrict__ flags) { STRATA_KACQ();
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n_rows) return;
    const float v1 = own[t * 4], v0 = peer[t * 4];
    const int i1 = __float_as_int(own[t * 4 + 1]), i0 = __float_as_int(peer[t * 4 + 1]);
    out[t] = v0 > v1 ? i0 : i1;   // a tie: the own (lower) slice's id
    if (flags != nullptr && peer[t * 4 + 2] != 0.0f) flags[t * kNonfiniteBlocks + kNonfiniteBlocks - 1] = 1u;
}
}  // namespace

void head_argmax_part(const float* logits, int n_rows, int n, int base, int sentinel, float* vi, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    head_argmax_part_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(logits, n, base, sentinel, vi);
    check("head_argmax_part");
}
void head_argmax_combine(const float* own, const float* peer, int n_rows, int32_t* out, uint32_t* flags, void* stream) {
    if (n_rows <= 0) return;
    head_argmax_combine_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(own, peer, n_rows, out, flags);
    check("head_argmax_combine");
}

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

bool multi_block_head_ops() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MULTI_BLOCK_ARGMAX");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool argmax_rows_wanted() {
#if defined(__HIPCC__)
    return false;
#else
    // sm_80 to sm_89, and sm_7x with STRATA_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // STRATA_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("STRATA_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    if (n > 64) strata::kernels::launch_failed("dense_steps: %d rows, at most 64\n", n);
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        strata::kernels::launch_failed("gdn_conv_l2_multi: invalid arguments\n");
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, GdnAbW w_alpha,
                       GdnAbW w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        strata::kernels::launch_failed("gdn_conv_ab_multi: invalid arguments\n");
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
#if __has_include("strata/core/geometry_selected.hpp")
    static const bool q4_ab = [] { const char* v = std::getenv("STRATA_Q4_AB"); return v == nullptr || v[0] != '0'; }();
    // [claude] q4dec3: the a/b rows' loads first (gdn_ab_body_split1) at n_embd 2048; STRATA_Q4_ABSPLIT=0 keeps the loop
    static const bool q4_abs = [] { const char* v = std::getenv("STRATA_Q4_ABSPLIT"); return v == nullptr || v[0] != '0'; }();
    const bool split = q4_abs && n_embd == 2048;
    if (q4_ab && n_tok >= 2) {
        if (split)
            q4f_conv_ab_kernel<2048><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x,
                                                         w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
        else
            q4f_conv_ab_kernel<0><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x,
                                                      w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
        check("gdn_conv_ab_multi");
        return;
    }
    if (split && n_tok == 1) {
        q4f_conv_ab1_kernel<2048><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x,
                                                      w_alpha, w_beta, dt, ssm_a, gate, beta, h_v);
        check("gdn_conv_ab_multi");
        return;
    }
#endif
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
#if __has_include("strata/core/geometry_selected.hpp")
        case 7: gdn_conv_ab_kernel<7, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;   // [claude 12-15] exact 7/8 (per-row arithmetic as the generic loop)
        case 8: gdn_conv_ab_kernel<8, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 9: case 10: case 11: case 12: case 13: case 14: case 15: case 16:   // [claude 12-15] W32: the 16-row kernel as before
            gdn_conv_ab_kernel<16, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
#endif
        default: gdn_conv_ab_kernel<kVerifyMaxT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_conv_ab_multi");
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] gdn_conv_ab_groups: q4f_conv_ab_kernel with each grid row's conv on its own slot group (history, row base)
template <int SPLIT_N = 0>
__global__ void __launch_bounds__(S) q4f_conv_ab_groups_kernel(int conv_blocks, GdnConvGroups gr, const float* __restrict__ qkv,
                                                               const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                               float eps, bool commit, const float* __restrict__ x,
                                                               GDN_AB_W wa, GDN_AB_W wb,
                                                               const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                               float* __restrict__ gate, float* __restrict__ beta, int n, int h_v) { STRATA_KACQ();
    const int ab_blocks = (2 * h_v + 1) / 2;
    const int r = (int) blockIdx.y;
    if ((int) blockIdx.x >= ab_blocks) {
        const int g = gr.row_grp[r], f = gr.first[g];
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, r - f, gr.hist[g], qkv + (size_t) f * C, w, h + (size_t) f * C, C, qk_heads,
                         eps, 0, commit);
    } else if (threadIdx.x < 64) {
        const size_t t = (size_t) r;
        if constexpr (SPLIT_N > 0)
            gdn_ab_body_split1<SPLIT_N>((int) blockIdx.x, x + t * (size_t) SPLIT_N, wa, wb, dt, ssm_a, gate + t * (size_t) h_v,
                                        beta + t * (size_t) h_v, h_v);
        else
            gdn_ab_body<1, true>((int) blockIdx.x, x + t * (size_t) n, wa, wb, dt, ssm_a, gate + t * (size_t) h_v,
                                 beta + t * (size_t) h_v, n, h_v, 1);
    }
}

// [claude 12-24] the convolutions alone (the a/b rows went beside the qkv projection)
__global__ void __launch_bounds__(S) gdn_conv_groups_kernel(GdnConvGroups gr, const float* __restrict__ qkv, const float* __restrict__ w,
                                                            float* __restrict__ h, int C, int qk_heads, float eps, bool commit) { STRATA_KACQ();
    const int r = (int) blockIdx.y, g = gr.row_grp[r], f = gr.first[g];
    gdn_conv_l2_body((int) blockIdx.x, r - f, gr.hist[g], qkv + (size_t) f * C, w, h + (size_t) f * C, C, qk_heads, eps, 0, commit);
}

// 64-thread a/b projection kernel (no idle threads when launched separately beside qkv+z via own_dispatch_mark).
template <int SPLIT_N = 0>
__global__ void __launch_bounds__(64) q4f_ab_only_kernel(const float* __restrict__ x, GDN_AB_W wa, GDN_AB_W wb,
                                                         const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                         float* __restrict__ gate, float* __restrict__ beta, int n, int h_v) { STRATA_KACQ();
    const size_t t = (size_t) blockIdx.y;
    if constexpr (SPLIT_N > 0)
        gdn_ab_body_split1<SPLIT_N>((int) blockIdx.x, x + t * (size_t) SPLIT_N, wa, wb, dt, ssm_a,
                                    gate + t * (size_t) h_v, beta + t * (size_t) h_v, h_v);
    else
        gdn_ab_body<1, true>((int) blockIdx.x, x + t * (size_t) n, wa, wb, dt, ssm_a,
                             gate + t * (size_t) h_v, beta + t * (size_t) h_v, n, h_v, 1);
}

void gdn_ab_solo(const float* x, GdnAbW w_alpha, GdnAbW w_beta, const float* dt, const float* ssm_a,
                 float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (!x || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT || h_v <= 0) {
        strata::kernels::launch_failed("gdn_ab_solo: invalid arguments\n");
    }
    const int ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) ab_blocks, (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    static const bool q4_abs = [] { const char* v = std::getenv("STRATA_Q4_ABSPLIT"); return v == nullptr || v[0] != '0'; }();
    if (q4_abs && n_embd == 2048)
        q4f_ab_only_kernel<2048><<<grid, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    else
        q4f_ab_only_kernel<0><<<grid, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    check("gdn_ab_solo");
}

bool gdn_conv_step_split(const float* state, const float* history, const float* qkv, const float* conv_w, float conv_eps,
                         float* h, int conv_channels, const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok, void* stream,
                         void* xq_out) {
    if (!state || !history || !qkv || !conv_w || !h || !gate || !beta || !z || !gamma || !y ||
        h_k <= 0 || h_v <= 0 || h_v > kGdnSplitMaxHeads || h_v % h_k != 0 ||
        conv_channels != S * (2 * h_k + h_v) || n_tok < 1 || n_tok > 8)
        return false;
    static const int gdn_mode = [] {
        const char* v = std::getenv("STRATA_SOLO_GDN_MODE");
        return v ? std::atoi(v) : 1;   // 1 = 32-blk (1 blk/head, zero cross-blk sync, default); 2 = 64-blk (2 blks/head)
    }();
    static const bool gdn_nt = [] {
        const char* v = std::getenv("STRATA_SOLO_GDN_NT");
        return !(v && v[0] == '0');    // default ON: NT state loads avoid thrashing 6 MB L2 with 63 MB read-once state
    }();
    cudaStream_t st = (cudaStream_t) stream;
    if (gdn_mode == 1) {
        const dim3 grid((unsigned) h_v), block(S, RG);
        if (xq_out != nullptr) {
            if (gdn_nt)
                gdn_conv_step_1blk_kernel<true, true><<<grid, block, 0, st>>>(
                    state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                    static_cast<GdnQ81*>(xq_out));
            else
                gdn_conv_step_1blk_kernel<true, false><<<grid, block, 0, st>>>(
                    state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                    static_cast<GdnQ81*>(xq_out));
        } else {
            if (gdn_nt)
                gdn_conv_step_1blk_kernel<false, true><<<grid, block, 0, st>>>(
                    state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                    nullptr);
            else
                gdn_conv_step_1blk_kernel<false, false><<<grid, block, 0, st>>>(
                    state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                    nullptr);
        }
    } else {
        const dim3 grid((unsigned) h_v, S / GS2_COLS), block(GS2_COLS, RG);
        if (xq_out != nullptr)
            gdn_conv_step_2blk_kernel<true><<<grid, block, 0, st>>>(
                state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                static_cast<GdnQ81*>(xq_out));
        else
            gdn_conv_step_2blk_kernel<false><<<grid, block, 0, st>>>(
                state, history, qkv, conv_w, conv_eps, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                nullptr);
    }
    check("gdn_conv_step_split");
    return true;
}

void gdn_conv_ab_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                        float eps, bool commit, const float* x, GdnAbW w_alpha, GdnAbW w_beta, const float* dt,
                        const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, int n_rows, void* stream, int part) {
    if (!qkv || !conv_w || !h || channels % S != 0 || n_rows < 1 || n_rows > kVerifyMaxT || n_rows > 32 || n_embd % 8 != 0 ||
        groups.n < 1 || groups.n > kGdnSlotsMax) {
        strata::kernels::launch_failed("gdn_conv_ab_groups: invalid arguments\n");
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    cudaStream_t st = (cudaStream_t) stream;
    if (part == 2) {
        gdn_conv_groups_kernel<<<dim3((unsigned) conv_blocks, (unsigned) n_rows), S, 0, st>>>(groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
        check("gdn_conv_groups");
        return;
    }
    if (part == 1) {
        gdn_ab_solo(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_rows, stream);
        return;
    }
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_rows);
    static const bool q4_abs = [] { const char* v = std::getenv("STRATA_Q4_ABSPLIT"); return v == nullptr || v[0] != '0'; }();
    if (q4_abs && n_embd == 2048)
        q4f_conv_ab_groups_kernel<2048><<<grid, S, 0, st>>>(conv_blocks, groups, qkv, conv_w, h, channels, qk_heads, eps, commit, x,
                                                            w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    else
        q4f_conv_ab_groups_kernel<0><<<grid, S, 0, st>>>(conv_blocks, groups, qkv, conv_w, h, channels, qk_heads, eps, commit, x,
                                                         w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    check("gdn_conv_ab_groups");
}
#endif

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    // the per-layer commit's kernel choice (gdn_step_norm_multi below): only its state-only kernel is batched here
    static const bool per_layer = [] {
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
        return (sp && sp[0] == '1') || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyMaxT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    gdn_step_commit_layers_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
        state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
        n_keep);
    check("gdn_commit_layers");
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] multi-stream: the batch commit's GDN part for every (layer, slot group) in two launches (blockIdx.z / y = layer * n + group);
// each group's blocks run the same bodies its own per-layer launches ran (gdn_conv_commit_kernel, gdn_step_commit_kernel): bitwise
__global__ void gdn_conv_commit_slots_kernel(GdnCommitSlots g, long long hist_stride, const float* __restrict__ qkv0, long long qkv_stride, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int gi = blockIdx.y % g.n, l = blockIdx.y / g.n;
    const int n = *g.keep[gi];
    if (n <= 0) return;
    float* hist = g.state[gi] + g.conv_off + (long long) l * hist_stride;
    const float* qkv = qkv0 + (long long) l * qkv_stride + (long long) g.first[gi] * C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_slots_kernel(GdnCommitSlots g, long long state_stride, const float* __restrict__ hbuf,
                                                                        long long h_stride, int C, const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, long long gb_stride, int h_k, int h_v, int HVs) {
    const int gi = blockIdx.z % g.n, l = blockIdx.z / g.n;
    if (!g.multi[gi]) return;
    const int n = *g.keep[gi];
    if (n <= 0) return;
    gdn_step_commit_body(g.state[gi] + (long long) l * state_stride, hbuf + (long long) l * h_stride + (long long) g.first[gi] * C, C,
                         gate + (long long) l * gb_stride + (long long) g.first[gi] * HVs, beta + (long long) l * gb_stride + (long long) g.first[gi] * HVs,
                         h_k, h_v, n);
}
bool gdn_commit_slots(const GdnCommitSlots& g, int64_t state_stride, const float* qkv, int64_t qkv_stride, const float* h, int64_t h_stride,
                      const float* gate, const float* beta, int64_t gb_stride, int conv_channels, int h_k, int h_v, int n_layers, bool any_multi,
                      void* stream) {
    static const bool per_layer = [] {
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
        const char* off = std::getenv("STRATA_COMMIT_SLOTS");
        return (sp && sp[0] == '1') || (cs && cs[0] == '0') || (dbg && dbg[0] == '1') || (off && off[0] == '0');
    }();
    if (per_layer || g.n < 1 || g.n > kGdnSlotsMax || n_layers <= 0 || n_layers * g.n > 65535 || h_v <= 0 || h_k <= 0 || h_v % h_k != 0) return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_slots_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) (n_layers * g.n)), 256, 0, st>>>(
        g, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels);
    if (any_multi)
        gdn_step_commit_slots_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) (n_layers * g.n)), dim3(32, RG), 0, st>>>(
            g, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v, h_v);
    check("gdn_commit_slots");
    return true;
}
#endif

void gdn_ab_multi(const float* x, GdnAbW w_alpha, GdnAbW w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        strata::kernels::launch_failed("gdn_ab_multi: invalid arguments\n");
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
#if __has_include("strata/core/geometry_selected.hpp")
        case 7: gdn_ab_multi_kernel<7, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;   // [claude 12-15] exact 7/8 (per-row arithmetic as the generic loop)
        case 8: gdn_ab_multi_kernel<8, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 9: case 10: case 11: case 12: case 13: case 14: case 15: case 16:   // [claude 12-15] W32: the 16-row kernel as before
            gdn_ab_multi_kernel<16, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
#endif
        default: gdn_ab_multi_kernel<kVerifyMaxT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_ab_multi");
}

void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
#if __has_include("strata/core/geometry_selected.hpp")
                          void* stream, void* xq_out) {
#else
                          void* stream) {
#endif
    if (groups.n < 1 || groups.n > kGdnSlotsMax || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        strata::kernels::launch_failed("gdn_step_norm_groups: invalid arguments\n");
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            strata::kernels::launch_failed("gdn_step_norm_groups: invalid group %d\n", i);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-18] xq_out (row 0 of the window): the outputs' q8_1 stored by the kernel (the solo path's exact store), so the
    // caller's separate quantize launch goes (Codex c600 #8; one launch per GDN layer)
    if (xq_out != nullptr) {
        GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);
        if (commit)
            gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
                nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, xq, groups);
        else
            gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
                nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, xq, groups);
        check("gdn_step_norm_groups");
        return;
    }
#endif
    if (commit)
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    else
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT) {
        strata::kernels::launch_failed("gdn_step_norm_multi: invalid arguments\n");
    }
    static const bool split = [] { const char* v = std::getenv("STRATA_GDN_SPLIT"); return v && v[0] == '1'; }();
    // S26: the split runs where it is faster (gfx1151 harness, h_v 48: the commit 8-19% per call; a window of 2+ rows
    // 3-13%; one row: no gain, the old kernel stays) - bitwise equal in every case
    if (split && (t_out_begin >= n_tok || n_tok - t_out_begin >= 2)) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        if (t_out_begin >= n_tok) {   // no outputs (the commit): the state only
#if __has_include("strata/core/geometry_selected.hpp")
            if (n_tok <= 16)   // [claude 12-15] W32: the 16-row kernel as before
                gdn_state_replay_kernel<16><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
#endif
            gdn_state_replay_kernel<kVerifyMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else {
            gdn_step_split_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("STRATA_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg) gdn_step_commit_kernel<true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
#if __has_include("strata/core/geometry_selected.hpp") && defined(__HIPCC__)
    static const bool split_fused = [] { const char* v = std::getenv("STRATA_GDN_SPLIT_FUSED"); return v == nullptr || v[0] != '0'; }();
    if (split_fused && all_out && h_v <= kGdnSplitMaxHeads) {
        const dim3 sg((unsigned) h_v, S / GS_COLS), sb(GS_COLS, RG);
        if (xq)
            gdn_step_split_fused_kernel<true><<<sg, sb, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, xq);
        else
            gdn_step_split_fused_kernel<false><<<sg, sb, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr);
        check("gdn_step_split_fused");
        return;
    }
#endif
    if (xq && t_out_begin < n_tok) {
        if (all_out) gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        else gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
    } else if (all_out) {
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}

namespace {
__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) { STRATA_KACQ();
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
}
__global__ void wait_flag_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                          const volatile int32_t* src, int n) { STRATA_KACQ();
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire, not only the spinning thread's
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long strata_now_ns() {
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) { STRATA_KACQ();
    const unsigned long long t0 = timeout_ns ? strata_now_ns() : 0ull;
    while (*flag < value) {
        strata_spin_pause();
        if (timeout_ns && strata_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

__global__ void handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const volatile uint32_t* drop) { STRATA_KACQ();
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (STRATA_TEST_HANDOFF_DROP): a lost publish
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = strata_now_ns();
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
    if (t_out != nullptr) *t_out = strata_now_ns();
}
}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        strata::kernels::launch_failed("handoff_publish: invalid arguments\n");
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
    handoff_publish_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyMaxT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries)
// [claude 12-15] W16: 16 rows x 10 = 160 entries -> 256 threads (8 warps) in the q4_lite build; 128 elsewhere (as it was)
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] W32: 32 rows x 10 = 320 entries -> a 512-thread instantiation, launched only for windows of more than 256
// entries (the 128/256-thread kernel stays the one every narrower window runs)
constexpr int kResidentPlanMax = kVerifyMaxT * 10 <= 128 ? 128 : 256;
constexpr int kResidentPlanWide = kVerifyMaxT * 10 <= 256 ? kResidentPlanMax : 512;
static_assert(kVerifyMaxT * 10 <= kResidentPlanWide, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanWide <= 512 && kResidentPlanMax % 32 == 0, "resident_plan: at most 16 warps");
static_assert(kResidentPlanWide < 32768, "resident_plan: the packed entry count must stay below 2^15");
#define STRATA_RP_TEMPLATE template <int kResidentPlanMax>
#define STRATA_RP_WARPS constexpr int kResidentPlanWarps = kResidentPlanMax / 32;
#else
constexpr int kResidentPlanMax = kVerifyMaxT * 10 <= 128 ? 128 : 256;
constexpr int kResidentPlanWarps = kResidentPlanMax / 32;
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[4] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 256 && kResidentPlanMax % 32 == 0, "resident_plan: at most 8 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
#define STRATA_RP_TEMPLATE
#define STRATA_RP_WARPS
#endif
STRATA_RP_TEMPLATE
__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err, bool partial
#if __has_include("strata/core/geometry_selected.hpp")
                                     , uint32_t* usage
#endif
                                     ) { STRATA_KACQ();
    __shared__ int32_t s_ids[kResidentPlanMax];
    __shared__ int32_t s_excl[kResidentPlanMax];
    STRATA_RP_WARPS
    __shared__ int32_t s_wsum[kResidentPlanWarps];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0 && !(partial && eid >= 0 && eid < n_expert)) atomicOr(&s_bad, 1);
#if __has_include("strata/core/geometry_selected.hpp")
        if (usage != nullptr && eid >= 0 && eid < n_expert) atomicAdd(usage + eid, 1u);   // [claude 12-27] which experts a window used
#endif
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
            pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < kResidentPlanWarps; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && slot >= 0) {   // (partial: an entry of an expert another card holds gets no row)
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < kResidentPlanWarps; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int sum;
        if constexpr (kResidentPlanWarps == 4) sum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        else { sum = 0; for (int w = 0; w < kResidentPlanWarps; ++w) sum += s_wsum[w]; }
        const int groups = sum & 0xffff, entries = partial ? (sum >> 16) : n;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err, bool partial
#if __has_include("strata/core/geometry_selected.hpp")
                   , uint32_t* usage
#endif
                   ) {
#if __has_include("strata/core/geometry_selected.hpp")
    if (kResidentPlanWide > kResidentPlanMax && n_entries > kResidentPlanMax)   // [claude 12-15] W32
        resident_plan_kernel<kResidentPlanWide><<<1, kResidentPlanWide, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err, partial, usage);
    else
    resident_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                              blob, plan, capx, skip, ring, plan_err, partial, usage);
#else
    resident_plan_kernel<<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                              blob, plan, capx, skip, ring, plan_err, partial);
#endif
    check("resident_plan");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
// [claude] a check kernel (STRATA_TP_NOMEMSET=2): the 32-bit words where a and b differ, counted into counter[0]; counter[1] counts the calls
namespace {
__global__ void count_mismatch_kernel(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, long long n, unsigned* counter) {
    unsigned bad = 0;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x) bad += a[i] != b[i];
    if (bad) atomicAdd(counter, bad);
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(counter + 1, 1u);
}
}  // namespace
void count_mismatch_f32(const float* a, const float* b, long long n, unsigned* counter, void* stream) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    count_mismatch_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const uint32_t*) a, (const uint32_t*) b, n, counter);
    check("count_mismatch_f32");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire (as wait_flag_copy_i32_kernel)
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}
void wait_flag_copy_i32(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    wait_flag_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, (const volatile int32_t*) src, (int) n);
    check("wait_flag_copy_i32");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

#if __has_include("strata/core/geometry_selected.hpp")
void route_log(const int32_t* ids, int n, uint32_t* log, int* count, int cap, void* stream) {
    route_log_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, log, count, cap);
    check("route_log");
}
#endif
void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;   // gfx906: the wall clock runs at 25 MHz (hipDeviceAttributeWallClockRate) -> ns
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
}
}  // namespace
namespace {
__global__ void noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) { noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        strata::kernels::launch_failed("copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // per device (a layer split runs on several): 1 = runs, 2 = does not.  sm_90+ (the card's, or STRATA_EMULATE_CC's),
    // and code built for it: on a build with only older code the driver JIT-compiles PTX without griddepcontrol.
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        static const bool env_on = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v != nullptr && std::atoi(v) != 0; }();   // opt-in until the A/B says otherwise
        int major = 0;
        cudaFuncAttributes fa{};
        const bool on = env_on && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                        fa.binaryVersion >= 90;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; STRATA_DF_PDL=2 allows a single predecessor only.
    static const int mode = [] { const char* v = std::getenv("STRATA_DF_PDL"); return v ? std::atoi(v) : 1; }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

// ---- TENSOR PARALLEL (verify_kernels.hpp): the cross-card exchange through coherent pinned host memory
namespace {
__global__ void tp_window_begin_kernel(uint32_t* epoch_d, unsigned* cnt, const volatile uint32_t* epoch_h) { STRATA_KACQ();
    *epoch_d = *epoch_h;
#if defined(STRATA_TP_RACE_TEST)
    epoch_d[1] = epoch_h[1];
#endif
    *cnt = 0u;
}
constexpr int kTpThreads = 256;
// The stores into the peer's inbox are plain stores into mapped host memory followed by a system fence (as the doorbell
// publish does); the inbox is read with volatile loads (as copy_from_mapped does: fine-grained host memory is not
// cached, and the volatile keeps the compiler from hoisting them over the wait).  The flag store is volatile and fenced
// on both sides (#697: on RDNA a plain store can sit in L2 until the stream syncs).
// [claude] VRAM (STRATA_TP_INBOX=vram): the flag word is in the receiving card's VRAM (uncached) and the inbox fine-grained
// VRAM there, written by the peer over PCIe: the flag is raised with a system-scope release store and polled with
// system-scope acquire loads (p2p_pingpong's recipe); the data path is the same.
template <int MODE, bool VRAM>
__global__ void __launch_bounds__(kTpThreads) tp_exchange_kernel(float4* __restrict__ mine, float4* peer_inbox,
                                                                   const volatile float4* my_inbox,
                                                                   volatile uint32_t* peer_flag,
                                                                   const volatile uint32_t* my_flag,
                                                                   const uint32_t* __restrict__ epoch_d, uint32_t k,
                                                                   uint32_t pub, unsigned* cnt, int rank, int n4) { STRATA_KACQ();
    const uint32_t want = *epoch_d + k;
    const int stride = gridDim.x * blockDim.x;
    if (MODE != 2 && MODE != 3) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) peer_inbox[i] = mine[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned done = atomicAdd(cnt, 1u) + 1u;
            if (done == pub) {   // the last block of this exchange to have stored (pub: the card's sends' blocks so far, this one's included)
                __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__)
                if (VRAM) __hip_atomic_store((uint32_t*) peer_flag, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                else
#endif
                *peer_flag = want;
                __threadfence_system();
            }
        }
    }
    if (MODE == 1) return;
#if defined(STRATA_WAVE_WAIT)
    if (VRAM) wave_wait_ge<true>((const uint32_t*) my_flag, want);
    else
#endif
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        if (VRAM) { while (__hip_atomic_load((const uint32_t*) my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) strata_spin_pause(); }
        else
#endif
        while (*my_flag < want) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
#if defined(STRATA_TP_RACE_TEST)
    if (rank == 1) for (uint32_t d = 0, nd = ((const volatile uint32_t*) epoch_d)[1]; d < nd; ++d) __builtin_amdgcn_s_sleep(127);
#endif
    __threadfence_system();   // every wave's acquire (RDNA3: else stale lines of the reused inbox)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 b = const_cast<const float4*>(my_inbox)[i];
        if (MODE == 2) { mine[i] = b; continue; }
        const float4 a = mine[i];
        float4 r;
        if (rank == 0) { r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w; }
        else { r.x = b.x + a.x; r.y = b.y + a.y; r.z = b.z + a.z; r.w = b.w + a.w; }
        mine[i] = r;
    }
}
__global__ void tp_wait_epoch_kernel(const volatile uint32_t* flag, const uint32_t* __restrict__ epoch_d, uint32_t k) { STRATA_KACQ();
    const uint32_t want = *epoch_d + k;
    while (*flag < want) strata_spin_pause();
    __threadfence_system();
}
}  // namespace

void tp_window_begin(uint32_t* epoch_d, unsigned* cnt, const uint32_t* epoch_h, void* stream) {
    tp_window_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(epoch_d, cnt, (const volatile uint32_t*) epoch_h);
    check("tp_window_begin");
}

int tp_exchange_blocks(int64_t n) {
    int blocks = (int) ((n / 4 + kTpThreads - 1) / kTpThreads);
    if (blocks > 16) blocks = 16;
    if (blocks < 1) blocks = 1;
    return blocks;
}

void tp_exchange(float* mine, float* peer_inbox, const float* my_inbox, uint32_t* peer_flag, const uint32_t* my_flag,
                 const uint32_t* epoch_d, uint32_t k, uint32_t pub, unsigned* cnt, int64_t n, int rank, int mode,
                 void* stream, bool vram) {
    if (mine == nullptr || epoch_d == nullptr || cnt == nullptr || n <= 0 || (n & 3) != 0 || ((uintptr_t) mine & 15) != 0 ||
        (mode < 2 && (peer_inbox == nullptr || peer_flag == nullptr)) || (mode != 1 && (my_inbox == nullptr || my_flag == nullptr))) {
        strata::kernels::launch_failed("tp_exchange: invalid arguments\n");
    }
    const int n4 = (int) (n / 4);
    const int blocks = tp_exchange_blocks(n);
    const dim3 grid((unsigned) blocks), block(kTpThreads);
    cudaStream_t cs = (cudaStream_t) stream;
    float4* m4 = (float4*) mine;
    float4* p4 = (float4*) peer_inbox;
    const volatile float4* i4 = (const volatile float4*) my_inbox;
    volatile uint32_t* pf = (volatile uint32_t*) peer_flag;
    const volatile uint32_t* mf = (const volatile uint32_t*) my_flag;
    if (vram) {
        if (mode == 0) tp_exchange_kernel<0, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else if (mode == 1) tp_exchange_kernel<1, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
#if __has_include("strata/core/geometry_selected.hpp")
        else if (mode == 3) tp_exchange_kernel<3, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
#endif
        else tp_exchange_kernel<2, true><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
    } else {
        if (mode == 0) tp_exchange_kernel<0, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
        else if (mode == 1) tp_exchange_kernel<1, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
#if __has_include("strata/core/geometry_selected.hpp")
        else if (mode == 3) tp_exchange_kernel<3, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
#endif
        else tp_exchange_kernel<2, false><<<grid, block, 0, cs>>>(m4, p4, i4, pf, mf, epoch_d, k, pub, cnt, rank, n4);
    }
    check("tp_exchange");
}

void tp_wait_epoch(const uint32_t* flag, const uint32_t* epoch_d, uint32_t k, void* stream) {
    tp_wait_epoch_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((const volatile uint32_t*) flag, epoch_d, k);
    check("tp_wait_epoch");
}

}  // namespace strata::kernels

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
// [claude] q4aql-20261207 (not compiled into the Flash-Next shape): own-packet decode dispatch (strata/core/own_dispatch.hpp)
// finds the HSA queue HIP submits a stream's work to: one wave reports its queue pointer (the AQL queue's hsa_queue_t)
// and the address of its own dispatch packet (inside that queue's ring, a cross-check), then a ready word.
namespace strata::kernels {
namespace {
__global__ void own_dispatch_probe_kernel(unsigned long long* out) {
    if (threadIdx.x != 0) return;
    out[0] = (unsigned long long) (uintptr_t) __builtin_amdgcn_queue_ptr();
    out[1] = (unsigned long long) (uintptr_t) __builtin_amdgcn_dispatch_ptr();
    __threadfence_system();
    *(volatile unsigned long long*) &out[2] = 1ull;
}
}  // namespace
void own_dispatch_probe(unsigned long long* out, cudaStream_t stream) { own_dispatch_probe_kernel<<<1, 32, 0, stream>>>(out); }
namespace {   // [claude 12-24] own_dispatch_mark.hpp
__global__ void own_dispatch_mark_kernel(unsigned long long magic) { (void) magic; }
thread_local bool t_od_marks = false;
}  // namespace
void own_dispatch_marks(bool on) { t_od_marks = on; }
void own_dispatch_mark(cudaStream_t stream) { if (t_od_marks) own_dispatch_mark_kernel<<<1, 1, 0, stream>>>(STRATA_OD_MARK_MAGIC); }
#if __has_include("strata/core/geometry_selected.hpp")
namespace {
#include "gdn_lazy.cuh"
}  // namespace
void gdn_step_norm_groups_lazy(const GdnGroups& groups, const GdnPendRef& pend, const float* h, int conv_channels, const float* gate, const float* beta,
                               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream, void* xq_out) {
    bool ok = groups.n >= 1 && groups.n <= kGdnSlotsMax && h && gate && beta && z && gamma && y && h_k > 0 && h_v % h_k == 0;
    for (int i = 0; ok && i < groups.n; ++i) ok = groups.state[i] && pend.pend[i] && groups.ntok[i] == 1;
    if (!ok) { strata::kernels::launch_failed("gdn_step_norm_groups_lazy: invalid arguments\n"); }
    const dim3 g((unsigned) h_v, (unsigned) groups.n), b(S, RG);
    if (xq_out) gdn_step_lazy_kernel<true><<<g, b, 0, (cudaStream_t) stream>>>(h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, static_cast<GdnQ81*>(xq_out), groups, pend);
    else gdn_step_lazy_kernel<false><<<g, b, 0, (cudaStream_t) stream>>>(h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr, groups, pend);
    check("gdn_step_norm_groups_lazy");
}
bool gdn_step_norm_groups_lazy_multi(const GdnGroups& groups, const GdnPendRef& pend, const float* h, int conv_channels, const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream, void* xq_out) {
    bool ok = groups.n >= 1 && groups.n <= kGdnSlotsMax && h && gate && beta && z && gamma && y && h_k > 0 && h_v % h_k == 0;
    for (int i = 0; ok && i < groups.n; ++i) ok = groups.state[i] && pend.pend[i] && groups.ntok[i] >= 1 && groups.ntok[i] <= gdn_lazy_multi_rows();
    if (!ok) return false;
    const dim3 g((unsigned) h_v, (unsigned) groups.n), b(S, RG);
    if (xq_out) gdn_step_lazy_multi_kernel<true><<<g, b, 0, (cudaStream_t) stream>>>(h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, static_cast<GdnQ81*>(xq_out), groups, pend);
    else gdn_step_lazy_multi_kernel<false><<<g, b, 0, (cudaStream_t) stream>>>(h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr, groups, pend);
    check("gdn_step_norm_groups_lazy_multi");
    return true;
}
bool gdn_conv_step_lazy(const GdnConvGroups& conv, const float* qkv, const float* conv_w, float conv_eps, const GdnGroups& groups, const GdnPendRef& pend,
                        int conv_channels, const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                        void* stream, void* xq_out) {
    bool ok = groups.n >= 1 && groups.n <= kGdnSlotsMax && conv.n == groups.n && qkv && conv_w && gate && beta && z && gamma && y && h_k > 0 &&
              h_v % h_k == 0 && conv_channels == S * (2 * h_k + h_v);
    for (int i = 0; ok && i < groups.n; ++i)
        ok = groups.state[i] && pend.pend[i] && conv.hist[i] && conv.first[i] == groups.first[i] && groups.ntok[i] >= 1 && groups.ntok[i] <= gdn_lazy_multi_rows();
    if (!ok) return false;
    const dim3 g((unsigned) h_v, (unsigned) groups.n), b(S, RG);
    if (xq_out) gdn_conv_step_lazy_kernel<true><<<g, b, 0, (cudaStream_t) stream>>>(conv, qkv, conv_w, conv_eps, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, static_cast<GdnQ81*>(xq_out), groups, pend);
    else gdn_conv_step_lazy_kernel<false><<<g, b, 0, (cudaStream_t) stream>>>(conv, qkv, conv_w, conv_eps, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr, groups, pend);
    check("gdn_conv_step_lazy");
    return true;
}
void gdn_lazy_keep(const GdnCommitSlots& g, const GdnPendRef& pend, int64_t pend_stride, int h_v, int n_layers, void* stream) {
    if (g.n < 1 || g.n > kGdnSlotsMax || h_v < 1 || h_v > 1024 || n_layers < 1) { strata::kernels::launch_failed("gdn_lazy_keep: invalid arguments\n"); }
    gdn_lazy_keep_kernel<<<(unsigned) (n_layers * g.n), (unsigned) h_v, 0, (cudaStream_t) stream>>>(g, pend, (long long) pend_stride, h_v);
    check("gdn_lazy_keep");
}
void gdn_lazy_settle(float* state, int64_t state_stride, float* pend, int64_t pend_stride, int h_v, int n_layers, void* stream) {
    if (!state || !pend || h_v < 1 || n_layers < 1) return;
    gdn_lazy_settle_kernel<<<dim3((unsigned) h_v, (unsigned) n_layers), dim3(S, RG), 0, (cudaStream_t) stream>>>(state, (long long) state_stride, pend, (long long) pend_stride, h_v);
    check("gdn_lazy_settle");
}
#endif
namespace {   // [claude 12-21] rel21b: the stream registry's queue probe (hip_compat/cuda_runtime.h strata_streams)
struct StreamProbeReg {
    StreamProbeReg() { strata_streams::g_probe = [](unsigned long long* o, hipStream_t s) { own_dispatch_probe(o, s); }; }
} g_stream_probe_reg;
}  // namespace
}  // namespace strata::kernels
#endif
