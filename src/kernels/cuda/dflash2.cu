// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)

#include "strata/core/geometry.hpp"   // [claude] df2q4: kFlashNextShape (the Qwen4 attention is compiled into the other shapes only)
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#if __has_include("strata/core/geometry_selected.hpp")
#include <cstring>   // [claude 12-15] gemm_wide_gfx11
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_variant = 0;   // bench only (df2_attention_variant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) { STRATA_KACQ();
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) HD);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)
__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma, const int32_t* __restrict__ pos,
                                 const float* __restrict__ table, float* __restrict__ out, int slot_mod, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[(size_t) r * in_stride + h * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], s = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    }
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    // a ring (slot_mod > 0) is head-major [head][slot][128], the block's own keys row-major [row][head][128]
    out[slot_mod > 0 ? ((size_t) h * slot_mod + slot) * HD + d : ((size_t) slot * heads + h) * HD + d] = res;
}

__global__ void copy_rows_kernel(const float* __restrict__ in, float* __restrict__ out, const int32_t* __restrict__ pos, int slot_mod, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
}

// ---- attention.  grid (8 K/V heads, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a K/V head share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]
__global__ void __launch_bounds__(128) attn_part_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                       const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part, int variant) {
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    const int kvh = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    float* const pbase = part + (((size_t) chunk * kDf2Kv + kvh) * 32) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * 32 + kvh * kDf2Gqa + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    // a tile is 32 keys x 128 dims = 1024 float4: eight per thread, loaded into registers ahead of their use
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kDf2Kv + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
        put(kreg);
        fetch(k0, vreg, vring, vblk);   // this tile's V, hidden behind the S stage and the softmax
        __syncthreads();
        if (tid < 64) {   // S tile: 4 queries x 4 keys per thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window);   // s + row - j < window
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();   // Ps, corr_s complete; every read of Ks (the S tile) done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);   // the next tile's K, hidden behind the PV stage
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd);

__global__ void attn_merge_kernel(const float* __restrict__ part, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int a = blockIdx.x;                      // kvh * 32 + qi
    const int kvh = a >> 5, qi = a & 31, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < kDf2MaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * kDf2Kv + kvh) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        const float* p = part + (((size_t) c * kDf2Kv + kvh) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    // the output row `row`, head kvh * 4 + g, dims d: quant block (kvh * 4 + g) * 4 + d / 32 of the 4096-wide row
    quant_block(L > 0.0f ? o / L : 0.0f, (kvh * kDf2Gqa + g) * (HD / 32) + (d >> 5), row, 32 * HD, xq, xd);
}

// ---- [claude] df2q4: the same attention for K/V heads x GQA query heads (df2_attention_gqa).  attn_part_kernel / attn_merge_kernel above are the
// (8, 4) case and stay as they are (the Flash-Next build's code objects do not change); this template is the general form and is instantiated only
// for a shape the default build does not have (Qwen4's (2, 8), see attention_qwen4 below).  A block takes 32 queries of one K/V head - query qq of
// that head is block row qq / GQA, head kvh * GQA + qq % GQA - so a K/V head with GQA * 8 > 32 queries spans QG = GQA * 8 / 32 blocks, which
// each read the same key tiles.  blockIdx.x = kvh * QG + query group; the partials are [chunk][kvh * QG + group][32][130].
template <int GQA> struct Df2Log2 { static constexpr int v = 1 + Df2Log2<GQA / 2>::v; };
template <> struct Df2Log2<1> { static constexpr int v = 0; };

template <int KV, int GQA>
__global__ void __launch_bounds__(128) attn_part_gqa_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                           const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                           const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
                                                           int variant) {
    static_assert((GQA & (GQA - 1)) == 0 && (GQA * kDf2Rows) % 32 == 0, "32 queries a block: GQA a power of two, GQA * 8 a multiple of 32");
    constexpr int QG = GQA * kDf2Rows / 32, GS = Df2Log2<GQA>::v, NHQ = KV * GQA;
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    const int kvh = blockIdx.x / QG, qgp = blockIdx.x % QG, chunk = blockIdx.y, tid = threadIdx.x;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    float* const pbase = part + (((size_t) chunk * (KV * QG) + blockIdx.x) * 32) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int qq = qgp * 32 + a, row = qq >> GS, g = qq & (GQA - 1);
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * NHQ + kvh * GQA + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * KV + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        fetch(k0, vreg, vring, vblk);
        __syncthreads();
        if (tid < 64) {   // S tile: 4 queries x 4 keys per thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = (qgp * 32 + qi) >> GS;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window);   // s + row - j < window
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

// the merge of attn_part_gqa_kernel's chunks: one block (HD threads) per (K/V head, query group, query); grid KV * QG * 32
template <int KV, int GQA>
__global__ void attn_merge_gqa_kernel(const float* __restrict__ part, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    constexpr int QG = GQA * kDf2Rows / 32, GS = Df2Log2<GQA>::v, NHQ = KV * GQA;
    const int a = blockIdx.x;                      // (kvh * QG + query group) * 32 + qi
    const int b = a >> 5, qi = a & 31, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < kDf2MaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * (KV * QG) + b) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        const float* p = part + (((size_t) c * (KV * QG) + b) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int kvh = b / QG, qq = (b % QG) * 32 + qi, row = qq >> GS, g = qq & (GQA - 1);
    // the output row `row`, head kvh * GQA + g, dims d: quant block (kvh * GQA + g) * 4 + d / 32 of the NHQ * 128-wide row
    quant_block(L > 0.0f ? o / L : 0.0f, (kvh * GQA + g) * (HD / 32) + (d >> 5), row, NHQ * HD, xq, xd);
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4dfuse: the attention's first pass for Qwen4's drafter, the default there.  A block takes (K/V head, QB queries, chunk) and runs
// the chunk in three phases - Q K^T of all its keys (one key a thread), the tiles' online softmax in order, then P V over all its keys with
// each tile's correction first - with K and V read straight from memory (no tile staging, 3 barriers instead of 4 a tile).  Per query the
// arithmetic is attn_part_gqa_kernel's exactly (the same dot order, the same 4-lane sums, the same fma chain, zeros past the last key), so
// the partials and attn_merge_gqa_kernel's output are bitwise the same.  1 XTX, with the merge: 36 -> 18 us (s = 130), 43 -> 27 us (s = 3000).
// [claude 12-18] the batched round's slots in one launch (blockIdx.z = slot): each slot's ring, anchor and partials; its query / block
// K/V / output rows at a fixed stride.  n = 0: one slot (the arguments as given)
struct Df2AttnZ {
#if __has_include("strata/core/geometry_selected.hpp")
    const float* kring[8]; const float* vring[8]; const int32_t* anchor[kDf2BatchSlots]; float* part[kDf2BatchSlots];
#else
    const float* kring[8]; const float* vring[8]; const int32_t* anchor[8]; float* part[8];
#endif
    long long q_st, kv_st, xq_st, xd_st;
    int n;
#if __has_include("strata/core/geometry_selected.hpp")
    const unsigned long long* rings;   // [claude 12-22] set: the ring addresses are read here ([g] keys, [kDf2BatchSlots + g] values)
    int rb;
#endif
};
template <int KV, int GQA, int QB, int QPT, int NT>
__global__ void __launch_bounds__(NT) attn_part_q4_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                         const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                         const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
                                                         const Df2AttnZ z) { STRATA_KACQ();
    if (z.n > 0) {
        const int i = blockIdx.z;
        q += i * z.q_st; kblk += i * z.kv_st; vblk += i * z.kv_st;
        kring = z.kring[i]; vring = z.vring[i]; anchor_pos = z.anchor[i]; part = z.part[i];
#if __has_include("strata/core/geometry_selected.hpp")
        if (z.rings != nullptr) { kring = (const float*) z.rings[i]; vring = (const float*) z.rings[kDf2BatchSlots + i]; }
#endif
    }
#if defined(__HIPCC__)
    // addresses read from memory are generic: their loads would be flat ones, and every wait for local memory would wait for them too
    kring = (const float*) (const __attribute__((address_space(1))) float*) kring; vring = (const float*) (const __attribute__((address_space(1))) float*) vring;
#endif
    constexpr int HD = 128, NQB = GQA * 8 / QB, GS = Df2Log2<GQA>::v, NHQ = KV * GQA, QG = GQA * 8 / 32, CH = kDf2Chunk;
    constexpr int QS = 132, PSS = QB + 1;
    constexpr int DPT = QB * HD / NT / QPT;   // PV: dims a thread
    constexpr int SPL = NT / 128, QBS = QB / SPL;   // S: query splits, queries a thread
    static_assert(CH == 128 && DPT % 4 == 0 && QB % QPT == 0, "shape");
    __shared__ __align__(16) float Qs[QB * QS];
    __shared__ float Ps[CH * PSS];             // S, then P, [key][query]
    __shared__ float corr_s[4 * QB];
    __shared__ float m_s[QB], l_s[QB];
    const int nqb = z.n > 0 && z.rb > 0 ? z.rb * GQA / QB : NQB;   // [claude 12-23] a shorter block: its rows' queries only
    const int kvh = blockIdx.x / nqb, qb = blockIdx.x % nqb, chunk = blockIdx.y, tid = threadIdx.x;
    const int qq0 = qb * QB;
    const int b = kvh * QG + qq0 / 32, qi0 = qq0 % 32;
    const int s = *anchor_pos;
    // [claude 12-15] window <= 0: the round's window from anchor_pos[1] (meta[18]) - the batched round's one graph covers eager rounds too
    const int win = window > 0 ? window : anchor_pos[1];
    const int lo = s - (win - 1) > 0 ? s - (win - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + (z.n > 0 && z.rb > 0 ? z.rb : kDf2Rows);   // [claude 12-23] z.rb: the block rows seen (the anchor + the drafts asked for)
    const int k_begin = chunk * CH;
    float* const pbase = part + (((size_t) chunk * (KV * QG) + b) * 32 + qi0) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < QB * 130; i += NT) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < QB * HD / 4; i += NT) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int qq = qq0 + a, row = qq >> GS, g = qq & (GQA - 1);
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * NHQ + kvh * GQA + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * QS + d4 * 4]) = v;
    }
    const int k_end = min(k_begin + CH, nkeys);
    const int ntiles = (k_end - k_begin + 31) / 32;
    auto key_row = [&](const float* ring, const float* blk, int k) -> const float* {
        return k < nctx ? ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD : blk + ((size_t) (k - nctx) * KV + kvh) * HD;
    };
    __syncthreads();
    {   // S: this thread's key (tid) against the QB queries
        const int kt = tid % 128, qs0 = (tid / 128) * QBS;
        const int k = k_begin + kt;
        if (kt < ntiles * 32) {
            float acc[QBS];
#pragma unroll
            for (int i = 0; i < QBS; ++i) acc[i] = 0.0f;
            const bool live = k < nkeys;
            const float* kr = key_row(kring, kblk, live ? k : 0);
#pragma unroll 4
            for (int d = 0; d < HD; d += 4) {
                float4 kv = *reinterpret_cast<const float4*>(kr + d);   // (a key past the last: key 0's row, not used: no branch around the loads)
                if (!live) kv = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int i = 0; i < QBS; ++i) {
                    const float4 qv = *reinterpret_cast<const float4*>(&Qs[(qs0 + i) * QS + d]);
                    acc[i] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
#pragma unroll
            for (int i = 0; i < QBS; ++i) {
                const int row = (qq0 + qs0 + i) >> GS;
                bool ok = live;
                if (ok && k < nctx) ok = (lo + k) > (s + row - win);
                Ps[kt * PSS + qs0 + i] = ok ? acc[i] : -INFINITY;
            }
        }
    }
    __syncthreads();
    if (tid < QB * 4) {   // the tiles' online softmax in order: query = tid / 4, 8 keys of each tile, 4 lanes per query
        const int qi = tid >> 2, sub = tid & 3;
        float m_old = -INFINITY, l = 0.0f;
        for (int j = 0; j < ntiles; ++j) {
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Ps[(j * 32 + sub * 8 + u) * PSS + qi]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(j * 32 + sub * 8 + u) * PSS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            l = l * corr + psum;
            m_old = mn;
            if (sub == 0) corr_s[j * QB + qi] = corr;
        }
        if (sub == 0) { m_s[qi] = m_old; l_s[qi] = l; }
    }
    __syncthreads();
    {   // P V: queries pq .. pq + QPT - 1, dims pd .. pd + DPT - 1
        const int pq = (tid / (HD / DPT)) * QPT, pd = (tid % (HD / DPT)) * DPT;
        float O[QPT][DPT];
#pragma unroll
        for (int i = 0; i < QPT; ++i)
#pragma unroll
            for (int j = 0; j < DPT; ++j) O[i][j] = 0.0f;
        for (int j = 0; j < ntiles; ++j) {
#pragma unroll
            for (int i = 0; i < QPT; ++i) {
                const float c = corr_s[j * QB + pq + i];
#pragma unroll
                for (int e = 0; e < DPT; ++e) O[i][e] *= c;
            }
#pragma unroll 8
            for (int t = 0; t < 32; ++t) {
                const int k = k_begin + j * 32 + t;
                const bool live = k < nkeys;
                const float* vr = key_row(vring, vblk, live ? k : 0) + pd;
                float pv[QPT];
#pragma unroll
                for (int i = 0; i < QPT; ++i) pv[i] = Ps[(j * 32 + t) * PSS + pq + i];
#pragma unroll
                for (int j4 = 0; j4 < DPT; j4 += 4) {
                    float4 va = *reinterpret_cast<const float4*>(vr + j4);
                    if (!live) va = make_float4(0.f, 0.f, 0.f, 0.f);
                    const float vv[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
                    for (int i = 0; i < QPT; ++i)
#pragma unroll
                        for (int e = 0; e < 4; ++e) O[i][j4 + e] = fmaf(pv[i], vv[e], O[i][j4 + e]);
                }
            }
        }
        if (tid < QB) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
        for (int i = 0; i < QPT; ++i) {
            float* o = pbase + (size_t) (pq + i) * 130 + 2 + pd;
#pragma unroll
            for (int e = 0; e < DPT; e += 2) *reinterpret_cast<float2*>(o + e) = make_float2(O[i][e], O[i][e + 1]);
        }
    }
}
#endif

template <int KV, int GQA>
void attention_gqa_launch(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                          int ring_slots, int window, float* part, void* xq, float* xd, void* stream) {
    constexpr int QG = GQA * kDf2Rows / 32;
    attn_part_gqa_kernel<KV, GQA><<<dim3(KV * QG, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window,
                                                                                                 part, g_attn_variant);
    check("attn_part_gqa");
    attn_merge_gqa_kernel<KV, GQA><<<KV * QG * 32, HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd);
    check("attn_merge_gqa");
}

// Qwen4-35B-A3B's drafter (2 K/V heads x 8): `On` is !kFlashNextShape, so the Flash-Next build never instantiates the kernels (a discarded
// `if constexpr` branch of a template) and its code objects stay what they were
template <bool On>
void attention_qwen4(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                     int ring_slots, int window, float* part, void* xq, float* xd, void* stream) {
    if constexpr (On) {
#if __has_include("strata/core/geometry_selected.hpp")
        if (g_attn_variant == 0) {   // [claude] q4dfuse: 16 queries a block, 128 threads
            attn_part_q4_kernel<2, 8, 16, 4, 128><<<dim3(2 * 64 / 16, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, anchor_pos,
                                                                                                                 ring_slots, window, part, Df2AttnZ{});
            check("attn_part_q4");
            attn_merge_gqa_kernel<2, 8><<<2 * 2 * 32, HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd);
            check("attn_merge_gqa");
            return;
        }
#endif
        attention_gqa_launch<2, 8>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, xq, xd, stream);
    } else {
        (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos; (void) ring_slots; (void) window; (void) part; (void) xq;
        (void) xd; (void) stream;
        throw std::invalid_argument("df2_attention_gqa: the 2 x 8 head attention (Qwen4's drafter) is not compiled into a Flash-Next build");
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-18] attn_merge_gqa_kernel per slot of a batched round (blockIdx.y = slot): the same arithmetic, the slot's partials and rows
template <int KV, int GQA>
__global__ void attn_merge_gqa_z_kernel(const Df2AttnZ z, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const float* __restrict__ part = z.part[blockIdx.y];
    xq += blockIdx.y * z.xq_st; xd += blockIdx.y * z.xd_st;
    constexpr int QG = GQA * kDf2Rows / 32, GS = Df2Log2<GQA>::v, NHQ = KV * GQA;
    const int nq = z.rb > 0 ? z.rb * GQA : QG * 32;   // [claude 12-23] the queries of a K/V head that the block has
    const int b = (blockIdx.x / nq) * QG + (blockIdx.x % nq) / 32, qi = (blockIdx.x % nq) % 32, d = threadIdx.x;   // [kvh * QG + query group], query
    float M = -INFINITY;
    for (int c = 0; c < kDf2MaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * (KV * QG) + b) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        const float* p = part + (((size_t) c * (KV * QG) + b) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int kvh = b / QG, qq = (b % QG) * 32 + qi, row = qq >> GS, g = qq & (GQA - 1);
    quant_block(L > 0.0f ? o / L : 0.0f, (kvh * GQA + g) * (HD / 32) + (d >> 5), row, NHQ * HD, xq, xd);
}
#endif

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

template <int WARPS, bool COMPUTE, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm8_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;   // first row of this warp's group, over all the launch's matrices
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Df2Seg sg = segs.s[si];
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if (!COMPUTE) {   // bench only: the same loads, almost no arithmetic
            for (int r = 0; r < R; ++r) acc[r][0] += (float) (w[r].x ^ w[r].y ^ w[r].z ^ w[r].w) * dw[r];
            continue;
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float v = acc[r][c];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0 && c < ncols) sg.y[(size_t) c * sg.n_out + row0 + r] = v;
        }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4dfuse: gemm8_kernel with R (1, 2, 4 or 8) of a tile group's 8 rows per warp: 8 / R times the warps, so the drafter's narrow
// matrices (512 .. 2560 rows, one launch each) keep more loads in flight.  A row's arithmetic is gemm8_kernel's exactly (the same lane
// layout, the same per-lane step order, the same lane reduction): the results are bitwise the same.  Compiled into selected-geometry builds only.
// rows sub .. sub + R - 1 of the 8-row tile group at row0 of segment sg, all 8 columns; the sums go to sg.y (columns < ncols) and, when
// vout != null, to vout[r * 8 + c] (every lane holds them after the butterfly)
template <int R>
__device__ __forceinline__ void gemm_r_rows(const Df2Seg& sg, int row0, int sub, int lane, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in,
                                            int ncols, float* vout) {
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float v = acc[r][c];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0 && c < ncols) sg.y[(size_t) c * sg.n_out + row0 + sub + r] = v;
            if (vout != nullptr && lane == 0) vout[r * 8 + c] = v;
        }
}

template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) gemm_r_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) { STRATA_KACQ();
    constexpr int PER = 8 / R;   // warps per 8-row group
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * WARPS + warp;
    const int row_g = (wg / PER) * 8, sub = (wg % PER) * R;
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Df2Seg sg = segs.s[si];
    gemm_r_rows<R>(sg, row_g - sg.row0, sub, lane, xq, xd, n_in, ncols, nullptr);
}
// [claude] q4dec3: gemm_r_rows with the step count a constant (STEPS = n_in / 512) and the weights (int4 + scale) of PF steps
// loaded before the first of those steps' dot products (the #pragma unroll 1 loop waited on each step's 512-byte load in
// turn: 12 dependent HBM trips at n_in 6144, 20 at the fc's 10240).  Every acc[r][c] takes the same fmaf sequence in the same
// step order and the same butterfly: bitwise gemm_r_rows.
#ifndef DF2_PF6144
#define DF2_PF6144 3
#endif
template <int R, int STEPS, int PF>
__device__ __forceinline__ void gemm_rp_rows(const Df2Seg& sg, int row0, int sub, int lane, const int8_t* __restrict__ xq,
                                             const float* __restrict__ xd, int ncols) {
    static_assert(STEPS % PF == 0, "gemm_rp_rows: whole prefetch groups");
    constexpr int n_in = STEPS * 512, nb = n_in / 32;
    const int4* wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += PF) {
        int4 w[PF][R];
        float dw[PF][R];
#pragma unroll
        for (int p = 0; p < PF; ++p)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[p][r] = wq[(size_t) (s0 + p) * 256 + r * 32];
                dw[p][r] = __half2float(wd[(size_t) (s0 + p) * 128 + r * 16]);
            }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            float xs[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[p][r].x, x.x, 0);
                    isum = STRATA_DP4A(w[p][r].y, x.y, isum);
                    isum = STRATA_DP4A(w[p][r].z, x.z, isum);
                    isum = STRATA_DP4A(w[p][r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[p][r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float v = acc[r][c];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0 && c < ncols) sg.y[(size_t) c * sg.n_out + row0 + sub + r] = v;
        }
}
template <int WARPS, int R, int STEPS, int PF>
__global__ void __launch_bounds__(WARPS * 32) gemm_rp_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int ncols) { STRATA_KACQ();
    constexpr int PER = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wg = blockIdx.x * WARPS + warp;
    const int row_g = (wg / PER) * 8, sub = (wg % PER) * R;
    int si = 0;
    while (si + 1 < segs.n && row_g >= segs.s[si + 1].row0) ++si;
    const Df2Seg sg = segs.s[si];
    gemm_rp_rows<R, STEPS, PF>(sg, row_g - sg.row0, sub, lane, xq, xd, ncols);
}
#endif

// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// rows [ncols][K] -> planar; grid (ceil(K / 32 / 8), ncols), 256 threads (a warp per block)
__global__ void quant_rows_kernel(const float* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One block of 256 per row.
__global__ void rms_quant_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int N, float eps,
                                 int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq, xd);
    }
}

// conv (as conv_kernel, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 threads
__global__ void conv_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base, int H, int group,
                                  int8_t* __restrict__ xq, float* __restrict__ xd
#if __has_include("strata/core/geometry_selected.hpp")
                                  , int slot_rows
#endif
                                  ) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
#if __has_include("strata/core/geometry_selected.hpp")
        if ((b % slot_rows) - o < 0) continue;   // [claude 12-15] a slot's first row: no predecessor (several slots' rows in one launch)
#else
        if (b - o < 0) continue;
#endif
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    quant_block(acc, blk, b, H, xq, xd);
}

// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// One block of 1024 threads per row: a warp owns whole 32-blocks (80 of them for 2560), so the quantization needs no exchange.
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                                                              float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int H, int group,
                                                              float eps, int8_t* __restrict__ xq, float* __restrict__ xd
#if __has_include("strata/core/geometry_selected.hpp")
                                  , int slot_rows
#endif
                                  ) { STRATA_KACQ();
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
#if __has_include("strata/core/geometry_selected.hpp")
                if ((b % slot_rows) - o < 0) continue;   // [claude 12-15] a slot's first row: no predecessor (several slots' rows in one launch)
#else
                if (b - o < 0) continue;
#endif
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H, xq, xd);
        }
    }
}

// q and k of the block: per (row, head) RMS norm and rope; blockIdx.y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)
__global__ void norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots
__global__ void kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                               const float* __restrict__ table, float* __restrict__ kring, float* __restrict__ vring, int slots, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[((size_t) r * heads + h) * HD + d];
}

// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / W / 8), rows), 256 threads
/// W: 32-blocks a wave takes, one after the other: fewer waves, each of which starts with an invalidation in the own-dispatch window
template <int W>
__global__ void swiglu_quant_w_kernel(const float* __restrict__ gate, const float* __restrict__ up, int I, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int b = blockIdx.y, lane = threadIdx.x & 31, b0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * W;
    float v[W];
#pragma unroll
    for (int j = 0; j < W; ++j) {
        const size_t i = (size_t) b * I + (b0 + j) * 32 + lane;
        v[j] = 0.0f;
        if ((b0 + j) * 32 < I) { const float g = gate[i]; v[j] = g / (1.0f + __expf(-g)) * up[i]; }
    }
#pragma unroll
    for (int j = 0; j < W; ++j)
        if ((b0 + j) * 32 < I) quant_block(v[j], b0 + j, b, I, xq, xd);
}

// GGUF Q8_0 blocks (34 bytes: fp16 d, 32 int8) of a [n_out][n_in] matrix -> the tiled qs plane (n_out * n_in bytes) and the tiled d plane; one thread per block
__global__ void q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

#if __has_include("strata/core/geometry_selected.hpp")
__device__ __forceinline__ void topk_part_body(
#else
__global__ void topk_part_kernel(
#endif
const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) { STRATA_KACQ();
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    for (int i = tid; i < cs; i += 256) vals[i] = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < cs; i += 256)
            if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = ix;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
__device__ __forceinline__ void topk_merge_body(
#else
__global__ void topk_merge_kernel(
#endif
const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                  float* __restrict__ val, int32_t* __restrict__ tok) { STRATA_KACQ();
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) { si[p] = -1; }
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

// ---- the selector's walk: one block of 256 threads
#if __has_include("strata/core/geometry_selected.hpp")
__device__ __forceinline__ void select_body(
#else
__global__ void select_kernel(
#endif
const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob
#if __has_include("strata/core/geometry_selected.hpp")
                              , int first = -1, float first_below = 2.0f
#endif
                              ) { STRATA_KACQ();
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
            float acc = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
#if __has_include("strata/core/geometry_selected.hpp")
            if (i == 0 && first >= 0 && out_prob[0] < first_below) out_tok[0] = first;   // [claude 12-24] another drafter's first draft
#endif
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-23] the three kernels over one slot (as before) and over a batched round's slots in one launch: the same bodies
__global__ void topk_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) { topk_part_body(logits, n, cval, cidx); }
__global__ void topk_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                  float* __restrict__ val, int32_t* __restrict__ tok) { topk_merge_body(cval, cidx, idx_map, val, tok); }
__global__ void select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    select_body(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
}
__global__ void topk_part_slots_kernel(const Df2PickSlots z) {
    const int i = blockIdx.z;
    topk_part_body(z.logits[i], z.n[i], reinterpret_cast<float*>(z.scratch[i]), reinterpret_cast<int32_t*>(z.scratch[i] + (size_t) z.rows * kDf2TopBlocks * kDf2TopK));
}
__global__ void topk_merge_slots_kernel(const Df2PickSlots z) {
    const int i = blockIdx.y;
    topk_merge_body(reinterpret_cast<const float*>(z.scratch[i]), reinterpret_cast<const int32_t*>(z.scratch[i] + (size_t) z.rows * kDf2TopBlocks * kDf2TopK), z.idx_map, z.val[i], z.tok[i]);
}
__global__ void select_slots_kernel(const Df2PickSlots z) {
    const int i = blockIdx.x;
    select_body(z.hp[i], z.val[i], z.tok[i], z.pred_cb, z.succ_cb, z.rank, z.rows, z.anchor[i], z.out_tok[i], z.out_prob[i], z.first ? z.first[i] : -1, z.first_below);
}
#endif

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) { STRATA_KACQ();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

}  // namespace

bool df2_attention_qwen4_many(int n, const float* q, long long q_st, const float* const* kring, const float* const* vring, const float* kblk,
                              const float* vblk, long long kv_st, const int32_t* const* anchor, int ring_slots, float* const* part, void* xq, long long xq_st, float* xd,
                              long long xd_st, void* stream) {
#if __has_include("strata/core/geometry_selected.hpp")
    static const bool on = [] { const char* e = std::getenv("STRATA_DF2_ATTN_Z"); return !(e && e[0] == '0'); }();
    if (strata::core::kFlashNextShape || !on || g_attn_variant != 0 || n < 2 || n > 8) return false;
    Df2AttnZ z{};
    for (int i = 0; i < n; ++i) { z.kring[i] = kring[i]; z.vring[i] = vring[i]; z.anchor[i] = anchor[i]; z.part[i] = part[i]; }
    z.q_st = q_st; z.kv_st = kv_st; z.xq_st = xq_st; z.xd_st = xd_st; z.n = n;
    attn_part_q4_kernel<2, 8, 16, 4, 128><<<dim3(2 * 64 / 16, kDf2MaxChunks, n), 128, 0, (cudaStream_t) stream>>>(q, nullptr, nullptr, kblk, vblk, nullptr, ring_slots, -1,
                                                                                                                 nullptr, z);
    check("attn_part_q4 (slots)");
    attn_merge_gqa_z_kernel<2, 8><<<dim3(2 * 2 * 32, n), HD, 0, (cudaStream_t) stream>>>(z, static_cast<int8_t*>(xq), xd);
    check("attn_merge_gqa (slots)");
    return true;
#else
    (void) n; (void) q; (void) q_st; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) kv_st; (void) anchor; (void) ring_slots; (void) part; (void) xq; (void) xq_st;
    (void) xd; (void) xd_st; (void) stream;
    return false;
#endif
}

#if __has_include("strata/core/geometry_selected.hpp")
bool df2_attention_qwen4_rings(int n, const float* q, long long q_st, const unsigned long long* rings, const float* kblk, const float* vblk, long long kv_st,
                               const int32_t* anchor, int ring_slots, float* const* part, void* xq, long long xq_st, float* xd, long long xd_st, void* stream, int block_rows) {
    if (strata::core::kFlashNextShape || g_attn_variant != 0 || n < 2 || n > kDf2BatchSlots || block_rows < 2 || block_rows > kDf2Rows || block_rows % 2 != 0) return false;
    Df2AttnZ z{};
    for (int i = 0; i < n; ++i) { z.anchor[i] = anchor + 32 * i; z.part[i] = part[i]; }
    z.rings = rings;
    z.rb = block_rows;
    z.q_st = q_st; z.kv_st = kv_st; z.xq_st = xq_st; z.xd_st = xd_st; z.n = n;
    attn_part_q4_kernel<2, 8, 16, 4, 128><<<dim3(2 * block_rows * 8 / 16, kDf2MaxChunks, n), 128, 0, (cudaStream_t) stream>>>(q, nullptr, nullptr, kblk, vblk, nullptr, ring_slots, -1,
                                                                                                                 nullptr, z);
    check("attn_part_q4 (rings)");
    attn_merge_gqa_z_kernel<2, 8><<<dim3(2 * block_rows * 8, n), HD, 0, (cudaStream_t) stream>>>(z, static_cast<int8_t*>(xq), xd);
    check("attn_merge_gqa (rings)");
    return true;
}
#endif

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream) {
    attn_part_kernel<<<dim3(kDf2Kv, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, g_attn_variant);
    check("attn_part");
    attn_merge_kernel<<<kDf2Kv * 32, HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

bool df2_attention_supported(int kv_heads, int gqa) {
    return (kv_heads == kDf2Kv && gqa == kDf2Gqa) || (!strata::core::kFlashNextShape && kv_heads == 2 && gqa == 8);
}

void df2_attention_gqa(int kv_heads, int gqa, const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                       const int32_t* anchor_pos, int ring_slots, int window, float* part, void* xq, float* xd, void* stream) {
    if (kv_heads == kDf2Kv && gqa == kDf2Gqa) {   // Flash-Next: the original kernels
        df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, xq, xd, stream);
        return;
    }
    if (kv_heads == 2 && gqa == 8) {
        attention_qwen4<!strata::core::kFlashNextShape>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, xq, xd, stream);
        return;
    }
    throw std::invalid_argument("df2_attention_gqa: no attention kernel for " + std::to_string(kv_heads) + " K/V heads x " + std::to_string(gqa) +
                                " query heads");
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream
#if __has_include("strata/core/geometry_selected.hpp")
                        , int slot_rows
#endif
                        ) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    conv_rms_quant_kernel<<<rows, 1024, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd
#if __has_include("strata/core/geometry_selected.hpp")
        , slot_rows
#endif
    );
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    norm_rope_qk_kernel<<<dim3(rows, q_heads + k_heads), HD, 0, (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream) {
    kv_ring_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, heads, eps);
    check("kv_ring");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1 || ncols > 8) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4dfuse: one row a warp (two from n_in 8192 on, the fc), 4 warps a block.  Q8 GEMM alone, 1 XTX, bitwise equal to gemm8_kernel<4>:
    // akp/mkp 10.1 -> 4.3 us, q/k/v 16.1 -> 10.2, o 12.6 -> 8.6, gate/up 42.9 -> 37.8, down 41.7 -> 21.3, fc 61.8 -> 30.3, context k/v 9.5 -> 3.9.
    if (g_gemm_variant == 0) {
        // [claude] q4dec3: the prefetching form at the drafter's widths (harness grh: o 8.1 -> 7.7 us, gate/up 39.1 -> 38.6, down 15.8 -> 13.9;
        // the fc (n_in 10240) keeps gemm_r_kernel: every prefetch depth was slower there).  STRATA_DF2_GEMM_PF=0: gemm_r_kernel as before
        static const bool pf = [] { const char* v = std::getenv("STRATA_DF2_GEMM_PF"); return v == nullptr || v[0] != '0'; }();
        if (pf && n_in == 2048) { gemm_rp_kernel<4, 1, 4, 2><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, ncols); check("gemm_rp"); return; }
        if (pf && n_in == 6144) { gemm_rp_kernel<4, 1, 12, DF2_PF6144><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, ncols); check("gemm_rp"); return; }
        if (n_in >= 8192) gemm_r_kernel<4, 2><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
        else gemm_r_kernel<4, 1><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
        check("gemm_r");
        return;
    }
#endif
    const int variant = g_gemm_variant != 0 ? g_gemm_variant : (rows % 32 == 0 ? 1 : 2);
    switch (variant) {
        case 3: gemm8_kernel<2, false><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 4: gemm8_kernel<1, true, 2><<<rows / 8, 32, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 5: gemm8_kernel<2, true, 1><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 6: gemm8_kernel<2, true, 4><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 7: gemm8_kernel<4, true, 4><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 8: gemm8_kernel<8, true, 2><<<rows / 64, 256, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 9: gemm8_kernel<4, false><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 2: gemm8_kernel<2, true><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: gemm8_kernel<4, true><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    }
    check("gemm8");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    quant_rows_kernel<<<dim3((K / 32 + 7) / 8, ncols), 256, 0, (cudaStream_t) stream>>>(x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    rms_quant_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream
#if __has_include("strata/core/geometry_selected.hpp")
                    , int slot_rows
#endif
                    ) {
    conv_quant_kernel<<<dim3((H / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd
#if __has_include("strata/core/geometry_selected.hpp")
        , slot_rows
#endif
    );
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    // [claude 12-24] two blocks a wave; four where two would launch exactly 3,072 waves: a launch that fills the card's wave slots once (96 WGP x 32) takes
    // 12 us, every other size 3.0 to 6 (harness ms-20261214/harness/actw2.cpp: 6,144 values, one block a wave: 12 rows 3.3, 16 rows 12.1, 20 rows 3.8 us)
    const int g2 = (I / 64 + 7) / 8 * rows;
    if (g2 * 8 == 3072) swiglu_quant_w_kernel<4><<<dim3((I / 128 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(gate, up, I, static_cast<int8_t*>(xq), xd);
    else swiglu_quant_w_kernel<2><<<dim3((I / 64 + 7) / 8, rows), 256, 0, (cudaStream_t) stream>>>(gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    topk_part_kernel<<<dim3(rows, kDf2TopBlocks), 256, 0, (cudaStream_t) stream>>>(logits, n, cval, cidx);
    check("topk_part");
    topk_merge_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(cval, cidx, idx_map, val, tok);
    check("topk_merge");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-23] the batched round's context rows: quant_rows_kernel with every row at its own address, kv_ring_kernel with every row in its
// slot's ring (`rows` / `rings`: device tables, one entry a row / a slot)
namespace {
__global__ void quant_rows_at_kernel(const Df2CtxRow* __restrict__ rows, int K, int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(reinterpret_cast<const float*>(rows[col].taps)[blk * 32 + lane], blk, col, K, xq, xd);
}
__global__ void kv_ring_at_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const Df2CtxRow* __restrict__ rows,
                                  const unsigned long long* __restrict__ rings, const float* __restrict__ table, int slots, int heads, float eps) { STRATA_KACQ();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const size_t at = ((size_t) h * slots + (int) (rows[r].pos % slots)) * HD + d;
    reinterpret_cast<float*>(rings[rows[r].slot])[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    reinterpret_cast<float*>(rings[kDf2BatchSlots + rows[r].slot])[at] = vin[((size_t) r * heads + h) * HD + d];
}
}  // namespace
void df2_quant_rows_at(const Df2CtxRow* rows, int K, int ncols, void* xq, float* xd, void* stream) {
    quant_rows_at_kernel<<<dim3((K / 32 + 7) / 8, ncols), 256, 0, (cudaStream_t) stream>>>(rows, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows_at");
}
void df2_kv_ring_at(const float* kin, const float* vin, const float* gk, const Df2CtxRow* rows, const unsigned long long* rings, const float* table, int slots,
                    int nrows, int heads, float eps, void* stream) {
    kv_ring_at_kernel<<<dim3(nrows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, rows, rings, table, slots, heads, eps);
    check("kv_ring_at");
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
void df2_pick_slots(const Df2PickSlots& z, int slots, void* stream, void (*before_select)(void*), void* arg) {
    if (slots < 1 || slots > kDf2BatchSlots || z.rank != 256 || z.rows < 1) throw std::invalid_argument("df2_pick_slots: shape");
    for (int i = 0; i < slots; ++i)
        if ((z.n[i] + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_pick_slots: too many logits per row");
    cudaStream_t cs = (cudaStream_t) stream;
    topk_part_slots_kernel<<<dim3(z.rows, kDf2TopBlocks, slots), 256, 0, cs>>>(z);
    topk_merge_slots_kernel<<<dim3(z.rows, slots), 256, 0, cs>>>(z);
    if (before_select != nullptr) { (void) cudaStreamQuery(cs); before_select(arg); }
    select_slots_kernel<<<slots, 256, 0, cs>>>(z);
    check("pick_slots");
}
#endif

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4tp2: the draft head split over a tensor-parallel pair (core/dflash2.cpp set_head_peer).  Compiled into a selected-geometry
// build only, so the Flash-Next build's code objects are unchanged.  Both kernels are topk_part_kernel / topk_merge_kernel with the
// blocks' logits read from a slice and the partials of the two cards read from two buffers: the same candidates, the same order, the
// same tie-break, so the picks equal df2_topk's over the whole row.
namespace {
__device__ __forceinline__ void topk_part_range_body(const float* __restrict__ logits, int64_t ld, int n, int blk0, float* __restrict__ cval,
                                       int32_t* __restrict__ cidx) { STRATA_KACQ();
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int row = blockIdx.x, blk = blk0 + (int) blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    const float* src = logits + (size_t) row * (size_t) ld + (size_t) (c0 - blk0 * cs);
    for (int i = tid; i < cs; i += 256) vals[i] = (c0 + i < c1) ? src[i] : -INFINITY;
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < cs; i += 256)
            if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void topk_merge2_body(const float* __restrict__ cval_a, const int32_t* __restrict__ cidx_a, const float* cval_b,
                                   const int32_t* cidx_b, int split, const int32_t* __restrict__ idx_map, float* __restrict__ val,
                                   int32_t* __restrict__ tok) { STRATA_KACQ();
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) {
        const bool b = i / kDf2TopK >= split;   // block i / kDf2TopK's partials: the other card's from `split` on
        const size_t o = (size_t) row * NC + i;
        sv[i] = b ? ((const volatile float*) cval_b)[o] : cval_a[o];
        si[i] = b ? ((const volatile int32_t*) cidx_b)[o] : cidx_a[o];
    }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) { si[p] = -1; }
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}
__global__ void topk_part_range_kernel(const float* __restrict__ logits, int64_t ld, int n, int blk0, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    topk_part_range_body(logits, ld, n, blk0, cval, cidx);
}
__global__ void topk_merge2_kernel(const float* __restrict__ cval_a, const int32_t* __restrict__ cidx_a, const float* cval_b, const int32_t* cidx_b, int split,
                                   const int32_t* __restrict__ idx_map, float* __restrict__ val, int32_t* __restrict__ tok) {
    topk_merge2_body(cval_a, cidx_a, cval_b, cidx_b, split, idx_map, val, tok);
}
// [claude 12-25] the same two over a round's slots in one launch each
__global__ void topk_part_range_slots_kernel(const float* __restrict__ logits, int64_t slot_stride, int64_t ld, int n, int blk0,
                                             uint32_t* scratch0, int64_t scratch_stride, int rows) {
    const int i = blockIdx.z;
    uint32_t* sc = scratch0 + (size_t) i * (size_t) scratch_stride;
    topk_part_range_body(logits + (size_t) i * (size_t) slot_stride, ld, n, blk0, reinterpret_cast<float*>(sc), reinterpret_cast<int32_t*>(sc + (size_t) rows * kDf2TopBlocks * kDf2TopK));
}
__global__ void topk_merge2_slots_kernel(const Df2PickSlots z, const uint32_t* own, int64_t own_stride, const uint32_t* peer, int64_t peer_stride, int split) {
    const int i = blockIdx.y;
    const size_t half = (size_t) z.rows * kDf2TopBlocks * kDf2TopK;
    const uint32_t *a = own + (size_t) i * (size_t) own_stride, *b = peer + (size_t) i * (size_t) peer_stride;
    topk_merge2_body(reinterpret_cast<const float*>(a), reinterpret_cast<const int32_t*>(a + half), reinterpret_cast<const float*>(b),
                     reinterpret_cast<const int32_t*>(b + half), split, z.idx_map, z.val[i], z.tok[i]);
}
}  // namespace

void df2_topk_part_range_slots(const float* logits, int64_t slot_stride, int64_t ld, int n, int blk0, int nblk, int rows, int slots, uint32_t* scratch,
                               int64_t scratch_stride, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX || blk0 < 0 || nblk < 1 || blk0 + nblk > kDf2TopBlocks || slots < 1)
        throw std::invalid_argument("df2_topk_part_range_slots: shape");
    topk_part_range_slots_kernel<<<dim3(rows, nblk, slots), 256, 0, (cudaStream_t) stream>>>(logits, slot_stride, ld, n, blk0, scratch, scratch_stride, rows);
    check("topk_part_range_slots");
}

void df2_pick_slots_split(const Df2PickSlots& z, int slots, const uint32_t* own, int64_t own_stride, const uint32_t* peer, int64_t peer_stride, int split, void* stream,
                          void (*before_select)(void*), void* arg) {
    if (slots < 1 || slots > kDf2BatchSlots || z.rank != 256 || z.rows < 1) throw std::invalid_argument("df2_pick_slots_split: shape");
    cudaStream_t cs = (cudaStream_t) stream;
    topk_merge2_slots_kernel<<<dim3(z.rows, slots), 256, 0, cs>>>(z, own, own_stride, peer, peer_stride, split);
    if (before_select != nullptr) { (void) cudaStreamQuery(cs); before_select(arg); }
    select_slots_kernel<<<slots, 256, 0, cs>>>(z);
    check("pick_slots_split");
}

void df2_topk_part_range(const float* logits, int64_t ld, int n, int blk0, int nblk, int rows, uint32_t* scratch, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk_part_range: too many logits per row");
    if (blk0 < 0 || nblk < 1 || blk0 + nblk > kDf2TopBlocks) throw std::invalid_argument("df2_topk_part_range: block range");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    topk_part_range_kernel<<<dim3(rows, nblk), 256, 0, (cudaStream_t) stream>>>(logits, ld, n, blk0, cval, cidx);
    check("topk_part_range");
}

void df2_topk_merge2(const uint32_t* scratch_a, const uint32_t* scratch_b, int split, const int32_t* idx_map, int rows, float* val, int32_t* tok,
                     void* stream) {
    const size_t half = (size_t) rows * kDf2TopBlocks * kDf2TopK;
    topk_merge2_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float*>(scratch_a), reinterpret_cast<const int32_t*>(scratch_a + half),
                                                                reinterpret_cast<const float*>(scratch_b), reinterpret_cast<const int32_t*>(scratch_b + half),
                                                                split, idx_map, val, tok);
    check("topk_merge2");
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4dfuse: the drafter's Q8 GEMMs with the elementwise step that follows them (selected-geometry builds only).  Every GEMM row is
// gemm_r_rows<1> (gemm8_kernel's arithmetic); every epilogue is its standalone kernel's arithmetic on the same values, so the results are
// bitwise those of the separate launches.  The epilogue's inputs come from other blocks of the launch: each block counts itself on a unit
// counter after its stores, and the block that completes a unit runs that unit's epilogue (no block waits for another), then zeroes the
// counter for the next launch.  The GEMM's input xq_in and the epilogue's output xq_out must not overlap (other blocks still read xq_in).
namespace {

// the block's arrival on cnt: true in every thread of the block that completed the unit (count reached `need`); that block also resets it
__device__ __forceinline__ bool df2_last_block(uint32_t* cnt, uint32_t need) {
    __shared__ uint32_t s_last;
    __threadfence();   // this block's stores (every thread's) before the count
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t done = atomicAdd(cnt, 1u) + 1u;
        s_last = done == need ? 1u : 0u;
        if (done == need) *cnt = 0u;   // the next launch (stream-ordered after this one) starts from 0
    }
    __syncthreads();
    const bool last = s_last != 0u;
    if (last) __threadfence();   // every thread's acquire: the other blocks' stores
    return last;
}

// norm_rope_qk_kernel / kv_ring_kernel's (row, head) computation with one warp (4 dims a lane, d = lane + 32 k): the same sums (each
// 32-dim part's butterfly as lane 0 has it, then red[0] + red[1] + red[2] + red[3]) and the same rotation, so bitwise the same
__device__ __forceinline__ void df2_norm_rope_warp(const float* __restrict__ in, const float* __restrict__ gamma, const float* __restrict__ table, int r, float eps,
                                                   float (&res)[4]) {
    constexpr int HD = kDf2Hd;
    const int lane = threadIdx.x & 31;
    float x[4], red[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // the reference's code: fma(x, x, x^2 of lane ^ 16), then the 8 / 4 / 2 / 1 butterfly adds
        x[k] = in[lane + 32 * k];
        float ss = fmaf(x[k], x[k], __shfl_xor_sync(0xffffffffu, x[k] * x[k], 16));
        for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        red[k] = __shfl_sync(0xffffffffu, ss, 0);
    }
    const float rs = rsqrtf(fmaf(((red[0] + red[1]) + red[2]) + red[3], 1.0f / (float) HD, eps));   // the reference's v_fmamk
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = x[k] * rs * gamma[lane + 32 * k];
#pragma unroll
    for (int k = 0; k < 4; ++k) {   // the reference's c * v, then one fma with the partner
        const int i = lane + 32 * (k & 1);
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        const float vc = v[k] * c;
        res[k] = k < 2 ? fmaf(-v[k + 2], sn, vc) : fmaf(v[k - 2], sn, vc);
    }
}

// akp / mkp (rows: [2 taps][groups] prepare, then [2][groups] finish) + conv_quant_kernel.  Blocks [0, H / 32): the 4 prepare rows of quant
// block j (groups 2j, 2j + 1 of both taps; group 16), then the convolution of its 32 channels for the 8 rows; the rest: 4 finish rows each.
__global__ void __launch_bounds__(128) gemm_conv_quant_kernel(Df2Seg sg, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in,
                                                              const float* __restrict__ x, const float* __restrict__ base, int H, int group,
                                                              int8_t* __restrict__ xq, float* __restrict__ xd) { STRATA_KACQ();
    __shared__ float sdyn[4 * 8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nq = H / 32;
    const int j = blockIdx.x;
    const int row = j < nq ? (warp >> 1) * groups + 2 * j + (warp & 1) : 2 * groups + (j - nq) * 4 + warp;
    gemm_r_rows<1>(sg, row & ~7, row & 7, lane, xq_in, xd_in, n_in, 8, j < nq ? sdyn + warp * 8 : nullptr);
    if (j >= nq) return;
    __syncthreads();
    const int c = j * 32 + lane;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
        const int b = warp + bb * 4;
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + sdyn[(o * 2 + (lane >> 4)) * 8 + b];
            acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
        }
        quant_block(acc, j, b, H, xq, xd);
    }
}

// gate / up + swiglu_quant_kernel: unit = 32-channel quant block (16 blocks: 8 of gate rows, 8 of up rows)
__global__ void __launch_bounds__(128) gemm_swiglu_quant_kernel(Df2Segs segs, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in, int I,
                                                                uint32_t* __restrict__ cnt, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;   // over gate then up
    const int si = row >= I ? 1 : 0;
    const Df2Seg sg = segs.s[si];
    const int r = row - si * I;
    gemm_r_rows<1>(sg, r & ~7, r & 7, lane, xq_in, xd_in, n_in, 8, nullptr);
    const int unit = (blockIdx.x * 4 - si * I) / 32;
    if (!df2_last_block(cnt + unit, 16u)) return;
    const float* gate = segs.s[0].y;
    const float* up = segs.s[1].y;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
        const int b = warp + bb * 4;
        const size_t i = (size_t) b * I + unit * 32 + lane;
        const float g = gate[i];
        quant_block(g / (1.0f + __expf(-g)) * up[i], unit, b, I, xq, xd);
    }
}

// q / k / v + norm_rope_qk_kernel: unit = a q or k head (32 blocks of 4 rows); v rows have no epilogue
__global__ void __launch_bounds__(128) gemm_qkv_norm_rope_kernel(Df2Segs segs, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in,
                                                                 const float* __restrict__ gq, const float* __restrict__ gk, const float* __restrict__ table,
                                                                 float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps,
                                                                 uint32_t* __restrict__ cnt) { STRATA_KACQ();
    constexpr int HD = kDf2Hd;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_b = blockIdx.x * 4;
    int si = 0;
    while (si + 1 < segs.n && row_b >= segs.s[si + 1].row0) ++si;
    const Df2Seg sg = segs.s[si];
    const int r0 = row_b - sg.row0 + warp;
    gemm_r_rows<1>(sg, r0 & ~7, r0 & 7, lane, xq_in, xd_in, n_in, 8, nullptr);
    if (si == 2) return;
    const int h = (row_b - sg.row0) / HD, hh = si == 0 ? h : q_heads + h;
    if (!df2_last_block(cnt + hh, (uint32_t) (HD / 4))) return;
    // norm_rope_qk_kernel's (r, hh) for the 8 rows: a warp a row
    const bool isq = si == 0;
    const int heads = isq ? q_heads : k_heads;
    float* out = isq ? qo : ko;
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
        const int r = warp + 4 * bb;
        float res[4];
        df2_norm_rope_warp(sg.y + ((size_t) r * heads + h) * HD, isq ? gq : gk, table, r, eps, res);
#pragma unroll
        for (int k = 0; k < 4; ++k) out[((size_t) r * heads + h) * HD + lane + 32 * k] = res[k];
    }
}

// the context's k / v + kv_ring_kernel: unit = a K/V head (its 32 k blocks and 32 v blocks); rows r < ncols
__global__ void __launch_bounds__(128) gemm_kv_ring_kernel(Df2Segs segs, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in, int ncols,
                                                           const float* __restrict__ gk, const int32_t* __restrict__ pos, const float* __restrict__ table,
                                                           float* __restrict__ kring, float* __restrict__ vring, int slots, int heads, float eps,
                                                           uint32_t* __restrict__ cnt) { STRATA_KACQ();
    constexpr int HD = kDf2Hd;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_b = blockIdx.x * 4;
    const int si = row_b >= segs.s[1].row0 ? 1 : 0;
    const Df2Seg sg = segs.s[si];
    const int r0 = row_b - sg.row0 + warp;
    gemm_r_rows<1>(sg, r0 & ~7, r0 & 7, lane, xq_in, xd_in, n_in, ncols, nullptr);
    const int h = (row_b - sg.row0) / HD;
    if (!df2_last_block(cnt + h, (uint32_t) (2 * HD / 4))) return;
    const float* kin = segs.s[0].y;
    const float* vin = segs.s[1].y;
    for (int r = warp; r < ncols; r += 4) {
        float res[4];
        df2_norm_rope_warp(kin + ((size_t) r * heads + h) * HD, gk, table, r, eps, res);
        const int slot = (int) (pos[r] % slots);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const size_t at = ((size_t) h * slots + slot) * HD + lane + 32 * k;
            kring[at] = res[k];
            vring[at] = vin[((size_t) r * heads + h) * HD + lane + 32 * k];
        }
    }
}

Df2Seg df2_seg(const Df2Mat& m, int n_in, int row0) {
    const int8_t* q = static_cast<const int8_t*>(m.w);
    return Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) m.n_out * n_in), m.y, m.n_out, row0};
}
}  // namespace

bool df2_fused_supported(int n_in, int H, int group, int I) {
    return n_in % 512 == 0 && group == 16 && H % 32 == 0 && I % 32 == 0;
}

void df2_gemm_conv_quant(const Df2Mat& m, const void* xq_in, const float* xd_in, int n_in, const float* x, const float* base, int H, int group, void* xq,
                         float* xd, void* stream) {
    if (group != 16 || m.n_out != 4 * (H / group) || H % 32 != 0 || n_in % 512 != 0) throw std::invalid_argument("df2_gemm_conv_quant: shape");
    const int nq = H / 32, nfin = 2 * (H / group) / 4;
    gemm_conv_quant_kernel<<<nq + nfin, 128, 0, (cudaStream_t) stream>>>(df2_seg(m, n_in, 0), static_cast<const int8_t*>(xq_in), xd_in, n_in, x, base, H, group,
                                                                         static_cast<int8_t*>(xq), xd);
    check("gemm_conv_quant");
}

void df2_gemm_swiglu_quant(const Df2Mat& gate, const Df2Mat& up, const void* xq_in, const float* xd_in, int n_in, uint32_t* cnt, void* xq, float* xd,
                           void* stream) {
    const int I = gate.n_out;
    if (up.n_out != I || I % 32 != 0 || n_in % 512 != 0) throw std::invalid_argument("df2_gemm_swiglu_quant: shape");
    Df2Segs segs;
    segs.n = 2;
    segs.s[0] = df2_seg(gate, n_in, 0);
    segs.s[1] = df2_seg(up, n_in, I);
    gemm_swiglu_quant_kernel<<<2 * I / 4, 128, 0, (cudaStream_t) stream>>>(segs, static_cast<const int8_t*>(xq_in), xd_in, n_in, I, cnt, static_cast<int8_t*>(xq),
                                                                           xd);
    check("gemm_swiglu_quant");
}

void df2_gemm_qkv_norm_rope(const Df2Mat& q, const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, const float* gq, const float* gk,
                            const float* table, float* qo, float* ko, float eps, uint32_t* cnt, void* stream) {
    const int q_heads = q.n_out / kDf2Hd, k_heads = k.n_out / kDf2Hd;
    if (q.n_out % kDf2Hd != 0 || k.n_out % kDf2Hd != 0 || v.n_out != k.n_out || n_in % 512 != 0) throw std::invalid_argument("df2_gemm_qkv_norm_rope: shape");
    Df2Segs segs;
    segs.n = 3;
    segs.s[0] = df2_seg(q, n_in, 0);
    segs.s[1] = df2_seg(k, n_in, q.n_out);
    segs.s[2] = df2_seg(v, n_in, q.n_out + k.n_out);
    const int rows = q.n_out + k.n_out + v.n_out;
    gemm_qkv_norm_rope_kernel<<<rows / 4, 128, 0, (cudaStream_t) stream>>>(segs, static_cast<const int8_t*>(xq_in), xd_in, n_in, gq, gk, table, qo, ko, q_heads,
                                                                           k_heads, eps, cnt);
    check("gemm_qkv_norm_rope");
}

void df2_gemm_kv_ring(const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, int ncols, const float* gk, const int32_t* pos,
                      const float* table, float* kring, float* vring, int slots, float eps, uint32_t* cnt, void* stream) {
    const int heads = k.n_out / kDf2Hd;
    if (k.n_out % kDf2Hd != 0 || v.n_out != k.n_out || n_in % 512 != 0 || ncols < 1 || ncols > 8) throw std::invalid_argument("df2_gemm_kv_ring: shape");
    Df2Segs segs;
    segs.n = 2;
    segs.s[0] = df2_seg(k, n_in, 0);
    segs.s[1] = df2_seg(v, n_in, k.n_out);
    gemm_kv_ring_kernel<<<2 * k.n_out / 4, 128, 0, (cudaStream_t) stream>>>(segs, static_cast<const int8_t*>(xq_in), xd_in, n_in, ncols, gk, pos, table, kring, vring,
                                                                            slots, heads, eps, cnt);
    check("gemm_kv_ring");
}
#endif


#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] multi-stream G4b: the draft head for every batch slot's rows in ONE pass over its Q8_0 weights (S slots x 7 rows,
// up to 32 columns) instead of one native_mmvq per slot (each reading the whole 415 MiB head).  A lane owns one head row; the
// columns' q8_1 blocks are wave-uniform (scalar loads).  Per 32-block: sumi (dp4a) * d_w * d_x, native_mmvq's Q8_0 x q8_1 terms;
// the sum order differs from native_mmvq's, so logits can differ in the last bits - drafts only steer speed, the target verifies.
namespace {
struct Df2Q80 { half d; int8_t qs[32]; };
struct Df2Q81 { half2 ds; int8_t qs[32]; };
template <int NC>
__global__ void __launch_bounds__(128) df2_head_wide_kernel(const Df2Q80* __restrict__ w, const uint8_t* __restrict__ x0,
                                                            int64_t xgs, uint8_t* __restrict__ y0, int64_t ygs, int64_t ld_y,
                                                            int rows, int nb, int ncols, int cpg) {
    const int r = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (r >= rows) return;
    // two 34-byte blocks are 68 bytes = 17 aligned dwords (a row is nb * 34 bytes, nb even): dword loads, not byte loads
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(w) + (int64_t) r * nb * 34);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int bp = 0; bp < nb; bp += 2) {
        uint32_t u[17];
#pragma unroll
        for (int i = 0; i < 17; ++i) u[i] = wr[(bp / 2) * 17 + i];
        int wq0[8], wq1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { wq0[i] = (int) ((u[i] >> 16) | (u[i + 1] << 16)); wq1[i] = (int) u[9 + i]; }
        const float d0 = __half2float(__ushort_as_half((unsigned short) (u[0] & 0xffffu)));
        const float d1 = __half2float(__ushort_as_half((unsigned short) (u[8] >> 16)));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c >= ncols) break;
            const Df2Q81* xc = reinterpret_cast<const Df2Q81*>(x0 + (int64_t) (c / cpg) * xgs) + (int64_t) (c % cpg) * nb;
            const Df2Q81& xa = xc[bp];
            const Df2Q81& xb = xc[bp + 1];
            const int* xq0 = reinterpret_cast<const int*>(xa.qs);
            const int* xq1 = reinterpret_cast<const int*>(xb.qs);
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { s0 = STRATA_DP4A(wq0[i], xq0[i], s0); s1 = STRATA_DP4A(wq1[i], xq1[i], s1); }
            acc[c] += (float) s0 * d0 * __low2float(xa.ds);
            acc[c] += (float) s1 * d1 * __low2float(xb.ds);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < ncols) reinterpret_cast<float*>(y0 + (int64_t) (c / cpg) * ygs)[(int64_t) (c % cpg) * ld_y + r] = acc[c];
}
}  // namespace

namespace {
// [claude 12-15] the wide drafter head on gfx11 matrix cores (v_wmma_i32_16x16x16_iu8): a wave = 16 head rows x CT tiles of 16 columns,
// the weights read once for every column (the dp4a kernel above made passes of at most 32 columns).  Harness headw (200000 x 2048 Q8_0):
// 7 cols 0.74 -> 0.67 ms, 28 cols 1.03 -> 0.75, 56 cols 2.07 -> 1.27; argmax the same, max abs diff 4e-5 of 85 (drafts only steer)
typedef int df2h_i4 __attribute__((ext_vector_type(4)));
typedef int df2h_i8 __attribute__((ext_vector_type(8)));
// a wave = 16 head rows x CT tiles of 16 columns; 4 Q8_0 blocks (136 bytes, 8-byte aligned when the block index is a multiple of 4) a step
// CH column halves: CH waves of a workgroup share the same 16 rows (the second read of the weights comes from the cache), each CT tiles
template <int CT, int CH>
__global__ void __launch_bounds__(128) head_wmma_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x0, int64_t xgs,
                                                        uint8_t* __restrict__ y0, int64_t ygs, int64_t ld_y, int rows, int nb, int ncols, int cpg,
                                                        unsigned full_mask, int64_t ld_full, int rows_part) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int l = threadIdx.x & 31, r16 = l & 15, hi = l >> 4;
    const int wv = threadIdx.x >> 5, c0 = (wv % CH) * CT * 16;
    const int row0 = (blockIdx.x * (4 / CH) + wv / CH) * 16;
    if (row0 >= rows) return;
    const int row = row0 + r16 < rows ? row0 + r16 : rows - 1;
    const uint2* wr = reinterpret_cast<const uint2*>(w + (size_t) row * nb * 34);
    const uint8_t* xc[CT];
    bool cv[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        const int c = c0 + t * 16 + r16;
        cv[t] = c < ncols;
        const int cc = cv[t] ? c : 0;
        xc[t] = x0 + (int64_t) (cc / cpg) * xgs + (int64_t) (cc % cpg) * nb * 36;
    }
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    for (int b4 = 0; b4 < nb; b4 += 4) {
        uint32_t u[35];
#pragma unroll
        for (int k = 0; k < 17; ++k) { const uint2 v = wr[b4 / 4 * 17 + k]; u[2 * k] = v.x; u[2 * k + 1] = v.y; }
        u[34] = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __builtin_amdgcn_sched_barrier(0);
            // block j: d at byte 34j, qs at 34j+2 .. 34j+33
            const int o = 34 * j + 2, wo = o / 4, sh = o % 4;   // sh is 2 (j even) or 0 (j odd)
            int q[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = sh == 0 ? (int) u[wo + k] : (int) __builtin_amdgcn_alignbyte(u[wo + k + 1], u[wo + k], 2);
            const uint32_t dword = u[(34 * j) / 4];
            const uint16_t dbits = (uint16_t) (((34 * j) % 4) == 0 ? dword & 0xffff : dword >> 16);
            __half_raw hr; hr.x = dbits;
            const float dme = __half2float(__half(hr));
            const df2h_i4 A0 = df2h_i4{q[0], q[1], q[2], q[3]}, A1 = df2h_i4{q[4], q[5], q[6], q[7]};
            float dw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw[i] = __shfl(dme, 2 * i + hi, 32);
            const int blk = b4 + j;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int* xp = reinterpret_cast<const int*>(xc[t] + (size_t) blk * 36);
                const df2h_i4 B0 = df2h_i4{xp[1], xp[2], xp[3], xp[4]}, B1 = df2h_i4{xp[5], xp[6], xp[7], xp[8]};
                const float dx = cv[t] ? __low2float(*reinterpret_cast<const __half2*>(xp)) : 0.0f;
                df2h_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B0, df2h_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
                D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, D, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(dw[i] * dx, (float) D[i], acc[t][i]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!cv[t]) continue;
        const int c = c0 + t * 16 + r16;
        const bool full = (full_mask >> (c / cpg)) & 1u;   // a whole-head group: every row, its own pitch
        const int lim = full ? rows : rows_part;
        float* yc = reinterpret_cast<float*>(y0 + (int64_t) (c / cpg) * ygs) + (int64_t) (c % cpg) * (full ? ld_full : ld_y);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int r = row0 + 2 * i + hi; if (r < lim) yc[r] = acc[t][i]; }
    }
#endif
}
template <int CT, int CH>
__global__ void __launch_bounds__(128) head_w2_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x0, int64_t xgs,
                                                        uint8_t* __restrict__ y0, int64_t ygs, int64_t ld_y, int rows, int nb, int ncols, int cpg,
                                                        unsigned full_mask, int64_t ld_full, int rows_part) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int l = threadIdx.x & 31, r16 = l & 15, hi = l >> 4;
    const int wv = threadIdx.x >> 5, c0 = (wv % CH) * CT * 16;
    const int row0 = (blockIdx.x * (4 / CH) + wv / CH) * 16;
    if (row0 >= rows) return;
    const int row = row0 + r16 < rows ? row0 + r16 : rows - 1;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w + (size_t) row * nb * 34);
    const uint8_t* xc[CT];
    bool cv[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        const int c = c0 + t * 16 + r16;
        cv[t] = c < ncols;
        const int cc = cv[t] ? c : 0;
        xc[t] = x0 + (int64_t) (cc / cpg) * xgs + (int64_t) (cc % cpg) * nb * 36;
    }
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
#pragma unroll 2
    for (int b4 = 0; b4 < nb; b4 += 2) {
        uint32_t u[18];
#pragma unroll
        for (int k = 0; k < 17; ++k) u[k] = wr[b4 / 2 * 17 + k];
        u[17] = 0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            // block j: d at byte 34j, qs at 34j+2 .. 34j+33
            const int o = 34 * j + 2, wo = o / 4, sh = o % 4;   // sh is 2 (j even) or 0 (j odd)
            int q[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) q[k] = sh == 0 ? (int) u[wo + k] : (int) __builtin_amdgcn_alignbyte(u[wo + k + 1], u[wo + k], 2);
            const uint32_t dword = u[(34 * j) / 4];
            const uint16_t dbits = (uint16_t) (((34 * j) % 4) == 0 ? dword & 0xffff : dword >> 16);
            __half_raw hr; hr.x = dbits;
            const float dme = __half2float(__half(hr));
            const df2h_i4 A0 = df2h_i4{q[0], q[1], q[2], q[3]}, A1 = df2h_i4{q[4], q[5], q[6], q[7]};
            float dw[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dw[i] = __shfl(dme, 2 * i + hi, 32);
            const int blk = b4 + j;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int* xp = reinterpret_cast<const int*>(xc[t] + (size_t) blk * 36);
                const df2h_i4 B0 = df2h_i4{xp[1], xp[2], xp[3], xp[4]}, B1 = df2h_i4{xp[5], xp[6], xp[7], xp[8]};
                const float dx = cv[t] ? __low2float(*reinterpret_cast<const __half2*>(xp)) : 0.0f;
                df2h_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B0, df2h_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
                D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, D, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(dw[i] * dx, (float) D[i], acc[t][i]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!cv[t]) continue;
        const int c = c0 + t * 16 + r16;
        const bool full = (full_mask >> (c / cpg)) & 1u;   // a whole-head group: every row, its own pitch
        const int lim = full ? rows : rows_part;
        float* yc = reinterpret_cast<float*>(y0 + (int64_t) (c / cpg) * ygs) + (int64_t) (c % cpg) * (full ? ld_full : ld_y);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int r = row0 + 2 * i + hi; if (r < lim) yc[r] = acc[t][i]; }
    }
#endif
}
bool head_wmma_gfx11() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_WMMA");
        if (e != nullptr && e[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return on;
}
}  // namespace

bool df2_head_wide_mixed(const void* w_q80, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_part, int rows,
                         int n_in, int groups, int cols_per_group, unsigned full_mask, int64_t ld_full, int rows_part, void* stream) {
    const int ncols = groups * cols_per_group;
    if (!head_wmma_gfx11() || ncols < 1 || ncols > 64 || groups > 32 || rows <= 0 || n_in % 128 != 0 || cols_per_group < 1 || rows_part > rows) return false;
    const int nb = n_in / 32;
    const auto* w = static_cast<const uint8_t*>(w_q80);
    const auto* x = static_cast<const uint8_t*>(x0);
    auto* y = reinterpret_cast<uint8_t*>(y0);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned g = (unsigned) ((rows + 63) / 64);
    if (ncols <= 16) head_wmma_kernel<1, 1><<<g, 128, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_part, rows, nb, ncols, cols_per_group, full_mask, ld_full, rows_part);
    else if (ncols <= 32) head_wmma_kernel<2, 1><<<g, 128, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_part, rows, nb, ncols, cols_per_group, full_mask, ld_full, rows_part);
    else head_w2_kernel<4, 1><<<g, 128, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_part, rows, nb, ncols, cols_per_group, full_mask, ld_full, rows_part);
    check("df2_head_wmma");
    return true;
}

void df2_head_wide(const void* w_q80, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_y, int rows,
                   int n_in, int groups, int cols_per_group, void* stream) {
    const int ncols = groups * cols_per_group;
    if (head_wmma_gfx11() && ncols >= 1 && ncols <= 64 && rows > 0 && n_in % 128 == 0 && cols_per_group >= 1) {
        if (df2_head_wide_mixed(w_q80, x0, x_group_bytes, y0, y_group_bytes, ld_y, rows, n_in, groups, cols_per_group, 0u, 0, rows, stream)) return;
    }
    // [claude 12-15] more than 32 columns (5+ slots of 7 drafts): passes over at most 32 columns' worth of whole groups (each
    // column its own dot products: the same values)
    if (ncols > 32 && cols_per_group >= 1 && cols_per_group <= 32) {
        const int per = 32 / cols_per_group;
        for (int g0 = 0; g0 < groups; g0 += per)
            df2_head_wide(w_q80, static_cast<const uint8_t*>(x0) + (size_t) g0 * (size_t) x_group_bytes, x_group_bytes,
                          reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(y0) + (size_t) g0 * (size_t) y_group_bytes), y_group_bytes, ld_y,
                          rows, n_in, groups - g0 < per ? groups - g0 : per, cols_per_group, stream);
        return;
    }
    if (rows <= 0 || n_in <= 0 || n_in % 64 != 0 || cols_per_group < 1 || ncols < 1 || ncols > 32 || ld_y < rows)
        throw std::invalid_argument("df2_head_wide: bad shape");
    const dim3 g((unsigned) ((rows + 127) / 128)), b(128);
    const auto* w = static_cast<const Df2Q80*>(w_q80);
    const auto* x = static_cast<const uint8_t*>(x0);
    auto* y = reinterpret_cast<uint8_t*>(y0);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int nb = n_in / 32;
    if (ncols <= 8) df2_head_wide_kernel<8><<<g, b, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_y, rows, nb, ncols, cols_per_group);
    else if (ncols <= 16) df2_head_wide_kernel<16><<<g, b, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_y, rows, nb, ncols, cols_per_group);
    else df2_head_wide_kernel<32><<<g, b, 0, cs>>>(w, x, x_group_bytes, y, y_group_bytes, ld_y, rows, nb, ncols, cols_per_group);
    check("df2_head_wide");
}
// [claude 12-23] the wide drafter head over a Q6_K head (type 14: UD-IQ4_XS, UD-Q4_K_XL), gfx11 matrix cores: a wave = 16 head rows x CT
// tiles of 16 columns, the weights read once for every slot.  A Q6_K block = 256 values: ql 128 bytes, qh 64, 16 int8 scales, half d (210
// bytes); a scale covers 16 values = one 16x16x16 pass, so each pass takes its own scale.  Drafts only steer speed, the target verifies.
namespace {
typedef uint32_t df2h_u4a __attribute__((ext_vector_type(4), aligned(4)));
template <int CT>
__global__ void __launch_bounds__(128) head_q6k_wmma_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x0, int64_t xgs,
                                                            uint8_t* __restrict__ y0, int64_t ygs, int64_t ld_y, int rows, int nsb, int ncols, int cpg,
                                                            unsigned full_mask, int64_t ld_full, int rows_part) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int l = threadIdx.x & 31, r16 = l & 15, hi = l >> 4;
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
    if (row0 >= rows) return;
    const int row = row0 + r16 < rows ? row0 + r16 : rows - 1;
    const uint8_t* wrow = w + (size_t) row * nsb * 210;
    const uint8_t* xc[CT];
    bool cv[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        const int c = t * 16 + r16;
        cv[t] = c < ncols;
        const int cc = cv[t] ? c : 0;
        xc[t] = x0 + (int64_t) (cc / cpg) * xgs + (int64_t) (cc % cpg) * nsb * 8 * 36;
    }
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        // a block starts 2 bytes into a dword when its index is odd (nsb even: a row starts on a dword): the 53 dwords that hold it are
        // read as they lie, 16 bytes a load, and shifted by 0 or 2 bytes
        const int odd = sb & 1, sh = 2 * odd;
        const uint32_t* b = reinterpret_cast<const uint32_t*>(wrow + (size_t) sb * 210 - 2 * odd);
        uint32_t u[53];
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            const df2h_u4a v = *reinterpret_cast<const df2h_u4a*>(b + 4 * k);
            u[4 * k] = v[0]; u[4 * k + 1] = v[1]; u[4 * k + 2] = v[2]; u[4 * k + 3] = v[3];
        }
        u[52] = b[52];
#pragma unroll
        for (int k = 0; k < 52; ++k) u[k] = __builtin_amdgcn_alignbyte(u[k + 1], u[k], sh);
        __half_raw hr; hr.x = (unsigned short) (u[52] >> (8 * sh));
        const float d = __half2float(__half(hr));
        float dr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dr[i] = __shfl(d, 2 * i + hi, 32);
#pragma unroll
        for (int hg = 0; hg < 8; ++hg) {     // 32 values = one q8_1 block: two scales of 16 values, summed as integers
            __builtin_amdgcn_sched_barrier(0);
            const int h = hg >> 2, g = hg & 3;
            int q[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t lo = (u[16 * h + (g & 1) * 8 + k] >> (4 * (g >> 1))) & 0x0f0f0f0fu;
                const uint32_t v = lo | (((u[32 + 8 * h + k] >> (2 * g)) & 0x03030303u) << 4);   // 0 .. 63
                q[k] = (int) ((v & 0x1f1f1f1fu) | (((~v & 0x20202020u) >> 5) * 0xe0u));          // v - 32, a byte each
            }
            const uint32_t s2 = u[48 + (hg >> 1)] >> (16 * (hg & 1));   // this block's two int8 scales
            uint32_t sr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) sr[i] = __shfl(s2, 2 * i + hi, 32);
            const df2h_i4 A0 = df2h_i4{q[0], q[1], q[2], q[3]}, A1 = df2h_i4{q[4], q[5], q[6], q[7]};
            const int blk = sb * 8 + hg;
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const df2h_u4a xa = *reinterpret_cast<const df2h_u4a*>(xc[t] + (size_t) blk * 36 + 4);
                const df2h_u4a xb = *reinterpret_cast<const df2h_u4a*>(xc[t] + (size_t) blk * 36 + 20);
                const float dx = cv[t] ? __low2float(*reinterpret_cast<const __half2*>(xc[t] + (size_t) blk * 36)) : 0.0f;
                const df2h_i8 D0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, df2h_i4{(int) xa[0], (int) xa[1], (int) xa[2], (int) xa[3]},
                                                                              df2h_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
                const df2h_i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, df2h_i4{(int) xb[0], (int) xb[1], (int) xb[2], (int) xb[3]},
                                                                              df2h_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) {   // |D| <= 16 * 32 * 127 and |scale| <= 128: 24-bit products, their sum fits 32 bits
                    const int v = __mul24(D0[i], (int) (int8_t) sr[i]) + __mul24(D1[i], (int) (int8_t) (sr[i] >> 8));
                    acc[t][i] = fmaf(dr[i] * dx, (float) v, acc[t][i]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        if (!cv[t]) continue;
        const int c = t * 16 + r16;
        const bool full = (full_mask >> (c / cpg)) & 1u;
        const int lim = full ? rows : rows_part;
        float* yc = reinterpret_cast<float*>(y0 + (int64_t) (c / cpg) * ygs) + (int64_t) (c % cpg) * (full ? ld_full : ld_y);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int r = row0 + 2 * i + hi; if (r < lim) yc[r] = acc[t][i]; }
    }
#endif
}
// [claude 12-28] the same for the K types with a minimum (Q4_K, Q5_K heads: the IQ1 and IQ2 files): 32 values take one scale and one
// minimum, and the minimum's term needs the sum of a column's 32 activations - each lane holds its own column, so it sums it itself
template <int TY>
__global__ void __launch_bounds__(128) head_kq_wmma_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x0, int64_t xgs,
                                                           uint8_t* __restrict__ y0, int64_t ygs, int64_t ld_y, int rows, int nsb, int ncols, int cpg,
                                                           unsigned full_mask, int64_t ld_full, int rows_part) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(TY == 12 || TY == 13, "Q4_K or Q5_K");
    constexpr int NW = TY == 12 ? 36 : 44, QS = TY == 12 ? 4 : 12;   // {d, dmin}, scales[12], (Q5_K: qh[32],) qs[128]: words, the first of qs
    const int l = threadIdx.x & 31, r16 = l & 15, hi = l >> 4;
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
    if (row0 >= rows) return;
    const int row = row0 + r16 < rows ? row0 + r16 : rows - 1;
    const uint8_t* wrow = w + (size_t) row * nsb * (4 * NW);
    const bool cv = r16 < ncols;
    const int c = cv ? r16 : 0;
    const uint8_t* xc = x0 + (int64_t) (c / cpg) * xgs + (int64_t) (c % cpg) * nsb * 8 * 36;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t u[NW];
#pragma unroll
        for (int k = 0; k < NW / 4; ++k) {
            const df2h_u4a v = *reinterpret_cast<const df2h_u4a*>(wrow + (size_t) sb * (4 * NW) + 16 * k);
            u[4 * k] = v[0]; u[4 * k + 1] = v[1]; u[4 * k + 2] = v[2]; u[4 * k + 3] = v[3];
        }
        float dr[8], mr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t dm = __shfl(u[0], 2 * i + hi, 32);
            __half_raw a, b; a.x = (unsigned short) dm; b.x = (unsigned short) (dm >> 16);
            dr[i] = __half2float(__half(a)); mr[i] = __half2float(__half(b));
        }
#pragma unroll
        for (int hg = 0; hg < 8; ++hg) {
            __builtin_amdgcn_sched_barrier(0);
            int q[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                q[k] = (int) ((u[QS + 8 * (hg >> 1) + k] >> (4 * (hg & 1))) & 0x0f0f0f0fu);
                if constexpr (TY == 13) q[k] |= (int) (((u[4 + k] >> hg) & 0x01010101u) << 4);
            }
            const int b = 8 * (hg & 3);   // the 6-bit scale and minimum (ggml's get_scale_min_k4)
            const uint32_t s0 = (u[1] >> b) & 255, s4 = (u[2] >> b) & 255, s8 = (u[3] >> b) & 255;
            const uint32_t sm = hg < 4 ? (s0 & 63) | ((s4 & 63) << 8) : ((s8 & 15) | ((s0 >> 6) << 4)) | (((s8 >> 4) | ((s4 >> 6) << 4)) << 8);
            uint32_t sr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) sr[i] = __shfl(sm, 2 * i + hi, 32);
            const uint8_t* xb = xc + (size_t) (sb * 8 + hg) * 36;
            const df2h_u4a x1 = *reinterpret_cast<const df2h_u4a*>(xb + 4), x2 = *reinterpret_cast<const df2h_u4a*>(xb + 20);
            const float dx = cv ? __low2float(*reinterpret_cast<const __half2*>(xb)) : 0.0f;
            int sx = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) sx = __builtin_amdgcn_sudot4(true, (int) x1[k], false, 0x01010101u, __builtin_amdgcn_sudot4(true, (int) x2[k], false, 0x01010101u, sx, false), false);
            df2h_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, df2h_i4{q[0], q[1], q[2], q[3]}, true, df2h_i4{(int) x1[0], (int) x1[1], (int) x1[2], (int) x1[3]},
                                                                   df2h_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
            D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, df2h_i4{q[4], q[5], q[6], q[7]}, true, df2h_i4{(int) x2[0], (int) x2[1], (int) x2[2], (int) x2[3]}, D, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // |D| <= 32 x 31 x 127 and the scales < 64: 24-bit products
                acc[i] = fmaf(dr[i] * dx, (float) __mul24(D[i], (int) (sr[i] & 255)), acc[i]);
                acc[i] = fmaf(-(mr[i] * dx), (float) __mul24(sx, (int) (sr[i] >> 8)), acc[i]);
            }
        }
    }
    if (!cv) return;
    const bool full = (full_mask >> (c / cpg)) & 1u;
    const int lim = full ? rows : rows_part;
    float* yc = reinterpret_cast<float*>(y0 + (int64_t) (c / cpg) * ygs) + (int64_t) (c % cpg) * (full ? ld_full : ld_y);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int r = row0 + 2 * i + hi; if (r < lim) yc[r] = acc[i]; }
#endif
}
}  // namespace

bool df2_head_wide_takes(int type) { return type == 8 || ((type == 14 || type == 12 || type == 13) && head_wmma_gfx11()); }

bool df2_head_wide_mixed_t(int type, const void* w, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_part, int rows,
                           int n_in, int groups, int cols_per_group, unsigned full_mask, int64_t ld_full, int rows_part, void* stream) {
    if (type == 8) return df2_head_wide_mixed(w, x0, x_group_bytes, y0, y_group_bytes, ld_part, rows, n_in, groups, cols_per_group, full_mask, ld_full, rows_part, stream);
    const int ncols = groups * cols_per_group;
    if ((type != 14 && type != 12 && type != 13) || !head_wmma_gfx11() || ncols < 1 || ncols > 64 || groups > 32 || rows <= 0 || n_in % 512 != 0 || cols_per_group < 1 || rows_part > rows) return false;
    const int nsb = n_in / 256;
    const auto* wp = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const uint8_t*>(x0);
    auto* y = reinterpret_cast<uint8_t*>(y0);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cols_per_group > 16) return false;
    const unsigned g = (unsigned) ((rows + 63) / 64);
    // whole groups, at most 16 columns a launch (harness headq6n, 200000 rows: 14 columns 0.61 ms; 2 or 4 tiles in one kernel cost 2.0 / 6.1 ms)
    const int per = 16 / cols_per_group;
    for (int g0 = 0; g0 < groups; g0 += per) {
        const int ng = groups - g0 < per ? groups - g0 : per;
        const unsigned fm = (full_mask >> g0) & ((1u << ng) - 1u);
#define STRATA_HEAD_K(KERNEL) KERNEL<<<g, 128, 0, cs>>>(wp, x + (size_t) g0 * (size_t) x_group_bytes, x_group_bytes, y + (size_t) g0 * (size_t) y_group_bytes, y_group_bytes, \
                                                   ld_part, fm != 0 ? rows : rows_part, nsb, ng * cols_per_group, cols_per_group, fm, ld_full, rows_part)
        if (type == 14) STRATA_HEAD_K(head_q6k_wmma_kernel<1>);
        else if (type == 12) STRATA_HEAD_K(head_kq_wmma_kernel<12>);
        else STRATA_HEAD_K(head_kq_wmma_kernel<13>);
#undef STRATA_HEAD_K
    }
    check("df2_head_q6k_wmma");
    return true;
}

void df2_head_wide_t(int type, const void* w, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_y, int rows,
                     int n_in, int groups, int cols_per_group, void* stream) {
    if (type == 8) { df2_head_wide(w, x0, x_group_bytes, y0, y_group_bytes, ld_y, rows, n_in, groups, cols_per_group, stream); return; }
    if (cols_per_group < 1 || cols_per_group > 64) throw std::invalid_argument("df2_head_wide: bad shape");
    const int per = 64 / cols_per_group;
    for (int g0 = 0; g0 < groups; g0 += per)
        if (!df2_head_wide_mixed_t(type, w, static_cast<const uint8_t*>(x0) + (size_t) g0 * (size_t) x_group_bytes, x_group_bytes,
                                   reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(y0) + (size_t) g0 * (size_t) y_group_bytes), y_group_bytes, ld_y,
                                   rows, n_in, groups - g0 < per ? groups - g0 : per, cols_per_group, 0u, 0, rows, stream))
            throw std::invalid_argument("df2_head_wide: head type or shape");
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] multi-stream: the batched drafter round's GEMM - every slot's block rows (8 a slot, up to 64 columns) through the tiled Q8
// weights ONCE, on gfx11 matrix cores (v_wmma_i32_16x16x16_iu8: a 32-value block = two k-steps into one int32 tile; acc += dw * dx * dot).
// A block = 16 weight rows (two of the tiled 8-row groups) x up to 4 tiles of 16 columns, KS waves splitting the K blocks (LDS reduce).
// Drafts only steer the verification (exact either way), so the order is free. Harness df2wmma: 64 columns gate+up 330 -> 68 us (8 launches
// of 8 columns -> one), down 203 -> 41, qkv 141 -> 25.
namespace {
typedef int df2w_i4 __attribute__((ext_vector_type(4)));
typedef int df2w_i8 __attribute__((ext_vector_type(8)));
template <int CT, int KS>
__global__ void __launch_bounds__(32 * KS) gemm_wide_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float red[KS > 1 ? KS : 1][CT][8][32];
    const int l = threadIdx.x & 31, ks = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4;
    int rg = blockIdx.x * 16, si = 0;
    while (si + 1 < segs.n && rg >= segs.s[si + 1].row0) ++si;
    const Df2Seg sg = segs.s[si];
    const int row0 = rg - sg.row0, nb = n_in / 32;
    const int row = row0 + r16, g = row / 8, r = row % 8;
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    // [claude 12-24] a wave takes 4 blocks in a row = whole 128-byte lines of its 16 weight rows, all loaded before the first is used.
    // One block a wave made the group's 4 waves ask for the same lines at the same time: gate + up 57 -> 40 us (harness ms-20261214/harness/gw2.hip)
    constexpr int C = CT <= 2 ? 4 : 1;   // (four tiles of columns: 4 blocks of inputs no longer fit the registers, 18 -> 64 us)
    for (int b0 = ks * C; b0 < nb; b0 += KS * C) {
        int4 w0[C], w1[C];
        float dme[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const int blk = b0 + j, st = blk / 16, bi = blk % 16;
            const int8_t* wp = sg.q + (size_t) g * 8 * n_in + st * 4096 + r * 512 + bi * 32;
            w0[j] = *reinterpret_cast<const int4*>(wp);
            w1[j] = *reinterpret_cast<const int4*>(wp + 16);
            dme[j] = __half2float(sg.d[(size_t) g * 8 * nb + st * 128 + r * 16 + bi]);
        }
#pragma unroll
        for (int t = 0; t < CT; ++t) {
            const int c = t * 16 + r16;
            int4 x0[C], x1[C];
            float dx[C];
#pragma unroll
            for (int j = 0; j < C; ++j) {
                x0[j] = make_int4(0, 0, 0, 0); x1[j] = make_int4(0, 0, 0, 0); dx[j] = 0.0f;
                if (c < ncols) {
                    x0[j] = *reinterpret_cast<const int4*>(xq + (size_t) c * n_in + (b0 + j) * 32);
                    x1[j] = *reinterpret_cast<const int4*>(xq + (size_t) c * n_in + (b0 + j) * 32 + 16);
                    dx[j] = xd[(size_t) c * nb + b0 + j];
                }
            }
#pragma unroll
            for (int j = 0; j < C; ++j) {
                const df2w_i4 A0 = df2w_i4{w0[j].x, w0[j].y, w0[j].z, w0[j].w}, A1 = df2w_i4{w1[j].x, w1[j].y, w1[j].z, w1[j].w};
                const df2w_i4 B0 = df2w_i4{x0[j].x, x0[j].y, x0[j].z, x0[j].w}, B1 = df2w_i4{x1[j].x, x1[j].y, x1[j].z, x1[j].w};
                df2w_i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A0, true, B0, df2w_i8{0, 0, 0, 0, 0, 0, 0, 0}, false);
                D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, D, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(__shfl(dme[j], 2 * i + hi, 32) * dx[j], (float) D[i], acc[t][i]);
            }
        }
    }
    if (KS > 1) {
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) red[ks][t][i][l] = acc[t][i];
        __syncthreads();
        if (ks != 0) return;
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = acc[t][i];
                for (int k = 1; k < KS; ++k) v += red[k][t][i][l];
                acc[t][i] = v;
            }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        const int c = t * 16 + r16;
        if (c >= ncols) continue;
#pragma unroll
        for (int i = 0; i < 8; ++i) sg.y[(size_t) c * sg.n_out + row0 + 2 * i + hi] = acc[t][i];
    }
#endif
}
template <int CT>
void gemm_wide_launch(const Df2Segs& segs, int rows, const int8_t* xq, const float* xd, int n_in, int ncols, cudaStream_t st) {
    if (n_in >= 4096) gemm_wide_kernel<CT, 8><<<rows / 16, 256, 0, st>>>(segs, xq, xd, n_in, ncols);
    else gemm_wide_kernel<CT, 4><<<rows / 16, 128, 0, st>>>(segs, xq, xd, n_in, ncols);
}
bool gemm_wide_gfx11() {
    static const bool on = [] {
        int dev = 0;
        hipDeviceProp_t p;
        return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return on;
}
}  // namespace

bool df2_gemm_wide(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (!gemm_wide_gfx11() || n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1 || ncols > 64) return false;
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) return false;
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* x = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    const int ct = (ncols + 15) / 16;
    if (ct == 1) gemm_wide_launch<1>(segs, rows, x, xd, n_in, ncols, st);
    else if (ct == 2) gemm_wide_launch<2>(segs, rows, x, xd, n_in, ncols, st);
    else gemm_wide_launch<4>(segs, rows, x, xd, n_in, ncols, st);
    check("gemm_wide");
    return true;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-19] the draft head's context ring (STRATA_DF2_RING): pairs[2i] = slot, pairs[2i+1] = token; the token's row of the whole
// head goes to the slot's row of the gathered head and the slot's id to the token.  One block a pair (slots are distinct).
namespace {
__global__ void __launch_bounds__(256) df2_ring_scatter_kernel(const uint32_t* __restrict__ full, int64_t row_words,
                                                               const int32_t* __restrict__ pairs, int n, uint32_t* __restrict__ head,
                                                               int32_t* __restrict__ vocab) {
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int32_t slot = pairs[2 * i], tok = pairs[2 * i + 1];
        const uint32_t* src = full + (int64_t) tok * row_words;
        uint32_t* dst = head + (int64_t) slot * row_words;
        for (int64_t w = threadIdx.x; w < row_words; w += blockDim.x) dst[w] = src[w];
        if (threadIdx.x == 0) vocab[slot] = tok;
    }
}
}  // namespace
void df2_ring_scatter(const void* full_head, int64_t row_bytes, const int32_t* pairs, int n, void* head, int32_t* vocab, void* stream) {
    if (n <= 0) return;
    if (row_bytes % 4 != 0) throw std::invalid_argument("df2_ring_scatter: row bytes not a multiple of 4");
    df2_ring_scatter_kernel<<<(unsigned) (n < 1024 ? n : 1024), 256, 0, (cudaStream_t) stream>>>(
        (const uint32_t*) full_head, row_bytes / 4, pairs, n, (uint32_t*) head, vocab);
}
#endif

}  // namespace strata::kernels
