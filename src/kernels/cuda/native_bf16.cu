#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/own_dispatch_mark.hpp"
#endif
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#include "s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_W16 1   // [claude 12-15] W16: 9..16-row windows take one 16-column launch (each column bitwise its narrow result)
#define STRATA_MMVF_WIDE_PRE(N, ...) if (n_tok > 8) { mmvf_wide_launch<N>(n_tok, __VA_ARGS__); break; }
// [claude 12-15] exact 7/8 (each row's arithmetic is the generic loop's: bitwise); harness route_rows: 7.6 -> ~4 us a layer
#define STRATA_MMVF_X78(N, ...) case 7: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 7, true>, __VA_ARGS__); break; \
                                case 8: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, true>, __VA_ARGS__); break;
#else
#define STRATA_MMVF_X78(N, ...)
#define STRATA_W16 0
#define STRATA_MMVF_WIDE_PRE(N, ...)
#endif
namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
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
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) { STRATA_KACQ();
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok,
                                          const uint16_t* __restrict__ w_aux, float* y_aux, int64_t ldy_aux, int n_main) { STRATA_KACQ();
    // blocks from n_main on: the aux matrix's rows (STRATA_COMBINE_CPU's shared gate row in the router launch), each
    // the same arithmetic as its own launch
    const bool aux = (int) blockIdx.x >= n_main;
    const int orow = aux ? (int) blockIdx.x - n_main : (int) blockIdx.x;
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = aux ? y_aux : y_;
    if (aux) ldy = ldy_aux;
    const int t = threadIdx.x;
    const uint16_t* row = (aux ? w_aux : w) + (size_t) orow * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + orow] = acc[k];
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-19] 9..16 rows at block 256 (the router GEMV): an exact-count launch (EXACT_T: no per-row guards), each row's
// arithmetic the generic loop's - bitwise; the C9 profile had <256, 16, false> at 9 rows +70% over <256, 8, true> at 8
template <int N, class... A>
inline void mmvf_wide_launch(int n_tok, dim3 g, dim3 b, size_t sm, cudaStream_t st, A&&... a) {
    static const bool exact = [] { const char* v = std::getenv("STRATA_MMVF_X16"); return !(v && v[0] == '0'); }();
    if constexpr (N == 256) {
        if (exact) switch (n_tok) {
            case 9: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 9, true>, g, b, sm, st, a...); return;
            case 10: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 10, true>, g, b, sm, st, a...); return;
            case 11: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 11, true>, g, b, sm, st, a...); return;
            case 12: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 12, true>, g, b, sm, st, a...); return;
            case 13: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 13, true>, g, b, sm, st, a...); return;
            case 14: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 14, true>, g, b, sm, st, a...); return;
            case 15: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 15, true>, g, b, sm, st, a...); return;
            case 16: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 16, true>, g, b, sm, st, a...); return;
            default: break;
        }
    }
    launch_pdl(bf16_f32_mmvf_multi_kernel<N, 16, false>, g, b, sm, st, a...);
}
// [claude 12-16] the multi kernel reading a TP slice in place through a map (WeightRef::map_*, element units; BfMap in
// pairs): logical row r is full row r + radd[k] (k: the last range with rlo[k] <= r), logical pair p is full pair
// p + (p >> cws) * cgapp + caddp (range widths a power of two; one range: p + caddp).  Thread t walks the logical pairs t, t + BLOCK_SIZE, ... with the multi
// kernel's two ordered FMAs, warp then block sums - each output bitwise the multi kernel on a dense copy of the slice
// (the copy holds the same bf16 values in logical order).  Aux rows (blocks from n_main on): the second matrix, its own map.
struct BfMap { int pitchp = 0, nr = 0, cws = -1, cgapp = 0, caddp = 0; int rlo[8] = {}, radd[8] = {}; };   // cws: log2 of the range width in pairs (-1: one range)
template <int BLOCK_SIZE, int NT, bool EXACT_T>
__global__ void bf16_f32_mmvf_mapped_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w, BfMap m,
                                            float* y_, int64_t ldy, int n_in, int n_tok,
                                            const uint16_t* __restrict__ w_aux, BfMap ma, float* y_aux, int64_t ldy_aux,
                                            int n_main) { STRATA_KACQ();
    const bool aux = (int) blockIdx.x >= n_main;
    const int orow = aux ? (int) blockIdx.x - n_main : (int) blockIdx.x;
    // the map's scalars in registers once (a dynamically chosen struct would live in scratch and be re-read every pair)
    const int pitchp = aux ? ma.pitchp : m.pitchp, nr = aux ? ma.nr : m.nr, cws = aux ? ma.cws : m.cws;
    const int cgapp = aux ? ma.cgapp : m.cgapp, caddp = aux ? ma.caddp : m.caddp;
    int radd = aux ? ma.radd[0] : m.radd[0];   // the last range starting at or before this row (rlo[0] = 0)
#pragma unroll
    for (int k = 1; k < 8; ++k) {
        const int lo = aux ? ma.rlo[k] : m.rlo[k], ad = aux ? ma.radd[k] : m.radd[k];
        if (k < nr && orow >= lo) radd = ad;
    }
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = aux ? y_aux : y_;
    if (aux) ldy = ldy_aux;
    const int t = threadIdx.x;
    const int prow = orow + radd;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>((aux ? w_aux : w) + (size_t) prow * (size_t) pitchp * 2);
    const bool colmap = cws >= 0;
    auto phys = [=](int pair) { return colmap ? pair + (pair >> cws) * cgapp + caddp : pair + caddp; };   // a shift, no division
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + phys(pair)) : 0u;
    }
    pdl_wait();
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + phys(pair));
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + orow] = acc[k];
}
// [claude 12-18] the mapped kernel with RPB output rows per block: the activations are read once per pair for all RPB rows
// (one block per row read all NT activation rows again for every output: L2-bound, ~360 GB/s on the Q8 TP slices at 8 rows).
// Per output: the same logical pair walk t, t + BLOCK_SIZE, ..., the same two ordered FMAs, warp then block sums -> bitwise
// the mapped kernel (harness bfmap: IDENTICAL on qkv/gate/out-proj/hc-up slices; qkv 45 -> 28 us, gate/out 23 -> 17 us).
// Blocks [0, nb) the main matrix, [nb, nb + nb_aux) the aux matrix (its own map). STRATA_BF16_MAP_ROWS=0: one row a block.
template <int BLOCK_SIZE, int NT, int RPB>
__global__ void bf16_f32_mmvf_mapped_rows_kernel(const float* x, int64_t ldx, const uint16_t* __restrict__ w, BfMap m,
                                                 float* y_, int64_t ldy, int n_in, int n_out,
                                                 const uint16_t* __restrict__ w_aux, BfMap ma, float* y_aux, int64_t ldy_aux,
                                                 int n_out_aux, int nb) { STRATA_KACQ();
    const bool aux = (int) blockIdx.x >= nb;
    const int o0 = (aux ? (int) blockIdx.x - nb : (int) blockIdx.x) * RPB;
    const int no = aux ? n_out_aux : n_out;
    const int pitchp = aux ? ma.pitchp : m.pitchp, nr = aux ? ma.nr : m.nr, cws = aux ? ma.cws : m.cws;
    const int cgapp = aux ? ma.cgapp : m.cgapp, caddp = aux ? ma.caddp : m.caddp;
    const uint16_t* wb = aux ? w_aux : w;
    float* y = aux ? y_aux : y_;
    if (aux) ldy = ldy_aux;
    const uint32_t* wr[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        const int orow = o0 + r < no ? o0 + r : no - 1;   // past the end: a valid row, its result not stored
        int radd = aux ? ma.radd[0] : m.radd[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            const int lo = aux ? ma.rlo[k] : m.rlo[k], ad = aux ? ma.radd[k] : m.radd[k];
            if (k < nr && orow >= lo) radd = ad;
        }
        wr[r] = reinterpret_cast<const uint32_t*>(wb + (size_t) (orow + radd) * (size_t) pitchp * 2);
    }
    const bool colmap = cws >= 0;
    __shared__ float partials[RPB][NT][32];
    if (threadIdx.x < 32)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[r][k][threadIdx.x] = 0.0f;
    __syncthreads();
    const int t = threadIdx.x;
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    pdl_wait();
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const int pp = colmap ? pair + (pair >> cws) * cgapp + caddp : pair + caddp;
        uint32_t wv[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) wv[r] = __ldg(wr[r] + pp);
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) in[k] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const float w0 = f32_from_bf16((uint16_t) wv[r]), w1 = f32_from_bf16((uint16_t) (wv[r] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(partials[r][k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < no)
#pragma unroll
                for (int k = 0; k < NT; ++k) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}
#endif

// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)
template <int BLOCK_SIZE, int NT, int RPB, bool TS = false, bool AUX = false>
__global__ void bf16_f32_mmvf_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
                                          int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
    if constexpr (TS) {   // S26 STRATA_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = q < V ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && k < n_tok) y[(size_t) k * ldy + o0 + r] = sum;
        return;
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(partials[r][k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < n_out)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}

template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 cudaStream_t st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int RPB = 4;
    const unsigned nb = (unsigned) ((n_out + RPB - 1) / RPB);
    static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    if (w_aux != nullptr) {   // S26 STRATA_LFUSE: + one aux row block
#define S26_AUX(TSV) \
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux); \
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
        if (ts) { S26_AUX(true) } else { S26_AUX(false) }
#undef S26_AUX
        return;
    }
    if (ts) {
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        return;
    }
    if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
    else bf16_f32_mmvf_rows_kernel<B, 8, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

// STRATA_COMBINE_CPU (or STRATA_MMVF_AUX=1): the aux row rides in the multi kernel's launch too, not only in the rows one
static bool mmvf_aux_multi_enabled() {
    static const bool on = [] {
        const char* a = std::getenv("STRATA_MMVF_AUX");
        if (a) return a[0] == '1';
        const char* c = std::getenv("STRATA_COMBINE_CPU");
        return c != nullptr && c[0] == '1';
    }();
    return on;
}
bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (!rows && n_tok >= 2 && n_tok <= 8 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 && x && w && y && w_aux && y_aux &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_aux_multi_enabled()) {   // the multi kernel, one aux row block
        const cudaStream_t st = (cudaStream_t) stream;
        const int64_t n_aux = 1;
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        STRATA_MMVF_X78(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) default: STRATA_MMVF_WIDE_PRE(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
    } break
        switch (mmvf_block_size(n_in)) {
            STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
            STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
        }
#undef STRATA_MMVF_M
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
        return true;
    }
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (!rows || n_out < 64 || n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
    return true;
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
#if STRATA_W16
    if (n_tok > 16) {   // [claude 12-15] W32: 17..32 rows in 16-row launches (each row as before)
        static const bool beside = [] { const char* v = std::getenv("STRATA_MMVF_PARTS"); return !(v && v[0] == '0'); }();
        for (int c0 = 0; c0 < n_tok; c0 += 16) {
            if (c0 > 0 && beside) own_dispatch_mark((cudaStream_t) stream);   // [claude 12-24] (other rows of the same projection)
            bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * (size_t) ldx, ldx, w, y + (size_t) c0 * (size_t) ldy, ldy, n_in, n_out,
                                      n_tok - c0 < 16 ? n_tok - c0 : 16, stream);
        }
        return;
    }
#endif
    if (n_tok < 1 || n_tok > (STRATA_W16 ? 16 : 8) || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (rows && n_out >= 64) {
        const int ni = (int) n_in, no = (int) n_out;
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
        return;
    }
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        STRATA_MMVF_X78(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) default: STRATA_MMVF_WIDE_PRE(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
    } break
    const uint16_t* w_aux = nullptr; float* y_aux = nullptr; const int64_t ldy_aux = 0; const int64_t n_aux = 0;
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



#if __has_include("strata/core/geometry_selected.hpp")
bool q8xl_bf16_mmvf_mapped(const float* x, int64_t ldx, const uint16_t* w, const int* map, float* y, int64_t ldy, int64_t n_out,
                           const uint16_t* w2, const int* map2, float* y2, int64_t ldy2, int64_t n_out2, int64_t n_in, int n_tok,
                           void* stream);
#endif
void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-18] STRATA_BF16_ROWS_ALL=1: an unmapped matrix through the mapped 4-rows kernel on the identity map (pitch n_in,
    // one row range): each output bitwise its mmvf launch (the rows kernel = the one-row mapped kernel = mmvf_multi's order),
    // the activations read once a block for 4 rows instead of once an output.
    static const bool rows_all = [] { const char* v = std::getenv("STRATA_BF16_ROWS_ALL"); return v != nullptr && v[0] == '1'; }();
    if (rows_all && n_out >= 1024) {
        int a[21] = {0};
        a[0] = (int) n_in; a[1] = 1;
        if (q8xl_bf16_mmvf_mapped(x, n_in, w, a, y, n_out, n_out, nullptr, nullptr, nullptr, 0, 0, n_in, ncols, stream)) return;
    }
#endif
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
#if STRATA_W16
    constexpr int kCols = 16;   // [claude 12-16] W16 builds: 9..16 columns in one launch (router weight read once; each column bitwise)
    for (int c0 = 0; c0 < ncols; c0 += kCols) {
        const int nc = ncols - c0 < kCols ? ncols - c0 : kCols;
        // [claude 12-24] 17..32 columns: the second part beside the first (other rows of the same projection), as mmvf_multi's
        // own parts; the router of a 32-row window came through here and ran them one after the other
        static const bool beside = [] { const char* v = std::getenv("STRATA_MMVF_PARTS"); return !(v && v[0] == '0'); }();
        if (c0 > 0 && beside) own_dispatch_mark((cudaStream_t) stream);
#else
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
#endif
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): two BF16 matrices on the same f32 rows (the QSA
// indexer's query and key projections) in ONE launch of bf16_f32_mmvf_multi_kernel - the second matrix's rows ride as its
// aux rows (blocks from n_out on), each row the same arithmetic as its own launch.  One token: the single-row
// bf16_gemv_fp32_mmvf call runs bf16_f32_mmvf_kernel, whose order (pairs, two ordered __fmaf_rn, warp then block sum) the
// multi kernel's NT = 1 instance repeats line for line - bitwise (harness q4fuse/harness/qp_parity).
bool q4_bf16_mmvf_pair(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_out,
                       const uint16_t* w2, float* y2, int64_t ldy2, int64_t n_out2, int64_t n_in, int n_tok, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_BFPAIR"); return v == nullptr || v[0] != '0'; }();
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (!on || rows || n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || n_out2 <= 0 || (ldx & 1) != 0 ||
        !x || !w || !y || !w2 || !y2 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w2) & 3u) != 0 || n_in > std::numeric_limits<int>::max() || !stream)
        return false;
    if (n_tok == 1 && (ldy < n_out || ldy2 < n_out2)) return false;   // (the single-row call ignores ldy)
    const cudaStream_t st = (cudaStream_t) stream;
    const uint16_t* w_aux = w2; float* y_aux = y2; const int64_t ldy_aux = ldy2, n_aux = n_out2;
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
        STRATA_MMVF_X78(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) default: STRATA_MMVF_WIDE_PRE(N, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out) launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, w_aux, y_aux, ldy_aux, (int) n_out); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) throw std::runtime_error(std::string("q4_bf16_mmvf_pair launch: ") + cudaGetErrorString(result));
    return true;
}

// [claude 12-16] map: {pitch, nr, cw, cgap, cadd, rlo[8], radd[8]} in elements (WeightRef::map_* order)
bool q8xl_bf16_mmvf_mapped(const float* x, int64_t ldx, const uint16_t* w, const int* map, float* y, int64_t ldy, int64_t n_out,
                           const uint16_t* w2, const int* map2, float* y2, int64_t ldy2, int64_t n_out2, int64_t n_in, int n_tok,
                           void* stream) {
    auto to_pairs = [](const int* a, BfMap& b) {
        if (a == nullptr) return false;
        if ((a[0] | a[2] | a[3] | a[4]) & 1) return false;   // a pair never straddles a range edge
        if (a[1] < 1 || a[1] > 8) return false;
        b.pitchp = a[0] / 2; b.nr = a[1]; b.cgapp = a[3] / 2; b.caddp = a[4] / 2;
        const int cwp = a[2] / 2;
        if (cwp > 0) {
            if ((cwp & (cwp - 1)) != 0) return false;   // power-of-two widths only (tp.cpp maps no others)
            b.cws = 0;
            while ((1 << b.cws) < cwp) ++b.cws;
        }
        for (int k = 0; k < 8; ++k) { b.rlo[k] = a[5 + k]; b.radd[k] = a[13 + k]; }
        return b.rlo[0] == 0;
    };
    BfMap m, m2;
    if (!to_pairs(map, m) || (w2 != nullptr && !to_pairs(map2, m2))) return false;
    if (n_tok < 1 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || !x || !w || !y || !stream ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (w2 != nullptr && ((reinterpret_cast<uintptr_t>(w2) & 3u) != 0 || !y2 || n_out2 <= 0)) || n_in > std::numeric_limits<int>::max())
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t n_aux = w2 != nullptr ? n_out2 : 0;
    static const bool map_rows = [] { const char* v = std::getenv("STRATA_BF16_MAP_ROWS"); return v == nullptr || v[0] != '0'; }();
    if (map_rows) {   // [claude 12-18] RPB = 4 output rows a block (bitwise the one-row kernel; see the kernel)
        constexpr int RPB = 4;
        const int nb = (int) ((n_out + RPB - 1) / RPB), nb2 = (int) ((n_aux + RPB - 1) / RPB);
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude 12-27] 9..16 rows in one pass over the weights (8 and the rest read them twice): 9 rows of the qkv slice 45.9 -> 29.7 us,
        // 16 rows 56.2 -> 45.6, the same bytes.  STRATA_BF16_MAP_WIDE=0: passes of 8
        static const bool wide_on = [] { const char* v = std::getenv("STRATA_BF16_MAP_WIDE"); return v == nullptr || v[0] != '0'; }();
        const int bs = mmvf_block_size(n_in), cmax = wide_on && (bs == 128 || bs == 256) ? 16 : 8;
#else
        const int cmax = 8;
#endif
        for (int c0 = 0, nc = 0; c0 < n_tok; c0 += nc) {
            nc = n_tok - c0 < cmax ? n_tok - c0 : cmax;
            const float* xc = x + (size_t) c0 * (size_t) ldx;
            float* yc = y + (size_t) c0 * (size_t) ldy;
            float* y2c = w2 != nullptr ? y2 + (size_t) c0 * (size_t) ldy2 : nullptr;
#define STRATA_MAPR(N, T) case T: launch_pdl(bf16_f32_mmvf_mapped_rows_kernel<N, T, RPB>, dim3((unsigned) (nb + nb2)), dim3(N), 0, st, \
                                             xc, ldx, w, m, yc, ldy, (int) n_in, (int) n_out, w2, m2, y2c, ldy2, (int) n_aux, nb); break
#define STRATA_MAPR_N(N) case N: switch (nc) { STRATA_MAPR(N, 1); STRATA_MAPR(N, 2); STRATA_MAPR(N, 3); STRATA_MAPR(N, 4); \
                                               STRATA_MAPR(N, 5); STRATA_MAPR(N, 6); STRATA_MAPR(N, 7); default: STRATA_MAPR(N, 8); } break
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_MAPR_W(N) switch (nc) { STRATA_MAPR(N, 9); STRATA_MAPR(N, 10); STRATA_MAPR(N, 11); STRATA_MAPR(N, 12); \
                                       STRATA_MAPR(N, 13); STRATA_MAPR(N, 14); STRATA_MAPR(N, 15); default: STRATA_MAPR(N, 16); }
            if (nc > 8) {
                if (bs == 256) { STRATA_MAPR_W(256) } else { STRATA_MAPR_W(128) }
                continue;
            }
#undef STRATA_MAPR_W
#endif
            switch (mmvf_block_size(n_in)) {
                STRATA_MAPR_N(32); STRATA_MAPR_N(64); STRATA_MAPR_N(96); STRATA_MAPR_N(128);
                STRATA_MAPR_N(160); STRATA_MAPR_N(192); STRATA_MAPR_N(224); STRATA_MAPR_N(256);
            }
#undef STRATA_MAPR_N
#undef STRATA_MAPR
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess) throw std::runtime_error(std::string("q8xl_bf16_mmvf_mapped rows launch: ") + cudaGetErrorString(result));
        return true;
    }
    for (int c0 = 0; c0 < n_tok; c0 += 8) {
        const int nc = n_tok - c0 < 8 ? n_tok - c0 : 8;
        const float* xc = x + (size_t) c0 * (size_t) ldx;
        float* yc = y + (size_t) c0 * (size_t) ldy;
        float* y2c = w2 != nullptr ? y2 + (size_t) c0 * (size_t) ldy2 : nullptr;
#define STRATA_MMVF_MAPPED(N) case N: \
        switch (nc) { \
            case 1: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 1, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 2: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 2, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 3: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 3, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 4: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 4, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 5: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 5, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 6: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 6, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            case 7: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 7, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
            default: launch_pdl(bf16_f32_mmvf_mapped_kernel<N, 8, true>, dim3((unsigned) (n_out + n_aux)), dim3(N), 0, st, xc, ldx, w, m, yc, ldy, (int) n_in, nc, w2, m2, y2c, ldy2, (int) n_out); break; \
        } break
        switch (mmvf_block_size(n_in)) {
            STRATA_MMVF_MAPPED(32); STRATA_MMVF_MAPPED(64); STRATA_MMVF_MAPPED(96); STRATA_MMVF_MAPPED(128);
            STRATA_MMVF_MAPPED(160); STRATA_MMVF_MAPPED(192); STRATA_MMVF_MAPPED(224); STRATA_MMVF_MAPPED(256);
        }
#undef STRATA_MMVF_MAPPED
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) throw std::runtime_error(std::string("q8xl_bf16_mmvf_mapped launch: ") + cudaGetErrorString(result));
    return true;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q8xl-20261214: the UD-Q8_K_XL BF16 projections in the verify windows.  bf16_f32_mmvf_*_kernel read 4 bytes a
// lane; at 1-2 rows its single-row path reaches ~500 GB/s (2048x8192: 63 us) and from 7 rows it falls to a slow variant
// (136 us).  Here each wave owns one output row, its lanes load 16-byte weight chunks for all KS 256-value steps up front,
// the rows' activations come from the cache (a few KB, shared by the block's 8 waves).  FP32 FMAs, a wave butterfly:
// exact (FP32 activations, FP32 sums), the order differs from the mmvf kernels at rounding level only.
// gfx1100, weights in DRAM (q8xl harness 12-14), us old -> this: 2048x8192 1 row 63 -> 43, 2 rows 66 -> 46, 7 rows 136 -> 59;
// 3-6 rows the mmvf kernel is as fast or faster (qkv 46-55 us) and keeps them.
namespace {
__device__ __forceinline__ float q8xl_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float q8xl_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
template <int NT, int KS>
__global__ void __launch_bounds__(256) q8xs_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                   float* __restrict__ y, int n_out) {
    constexpr int R = 1, n_in = KS * 256, CH = KS < 8 ? KS : 8;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    float acc[R][NT];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NT; ++c) acc[r][c] = 0.f;
#pragma unroll
    for (int s0 = 0; s0 < KS; s0 += CH) {
        uint4 wv[R][CH];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) (row0 + r) * (size_t) n_in);
#pragma unroll
            for (int j = 0; j < CH; ++j) wv[r][j] = wr[(s0 + j) * 32 + lane];
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            const int e = (s0 + j) * 256 + lane * 8;
            float4 a[NT], b[NT];
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                a[c] = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + e);
                b[c] = *reinterpret_cast<const float4*>(x + (size_t) c * n_in + e + 4);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 v = wv[r][j];
                const float w0 = q8xl_lo(v.x), w1 = q8xl_hi(v.x), w2 = q8xl_lo(v.y), w3 = q8xl_hi(v.y);
                const float w4 = q8xl_lo(v.z), w5 = q8xl_hi(v.z), w6 = q8xl_lo(v.w), w7 = q8xl_hi(v.w);
#pragma unroll
                for (int c = 0; c < NT; ++c) {
                    float t = acc[r][c];
                    t = __fmaf_rn(w0, a[c].x, t); t = __fmaf_rn(w1, a[c].y, t); t = __fmaf_rn(w2, a[c].z, t); t = __fmaf_rn(w3, a[c].w, t);
                    t = __fmaf_rn(w4, b[c].x, t); t = __fmaf_rn(w5, b[c].y, t); t = __fmaf_rn(w6, b[c].z, t); t = __fmaf_rn(w7, b[c].w, t);
                    acc[r][c] = t;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NT; ++c)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][c] += __shfl_xor(acc[r][c], o, 32);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int c = 0; c < NT; ++c) y[(size_t) c * n_out + row0 + r] = acc[r][c];
    }
}
template <int KS>
void q8xs_launch(int nt, const float* x, const uint16_t* w, float* y, int n_out, cudaStream_t st) {
    const unsigned nb = (unsigned) (n_out / 8);
    switch (nt) {
        case 1: q8xs_kernel<1, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 2: q8xs_kernel<2, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 3: q8xs_kernel<3, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 4: q8xs_kernel<4, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 5: q8xs_kernel<5, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 6: q8xs_kernel<6, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        case 7: q8xs_kernel<7, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
        default: q8xs_kernel<8, KS><<<nb, 256, 0, st>>>(x, w, y, n_out); break;
    }
}
}  // namespace

bool q8xl_split() {   // [claude 12-16] STRATA_Q8XL_ALL=0: the old row split (3-6 rows on the mmvf pairs)
    static const bool v = [] { const char* e = std::getenv("STRATA_Q8XL_ALL"); return e != nullptr && e[0] == '0'; }();
    return v;
}
// [claude 12-16] the kernel a BF16 matrix takes is fixed by its shape, never by the window's rows: q8xs for small matrices (<= 2 Mi
// values: 2048x512 / 512x2048 - 0.63-0.95x mmvf's time at 1-8 rows), mmvf for the large ones (2048x8192 / 2048x4096 / 4096x2048 -
// mmvf 1.00-1.37x faster at every row count since its 12-15 rework; harness q8xs_t, weights from DRAM).  Exact across window sizes:
// batched rows = solo rows, and a reply no longer moves with the draft count.  STRATA_Q8XL_MMV=0: mmvf for every matrix.
bool q8xl_takes(int64_t n_in, int64_t n_out) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q8XL_MMV"); return v == nullptr || v[0] != '0'; }();
    if (!on || (n_in != 512 && n_in != 2048 && n_in != 4096) || n_out <= 0 || n_out % 8 != 0) return false;
    return q8xl_split() || n_in * n_out <= (int64_t) 2 << 20;
}
bool q8xl_bf16_mmv(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols, void* stream) {
    const bool on = q8xl_takes(n_in, n_out);
    // STRATA_Q8XL_ALL=1 (harness): every row count here, not only 1-2 and 7+
    // [claude 12-16] every row count by default: a row's bits must not depend on its window's size (the 3-6 row mmvf paths sum in
    // another order: batched != solo, and Q8 replies moved with the draft count).  Each column's bits are the 1-row launch's for
    // every NT (harness q8xs_nt).  STRATA_Q8XL_ALL=0: the old 1-2 / 7+ split.  Callers' 3-6 row mmvf pairs follow q8xl_split().
    static const bool all = !q8xl_split();
    if (!on || ncols < 1 || (!all && ncols >= 3 && ncols <= 6) || (n_in != 512 && n_in != 2048 && n_in != 4096) ||
        n_out <= 0 || n_out % 8 != 0 || n_out > std::numeric_limits<int>::max() || !x || !w || !y ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        const float* xc = x + (size_t) c0 * (size_t) n_in;
        float* yc = y + (size_t) c0 * (size_t) n_out;
        if (n_in == 512) q8xs_launch<2>(nc, xc, w, yc, (int) n_out, st);
        else if (n_in == 2048) q8xs_launch<8>(nc, xc, w, yc, (int) n_out, st);
        else q8xs_launch<16>(nc, xc, w, yc, (int) n_out, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("q8xl_bf16_mmv launch: ") + cudaGetErrorString(e));
    return true;
}
#endif

}  // namespace strata::kernels
