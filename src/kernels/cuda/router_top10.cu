// src/kernels/cuda/router_top10.cu - P2.S2: the MoE router.
//
// P2.S2's spec: "BF16 GEMV, softmax / top-k / renormalize per docs/semantics.md; emits (expert_id, weight) x 10
// per token".  This is the softmax/top-k/renormalize half; the BF16 GEMV that produces the logits is a
// separate kernel and is NOT here.
//
// The semantics are transcribed from `ref/moe.py::router`, which is itself transcribed from llama-graph.cpp:
//
//     p   = softmax(logits)                       over ALL experts, not over the selected subset
//     ids = stable argsort(-p)[:k]                ties break by INDEX, ascending
//     w   = gather(p, ids)
//     s   = max(sum(w), 2**-14)                   ggml_clamp(..., 2**-14, INF)
//     return ids, w / s
//
// The two-step structure matters and is not cosmetic: computing softmax over the selected subset instead is
// mathematically identical (softmax is shift-invariant) but it moves the renormalisation, and the CLAMP is
// part of the renormalisation.  Reproducing the gather form is what makes the clamp land in the same place.
//
// WHY THIS IS NO LONGER "NAIVE BY DESIGN", AND WHAT THE OLD REASONING GOT WRONG.
//
// The first version was ONE THREAD PER TOKEN: k passes over the experts, each pass recomputing
// `exp((double) l[e] - mx)` for every expert.  Its comment justified that with
//
//     "5,120 operations per token against 2.36e9 weights of expert matvec - three orders of magnitude smaller
//      than the thing it feeds, so the simplest correct version is also fast enough"
//
// **That is a statement about OPERATION COUNT and it says nothing about TIME, because all 5,120 operations were
// on ONE THREAD while the matvec has thousands.**  Measured (round 218, stage-by-stage inside one block):
//
//     moe_layer   4.077 ms      router_top10   3.387 ms      bf16 gemv   0.270 ms
//
// 3.39 ms per layer x 48 layers = 163 ms of a 289 ms token - **56% of the whole forward pass, in a kernel that
// reads 2.6 MB.**  It was invisible in `router_top10_parity` because that test runs the kernel ONCE and checks
// the right ids, and invisible in every per-layer test for the same reason.
//
// WHAT IS PARALLELISED AND WHAT IS DELIBERATELY NOT:
//
//   * the MAX is a tree reduction of `fmaxf`, which is exact and order-independent - bit-identical to the
//     serial scan it replaces;
//   * the 512 EXPONENTIALS are computed ONCE each, in parallel.  The old kernel computed them ELEVEN TIMES
//     (once for the softmax, then again inside every one of the k passes).  This is where the 3.4 ms was;
//   * the DOUBLE SUM is still accumulated on ONE thread in ASCENDING order.  512 double adds is about a
//     microsecond and it keeps the accumulation order - and therefore the last bits - identical to the
//     reference-faithful serial version.  Parallelising it would be a free speedup and a silent change to the
//     values, and the exp was the cost, not this;
//   * the SELECTION is by RANK rather than by k repeated maxima:
//
//         rank(e) = #{ f : p[f] > p[e] }  +  #{ f < e : p[f] == p[e] }
//
//     which IS "stable descending argsort, ties by ascending index" - the same order the repeated-maximum loop
//     produced - computed in ONE parallel pass over the experts instead of k serial ones.  It is O(n^2)
//     comparisons and that is the right trade here: n = 512, every comparison is independent, and the old
//     version was O(k*n) with a serial `exp` inside.
#include "strata/kernels/launch_fail.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/tp_tail.cuh"   // [claude 12-18] the routing send fused into the plan block
#endif

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#if __has_include("strata/core/geometry_selected.hpp")
#include <map>
#include <mutex>
#include <utility>
#if defined(__HIPCC__)
#include "q4_route_bodies.cuh"   // [claude] q4topk
#include "strata/kernels/native_mmvq.hpp"   // [claude] q4topk: q4_route_shared_launch
#endif
#endif

namespace strata::kernels {
namespace {

constexpr int RT_MAX_THREADS = 512;

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.
__global__ void router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                    int* __restrict__ ids, float* __restrict__ weights) {
    // **`s_taken` IS FIRST SO THE OTHER TWO KEEP THEIR ALIGNMENT WITHOUT AN OFFSET PARAMETER**, and `s_p`'s
    // existing `s_ex + n_expert` stays correct because it is relative to `s_ex`.  One byte per expert.
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    // ---- softmax over ALL experts, for stability: the max.  A tree of `fmaxf` is EXACT and order-independent,
    // so this is bit-identical to the serial scan.
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];

    // ---- THE 512 EXPONENTIALS, ONCE EACH AND IN PARALLEL.  `exp` in double is software-emulated on this die
    // and was 5,632 serial calls before; it is 512 parallel ones now.
    for (int e = tid; e < n_expert; e += nt) s_ex[e] = exp((double) l[e] - (double) mx);
    __syncthreads();

    // ---- the sum, ascending, on one thread: see the note above on why this is NOT parallelised.
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = (float) (1.0 / s_sum);

    // ---- the selection, by rank.  `p[e] = (float)(s_ex[e] * inv)` reproduces the old expression exactly:
    // `(float)(exp((double) l[e] - (double) mx) * inv)` with `inv` a FLOAT.
    // ---- p[] ONCE.  The rank loop below compares every expert against every other, so computing
    // `(float) (s_ex[f] * inv)` INSIDE it did **512 x 512 = 262,144** double multiplies and float converts per
    // token per layer instead of 512 - and a consumer die runs FP64 at a small fraction of FP32, which is why
    // this was worth more than the branch.  The shared load stays either way; the ARITHMETIC is what goes.
    //
    // THIS IS BIT-IDENTICAL, not merely equivalent: `p[e]` is the same expression it was, computed once instead
    // of 513 times, and the comparisons then see exactly the same floats.
    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) s_p[e] = (float) (s_ex[e] * inv);
    __syncthreads();

    // ================================ THE SELECTION, IN k PASSES ================================
    //
    // **THE RANK-BY-COUNTING LOOP COMPARED EVERY EXPERT AGAINST EVERY OTHER**: 512 x 512 = 262,144 shared
    // loads and compares per token per layer, to choose ten things out of 512 - measured at 34.35 us, 63% of
    // `moe_route`'s accounted cost and the largest single item in the R3 plan.  The comment above records that
    // the FP64 ARITHMETIC inside that loop was hoisted out once already ("262,144 double multiplies per token
    // per layer instead of 512"); **the O(n^2) STRUCTURE was left, and it is the structure that costs.**
    //
    // `k` passes of a block-wide argmax is 10 x 512 = 5,120 compares - **51x less work** - and it produces the
    // SAME ORDER.  That is the whole correctness argument: scanning `e` ascending with a strict `>` keeps the
    // LOWEST index on a tie, which is exactly the rule the rank loop spelled out as
    // `else if (f < e && pf == pe) ++rank`.  A stable descending top-k, ties by index.
    for (int e = tid; e < n_expert; e += nt) s_taken[e] = 0;
    __syncthreads();

    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;               // a sentinel that loses to every real index
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv) { bv = pe; bi = e; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { s_red[tid >> 5] = bv; s_rid[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            const int nw = (nt + 31) >> 5;
            float v = (tid < nw) ? s_red[tid] : -INFINITY;
            int ix = (tid < nw) ? s_rid[tid] : n_expert;
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, v, off);
                const int oi = __shfl_down_sync(0xffffffffu, ix, off);
                if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
            }
            if (tid == 0 && ix < n_expert) {
                ids[(size_t) t * k + i] = ix;
                weights[(size_t) t * k + i] = v;
                s_taken[ix] = 1;
            }
        }
        __syncthreads();
    }
    __syncthreads();

    // ---- renormalise, with ggml's lower clamp.  Order preserved.
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}


#if defined(STRATA_HIP_GFX906)
// AMD (wave64): the same routing in ONE wavefront per token.  The block-wide kernel above spends its time in
// barriers - 10 selection passes with two __syncthreads each over 8 logical warps - not in arithmetic (43 us per
// token on gfx906).  Here every lane holds up to RW_PER probabilities in registers and each pass is a 64-lane
// butterfly argmax: no LDS round trip, no block barrier.  Bit-identical to the kernel above: fmaxf trees are
// exact, the exponentials and the (float) products are the same expressions, the sum stays one serial ascending
// scan, and the argmax keeps the lowest index on a tie (a total order, so the butterfly's association is free).
constexpr int RW_PER = 8;   // n_expert <= 64 * 8
__global__ void __launch_bounds__(64) router_top10_wave_kernel(const float* __restrict__ logits, int n_tokens,
                                                               int n_expert, int k, int* __restrict__ ids,
                                                               float* __restrict__ weights) {
    __shared__ double s_ex[64 * RW_PER];
    __shared__ double s_sum;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int lane = threadIdx.x;
    const float* l = logits + (size_t) t * n_expert;
    float lv[RW_PER];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        lv[j] = e < n_expert ? l[e] : -INFINITY;
        mx = fmaxf(mx, lv[j]);
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 64));
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        if (e < n_expert) s_ex[e] = exp((double) lv[j] - (double) mx);
    }
    __syncthreads();
    if (lane == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = (float) (1.0 / s_sum);
    float p[RW_PER];
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        p[j] = e < n_expert ? (float) (s_ex[e] * inv) : -INFINITY;
    }
    unsigned taken = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < RW_PER; ++j) {
            const int e = lane + 64 * j;
            if (e >= n_expert || (taken >> j & 1u)) continue;
            if (p[j] > bv || (p[j] == bv && e < bi)) { bv = p[j]; bi = e; }
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;
        if ((bi & 63) == lane) taken |= 1u << (bi >> 6);
        if (lane == 0) { ids[(size_t) t * k + i] = bi; weights[(size_t) t * k + i] = bv; }
    }
    if (lane == 0) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * k + i];
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        for (int i = 0; i < k; ++i)
            weights[(size_t) t * k + i] = (float) ((double) weights[(size_t) t * k + i] / sc);
    }
}
#endif  // STRATA_HIP_GFX906

#if defined(__HIPCC__)
// ---- S6, AMD: the same router, BIT-IDENTICAL, without its serial parts. Measured on RDNA4 (gfx1201) the kernel
// above took 39 us per call in decode (16% of the GPU's decode time): the ascending double sum is 512 dependent FP64
// adds (~50 cycles each there), the ten selection passes are 20 block barriers, and the renormalisation re-reads its
// ten weights from global memory one by one.  Here:
//   * the sum's ONLY use is inv = (float) (1.0 / sum).  Every term is positive and the largest is exactly 1
//     (exp(0)), so the serial sum and any other summation order both lie within 2^-43 (relative) of the exact sum
//     (|serial - exact| <= 511u, |tree - exact| <= 21u, u = 2^-53).  1.0 / x and the float cast are monotone: when
//     the bracket [tree (1 - 2^-40), tree (1 + 2^-40)] maps to ONE float, that float is the serial sum's.  Otherwise
//     (about 1 row in 1000 in the parity test, or a non-finite sum) thread 0 runs the serial sum as before;
//   * the selection runs on wave 0 alone with the probabilities in registers (16 per lane): the largest p with the
//     lowest index on ties is unique, so the butterfly finds the same expert as the block reduction did;
//   * the renormalisation sums the ten weights in rank order from registers and divides them in parallel.
// Same expressions, same operands: the ids and weights are bitwise those of router_top10_kernel (hip_router_fast
// checks it on 65,536 rows with ties, near-ties, NaN rows and the forced serial path). STRATA_HIP_ROUTER_OLD=1: the
// kernel above.
template <bool FORCE_SERIAL>
__global__ void router_top10_fast_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                                         int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ double s_dred[RT_MAX_THREADS / 32];
    __shared__ float s_inv;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nt = blockDim.x, nw = (nt + 31) >> 5;
    const float* l = logits + (size_t) t * n_expert;
    // the max: as router_top10_kernel (exact, order-independent)
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) mx = fmaxf(mx, l[e]);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (tid == 0) s_red[0] = v;
    }
    __syncthreads();
    mx = s_red[0];
    // the exponentials (the same expression), and a tree sum of them for the bracket
    double part = 0.0;
    for (int e = tid; e < n_expert; e += nt) {
        const double x = exp((double) l[e] - (double) mx);
        s_ex[e] = x;
        part += x;
    }
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_dred[warp] = part;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {   // block-uniform (every thread computed the same tot): the serial sum, exactly as router_top10_kernel
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_inv = (float) (1.0 / sum);
        }
        __syncthreads();
        inv = s_inv;
    }
    if (warp != 0) return;
    // wave 0: lane holds experts lane + 32 j; p is router_top10_kernel's expression
    constexpr int PER = 16;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        pv[j] = -INFINITY;
        if (e < n_expert) { pv[j] = (float) (s_ex[e] * inv); live |= 1u << j; }
    }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;   // a sentinel that loses to every real index
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (((live >> j) & 1u) && pv[j] > bv) { bv = pv[j]; bi = lane + 32 * j; }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;   // as router_top10_kernel: no rank i or later is written (every p left is NaN)
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) s += (double) __shfl_sync(0xffffffffu, my_w, i);
        const double sc = fmax(s, 6.103515625e-05);       // 2**-14
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = (float) ((double) my_w / sc);
        }
    } else {   // router_top10_kernel's tail exactly: unwritten ranks keep what the buffer held and are renormalised too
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

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4lat (not compiled into the Flash-Next shape): Qwen4's 256-expert top-8 with the selection as two rank rounds
// instead of k wave-0 argmax passes (each 5 dependent shuffle pairs; ~3.7 us of the fast kernel's ~5 us of work a call on
// gfx1100): an expert's rank in its wave's 32 (8 float4 LDS reads), then the rank of the waves' top-k candidates among the
// nw * k of them - the rank among all for every expert of the top k, since the experts above one of them are candidates
// too; candidate slots (wave, local rank) are in index order among equal probabilities, so the order is the fast kernel's
// (p descending, index ascending).  The max, the exponentials, the bracketed 1 / sum (and its serial fallback), p, the rank-
// order renormalisation sum and the divisions are router_top10_fast_kernel's expressions: ids and weights are bitwise its
// (rtk/mb.cpp: 65,536 rows with ties, equal rows, -inf and NaN, 0 mismatches).  A row with a NaN probability takes the fast
// kernel's selection and tail verbatim.  One block of NE threads a token.
template <int NE, int KK>
__global__ void __launch_bounds__(NE) q4_topk_rank_kernel(const float* __restrict__ logits, int n_tokens,
                                                  int* __restrict__ ids, float* __restrict__ weights) { STRATA_KACQ();
    q4_topk_rank_body<NE, KK>(logits, n_tokens, ids, weights, (int) blockIdx.x);
}

// [claude] q4topk: the top-k and verify's resident_plan in one launch.  Each block is q4_topk_rank_kernel's (its body, so
// ids and weights are bitwise its); the block that takes the last ticket of the launch's counter (every thread's release
// fence before, its acquire fence after: no block waits on another, so nothing depends on co-residency) builds the plan
// with resident_plan_kernel's body (verify_kernels.cu, copied line for line; threads 128.. of the block only take its
// barriers) and puts the counter back to 0.  Saves the plan's launch (~2.4 us in a graph) on the MoE's serial chain.
template <int NE, int KK, int PM = kQ4PlanMax>
__global__ void __launch_bounds__(NE) q4_topk_plan_kernel(const float* __restrict__ logits, int n_tokens,
                                                          int* __restrict__ ids_out, float* __restrict__ weights,
                                                          RouterPlanArgs pa, unsigned* __restrict__ ctr) { STRATA_KACQ();
    static_assert(NE >= PM && NE % 32 == 0, "q4_topk_plan_kernel: the plan needs a thread an entry");
    q4_topk_rank_body<NE, KK>(logits, n_tokens, ids_out, weights, (int) blockIdx.x);
    __shared__ unsigned s_tk;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_tk = atomicAdd(ctr, 1u);
    __syncthreads();
    if (s_tk != gridDim.x - 1) return;
    __threadfence();   // every wave: the other blocks' ids
    if (threadIdx.x == 0) *ctr = 0u;
    q4_plan_body<PM>(pa);
    if (pa.xsend != nullptr) {   // [claude 12-18] the routing to the peer (tp_exchange mode 1: the store, then the flag)
        __syncthreads();
        for (long long i = threadIdx.x; i < pa.xsend_n; i += blockDim.x) pa.xa.peer_inbox[i] = pa.xsend[i];
        tp_fused_tail(pa.xsend, pa.xsend_n, pa.xa);
    }
}

// [claude 12-24] router_recv_plan: tp_exchange_kernel's mode 2 in one block, then resident_plan_kernel's body
template <int PM>
__global__ void __launch_bounds__(256) q4_recv_plan_kernel(float4* __restrict__ mine, int n4, TpXArgs x, RouterPlanArgs pa) { STRATA_KACQ();
#if defined(STRATA_WAVE_WAIT)
    wave_wait_ge<true>(x.my_flag, *x.epoch_d + x.k);
#else
    if (threadIdx.x == 0) {
        const uint32_t want = *x.epoch_d + x.k;
        while (*(const volatile uint32_t*) x.my_flag < want) strata_spin_pause();
        __threadfence_system();
    }
#endif
    __syncthreads();
    tp_race_delay(x.epoch_d, x.rank);
    __threadfence_system();   // every wave's acquire (else stale lines of the reused inbox)
    const volatile float4* in = (const volatile float4*) x.my_inbox;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) mine[i] = const_cast<const float4*>(in)[i];
    __threadfence();
    __syncthreads();
    __threadfence();          // the ids the other waves (the block's other CU) stored
    q4_plan_body<PM>(pa);
}

// [claude 12-27] cold experts: the plan in a launch of its own (windows too wide for the top-k's block), and their copy into VRAM
template <int PM>
__global__ void __launch_bounds__(PM) plan_split_kernel(RouterPlanArgs pa) { STRATA_KACQ();
    q4_plan_body<PM>(pa);
}
__global__ void cold_fetch_kernel(const int32_t* __restrict__ pl, long long capx, int cap, long long n16) { STRATA_KACQ();
    const int m = pl[2] < cap ? pl[2] : cap;
    if (m <= 0) return;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const unsigned long long* ptr = (const unsigned long long*) (pl + ptr_off);
    const long long all = (long long) gridDim.x * blockDim.x;
    for (long long j = (long long) blockIdx.x * blockDim.x + threadIdx.x; j < (long long) m * n16; j += all) {
        const long long c = j / n16, i = j - c * n16;
        ((uint4*) ptr[capx + c])[i] = ((const uint4*) ptr[capx - 1 - c])[i];
    }
}

// the launch counters of q4_topk_plan_kernel: per device (module globals), one per plan buffer for the process's life
// (q4_plan_ctr): two launches only share a counter when they write the same plan, which would race anyway
constexpr int kQ4PlanSlots = 64;
__device__ unsigned g_q4plan_ctr[kQ4PlanSlots];
unsigned* q4_plan_ctr(const int32_t* pl) {
    static std::mutex mu;
    static std::map<std::pair<int, const int32_t*>, int> slot;
    static int next[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return nullptr; }
    unsigned* base = nullptr;
    if (hipGetSymbolAddress((void**) &base, HIP_SYMBOL(g_q4plan_ctr)) != hipSuccess) { (void) cudaGetLastError(); return nullptr; }
    std::lock_guard<std::mutex> g(mu);
    auto it = slot.find({dev, pl});
    if (it == slot.end()) {
        if (next[dev] >= kQ4PlanSlots) return nullptr;
        it = slot.emplace(std::make_pair(dev, pl), next[dev]++).first;
    }
    return base + it->second;
}
thread_local const RouterPlanArgs* t_plan = nullptr;   // router_top10_attach_plan's request, for this thread's next call
thread_local bool t_plan_taken = false;

#endif

void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode) {   // mode 0: router_top10_kernel, 1: the HIP fast kernel, 2: the fast kernel's serial path
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem = taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    if (mode == 1) {
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    if (mode == 2) {
        router_top10_fast_kernel<true><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
}
#endif

}  // namespace

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
#if defined(__HIPCC__)
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32) return false;
    if (variant < 0 || variant > 2) return false;
    launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) logits; (void) n_tokens; (void) n_expert; (void) k; (void) ids; (void) weights; (void) stream;
    (void) variant;
    return false;
#endif
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
#if defined(__HIPCC__)
    {
#if defined(STRATA_HIP_GFX906)
        // gfx906 (wave64): the one-wavefront kernel below stays the default; the S6 kernel is wave32-shaped and only
        // runs here on request (STRATA_HIP_ROUTER_FAST=1) until it is measured on this card
        static const bool old = std::getenv("STRATA_HIP_ROUTER_FAST") == nullptr;
#else
        static const bool old = std::getenv("STRATA_HIP_ROUTER_OLD") != nullptr;
#endif
        if (!old && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude] q4lat: Qwen4's 256 x 8 routing on the rank kernel above (bitwise the fast kernel's; STRATA_Q4_TOPK=0: it)
            static const bool q4_rank = [] { const char* v = std::getenv("STRATA_Q4_TOPK"); return v == nullptr || v[0] != '0'; }();
            // [claude] q4topk: a plan attached (router_top10_attach_plan) rides in the top-k's launch (STRATA_Q4_TOPK_PLAN=0: apart)
            static const bool q4_plan = [] { const char* v = std::getenv("STRATA_Q4_TOPK_PLAN"); return v == nullptr || v[0] != '0'; }();
            const RouterPlanArgs* pa = t_plan;
            t_plan = nullptr;
            unsigned* pctr = nullptr;
            if (q4_rank && q4_plan && pa != nullptr && n_expert == 256 && k == 8 && pa->n == n_tokens * k &&
                pa->ids == ids && pa->n <= kQ4PlanMax && q4_route_shared_launch(logits, n_tokens, ids, weights, pa, stream)) {
                t_plan_taken = true;   // [claude] q4topk: with the shared expert's tiles (native_mmvq.cu)
            } else if (q4_rank && q4_plan && pa != nullptr && n_expert == 256 && k == 8 && pa->n == n_tokens * k &&
                pa->ids == ids && pa->n <= kQ4PlanWide && (pctr = q4_plan_ctr(pa->pl)) != nullptr) {
                if (pa->n > kQ4PlanMax)
                    q4_topk_plan_kernel<256, 8, kQ4PlanWide><<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(logits, n_tokens, ids, weights,
                                                                                                                     *pa, pctr);
                else
                q4_topk_plan_kernel<256, 8><<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(logits, n_tokens, ids, weights,
                                                                                                    *pa, pctr);
                t_plan_taken = true;
            } else if (q4_rank && n_expert == 256 && k == 8)
                q4_topk_rank_kernel<256, 8><<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(logits, n_tokens, ids, weights);
            else
#endif
            launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                strata::kernels::launch_failed("router_top10 launch: %s\n", cudaGetErrorString(e));
            }
            if (stream == nullptr) {
                const cudaError_t s = cudaDeviceSynchronize();
                if (s != cudaSuccess) {
                    strata::kernels::launch_failed("router_top10: %s\n", cudaGetErrorString(s));
                }
            }
            return;
        }
    }
#endif
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        strata::kernels::launch_failed("router_top10: k %d exceeds the kernel's 64\n", k);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        strata::kernels::launch_failed("router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
    }
#if defined(STRATA_HIP_GFX906)
    if (n_expert <= 64 * RW_PER && !std::getenv("STRATA_ROUTER_BLOCK")) {
        router_top10_wave_kernel<<<(unsigned) n_tokens, 64, 0, (cudaStream_t) stream>>>(logits, n_tokens, n_expert, k,
                                                                                       ids, weights);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            strata::kernels::launch_failed("router_top10 launch: %s\n", cudaGetErrorString(e));
        }
        if (stream == nullptr && cudaDeviceSynchronize() != cudaSuccess) strata::kernels::launch_failed("router_top10: the card did not finish\n");
        return;
    }
#endif
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;                  // at least one full warp, for the reductions
    // the selection's taken-mask, then n_expert doubles for the exponentials, then n_expert floats for the
    // probabilities.  The mask is first so the two aligned arrays need no offset parameter.
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem =
        taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        strata::kernels::launch_failed("router_top10 launch: %s\n", cudaGetErrorString(e));
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            strata::kernels::launch_failed("router_top10: %s\n", cudaGetErrorString(s));
        }
    }
}

#if __has_include("strata/core/geometry_selected.hpp")
bool router_recv_plan(float* buf, long long n, const TpXArgs& xa, const RouterPlanArgs& plan, void* stream) {
#if defined(__HIPCC__)
    if (plan.n < 1 || plan.n > kQ4PlanWide || n < 4 || (n & 3) != 0 || ((uintptr_t) buf & 15u) != 0) return false;
    if (plan.n > kQ4PlanMax) q4_recv_plan_kernel<kQ4PlanWide><<<1, 256, 0, (cudaStream_t) stream>>>((float4*) buf, (int) (n / 4), xa, plan);
    else q4_recv_plan_kernel<kQ4PlanMax><<<1, 256, 0, (cudaStream_t) stream>>>((float4*) buf, (int) (n / 4), xa, plan);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        strata::kernels::launch_failed("router_recv_plan launch: %s\n", cudaGetErrorString(e));
    }
    return true;
#else
    (void) buf; (void) n; (void) xa; (void) plan; (void) stream;
    return false;
#endif
}
void router_top10_attach_plan(const RouterPlanArgs* plan) {
#if defined(__HIPCC__)
    t_plan = plan;
    t_plan_taken = false;
#else
    (void) plan;
#endif
}
bool router_top10_plan_taken() {
#if defined(__HIPCC__)
    const bool r = t_plan_taken;
    t_plan_taken = false;
    t_plan = nullptr;
    return r;
#else
    return false;
#endif
}

void resident_plan_split(const RouterPlanArgs& pa, void* stream) {
    if (pa.n <= 128) plan_split_kernel<128><<<1, 128, 0, (cudaStream_t) stream>>>(pa);
    else if (pa.n <= 256) plan_split_kernel<256><<<1, 256, 0, (cudaStream_t) stream>>>(pa);
    else if (pa.n <= 512) plan_split_kernel<512><<<1, 512, 0, (cudaStream_t) stream>>>(pa);
    else { strata::kernels::launch_failed("resident_plan_split: %d entries\n", pa.n); }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { strata::kernels::launch_failed("resident_plan_split launch: %s\n", cudaGetErrorString(e)); }
}
void cold_fetch(const int32_t* pl, long long capx, int cap, long long blob_bytes, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { strata::kernels::launch_failed("cold_fetch: a blob of %lld bytes\n", blob_bytes); }
    cold_fetch_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(pl, capx, cap, blob_bytes / 16);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) { strata::kernels::launch_failed("cold_fetch launch: %s\n", cudaGetErrorString(e)); }
}
#endif

}  // namespace strata::kernels
