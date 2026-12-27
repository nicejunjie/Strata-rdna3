// src/kernels/cuda/q4_route_bodies.cuh - [claude] q4topk: Qwen4's routing bodies shared by router_top10.cu (top-k, top-k +
// plan) and native_mmvq.cu (top-k + plan + shared expert): q4_topk_rank_kernel's body for row t, and resident_plan_kernel's
// body (verify_kernels.cu, copied line for line; a block of at least kQ4PlanMax threads, the ones past it only take the
// barriers).  Only in the geometry-selected (Qwen4) build; every kernel that runs them is bitwise the separate launches'.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "strata/kernels/router_top10.hpp"

namespace strata::kernels {
namespace {

constexpr int kQ4PlanMax = 128;   // verify_kernels.cu's kResidentPlanMax
constexpr int kQ4PlanWide = 256;  // [claude 12-23] 17..32 rows x 8: every thread of the top-k's 256-thread block owns an entry (kResidentPlanWide's body)

template <int NE, int KK>
__device__ __forceinline__ void q4_topk_rank_body(const float* __restrict__ logits, int n_tokens,
                                                  int* __restrict__ ids, float* __restrict__ weights, const int t) {
    __shared__ float s_red[NE / 32];
    __shared__ double s_dred[NE / 32];
    __shared__ double s_ex[NE];
    __shared__ float s_p[NE];
    __shared__ float s_w[32];
    __shared__ int s_wi[32];
    __shared__ float s_cp[NE];
    __shared__ int s_ci[NE];
    __shared__ float s_inv;
    constexpr int k = KK;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int nw = NE / 32;
    const float* l = logits + (size_t) t * NE;
    const float lv = l[tid];
    float mx = lv;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    mx = s_red[0];
#pragma unroll
    for (int w = 1; w < nw; ++w) mx = fmaxf(mx, s_red[w]);
    const double x = exp((double) lv - (double) mx);
    s_ex[tid] = x;
    double part = x;
    for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
    if (lane == 0) s_dred[warp] = part;
    __syncthreads();
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < NE; ++e) sum += s_ex[e];
            s_inv = (float) (1.0 / sum);
        }
        __syncthreads();
        inv = s_inv;
    }
    const float p = (float) (x * inv);
    s_p[tid] = p;
    __syncthreads();
    // rank in the order (p descending, index ascending) - the fast kernel's argmax order - in two rounds: an expert's rank in
    // its wave's 32, then, for the ones ranked under k there (every expert of the top k is), the rank among those candidates,
    // which is its rank among all for every expert of the top k (the experts above one of them are all candidates too)
    const bool nan_row = __syncthreads_or(p != p);
    if (!nan_row) {
        int c = 0;
        const float4* p4 = reinterpret_cast<const float4*>(s_p + warp * 32);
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
        if (c < kc) { s_cp[warp * kc + c] = p; s_ci[warp * kc + c] = tid; }   // slot order = index order among equal p (warps ascending, ranks by index)
        __syncthreads();
        constexpr int nc = nw * kc;
        if (tid < nc) {
            const float cp = s_cp[tid];
            int r = 0;
            const float4* c4 = reinterpret_cast<const float4*>(s_cp);
#pragma unroll
            for (int j4 = 0; j4 < nc / 4; ++j4) {
                const float4 q = c4[j4];
                const int j = 4 * j4;
                r += (q.x > cp || (q.x == cp && j < tid)) ? 1 : 0;
                r += (q.y > cp || (q.y == cp && j + 1 < tid)) ? 1 : 0;
                r += (q.z > cp || (q.z == cp && j + 2 < tid)) ? 1 : 0;
                r += (q.w > cp || (q.w == cp && j + 3 < tid)) ? 1 : 0;
            }
            if (r < k) { s_w[r] = cp; s_wi[r] = s_ci[tid]; }
        }
        __syncthreads();
        if (tid < k) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) s_w[i];
            const double sc = fmax(s, 6.103515625e-05);
            ids[(size_t) t * k + tid] = s_wi[tid];
            weights[(size_t) t * k + tid] = (float) ((double) s_w[tid] / sc);
        }
        return;
    }
    // NaN probabilities: the fast kernel's selection and tail, verbatim
    if (warp != 0) return;
    constexpr int PER = NE / 32;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) { pv[j] = s_p[lane + 32 * j]; live |= 1u << j; }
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

template <int PM = kQ4PlanMax>
__device__ __forceinline__ void q4_plan_body(const RouterPlanArgs& pa) {
    // ---- resident_plan_kernel (verify_kernels.cu), threads >= PM idle but at every barrier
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
    __shared__ int32_t s_ids[PM];
    __shared__ int32_t s_excl[PM];
    __shared__ int32_t s_wsum[PM / 32];
    __shared__ int32_t s_excl2[PM];     // the cold experts' (pa.cold_from)
    __shared__ int32_t s_wsum2[PM / 32];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    const bool act = tid < PM;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0 && !(partial && eid >= 0 && eid < n_expert)) atomicOr(&s_bad, 1);
        if (pa.usage != nullptr && eid >= 0 && eid < n_expert) atomicAdd(pa.usage + eid, 1u);   // [claude q4reg] the tier's usage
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
    const bool split = pa.cold_from > 0, cold = split && slot >= pa.cold_from;
    const bool first_any = (tid < n && first_j == tid && slot >= 0);
    const bool is_first = first_any && !cold;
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
    if (act) s_excl[tid] = pref - my_pack;
    if (act && lane == 31) {
        s_wsum[warp] = pref;
    }
    if (split) {
        const int pack2 = first_any && cold ? (count_same << 16) | 1 : 0;
        int pref2 = pack2;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref2, d);
            if (lane >= d) pref2 += up;
        }
        if (act) s_excl2[tid] = pref2 - pack2;
        if (act && lane == 31) s_wsum2[warp] = pref2;
    }
    __syncthreads();
    if (!act) return;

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
        for (int w = 0; w < PM / 32; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    int res_sum = 0, cold_sum = 0;
    if (split) {
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) { res_sum += s_wsum[w]; cold_sum += s_wsum2[w]; }
    }
    if (cold && tid < n) {   // a cold group and its entries: behind every resident one
        int tot = s_excl2[first_j];
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) if (w < (first_j >> 5)) tot += s_wsum2[w];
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
    if (tid < n && slot >= 0 && !cold) {   // (partial: an entry of an expert another card holds gets no row)
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < PM / 32; ++w) sum += s_wsum[w];
        const int groups = sum & 0xffff, entries = split ? (res_sum >> 16) + (cold_sum >> 16) : partial ? (sum >> 16) : n;
        start[groups] = split ? res_sum >> 16 : entries;
        start2[split ? cold_sum & 0xffff : 0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = split ? cold_sum & 0xffff : 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

}  // namespace
}  // namespace strata::kernels
#endif
