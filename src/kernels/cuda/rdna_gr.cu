// src/kernels/cuda/rdna_gr.cu - an RDNA3 (gfx1100) hyper-connection read: split-K down + partial-folding up.
// Same maths as fused_gr_read_multi, another summation order (opt-in, STRATA_GR_RDNA=1):
//   down: block (8-row group, stream c, half h) dots its rows with R'[c,h] * w_norm[c,h] (no rms yet) and, for row
//         group 0, writes the slice's sum of squares;  w_down . xn = sum_c rs[c] * partial[c]  (rs is per stream).
//   up:   every block folds the 8 partials into lo (and block 0 into inject_out / rs) in its prologue, then four lanes
//         per w_up row, two xor steps per token.  No counters, no inter-block order: safe on any stream.
#include "strata/kernels/launch_fail.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/dp4a.hpp"   // strata_spin_pause
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <chrono>
#if __has_include("strata/core/geometry_selected.hpp")
#include <type_traits>   // [claude 12-15] GrArgT
#endif

#ifndef STRATA_GR_WPE
#define STRATA_GR_WPE 8
#endif
namespace strata::kernels {
namespace {
// [claude] q4gr-20261206: the widths come from the compiled geometry (Flash-Next: N 2560, HC 4, LR 320; q4_lite: N 2048,
// HC 4, LR 256); every tiling assumption below is a static_assert, so a shape the kernels cannot serve fails the build
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr, PR = LR + HC;   // partial rows: LR down + HC inject (320 + 4)
constexpr int H = N / 2;                  // half-stream slice (1280; q4_lite 1024)
constexpr int TH = 256, WV = TH / 32;     // threads, waves (wave32)
constexpr int HQ = H / 8 / 32;            // uint4 per lane per row slice (5; q4_lite 4)
constexpr int UC = 16;                    // up: columns per block (x 4 streams = 64 rows = 256 quarter-rows)
constexpr int UB = N / UC;                // up blocks (160; q4_lite 128)
constexpr int UQ = LR / 32;               // up: uint4 (8 values) per lane of a w_up row, four lanes a row (10; q4_lite 8)
constexpr int NBX = LR / (2 * WV) + 1;    // the RW 2 down grid's x extent with the inject group (21; q4_lite 17)
static_assert(N % 2 == 0 && H % (8 * 32) == 0, "rdna_gr down: a half-stream slice is whole uint4 chunks for every lane");
static_assert((H / 4) % 32 == 0, "rdna_gr down: the staging loop's token index must be wave-uniform (H / 4 a multiple of 32)");
static_assert(H % 32 == 0 && D % 32 == 0 && LR % 32 == 0, "rdna_gr: int8 scales are per 32 values");
static_assert(HC * UC * 4 == TH, "rdna_gr up: four lanes per row, HC * UC rows per block");
static_assert(N % UC == 0 && 32 % UC == 0 && 32 / UC == 2, "rdna_gr up: two blocks per q8_1 group (q8_tail)");
static_assert(LR % (2 * WV) == 0, "rdna_gr down: whole row groups, the inject rows in group LR / (RW * WV)");
static_assert(LR % 4 == 0 && (LR / 4) % 8 == 0, "rdna_gr up: A8 quantizes lo in aligned 8-lane groups of float4");
static_assert(UB <= NBX * 2 * HC, "rdna_gr_fused: the up pass's blocks are a subset of the down grid");
static_assert(HC <= 2 * WV && (PR - LR) == HC, "rdna_gr: the inject rows");
static_assert(kFusedGrMaxT * HC <= TH && kFusedGrMaxT * UC <= TH, "rdna_gr up: per-token lanes");
static_assert((size_t) kFusedGrMaxT * 2 * HC * PR + (size_t) kFusedGrMaxT * 2 * HC <= 22000, "rdna_gr: STRATA_GR_INJ_CHECK's second buffer");

unsigned* g_gr_bar[64] = {};   // STRATA_GR_FUSED: per device {arrived, generation}, zeroed at load (rdna_r8_scratch_init)
struct RdnaGr { FusedGrArgs a[kFusedGrMaxT]; float* part; float* ss; unsigned* bar = nullptr; };   // bar: STRATA_GR_FUSED grid barrier   // part [T][2*HC][PR], ss [T][2*HC]
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] hc one pass at 9..16 rows (STRATA_GR_WIDE): rdna_gr_fused2<T> for T > kFusedGrMaxT takes this wider
// argument block; T <= kFusedGrMaxT keep RdnaGr (the same type, so their code objects are unchanged)
constexpr int kGrWideT = 16;
struct RdnaGrWide { FusedGrArgs a[kGrWideT]; float* part; float* ss; unsigned* bar = nullptr; };
struct RdnaGrOnce { FusedGrArgs a[kGrWideT]; float* fold; unsigned* bar; int n; };   // rdna_gr_once.cuh
// [claude 12-24] gr_receive_attach: bo_prev holds this card's half of the sum, `in` the peer's (rows of N), once its flag is up
struct GrNoRecv { static constexpr bool on = false; };
struct GrRecv { static constexpr bool on = true; const float* in; const uint32_t* flag; const uint32_t* epoch_d; uint32_t k; int rank; bool vram; };
thread_local GrRecv t_recv{};
thread_local float* t_recv_mine = nullptr;      // set: a receive is attached
thread_local long long t_recv_n = 0;
#if defined(STRATA_GR2_TRACE)   // harness only (mxr.cpp): the peer's half "arrives" at a time set by the kernel before; stamp 7 = seen
__device__ unsigned long long g_gr2_tr[256 * 8], g_gr2_go;
#endif
/// Is the peer's half there?  One group looks at the flag: it lives in uncached memory, and 160 groups reading it held up everything behind it
/// (harness mxr: 2 us a mixer; every wave looking between its loads: 22 us).  Group 0 passes it on through `relay`, a word in the L2 (its own word of the
/// device's barrier block), and clears it again behind the kernel's last barrier (gr_recv_done).
__device__ __forceinline__ bool gr_recv_flag(const GrRecv& r) {
#if defined(STRATA_GR2_TRACE)
    { const uint32_t f = __hip_atomic_load(r.flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); asm volatile("" :: "v"(f)); }
    return wall_clock64() >= *(volatile unsigned long long*) &g_gr2_go;
#elif defined(__HIP_PLATFORM_AMD__)
    if (r.vram) return __hip_atomic_load(r.flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) >= *r.epoch_d + r.k;
    return *(const volatile uint32_t*) r.flag >= *r.epoch_d + r.k;
#else
    return *(const volatile uint32_t*) r.flag >= *r.epoch_d + r.k;
#endif
}
/// This wave's look at the relay, no wait.
__device__ __forceinline__ bool gr_recv_here(const unsigned* relay) {
    int y = 0;
    if ((threadIdx.x & 31) == 0) y = __hip_atomic_load(relay, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0;
    return __builtin_amdgcn_readfirstlane(y) != 0;
}
/// The group's one look at the flag itself (`w`: a word of its LDS nobody uses yet): there already is the common case, and costs no relay.
__device__ __forceinline__ bool gr_recv_look(const GrRecv& r, uint32_t* w) {
    if (threadIdx.x == 0) *(volatile uint32_t*) w = gr_recv_flag(r) ? 1u : 0u;
    __syncthreads();
    const bool y = *(volatile uint32_t*) w != 0;
    __syncthreads();
    return y;
}
/// `here`: gr_recv_look's answer.
__device__ __forceinline__ void gr_recv_wait(const GrRecv& r, unsigned* relay, bool here) {
    if (threadIdx.x < 32 && (!here || blockIdx.x == 0)) {   // wave 0 as a whole: no loop that only one lane is in (it can hang on gfx11)
#if defined(GO_NORELAY)
        while (!__builtin_amdgcn_readfirstlane((int) gr_recv_flag(r))) strata_spin_pause();
#else
        if (blockIdx.x == 0) {
            while (!__builtin_amdgcn_readfirstlane((int) gr_recv_flag(r))) strata_spin_pause();
            __hip_atomic_store(relay, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else
            while (!__builtin_amdgcn_readfirstlane((int) __hip_atomic_load(relay, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))) strata_spin_pause();
#endif
#if defined(STRATA_GR2_TRACE)
        if (threadIdx.x == 0) g_gr2_tr[blockIdx.x * 8 + 7] = wall_clock64();
#endif
    }
    __syncthreads();
    __threadfence_system();   // every wave's acquire (else stale lines of the reused inbox)
}
/// Behind the last barrier: every group is past the wait.
__device__ __forceinline__ void gr_recv_done(unsigned* relay) {
    if (blockIdx.x == 0 && threadIdx.x == 0) __hip_atomic_store(relay, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float gr_recv_add(float mine, float peer, int rank) { return rank == 0 ? mine + peer : peer + mine; }
__device__ __forceinline__ float4 gr_recv_add(const float4 a, const float4 b, int rank) {
    return make_float4(gr_recv_add(a.x, b.x, rank), gr_recv_add(a.y, b.y, rank), gr_recv_add(a.z, b.z, rank), gr_recv_add(a.w, b.w, rank));
}
float* g_gr_fold[64] = {};
float* g_gr_fold32[64] = {};   // rdna_gr_once32.cuh
template <int T> using GrArgT = typename std::conditional<(T > kFusedGrMaxT), RdnaGrWide, RdnaGr>::type;
#endif

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ntload(const uint4* p) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
// wave32 all-reduce with DPP and permlanex16 (no LDS round trip, unlike __shfl_xor's ds_bpermute)
__device__ __forceinline__ float dpp_f(float v, int ctrl);
#define STRATA_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false))
__device__ __forceinline__ float wsum(float v) {
    v += STRATA_DPP(v, 0xB1);    // quad_perm [1,0,3,2]
    v += STRATA_DPP(v, 0x4E);    // quad_perm [2,3,0,1]
    v += STRATA_DPP(v, 0x141);   // row_half_mirror: 8-lane sums
    v += STRATA_DPP(v, 0x140);   // row_mirror: 16-lane sums
    int x16 = __builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false);
#if !defined(__clang_major__) || __clang_major__ != 22   // [claude 12-20] #45: clang 22 (our SDK) verified unaffected; the pin costs TP decode 0.7 %
    asm volatile("" : "+v"(x16));   // [claude 12-20] #45: pinned - clang 20 (ROCm 7.1.1) sank v_permlanex16 into a later lane-0 branch (wrong sums)
#endif
    v += __int_as_float(x16);
    return v;
}
__device__ __forceinline__ float dot8(const uint4 w, const float4 x0, const float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc); acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc); acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc); acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc); acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

template <int T, int RW>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_down(RdnaGr m) { STRATA_KACQ();
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;   // slice = 2c + h
    uint4 wv4[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
        if (act[r]) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;   // this slice's first element in D
    // stage R'[c,h] * w_norm for every token: one flattened (token, float4) loop, loads of several tokens in flight
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
            *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    if (rg == 0) {   // the slice's sums of squares (only row group 0 publishes them)
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));   // explicit: the same in every instance
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
    // tokens in pairs: the weights stay in registers, the accumulators do not grow with T
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) { b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]); b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]); }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]), v1 = wsum(acc1[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (act[r] && lane == 1 && two) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
        }
    }
}


// ---- STRATA_GR_RDNA_Q8: the same two kernels on int8 + fp16-scale weights (hc_r8 layout; inject rows stay BF16)
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float dot8q(const uint2 w, float d, const float4 x0, const float4 x1, float acc) {
    float s = 0.0f;
    s = fmaf((float) (int8_t) (w.x), x0.x, s);       s = fmaf((float) (int8_t) (w.x >> 8), x0.y, s);
    s = fmaf((float) (int8_t) (w.x >> 16), x0.z, s); s = fmaf((float) (int8_t) (w.x >> 24), x0.w, s);
    s = fmaf((float) (int8_t) (w.y), x1.x, s);       s = fmaf((float) (int8_t) (w.y >> 8), x1.y, s);
    s = fmaf((float) (int8_t) (w.y >> 16), x1.z, s); s = fmaf((float) (int8_t) (w.y >> 24), x1.w, s);
    return fmaf(d, s, acc);
}
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
}
constexpr size_t r8_soff(size_t n) { return (n + 255) / 256 * 256; }

template <int T, int RW>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_down_q8(RdnaGr m) { STRATA_KACQ();
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    const int8_t* qd = m.a[0].r8_down;
    const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    uint4 wb[RW][HQ];   // the BF16 inject rows
    bool act[RW], inj[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        inj[r] = row >= LR;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        if (!act[r]) continue;
        if (!inj[r]) {
            const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
            const uint16_t* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
            for (int q = 0; q < HQ; ++q) { wq[r][q] = ntload2(w2 + lane + 32 * q); wd[r][q] = h2f(s2[(lane + 32 * q) >> 2]); }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) (row - LR) * D + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wb[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;   // this slice's first element in D
    // stage R'[c,h] * w_norm for every token: one flattened (token, float4) loop, loads of several tokens in flight
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
            *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    if (rg == 0) {   // the slice's sums of squares (only row group 0 publishes them)
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));   // explicit: the same in every instance
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) { b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]); b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]); }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (!inj[r]) {
                    acc0[r] = dot8q(wq[r][q], wd[r][q], a0, a1, acc0[r]);
                    acc1[r] = dot8q(wq[r][q], wd[r][q], b0, b1, acc1[r]);
                } else {
                    acc0[r] = dot8(wb[r][q], a0, a1, acc0[r]);
                    acc1[r] = dot8(wb[r][q], b0, b1, acc1[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]), v1 = wsum(acc1[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (act[r] && lane == 1 && two) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
        }
    }
}


// ---- STRATA_GR_RDNA_A8: the Q8 read with int8 activations (per-32 scale, q8_1-style rounding) and int8 dot4
__device__ __forceinline__ float max8(float v) {   // max over each aligned group of 8 lanes (DPP row_xmask 1, 2, 4)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    return v;
}
// 4 floats of an aligned 32-group (8 lanes x 4) -> 4 int8 + the group scale (written by the group's first lane)
__device__ __forceinline__ void quant4(float4 x, uint32_t* q, float* d, bool first) {
    const float amax = max8(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float dd = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int a = __float2int_rn(x.x * id), b = __float2int_rn(x.y * id), c = __float2int_rn(x.z * id), e = __float2int_rn(x.w * id);
    *q = (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (e & 0xff) << 24);
    if (first) *d = dd;
}
__device__ __forceinline__ int dot8i(uint2 w, uint2 a) {
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y, __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, 0, false), false);
}
// [claude 12-24] the int8 dots' order (every row count, so batched == alone): the 32 products under one scale pair are summed as integers,
// a group's value is gr_leaf, the groups are summed in the plain binary tree (g with g ^ 1, ^ 2, ^ 4, ...).  Fewer roundings than the
// 8-value chains before it, and the order rdna_gr_once reaches on the matrix cores with every weight read once.
__device__ __forceinline__ int dot8i(uint2 w, uint2 a, int acc) {
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y, __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, acc, false), false);
}
#if __has_include("strata/core/geometry_selected.hpp")
#include "rdna_gr_x6.cuh"
#include "rdna_gr_x4.cuh"
#define GR_X6_P , int XB = 0   // (the up kernels' forms of a matrix read as stored: 6 Q6_K, 4 Q4_K; other geometries keep their kernels as they were, names included)
#define GR_X6_A , XB
#else
#define GR_X6_P
#define GR_X6_A
constexpr int XB = 0;
#endif
__device__ __forceinline__ float gr_leaf(float scale, int sum) { return fmaf(scale, (float) sum, 0.0f); }   // + 0.0f: never contracted into the tree's adds
// The forms without fused2's ticket barrier (a card without room for its grid, GR_ROOM) take that order too, or a window of one row count
// would round differently from the same row alone.  Only the geometry build has fused2; the other keeps its 8-value chains.
#if __has_include("strata/core/geometry_selected.hpp")
constexpr bool GR_LEAF_ORDER = true;
static_assert(HQ == 4 && H == 1024 && UQ == 8, "gr_leaf: a lane is one 32-value group of the slice, two of an up row");
#else
constexpr bool GR_LEAF_ORDER = false;
#endif

// STRATA_GR_INJ_UP=1 (!INJ): the inject rows' slice dots in their own blocks (row group LR / 16, one per slice) with
// no LDS - wave w takes (row, token) items w, w + 8, ...; each is the INJ kernel's lane chunks and dot8 order over
// R'[c,h] * w_norm (the staging expressions), then wsum. The int8 blocks then need no float copy of the rows.
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-28] A lane's four chunks of 8 weights of inject row `row`, as numbers: BF16 as before, or a GGUF's Q8_0 rows with the file's own codes
// and scales (int8 plane + fp16 scales, hc_r8's layout) - they were rounded to BF16 before.  One dot for both: dot8's order.
struct GrInj { float v[HQ][8]; };
template <bool NT = true>
__device__ __forceinline__ GrInj inj_load(const uint16_t* wi, bool q8, int row, int e0, int lane) {
    GrInj o;
    if (q8) {
        const int8_t* const q = reinterpret_cast<const int8_t*>(wi) + (size_t) row * D + e0;
        const uint16_t* const sc = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(wi) + r8_soff((size_t) HC * D)) + ((size_t) row * D + e0) / 32;
        uint2 w[HQ]; uint16_t d[HQ];
#pragma unroll
        for (int qq = 0; qq < HQ; ++qq) {
            const uint2* const p = reinterpret_cast<const uint2*>(q) + lane + 32 * qq;
            w[qq] = NT ? ntload2(p) : *p;
            d[qq] = sc[(lane + 32 * qq) >> 2];
        }
#pragma unroll
        for (int qq = 0; qq < HQ; ++qq) {
            const float f = h2f(d[qq]);
#pragma unroll
            for (int i = 0; i < 8; ++i) o.v[qq][i] = f * (float) (int8_t) ((i < 4 ? w[qq].x : w[qq].y) >> (8 * (i & 3)));
        }
        return o;
    }
    const uint4* const w4 = reinterpret_cast<const uint4*>(wi + (size_t) row * D + e0);
    uint4 w[HQ];
#pragma unroll
    for (int qq = 0; qq < HQ; ++qq) w[qq] = NT ? ntload(w4 + lane + 32 * qq) : w4[lane + 32 * qq];
#pragma unroll
    for (int qq = 0; qq < HQ; ++qq) {
        const uint32_t x[4] = {w[qq].x, w[qq].y, w[qq].z, w[qq].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) { o.v[qq][2 * i] = __uint_as_float(x[i] << 16); o.v[qq][2 * i + 1] = __uint_as_float(x[i] & 0xffff0000u); }
    }
    return o;
}
__device__ __forceinline__ float inj_dot(const float (&w)[8], const float4 a, const float4 b, float acc) {
    acc = fmaf(w[0], a.x, acc); acc = fmaf(w[1], a.y, acc); acc = fmaf(w[2], a.z, acc); acc = fmaf(w[3], a.w, acc);
    acc = fmaf(w[4], b.x, acc); acc = fmaf(w[5], b.y, acc); acc = fmaf(w[6], b.z, acc); return fmaf(w[7], b.w, acc);
}
#endif
template <int T>
__device__ __forceinline__ void inject_slice(const RdnaGr& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inject + (size_t) row * D + e0);
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
#if __has_include("strata/core/geometry_selected.hpp")
        (void) w4;
        const GrInj wb = inj_load(a.w_inject, a.q8_inj, row, e0, lane);
#else
        uint4 wb[HQ];
#pragma unroll
        for (int q = 0; q < HQ; ++q) wb[q] = ntload(w4 + lane + 32 * q);
#endif
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u);
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
#if __has_include("strata/core/geometry_selected.hpp")
            acc = inj_dot(wb.v[q], v[0], v[1], acc);
#else
            acc = dot8(wb[q], v[0], v[1], acc);
#endif
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

template <int T, int RW, bool INJ = true>
__device__ __forceinline__ void down_a8_body(const RdnaGr& m, const int bx, const int by) {
    // !INJ (STRATA_GR_INJ_UP): the 4 BF16 inject rows are rdna_gr_up's extra blocks - no float copy of the rows here
    __shared__ __align__(16) float xs[INJ ? T : 1][INJ ? H : 4];   // float rows, for the BF16 inject rows
    __shared__ __align__(16) uint32_t xq[T][H / 4];       // int8 rows
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    constexpr bool LEAF = GR_LEAF_ORDER;   // [claude 12-27] (beside a BF16 up matrix, INJ, too: the order of rdna_gr_once<.., true>)
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if constexpr (!INJ) {
        if (rg == LR / (RW * WV)) { if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice); return; }
    }
    const int8_t* qd = m.a[0].r8_down;
    const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    uint4 wb[RW][HQ];
    bool act[RW], inj[RW];
    bool any_inj = false;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        inj[r] = INJ && row >= LR;
        act[r] = row < LR || (INJ && row < PR && m.a[0].w_inject != nullptr);
        any_inj |= inj[r] && act[r];
        if (!act[r]) continue;
        if (!inj[r]) {
            const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
            const uint16_t* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
            for (int q = 0; q < HQ; ++q) { const int ch = LEAF ? 4 * lane + q : lane + 32 * q; wq[r][q] = ntload2(w2 + ch); wd[r][q] = h2f(s2[ch >> 2]); }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) (row - LR) * D + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wb[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;   // this slice's first element in D
    // stage R'[c,h] * w_norm for every token: one flattened (token, float4) loop, loads of several tokens in flight
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
            const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            if constexpr (INJ) *reinterpret_cast<float4*>(&xs[k][i]) = v;
            quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
    }
    if (rg == 0) {   // the slice's sums of squares (only row group 0 publishes them)
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));   // explicit: the same in every instance
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
        int isum[RW];   // LEAF: the lane's group of 32 products
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc[r] = 0.0f; isum[r] = 0; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = LEAF ? 4 * lane + q : lane + 32 * q;   // chunk of 8 values
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (LEAF && !inj[r]) isum[r] = dot8i(wq[r][q], av, isum[r]);
                else if (!inj[r]) acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
                else if (INJ && any_inj) {
                    if constexpr (INJ) {
                    const int ci = lane + 32 * q;
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ci * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ci * 8 + 4]);
                    acc[r] = dot8(wb[r][q], x0, x1, acc[r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(LEAF && !inj[r] ? gr_leaf(wd[r][0] * xd[k][lane], isum[r]) : acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

// [#20, superbaenawa b26c295d5] T2-T5 only: the sums of squares by row group k (token k), the staging loop's token
// index wave-uniform, the gate weight once per block.  Same bits as down_a8_body.  T1 and T6+ keep down_a8_body: at T6+
// the up pass's VGPRs rise (116 -> 130, 12 -> 10 waves/SIMD), which cuts the grid barrier's co-residency margin.
template <int T, int RW, bool INJ = true>
__device__ __forceinline__ void down_a8_body_lds(const RdnaGr& m, const int bx, const int by) {
    // !INJ (STRATA_GR_INJ_UP): the 4 BF16 inject rows are rdna_gr_up's extra blocks - no float copy of the rows here
    __shared__ __align__(16) float xs[INJ ? T : 1][INJ ? H : 4];   // float rows, for the BF16 inject rows
    __shared__ __align__(16) uint32_t xq[T][H / 4];       // int8 rows
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    constexpr bool LEAF = GR_LEAF_ORDER;   // [claude 12-27] (beside a BF16 up matrix, INJ, too: the order of rdna_gr_once<.., true>)
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if constexpr (!INJ) {
        if (rg == LR / (RW * WV)) { if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice); return; }
    }
    const int8_t* qd = m.a[0].r8_down;
    const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    uint4 wb[RW][HQ];
    bool act[RW], inj[RW];
    bool any_inj = false;
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        inj[r] = INJ && row >= LR;
        act[r] = row < LR || (INJ && row < PR && m.a[0].w_inject != nullptr);
        any_inj |= inj[r] && act[r];
        if (!act[r]) continue;
        if (!inj[r]) {
            const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
            const uint16_t* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
            for (int q = 0; q < HQ; ++q) { const int ch = LEAF ? 4 * lane + q : lane + 32 * q; wq[r][q] = ntload2(w2 + ch); wd[r][q] = h2f(s2[ch >> 2]); }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) (row - LR) * D + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wb[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;   // this slice's first element in D
    __shared__ float gws[T];   // 2 * sigm(inj_prev[c] / HC) per token, once per block
    if (t < T && m.a[t].apply) gws[t] = 2.0f * sigm(m.a[t].inj_prev[c] / (float) HC);
    __syncthreads();
    // stage R'[c,h] * w_norm for every token: one flattened (token, float4) loop, loads of several tokens in flight
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        // H / 4 items per token (320; q4_lite 256), a multiple of the wave (static_assert): k is wave-uniform, so m.a[k] is a scalar load
        const int k = __builtin_amdgcn_readfirstlane(it / (H / 4)), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = gws[k];
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
            const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            if constexpr (INJ) *reinterpret_cast<float4*>(&xs[k][i]) = v;
            quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
    }
    if (rg < T) {   // the slice's sums of squares: row group k publishes token k's (same order as one block doing all)
        {
            const int k = rg;
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));   // explicit: the same in every instance
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][0] = v;
        }
    }
    __syncthreads();
    if (rg < T && t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][0];
        m.ss[rg * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
        int isum[RW];   // LEAF: the lane's group of 32 products
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc[r] = 0.0f; isum[r] = 0; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = LEAF ? 4 * lane + q : lane + 32 * q;   // chunk of 8 values
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (LEAF && !inj[r]) isum[r] = dot8i(wq[r][q], av, isum[r]);
                else if (!inj[r]) acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
                else if (INJ && any_inj) {
                    if constexpr (INJ) {
                    const int ci = lane + 32 * q;
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ci * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ci * 8 + 4]);
                    acc[r] = dot8(wb[r][q], x0, x1, acc[r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(LEAF && !inj[r] ? gr_leaf(wd[r][0] * xd[k][lane], isum[r]) : acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int RW, bool INJ = true>
__device__ __forceinline__ void down_a8_any(const RdnaGr& m, const int bx, const int by) {
    if constexpr (T >= 2 && T <= 5) down_a8_body_lds<T, RW, INJ>(m, bx, by);
    else down_a8_body<T, RW, INJ>(m, bx, by);
}

template <int T, int RW, bool INJ = true>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_down_a8(RdnaGr m) {
    down_a8_any<T, RW, INJ>(m, blockIdx.x, blockIdx.y);
}

// STRATA_QFUSE: the consumer's q8_1 image of `mixed`, as fused_gr.cu's gr_q8_tail - the two blocks of a 32-column
// group count in, the last one quantizes the group (one wave per token, the same bytes as native_quantize_q8_1)
struct RdnaQ81 { half2 ds; int8_t qs[32]; };
template <int T>
__device__ __forceinline__ void q8_tail(const RdnaGr& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wave >= T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[wave].mixed + c0 + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[wave].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

// a workgroup barrier that orders LDS only: __syncthreads' workgroup fence waits for every outstanding global load in
// WGP mode (vmcnt(0)), so the up pass's DRAM weight rows would be waited for at its first barrier instead of its dot
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int T, bool Q8 = false, bool A8 = false GR_X6_P>
__device__ __forceinline__ void up_body(const RdnaGr& m, const int bx) {

    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC];
    constexpr bool LEAF = GR_LEAF_ORDER && Q8 && A8;
    const int t = threadIdx.x;
    // four lanes per row: quarter q reads uint4 q, q+4, ..., q+4(UQ-1) (UQ of the row's LR / 8: 10 of 40) - issued first, so the DRAM
    // latency overlaps the partial folding below
    const int rr = t >> 2, q = t & 3;          // 64 rows: stream c = rr / UC, column dd = rr % UC
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    uint4 w[UQ];
    uint2 w8[UQ];
    uint32_t x6s = 0, x6d = 0;
    float d8[UQ];
    if constexpr (Q8) {
        const int8_t* qu = m.a[0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 6) x6_load(x6_view(qu, D), (size_t) i, q, w8, x6s, x6d);
        else if constexpr (XB == 4) x4_load(x4_view(qu, D), (size_t) i, q, w8, x6s, x6d); else
#endif
#pragma unroll
        for (int u = 0; u < UQ; ++u) { const int ch = LEAF ? UQ * q + u : q + 4 * u; w8[u] = ntload2(w2 + ch); d8[u] = h2f(su[(size_t) i * (LR / 32) + (ch >> 2)]); }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < UQ; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    float rv[T], wn = m.a[0].w_norm[i];
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = m.a[k].R[i];
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += TH) {
        const int k = i / PR, j = i - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.a[k].lo[j] = lo[k][j];
        } else if (bx == 0 && m.a[0].w_inject != nullptr) {
            m.a[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    if constexpr (A8) {   // lo -> int8 per 32 (aligned 8-lane groups of float4)
        for (int i = t; i < T * (LR / 4); i += TH) {
            const int k = i / (LR / 4), f = i - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
    float acc[T];
#if __has_include("strata/core/geometry_selected.hpp")
    static_assert(XB == 0 || LEAF, "an up projection read as stored: fused2's order");
    if constexpr (XB == 6) { x6_open(w8); d8[0] = d8[4] = 0.25f * h2f((uint16_t) x6d); }
    if constexpr (XB == 4) { x4_open(w8); d8[0] = h2f((uint16_t) x6d); d8[4] = h2f((uint16_t) (x6d >> 16)); }   // d, dmin
#endif
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
        int isum[XB == 6 ? 4 : 2] = {};   // LEAF: the groups 2 q and 2 q + 1 (X6: their halves)
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const int j = (LEAF ? UQ * q + u : q + 4 * u) * 8;
            if constexpr (LEAF) isum[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2]), isum[XB == 6 ? u >> 1 : u >> 2]);
            else if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else if constexpr (Q8) a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 6)
#pragma unroll
            for (int h = 0; h < 2; ++h) isum[h] = x6_join(x6_scale(x6s, 2 * h), isum[2 * h], x6_scale(x6s, 2 * h + 1), isum[2 * h + 1]);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 4) {
            int sx[2] = {};
#pragma unroll
            for (int u = 0; u < UQ; ++u) sx[u >> 2] = dot8i(make_uint2(kX4One, kX4One), *reinterpret_cast<const uint2*>(&loq[k][(UQ * q + u) * 2]), sx[u >> 2]);
            a = x4_leaf(d8[0], d8[4], x4_byte(x6s, 0), x4_byte(x6s, 2), isum[0], sx[0], lod[k][2 * q]) +
                x4_leaf(d8[0], d8[4], x4_byte(x6s, 1), x4_byte(x6s, 3), isum[1], sx[1], lod[k][2 * q + 1]);
        } else
#endif
        if constexpr (LEAF) a = gr_leaf(d8[0] * lod[k][2 * q], isum[0]) + gr_leaf(d8[4] * lod[k][2 * q + 1], isum[1]);
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[k] = a;
    }
    if (q == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = rv[k];
            if (a.apply) {
                r = fmaf(a.bo_prev[d], 2.0f * sigm(a.inj_prev[c] / (float) HC), r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UC);   // STRATA_QFUSE
}

// [#20, superbaenawa b26c295d5] T2-T5 only: ss, partials and R issued before the DRAM weight rows, LDS-only barriers,
// block 0 publishes lo / inject_out after the fold.  Same bits as up_body.  Measured per call: T2 -1.0, T3 -0.5, T4 -1.9,
// T5 -1.7 us; T1 +0.6 us on one card (so it keeps up_body), T6+ see down_a8_body_lds.
template <int T, bool Q8 = false, bool A8 = false GR_X6_P>
__device__ __forceinline__ void up_body_lds(const RdnaGr& m, const int bx) {

    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float injv[T][HC];
    __shared__ float g[T][HC][UC];
    constexpr bool LEAF = GR_LEAF_ORDER && Q8 && A8;
    const int t = threadIdx.x;
    // four lanes per row: quarter q reads uint4 q, q+4, ..., q+4(UQ-1) (UQ of the row's LR / 8: 10 of 40) - issued before the fold, so
    // the DRAM latency overlaps it
    const int rr = t >> 2, q = t & 3;          // 64 rows: stream c = rr / UC, column dd = rr % UC
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    // ss and the partials first, the DRAM weights after: vector loads complete in order, so the waits for rs and the
    // fold below would otherwise wait for the weight rows too
    constexpr int NI = (T * PR + TH - 1) / TH;
    float ss0 = 0.0f, ss1 = 0.0f, ep = 0.0f;
    float* rso = nullptr;
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        ss0 = m.ss[k * 2 * HC + 2 * cs];
        ss1 = m.ss[k * 2 * HC + 2 * cs + 1];
        ep = m.a[k].eps;
        rso = m.a[k].rs;
    }
    float pv[NI][2 * HC];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int i = t + u * TH;
        if (i < T * PR) {
            const int k = i / PR, j = i - k * PR;
            const float* p = m.part + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < 2 * HC; ++cc) pv[u][cc] = p[cc * PR];
        }
    }
    float rv[T], wn = m.a[0].w_norm[i];
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = m.a[k].R[i];
    uint4 w[UQ];
    uint2 w8[UQ];
    uint32_t x6s = 0, x6d = 0;
    float d8[UQ];
    uint16_t s8[UQ];
    if constexpr (Q8) {
        const int8_t* qu = m.a[0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 6) x6_load(x6_view(qu, D), (size_t) i, q, w8, x6s, x6d);
        else if constexpr (XB == 4) x4_load(x4_view(qu, D), (size_t) i, q, w8, x6s, x6d); else
#endif
#pragma unroll
        for (int u = 0; u < UQ; ++u) { const int ch = LEAF ? UQ * q + u : q + 4 * u; w8[u] = ntload2(w2 + ch); s8[u] = su[(size_t) i * (LR / 32) + (ch >> 2)]; }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < UQ; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = ss0 + ss1;
        rs[k][cs] = rsqrtf(s / (float) N + ep);
        if (bx == 0) rso[cs] = rs[k][cs];
    }
    lds_barrier();
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int i = t + u * TH;
        if (i >= T * PR) continue;
        const int k = i / PR, j = i - k * PR;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], pv[u][2 * cc] + pv[u][2 * cc + 1], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
        } else {
            injv[k][j - LR] = s;
        }
    }
    lds_barrier();
    if (bx == 0) {   // block 0 publishes lo and inject_out, token by token (uniform pointers: scalar loads)
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            for (int j = t; j < LR; j += TH) m.a[k].lo[j] = lo[k][j];
            if (t < HC && m.a[0].w_inject != nullptr) m.a[k].inject_out[t] = injv[k][t];
        }
    }
    if constexpr (A8) {   // lo -> int8 per 32 (aligned 8-lane groups of float4)
        for (int i = t; i < T * (LR / 4); i += TH) {
            const int k = i / (LR / 4), f = i - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        lds_barrier();
    }
    if constexpr (Q8) {
#pragma unroll
        for (int u = 0; u < UQ; ++u) d8[u] = h2f(s8[u]);
    }
    float acc[T];
#if __has_include("strata/core/geometry_selected.hpp")
    static_assert(XB == 0 || LEAF, "an up projection read as stored: fused2's order");
    if constexpr (XB == 6) { x6_open(w8); d8[0] = d8[4] = 0.25f * h2f((uint16_t) x6d); }
    if constexpr (XB == 4) { x4_open(w8); d8[0] = h2f((uint16_t) x6d); d8[4] = h2f((uint16_t) (x6d >> 16)); }   // d, dmin
#endif
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
        int isum[XB == 6 ? 4 : 2] = {};   // LEAF: the groups 2 q and 2 q + 1 (X6: their halves)
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const int j = (LEAF ? UQ * q + u : q + 4 * u) * 8;
            if constexpr (LEAF) isum[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2]), isum[XB == 6 ? u >> 1 : u >> 2]);
            else if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else if constexpr (Q8) a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 6)
#pragma unroll
            for (int h = 0; h < 2; ++h) isum[h] = x6_join(x6_scale(x6s, 2 * h), isum[2 * h], x6_scale(x6s, 2 * h + 1), isum[2 * h + 1]);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
        if constexpr (XB == 4) {
            int sx[2] = {};
#pragma unroll
            for (int u = 0; u < UQ; ++u) sx[u >> 2] = dot8i(make_uint2(kX4One, kX4One), *reinterpret_cast<const uint2*>(&loq[k][(UQ * q + u) * 2]), sx[u >> 2]);
            a = x4_leaf(d8[0], d8[4], x4_byte(x6s, 0), x4_byte(x6s, 2), isum[0], sx[0], lod[k][2 * q]) +
                x4_leaf(d8[0], d8[4], x4_byte(x6s, 1), x4_byte(x6s, 3), isum[1], sx[1], lod[k][2 * q + 1]);
        } else
#endif
        if constexpr (LEAF) a = gr_leaf(d8[0] * lod[k][2 * q], isum[0]) + gr_leaf(d8[4] * lod[k][2 * q + 1], isum[1]);
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[k] = a;
    }
    if (q == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = rv[k];
            if (a.apply) {
                r = fmaf(a.bo_prev[d], 2.0f * sigm(a.inj_prev[c] / (float) HC), r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UC);   // STRATA_QFUSE
}

template <int T, bool Q8 = false, bool A8 = false GR_X6_P>
__device__ __forceinline__ void up_any(const RdnaGr& m, const int bx) {
    if constexpr (T >= 2 && T <= 5) up_body_lds<T, Q8, A8 GR_X6_A>(m, bx);
    else up_body<T, Q8, A8 GR_X6_A>(m, bx);
}

template <int T, bool Q8 = false, bool A8 = false GR_X6_P>
__global__ void __launch_bounds__(TH) rdna_gr_up(RdnaGr m) { STRATA_KACQ();
    up_any<T, Q8, A8 GR_X6_A>(m, blockIdx.x);
}

// STRATA_GR_FUSED=1: the down and up passes of the A8 read (inject rows in their own blocks) in ONE launch - every
// block runs its down slice, a sense-reversing grid barrier (all 168 blocks are co-resident: 113 VGPRs, 4.4 KB LDS),
// then the first UB blocks run the up pass.  The same arithmetic per element as the two launches; one graph node less.
__device__ __forceinline__ void grid_barrier(unsigned* bar, unsigned nblocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1u) == nblocks - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            while (*gen == g) __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();   // every wave: the other blocks' partials and sums
}
template <int T>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_fused(RdnaGr m) {
    const int b = (int) blockIdx.x;
    down_a8_any<T, 2, false>(m, b % NBX, b / NBX);
    grid_barrier(m.bar, gridDim.x);
    if (b < UB) up_any<T, true, true>(m, b);
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4gr2-20261206: STRATA_Q4_GR2 (default on; q4 shape only - Flash-Next keeps rdna_gr_fused): the same arithmetic
// per element as rdna_gr_fused (down_a8_body<T, 2, false> + up_body<T, true, true>, bitwise: gr_leaf's order in both), rescheduled:
//  - the up pass's int8 rows (and R, w_norm, bo_prev at its columns) are issued before the down pass's dot, so their
//    DRAM time overlaps the down pass and the grid barrier instead of following them;
//  - the stream sums of squares come from the staging loop's own R' values (H / 4 == TH: one float4 a thread a token),
//    not from a second pass over R that row group 0 ran token after token;
//  - the up pass loads every partial it folds as float4 at once (no per-row-chunk round trip to L2 per token);
//  - the grid barrier is one atomic: a 64-bit ticket counter that only grows (target = the next multiple of the grid).
static_assert(H / 4 == TH, "rdna_gr_fused2: one float4 of a token's half-stream slice per thread");
static_assert(PR % 4 == 0 && LR % 4 == 0, "rdna_gr_fused2: the fold reads float4 groups of partial rows");
static_assert(PR - LR == 4 && WV == 8, "rdna_gr_fused2: the inject group runs its 4 rows x 2 tokens on the 8 waves");
constexpr int PR4 = PR / 4;
constexpr int UC2 = 2 * UC, UB2 = N / UC2;   // the up pass: 32 columns (one q8_1 group) a block, 64 blocks
// rows a wave in the down pass: 4 (rdna_gr_fused's 2 x 136 blocks -> 72 blocks: each slice's R' is staged by 8 row
// groups instead of 16, half the L2 traffic and staging work; harness: T1-T6 -0.2..0.4 us a read, T7-T8 even); the
// per-row arithmetic is the same either way
#if defined(STRATA_GR2_TRACE)   // [claude 12-15] harness-only phase stamps of rdna_gr_fused2 (never in an engine build)
#define GR2_ST(i) do { if (threadIdx.x == 0) g_gr2_tr[blockIdx.x * 8 + (i)] = wall_clock64(); } while (0)
#define GR2_STH(i) do { if (threadIdx.x == 0) g_gr2_tr[blockIdx.x * 8 + (i)] = wall_clock64(); } while (0)
#else
#define GR2_ST(i)   // nothing: "GR2_ST(i);" is an empty statement in every normal build
#define GR2_STH(i)
#endif
template <int T> constexpr int gr2_rw() { return 4; }
template <int T> constexpr int gr2_nbx() { return LR / (gr2_rw<T>() * WV) + 1; }   // + the inject group
static_assert(LR % (4 * WV) == 0, "rdna_gr_fused2: whole row groups at 4 rows a wave");
static_assert(UC2 == 32 && UB2 <= (LR / (4 * WV)) * 2 * HC && kFusedGrMaxT * UC2 <= TH, "rdna_gr_fused2: whole q8_1 groups in the up blocks");
__device__ __forceinline__ void gr_store_fence() {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#else
    __threadfence();
#endif
}
__device__ __forceinline__ void gr_l01_acquire() {
#if defined(__HIP_PLATFORM_AMD__)
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
#else
    __threadfence();
#endif
}
__device__ __forceinline__ void grid_barrier_ticket(unsigned long long* cnt, unsigned nb) {
    gr_store_fence();   // flush all global stores in every wave to GL2 without draining vmcnt (in-flight r8_up loads stay in flight)
    lds_barrier();
    if (threadIdx.x < 32) {   // wave 0, wave-uniform spin (lane 0 only issues the atomic; no lane-divergent loop)
        unsigned lo32 = 0, hi32 = 0;
        if (threadIdx.x == 0) {
            // RELAXED (not RELEASE): gr_store_fence() + lds_barrier() already flushed all 8 waves' stores to GL2;
            // RELEASE would emit s_waitcnt vmcnt(0) before the atomic, stalling on in-flight r8_up DRAM reads
            const unsigned long long tk = __hip_atomic_fetch_add(cnt, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            lo32 = (unsigned) tk; hi32 = (unsigned) (tk >> 32);
        }
        // readfirstlane returns int: without the cast a low word past 2^31 fills the high word with ones, the target leaves the grid's
        // boundary and the grid hangs or runs on early (#60; minutes of 16 streams, hours of one)
        const unsigned long long tk = ((unsigned long long) __builtin_amdgcn_readfirstlane(hi32) << 32) | (unsigned) __builtin_amdgcn_readfirstlane(lo32);
        const unsigned long long target = (tk / nb + 1) * nb;
        for (;;) {
            const unsigned long long v = __hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned long long u = ((unsigned long long) __builtin_amdgcn_readfirstlane((unsigned) (v >> 32)) << 32) |
                                         (unsigned) __builtin_amdgcn_readfirstlane((unsigned) v);
            if (u >= target) break;
            __builtin_amdgcn_s_sleep(1);
        }
    }
    lds_barrier();
    gr_l01_acquire();   // every wave: invalidate GL1/GL0 so the other blocks' partials and sums read fresh from GL2
}
template <int T, int XB = 0>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_fused2(GrArgT<T> m) { STRATA_KACQ();
    GR2_ST(0);
    constexpr int RW2 = gr2_rw<T>(), NB2 = gr2_nbx<T>(), NB_GRID = NB2 * 2 * HC;
    // the int8 rows (row groups 0..15) or, in the inject group, two tokens' float rows: one LDS region,
    // unioned with the up pass's LDS (disjoint across grid_barrier_ticket)
    constexpr int XQW = T * (H / 4) > 2 * H ? T * (H / 4) : 2 * H;
    union alignas(16) GrSmem {
        struct {
            alignas(16) uint32_t xqw[XQW];
            float xd[T][H / 32];
            float sq[WV][T];
        } dn;
        struct {
            alignas(16) uint32_t loq[T][LR / 4];
            float lod[T][LR / 32];
            alignas(16) float lo[T][LR];
            float rs[T][HC];
            float injv[T][HC];
            float g[T][HC][UC2];
        } up;
    };
    __shared__ GrSmem sm;
    uint32_t (*xq)[H / 4] = reinterpret_cast<uint32_t (*)[H / 4]>(sm.dn.xqw);
    float (*xsi)[H] = reinterpret_cast<float (*)[H]>(sm.dn.xqw);
    auto& xd = sm.dn.xd;
    auto& sq = sm.dn.sq;
    auto& loq = sm.up.loq;
    auto& lod = sm.up.lod;
    auto& lo = sm.up.lo;
    auto& rs = sm.up.rs;
    auto& injv = sm.up.injv;
    auto& g = sm.up.g;
    const int b = (int) blockIdx.x, t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = b % NB2, slice = b / NB2, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const bool inj_blk = rg == LR / (RW2 * WV);
    // Separate inject path (workgroup-uniform): isolates GrInj's 32 floats from w8/s8 VGPR live ranges
    if (inj_blk) {
        // inject_slice's items (row, token) with its arithmetic: wave w takes row w & 3 of token k0 + (w >> 2); the two
        // tokens' R'[c,h] * w_norm rows are staged in LDS a round at a time, the BF16 row stays in registers
        if (m.a[0].w_inject != nullptr) {
            const int ir = wv & 3;
            const GrInj wb = inj_load(m.a[0].w_inject, m.a[0].q8_inj, ir, e0, lane);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k = k0 + u;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                        const float ip = (a.apply ? a.inj_prev : a.R)[c];
                        const float4 bb = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
                        if (a.apply) {
                            const float gw = 2.0f * sigm(ip / (float) HC);
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
                lds_barrier();
                const int k = k0 + (wv >> 2);
                if (k < T) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = inj_dot(wb.v[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + ir] = s;
                }
                lds_barrier();
            }
        }
        GR2_ST(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 2), (unsigned) NB_GRID);
        GR2_ST(2);
        return;
    }
    // the up pass: block ub of UB2 (the int8 row groups of slices 0..3) takes 32 columns, so it owns whole q8_1 groups;
    // four lanes a row as up_body, each quad two rows: stream uc, columns ud and ud + 16
    const int ub = slice * (NB2 - 1) + rg;
    const bool up = ub < UB2;
    const int rr = t >> 2, q = t & 3, uc = rr / UC, dd = rr - uc * UC, ud = ub * UC2 + dd, ui = uc * N + ud;
    uint2 w8[2][UQ];
    uint4 s8[2];   // the row's UQ fp16 scales
    static_assert(UQ == 8, "rdna_gr_fused2: a row's 8 scales are one uint4");
    uint2 wq[RW2][HQ];
    float wd[RW2];
    static_assert(HQ == 4 && H == 1024, "rdna_gr_fused2: a lane is one 32-value group of the slice");
    {
        // Batch scalar arg loads, then L2 staging inputs pinned ahead of DRAM weight loads (prevents compiler sinking
        // bo_prev/inj_prev past r8_down and triggering s_waitcnt vmcnt(0) on DRAM weights before staging)
        const float *aR[T], *aB[T], *aI[T];
        bool aA[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            aR[k] = a.R; aA[k] = a.apply;
            aB[k] = a.apply ? a.bo_prev : a.R;
            aI[k] = a.apply ? a.inj_prev : a.R;
        }
        const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
        float4 sr[T], sb[T];
        float sg[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            sr[k] = *reinterpret_cast<const float4*>(aR[k] + e0 + 4 * t);
            sg[k] = aI[k][c];
            sb[k] = *reinterpret_cast<const float4*>(aB[k] + h * H + 4 * t);
        }
        asm volatile("" ::: "memory");   // order L2 staging loads ahead of DRAM r8_down loads (0 inst, 0 vmcnt wait)
        const int8_t* qd = m.a[0].r8_down;
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
#pragma unroll
        for (int r = 0; r < RW2; ++r) {
            const int row = (rg * WV + wv) * RW2 + r;
            const uint4* w4 = reinterpret_cast<const uint4*>(qd + (size_t) row * D + e0) + 2 * lane;
            const uint16_t* s2 = sd + (size_t) row * (D / 32) + e0 / 32;
            const uint4 v0 = ntload(w4), v1 = ntload(w4 + 1);
            wq[r][0] = make_uint2(v0.x, v0.y); wq[r][1] = make_uint2(v0.z, v0.w);
            wq[r][2] = make_uint2(v1.x, v1.y); wq[r][3] = make_uint2(v1.z, v1.w);
            wd[r] = h2f(s2[lane]);
        }
        // stage R'[c,h] * w_norm, token k = iteration k (thread t: elements 4t..4t+3); row group 0 also takes the sums of squares
        // Unconditional gw/ra before uniform select keeps sb[k]/sg[k] loads hoisted ahead of r8_down (zero vmcnt(0) stall on DRAM weights)
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = sr[k];
            const float gw = 2.0f * sigm(sg[k] / (float) HC);
            const float4 bb = sb[k];
            const float4 ra = make_float4(fmaf(bb.x, gw, r.x), fmaf(bb.y, gw, r.y), fmaf(bb.z, gw, r.z), fmaf(bb.w, gw, r.w));
            if (aA[k]) r = ra;
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &xq[k][((t & 7) >> 1) * 64 + (t >> 3) * 2 + (t & 1)], &xd[k][t >> 3], (t & 7) == 0);   // 8-byte words of the groups side by side: no LDS bank conflicts
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[wv][k] = ws;
            }
        }
    }
    auto run_down_dot = [&]() __attribute__((always_inline)) {
        lds_barrier();   // LDS only: a full __syncthreads would wait for the up rows in flight (vmcnt(0))
        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WV; ++w) s += sq[w][t];
            m.ss[t * 2 * HC + slice] = s;
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            int acc[RW2];
#pragma unroll
            for (int r = 0; r < RW2; ++r) acc[r] = 0;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
                const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][qq * 64 + lane * 2]);
#pragma unroll
                for (int r = 0; r < RW2; ++r) acc[r] = dot8i(wq[r][qq], av, acc[r]);
            }
            const float ad = xd[k][lane];
#pragma unroll
            for (int r = 0; r < RW2; ++r) {
                const int row = (rg * WV + wv) * RW2 + r;
                const float v = wsum(gr_leaf(wd[r] * ad, acc[r]));
                if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
            }
        }
    };
    // Keep up / !up non-merging through down_dot and the barrier so SIInsertWaitcnts does not intersect !up's vmcnt(0) onto up's in-flight r8_up loads
    if (up) {   // the up pass's DRAM rows, in flight across the down pass and the barrier
        const int8_t* qu = m.a[0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const size_t row = (size_t) ui + x * UC;
            if constexpr (XB == 6) { x6_load<true>(x6_view(qu, D), row, q, w8[x], s8[x].x, s8[x].y); continue; }
            if constexpr (XB == 4) { x4_load(x4_view(qu, D), row, q, w8[x], s8[x].x, s8[x].y); continue; }
            const uint4* w4 = reinterpret_cast<const uint4*>(qu + row * LR) + (UQ / 2) * q;
#pragma unroll
            for (int u = 0; u < UQ / 2; ++u) {
                const uint4 v = ntload(w4 + u);
                w8[x][2 * u] = make_uint2(v.x, v.y); w8[x][2 * u + 1] = make_uint2(v.z, v.w);
            }
            s8[x] = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
        }
        run_down_dot();
        GR2_ST(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 2), (unsigned) NB_GRID);
        GR2_ST(2);
    } else {
        run_down_dot();
        GR2_ST(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 2), (unsigned) NB_GRID);
        GR2_ST(2);
        return;
    }
    // ---- up pass (up_body<T, true, true>'s arithmetic)
    constexpr int NF = T * PR4, NI = (NF + TH - 1) / TH;
    float4 pv[NI][2 * HC];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f < NF) {
            const int k = f / PR4, j = (f - k * PR4) * 4;
            const float* p = m.part + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < 2 * HC; ++cc) pv[u][cc] = *reinterpret_cast<const float4*>(p + cc * PR);
        }
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[0].eps);   // eps is the same for every token (fused_gr.hpp)
    }
    lds_barrier();
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f >= NF) continue;
        const int k = f / PR4, j = (f - k * PR4) * 4;
        float s4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const float a0 = e == 0 ? pv[u][2 * cc].x : e == 1 ? pv[u][2 * cc].y : e == 2 ? pv[u][2 * cc].z : pv[u][2 * cc].w;
                const float a1 = e == 0 ? pv[u][2 * cc + 1].x : e == 1 ? pv[u][2 * cc + 1].y : e == 2 ? pv[u][2 * cc + 1].z : pv[u][2 * cc + 1].w;
                s = fmaf(rs[k][cc], a0 + a1, s);
            }
            s4[e] = s;
        }
        if (j < LR) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float x = s4[e] / (float) HC; lo[k][j + e] = x / (1.0f + __expf(-x)); }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) injv[k][j - LR + e] = s4[e];
        }
    }
    // the gate tail runs on all four lanes of a quad (after the DPP sums every lane holds the row's dots): lane q takes
    // tokens q, q + 4; its token's arguments are picked from the kernel's (scalar) ones
    constexpr int NG = (T + 3) / 4;
    float rv[2][NG], bv[2][NG], wn[2], gu[NG];
    bool ap[NG];
    float* ro[NG];
    {   // L2, after the fold (register pressure): consumed after the dot; branch-free (a token that does not apply reads its R)
#pragma unroll
        for (int x = 0; x < 2; ++x) wn[x] = m.a[0].w_norm[ui + x * UC];
#pragma unroll
        for (int i = 0; i < NG; ++i) {
            const float *pR = m.a[4 * i].R, *pI = m.a[4 * i].inj_prev, *pB = m.a[4 * i].bo_prev;
            bool apk = m.a[4 * i].apply;
            float* pO = m.a[4 * i].R_out;
#pragma unroll
            for (int jj = 1; jj < 4; ++jj)
                if (4 * i + jj < T && q == jj) {
                    pR = m.a[4 * i + jj].R; pI = m.a[4 * i + jj].inj_prev; pB = m.a[4 * i + jj].bo_prev;
                    apk = m.a[4 * i + jj].apply; pO = m.a[4 * i + jj].R_out;
                }
            ap[i] = apk; ro[i] = pO;
            gu[i] = (apk ? pI : pR)[uc];   // before any R_out store (may alias)
#pragma unroll
            for (int x = 0; x < 2; ++x) { rv[x][i] = pR[ui + x * UC]; bv[x][i] = (apk ? pB : pR)[ud + x * UC]; }
        }
    }
    lds_barrier();
    if (ub == 0) {   // up block 0 publishes rs, lo and inject_out
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            if (t < HC) m.a[k].rs[t] = rs[k][t];
            for (int j = t; j < LR; j += TH) m.a[k].lo[j] = lo[k][j];
            if (t < HC && m.a[0].w_inject != nullptr) m.a[k].inject_out[t] = injv[k][t];
        }
    }
    for (int i = t; i < T * (LR / 4); i += TH) {   // lo -> int8 per 32
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
        quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    lds_barrier();
    float d8[2][2];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        if constexpr (XB == 6) { x6_open(w8[x]); d8[x][0] = d8[x][1] = 0.25f * h2f((uint16_t) s8[x].y); continue; }
        if constexpr (XB == 4) { x4_open(w8[x]); d8[x][0] = h2f((uint16_t) s8[x].y); d8[x][1] = h2f((uint16_t) (s8[x].y >> 16)); continue; }   // d, dmin
        const unsigned w = q == 0 ? s8[x].x : q == 1 ? s8[x].y : q == 2 ? s8[x].z : s8[x].w;
        d8[x][0] = h2f((uint16_t) w); d8[x][1] = h2f((uint16_t) (w >> 16));
    }
    float acc[2][T];
#pragma unroll
    for (int k = 0; k < T; ++k) {   // token-major: a token's int8 lo chunks serve both rows, then die
        int i0[XB == 6 ? 4 : 2] = {}, i1[XB == 6 ? 4 : 2] = {};
        int sx[2] = {};   // (Q4_K: the activation's own sums)
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const uint2 lq = *reinterpret_cast<const uint2*>(&loq[k][(UQ * q + u) * 2]);
            i0[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[0][u], lq, i0[XB == 6 ? u >> 1 : u >> 2]);
            i1[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[1][u], lq, i1[XB == 6 ? u >> 1 : u >> 2]);
            if constexpr (XB == 4) sx[u >> 2] = dot8i(make_uint2(kX4One, kX4One), lq, sx[u >> 2]);
        }
        if constexpr (XB == 6)
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                i0[g] = x6_join(x6_scale(s8[0].x, 2 * g), i0[2 * g], x6_scale(s8[0].x, 2 * g + 1), i0[2 * g + 1]);
                i1[g] = x6_join(x6_scale(s8[1].x, 2 * g), i1[2 * g], x6_scale(s8[1].x, 2 * g + 1), i1[2 * g + 1]);
            }
        const float l0 = lod[k][2 * q], l1 = lod[k][2 * q + 1];
        float a0, a1;
        if constexpr (XB == 4) {
            a0 = x4_leaf(d8[0][0], d8[0][1], x4_byte(s8[0].x, 0), x4_byte(s8[0].x, 2), i0[0], sx[0], l0) + x4_leaf(d8[0][0], d8[0][1], x4_byte(s8[0].x, 1), x4_byte(s8[0].x, 3), i0[1], sx[1], l1);
            a1 = x4_leaf(d8[1][0], d8[1][1], x4_byte(s8[1].x, 0), x4_byte(s8[1].x, 2), i1[0], sx[0], l0) + x4_leaf(d8[1][0], d8[1][1], x4_byte(s8[1].x, 1), x4_byte(s8[1].x, 3), i1[1], sx[1], l1);
        } else {
            a0 = gr_leaf(d8[0][0] * l0, i0[0]) + gr_leaf(d8[0][1] * l1, i0[1]);
            a1 = gr_leaf(d8[1][0] * l0, i1[0]) + gr_leaf(d8[1][1] * l1, i1[1]);
        }
        a0 += STRATA_DPP(a0, 0xB1);   // = __shfl_xor(a, 1): quad_perm [1,0,3,2]
        a0 += STRATA_DPP(a0, 0x4E);   // = __shfl_xor(a, 2): quad_perm [2,3,0,1]
        a1 += STRATA_DPP(a1, 0xB1);
        a1 += STRATA_DPP(a1, 0x4E);
        acc[0][k] = a0; acc[1][k] = a1;
    }
#pragma unroll
    for (int i = 0; i < NG; ++i) {
        const int k = 4 * i + q;
        if (k < T) {
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                float ak = acc[x][4 * i];
#pragma unroll
                for (int jj = 1; jj < 4; ++jj) if (4 * i + jj < T && q == jj) ak = acc[x][4 * i + jj];
                float r = rv[x][i];
                if (ap[i]) {
                    r = fmaf(bv[x][i], 2.0f * sigm(gu[i] / (float) HC), r);
                    ro[i][ui + x * UC] = r;
                }
                g[k][uc][dd + x * UC] = r * wn[x] * rs[k][uc] * sigm(ak);
            }
        }
    }
    GR2_ST(3);
    lds_barrier();
    if constexpr (T <= kFusedGrMaxT) {   // [claude 12-15] the single pass, unchanged code for T <= 8
        if (t < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane(t / UC2), col = t - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[k].mixed[ub * UC2 + col] = xi;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    } else {   // T > 8 (STRATA_GR_WIDE): passes of 256 threads; a wave still holds one token's 32 columns
    #pragma unroll 1
        for (int tp = 0; tp < (T * UC2 + TH - 1) / TH; ++tp)   // [claude 12-15] T > 8: a second pass of 256 (T <= 8: one, as before)
        if (t + tp * TH < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane((t + tp * TH) / UC2), col = t + tp * TH - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[k].mixed[ub * UC2 + col] = xi;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
    GR2_ST(4);
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] STRATA_GR_HALF=1: 2T (ODD=false) or 2T-1 (ODD=true) row hc read as two half-grids of rdna_gr_fused2's blocks,
// rows [0, T) and [T, T + nt_h), one grid barrier over both (gridDim.x = 2 x fused2's = 144).  NT=false (default) uses cached
// 128-bit weight loads and interleaved half-grid pairing (hh = blockIdx.x & 1, b = blockIdx.x >> 1) so both half-grids hit L2/MALL
// instead of reading HC weights twice from GDDR6.  Each real row's arithmetic is fused2<1>'s (bit-exact).
template <int T, int XB = 0, bool ODD = false, bool NT = false>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_fused2h(GrArgT<2 * T> m) { STRATA_KACQ();   // [claude 12-19] RdnaGrWide for 2T > 8 (T <= 4: RdnaGr, code unchanged)
    GR2_STH(0);
    constexpr int RW2 = gr2_rw<T>(), NB2 = gr2_nbx<T>(), NBH = NB2 * 2 * HC;
    // the int8 rows (row groups 0..15) or, in the inject group, two tokens' float rows: one LDS region,
    // unioned with the up pass's LDS (disjoint across grid_barrier_ticket)
    constexpr int XQW = T * (H / 4) > 2 * H ? T * (H / 4) : 2 * H;
    union alignas(16) GrSmemH {
        struct {
            alignas(16) uint32_t xqw[XQW];
            float xd[T][H / 32];
            float sq[WV][T];
        } dn;
        struct {
            alignas(16) uint32_t loq[T][LR / 4];
            float lod[T][LR / 32];
            alignas(16) float lo[T][LR];
            float rs[T][HC];
            float injv[T][HC];
            float g[T][HC][UC2];
        } up;
    };
    __shared__ GrSmemH sm;
    uint32_t (*xq)[H / 4] = reinterpret_cast<uint32_t (*)[H / 4]>(sm.dn.xqw);
    float (*xsi)[H] = reinterpret_cast<float (*)[H]>(sm.dn.xqw);
    auto& xd = sm.dn.xd;
    auto& sq = sm.dn.sq;
    auto& loq = sm.up.loq;
    auto& lod = sm.up.lod;
    auto& lo = sm.up.lo;
    auto& rs = sm.up.rs;
    auto& injv = sm.up.injv;
    auto& g = sm.up.g;
    // Interleave halves on the low bit of blockIdx.x: 2 SALU ops (no software division) AND co-schedules (hh=0,b) with (hh=1,b) for L2 reuse
    const int hh = (int) blockIdx.x & 1, b = (int) blockIdx.x >> 1, to = hh * T;
    const int nt_h = ODD ? (T - hh) : T;   // workgroup-uniform active token count in this half (compile-time T when !ODD)
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = b % NB2, slice = b / NB2, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const bool inj_blk = rg == LR / (RW2 * WV);
    // Separate inject path (workgroup-uniform): isolates GrInj's 32 floats from w8/s8 VGPR live ranges (keeps Q8_0 <= 144 VGPRs -> 5 blks/WGP)
    if (inj_blk) {
        // inject_slice's items (row, token) with its arithmetic: wave w takes row w & 3 of token k0 + (w >> 2); the two
        // tokens' R'[c,h] * w_norm rows are staged in LDS a round at a time, the BF16 row stays in registers
        if (m.a[0].w_inject != nullptr) {
            const int ir = wv & 3;
            const GrInj wb = inj_load<NT>(m.a[0].w_inject, m.a[0].q8_inj, ir, e0, lane);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
#pragma unroll 1
            for (int k0 = 0; k0 < nt_h; k0 += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k = k0 + u;
                    if (k < nt_h) {
                        const FusedGrArgs& a = m.a[to + k];
                        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                        const float ip = (a.apply ? a.inj_prev : a.R)[c];
                        const float4 bb = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
                        if (a.apply) {
                            const float gw = 2.0f * sigm(ip / (float) HC);
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
                lds_barrier();
                const int k = k0 + (wv >> 2);
                if (k < nt_h) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = inj_dot(wb.v[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + LR + ir] = s;
                }
                lds_barrier();
            }
        }
        GR2_STH(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 4), (unsigned) (2 * NBH));
        GR2_STH(2);
        return;
    }
    // the up pass: block ub of UB2 (the int8 row groups of slices 0..3) takes 32 columns, so it owns whole q8_1 groups;
    // four lanes a row as up_body, each quad two rows: stream uc, columns ud and ud + 16
    const int ub = slice * (NB2 - 1) + rg;
    const bool up = ub < UB2;
    const int rr = t >> 2, q = t & 3, uc = rr / UC, dd = rr - uc * UC, ud = ub * UC2 + dd, ui = uc * N + ud;
    uint2 w8[2][UQ];
    uint4 s8[2];   // the row's UQ fp16 scales
    static_assert(UQ == 8, "rdna_gr_fused2: a row's 8 scales are one uint4");
    uint2 wq[RW2][HQ];
    float wd[RW2];
    static_assert(HQ == 4 && H == 1024, "rdna_gr_fused2: a lane is one 32-value group of the slice");
    {
        // Batch scalar arg loads, then L2 staging inputs pinned ahead of weight loads (prevents compiler sinking
        // bo_prev/inj_prev past r8_down and triggering s_waitcnt vmcnt(0) before staging)
        const float *aR[T], *aB[T], *aI[T];
        bool aA[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if constexpr (ODD) if (k >= nt_h) break;
            const FusedGrArgs& a = m.a[to + k];
            aR[k] = a.R; aA[k] = a.apply;
            aB[k] = a.apply ? a.bo_prev : a.R;
            aI[k] = a.apply ? a.inj_prev : a.R;
        }
        const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
        float4 sr[T], sb[T];
        float sg[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if constexpr (ODD) if (k >= nt_h) break;
            sr[k] = *reinterpret_cast<const float4*>(aR[k] + e0 + 4 * t);
            sg[k] = aI[k][c];
            sb[k] = *reinterpret_cast<const float4*>(aB[k] + h * H + 4 * t);
        }
        asm volatile("" ::: "memory");   // order L2 staging loads ahead of r8_down weight loads (0 inst, 0 vmcnt wait)
        const int8_t* qd = m.a[0].r8_down;
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
#pragma unroll
        for (int r = 0; r < RW2; ++r) {
            const int row = (rg * WV + wv) * RW2 + r;
            const uint4* w4 = reinterpret_cast<const uint4*>(qd + (size_t) row * D + e0) + 2 * lane;
            const uint16_t* s2 = sd + (size_t) row * (D / 32) + e0 / 32;
            const uint4 v0 = NT ? ntload(w4) : w4[0];
            const uint4 v1 = NT ? ntload(w4 + 1) : w4[1];
            wq[r][0] = make_uint2(v0.x, v0.y); wq[r][1] = make_uint2(v0.z, v0.w);
            wq[r][2] = make_uint2(v1.x, v1.y); wq[r][3] = make_uint2(v1.z, v1.w);
            wd[r] = h2f(s2[lane]);
        }
        // stage R'[c,h] * w_norm, token k = iteration k (thread t: elements 4t..4t+3); row group 0 also takes the sums of squares
        // Unconditional gw/ra before uniform select keeps sb[k]/sg[k] loads hoisted ahead of r8_down (zero vmcnt(0) stall on DRAM weights)
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if constexpr (ODD) if (k >= nt_h) break;
            float4 r = sr[k];
            const float gw = 2.0f * sigm(sg[k] / (float) HC);
            const float4 bb = sb[k];
            const float4 ra = make_float4(fmaf(bb.x, gw, r.x), fmaf(bb.y, gw, r.y), fmaf(bb.z, gw, r.z), fmaf(bb.w, gw, r.w));
            if (aA[k]) r = ra;
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &xq[k][((t & 7) >> 1) * 64 + (t >> 3) * 2 + (t & 1)], &xd[k][t >> 3], (t & 7) == 0);   // 8-byte words of the groups side by side: no LDS bank conflicts
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[wv][k] = ws;
            }
        }
    }
    auto run_down_dot = [&]() __attribute__((always_inline)) {
        lds_barrier();   // LDS only: a full __syncthreads would wait for the up rows in flight (vmcnt(0))
        if (rg == 0 && t < nt_h) {
            float s = 0.0f;
            for (int w = 0; w < WV; ++w) s += sq[w][t];
            (m.ss + to * 2 * HC)[t * 2 * HC + slice] = s;
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if constexpr (ODD) if (k >= nt_h) break;
            int acc[RW2];
#pragma unroll
            for (int r = 0; r < RW2; ++r) acc[r] = 0;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
                const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][qq * 64 + lane * 2]);
#pragma unroll
                for (int r = 0; r < RW2; ++r) acc[r] = dot8i(wq[r][qq], av, acc[r]);
            }
            const float ad = xd[k][lane];
#pragma unroll
            for (int r = 0; r < RW2; ++r) {
                const int row = (rg * WV + wv) * RW2 + r;
                const float v = wsum(gr_leaf(wd[r] * ad, acc[r]));
                if (lane == 0) (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + row] = v;
            }
        }
    };
    if (up) {   // the up pass's weight rows, in flight across the down pass and the barrier
        const int8_t* qu = m.a[0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const size_t row = (size_t) ui + x * UC;
            if constexpr (XB == 6) { x6_load<NT>(x6_view(qu, D), row, q, w8[x], s8[x].x, s8[x].y); continue; }
            if constexpr (XB == 4) { x4_load(x4_view(qu, D), row, q, w8[x], s8[x].x, s8[x].y); continue; }
            const uint4* w4 = reinterpret_cast<const uint4*>(qu + row * LR) + (UQ / 2) * q;
#pragma unroll
            for (int u = 0; u < UQ / 2; ++u) {
                const uint4 v = NT ? ntload(w4 + u) : w4[u];
                w8[x][2 * u] = make_uint2(v.x, v.y); w8[x][2 * u + 1] = make_uint2(v.z, v.w);
            }
            s8[x] = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
        }
        run_down_dot();
        GR2_STH(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 4), (unsigned) (2 * NBH));   // [claude 12-15] its own counter: the ticket barrier needs the count at a multiple of the grid (144 here, 72 for every fused2<T>) - a shared counter hung after an odd number of 72-block reads
        GR2_STH(2);
    } else {
        run_down_dot();
        GR2_STH(1);
        grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 4), (unsigned) (2 * NBH));
        GR2_STH(2);
        return;
    }
    // ---- up pass (up_body<T, true, true>'s arithmetic)
    constexpr int NF = T * PR4, NI = (NF + TH - 1) / TH;
    const int nf_h = nt_h * PR4;
    float4 pv[NI][2 * HC];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f < nf_h) {
            const int k = f / PR4, j = (f - k * PR4) * 4;
            const float* p = (m.part + (size_t) to * 2 * HC * PR) + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < 2 * HC; ++cc) pv[u][cc] = *reinterpret_cast<const float4*>(p + cc * PR);
        }
    }
    if (t < nt_h * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs] + (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[0].eps);   // eps is the same for every token (fused_gr.hpp)
    }
    lds_barrier();
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f >= nf_h) continue;
        const int k = f / PR4, j = (f - k * PR4) * 4;
        float s4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const float a0 = e == 0 ? pv[u][2 * cc].x : e == 1 ? pv[u][2 * cc].y : e == 2 ? pv[u][2 * cc].z : pv[u][2 * cc].w;
                const float a1 = e == 0 ? pv[u][2 * cc + 1].x : e == 1 ? pv[u][2 * cc + 1].y : e == 2 ? pv[u][2 * cc + 1].z : pv[u][2 * cc + 1].w;
                s = fmaf(rs[k][cc], a0 + a1, s);
            }
            s4[e] = s;
        }
        if (j < LR) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float x = s4[e] / (float) HC; lo[k][j + e] = x / (1.0f + __expf(-x)); }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) injv[k][j - LR + e] = s4[e];
        }
    }
    // the gate tail runs on all four lanes of a quad (after the DPP sums every lane holds the row's dots): lane q takes
    // tokens q, q + 4; its token's arguments are picked from the kernel's (scalar) ones
    constexpr int NG = (T + 3) / 4;
    float rv[2][NG], bv[2][NG], wn[2], gu[NG];
    bool ap[NG];
    float* ro[NG];
    {   // L2, after the fold (register pressure): consumed after the dot; branch-free (a token that does not apply reads its R)
#pragma unroll
        for (int x = 0; x < 2; ++x) wn[x] = m.a[0].w_norm[ui + x * UC];
#pragma unroll
        for (int i = 0; i < NG; ++i) {
            if (4 * i >= nt_h) break;
            const float *pR = m.a[to + 4 * i].R, *pI = m.a[to + 4 * i].inj_prev, *pB = m.a[to + 4 * i].bo_prev;
            bool apk = m.a[to + 4 * i].apply;
            float* pO = m.a[to + 4 * i].R_out;
#pragma unroll
            for (int jj = 1; jj < 4; ++jj)
                if (4 * i + jj < nt_h && q == jj) {
                    pR = m.a[to + 4 * i + jj].R; pI = m.a[to + 4 * i + jj].inj_prev; pB = m.a[to + 4 * i + jj].bo_prev;
                    apk = m.a[to + 4 * i + jj].apply; pO = m.a[to + 4 * i + jj].R_out;
                }
            ap[i] = apk; ro[i] = pO;
            gu[i] = (apk ? pI : pR)[uc];   // before any R_out store (may alias)
#pragma unroll
            for (int x = 0; x < 2; ++x) { rv[x][i] = pR[ui + x * UC]; bv[x][i] = (apk ? pB : pR)[ud + x * UC]; }
        }
    }
    lds_barrier();
    if (ub == 0) {   // up block 0 publishes rs, lo and inject_out
#pragma unroll 1
        for (int k = 0; k < nt_h; ++k) {
            if (t < HC) m.a[to + k].rs[t] = rs[k][t];
            for (int j = t; j < LR; j += TH) m.a[to + k].lo[j] = lo[k][j];
            if (t < HC && m.a[0].w_inject != nullptr) m.a[to + k].inject_out[t] = injv[k][t];
        }
    }
    for (int i = t; i < nt_h * (LR / 4); i += TH) {   // lo -> int8 per 32
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
        quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    lds_barrier();
    float d8[2][2];
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        if constexpr (XB == 6) { x6_open(w8[x]); d8[x][0] = d8[x][1] = 0.25f * h2f((uint16_t) s8[x].y); continue; }
        if constexpr (XB == 4) { x4_open(w8[x]); d8[x][0] = h2f((uint16_t) s8[x].y); d8[x][1] = h2f((uint16_t) (s8[x].y >> 16)); continue; }   // d, dmin
        const unsigned w = q == 0 ? s8[x].x : q == 1 ? s8[x].y : q == 2 ? s8[x].z : s8[x].w;
        d8[x][0] = h2f((uint16_t) w); d8[x][1] = h2f((uint16_t) (w >> 16));
    }
    float acc[2][T];
#pragma unroll
    for (int k = 0; k < T; ++k) {   // token-major: a token's int8 lo chunks serve both rows, then die
        if constexpr (ODD) if (k >= nt_h) break;
        int i0[XB == 6 ? 4 : 2] = {}, i1[XB == 6 ? 4 : 2] = {};
        int sx[2] = {};   // (Q4_K: the activation's own sums)
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const uint2 lq = *reinterpret_cast<const uint2*>(&loq[k][(UQ * q + u) * 2]);
            i0[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[0][u], lq, i0[XB == 6 ? u >> 1 : u >> 2]);
            i1[XB == 6 ? u >> 1 : u >> 2] = dot8i(w8[1][u], lq, i1[XB == 6 ? u >> 1 : u >> 2]);
            if constexpr (XB == 4) sx[u >> 2] = dot8i(make_uint2(kX4One, kX4One), lq, sx[u >> 2]);
        }
        if constexpr (XB == 6)
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                i0[g] = x6_join(x6_scale(s8[0].x, 2 * g), i0[2 * g], x6_scale(s8[0].x, 2 * g + 1), i0[2 * g + 1]);
                i1[g] = x6_join(x6_scale(s8[1].x, 2 * g), i1[2 * g], x6_scale(s8[1].x, 2 * g + 1), i1[2 * g + 1]);
            }
        const float l0 = lod[k][2 * q], l1 = lod[k][2 * q + 1];
        float a0, a1;
        if constexpr (XB == 4) {
            a0 = x4_leaf(d8[0][0], d8[0][1], x4_byte(s8[0].x, 0), x4_byte(s8[0].x, 2), i0[0], sx[0], l0) + x4_leaf(d8[0][0], d8[0][1], x4_byte(s8[0].x, 1), x4_byte(s8[0].x, 3), i0[1], sx[1], l1);
            a1 = x4_leaf(d8[1][0], d8[1][1], x4_byte(s8[1].x, 0), x4_byte(s8[1].x, 2), i1[0], sx[0], l0) + x4_leaf(d8[1][0], d8[1][1], x4_byte(s8[1].x, 1), x4_byte(s8[1].x, 3), i1[1], sx[1], l1);
        } else {
            a0 = gr_leaf(d8[0][0] * l0, i0[0]) + gr_leaf(d8[0][1] * l1, i0[1]);
            a1 = gr_leaf(d8[1][0] * l0, i1[0]) + gr_leaf(d8[1][1] * l1, i1[1]);
        }
        a0 += STRATA_DPP(a0, 0xB1);   // = __shfl_xor(a, 1): quad_perm [1,0,3,2]
        a0 += STRATA_DPP(a0, 0x4E);   // = __shfl_xor(a, 2): quad_perm [2,3,0,1]
        a1 += STRATA_DPP(a1, 0xB1);
        a1 += STRATA_DPP(a1, 0x4E);
        acc[0][k] = a0; acc[1][k] = a1;
    }
#pragma unroll
    for (int i = 0; i < NG; ++i) {
        const int k = 4 * i + q;
        if (k < nt_h) {
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                float ak = acc[x][4 * i];
#pragma unroll
                for (int jj = 1; jj < 4; ++jj) if (4 * i + jj < nt_h && q == jj) ak = acc[x][4 * i + jj];
                float r = rv[x][i];
                if (ap[i]) {
                    r = fmaf(bv[x][i], 2.0f * sigm(gu[i] / (float) HC), r);
                    ro[i][ui + x * UC] = r;
                }
                g[k][uc][dd + x * UC] = r * wn[x] * rs[k][uc] * sigm(ak);
            }
        }
    }
    GR2_STH(3);
    lds_barrier();
    if constexpr (T <= kFusedGrMaxT) {   // [claude 12-15] the single pass, unchanged code for T <= 8
        if (t < nt_h * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane(t / UC2), col = t - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    } else {   // T > 8 (STRATA_GR_WIDE): passes of 256 threads; a wave still holds one token's 32 columns
    #pragma unroll 1
        for (int tp = 0; tp < (T * UC2 + TH - 1) / TH; ++tp)   // [claude 12-15] T > 8: a second pass of 256 (T <= 8: one, as before)
        if (t + tp * TH < nt_h * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane((t + tp * TH) / UC2), col = t + tp * TH - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
    GR2_STH(4);
}
#include "rdna_gr_once.cuh"
#include "rdna_gr_once32.cuh"

// T <= 8 specialized 1x-weight-read WMMA mixer (rdna_gr_once8):
//  - 144 blocks (exact 3.0 blks/WGP on 48 WGPs): b=0..63 Up+Down, b=64..127 Fold+Down, b=128..143 Inject.
//  - Every HC weight (r8_down, r8_up, w_inject) is read EXACTLY ONCE with NT loads (slc dlc): zero L2/MALL pollution,
//    zero ATTN dirty-L2 writeback storm, and zero Shared_Router collateral.
//  - Split producer-consumer barriers (bar1 @ bar+6 count 144, bar2 @ bar+10 count 128) keep r8_up DRAM fetches 100%
//    overlapped with Fold (zero vmcnt(0) stall before bar1, zero Up-vs-Fold VGPR live-range collision).
//  - Bit-exact with rdna_gr_fused2<1> and rdna_gr_once (exact gr_leaf binary tree and q8_1 reduction order).
constexpr int ONCE8_GRID = 144;
constexpr int kOnce8Fold = 8 * 32 * LR + 8 * 32 + 8 * 64 + 8 * 64 + 8 * 12;
static_assert(kOnce8Fold <= kOnceFold, "rdna_gr_once8: fits inside g_gr_fold");
struct GrRow8 {
    const float* R; float* R_out; const float* bo; const float* inj;
    float* lo; float* rs; float* inject_out; float* mixed; uint8_t* q8;
};
struct RdnaGrOnce8 {
    GrRow8 a[kFusedGrMaxT];
    const float* w_norm; const uint16_t* w_inject; const int8_t* r8_down; const int8_t* r8_up;
    float* fold; unsigned* bar;
    unsigned apply; int n; float eps; int q8; int q8_inj;
};
__device__ __forceinline__ void gr_bar_arrive(unsigned long long* cnt) {
    gr_store_fence();
    lds_barrier();
    if (threadIdx.x == 0) (void) __hip_atomic_fetch_add(cnt, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <unsigned NB, bool STORE_FENCE>
__device__ __forceinline__ void gr_bar_sync(unsigned long long* cnt) {
    if constexpr (STORE_FENCE) {
        gr_store_fence();
        lds_barrier();
    }
    if (threadIdx.x < 32) {
        unsigned lo32 = 0, hi32 = 0;
        if (threadIdx.x == 0) {
            // RELAXED: prior gr_store_fence() + lds_barrier() already flushed stores; avoids s_waitcnt vmcnt(0) on in-flight r8_up loads
            const unsigned long long tk = __hip_atomic_fetch_add(cnt, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            lo32 = (unsigned) tk; hi32 = (unsigned) (tk >> 32);
        }
        const unsigned long long tk = ((unsigned long long) __builtin_amdgcn_readfirstlane(hi32) << 32) |
                                      (unsigned) __builtin_amdgcn_readfirstlane(lo32);
        const unsigned long long target = ((NB & (NB - 1u)) == 0u) ? ((tk & ~(unsigned long long) (NB - 1u)) + NB) : ((tk / NB + 1ull) * NB);
        for (;;) {
            const unsigned long long v = __hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned long long u = ((unsigned long long) __builtin_amdgcn_readfirstlane((unsigned) (v >> 32)) << 32) |
                                         (unsigned) __builtin_amdgcn_readfirstlane((unsigned) v);
            if (u >= target) break;
            __builtin_amdgcn_s_sleep(1);
        }
    }
    lds_barrier();
    gr_l01_acquire();
}
template <int XB = 0>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_once8(RdnaGrOnce8 m) { STRATA_KACQ();
    static_assert(kFusedGrMaxT == 8 && N == 2048 && HC == 4 && LR == 256 && TH == 256, "rdna_gr_once8: q4_lite's shape");
    const int nt = m.n;   // 1..8
    union alignas(16) Once8Smem {
        alignas(16) float xsi[4][H];   // 16 KiB for inject blocks (128 KiB / 16 KiB = 8 blks/WGP)
        struct {
            alignas(16) uint32_t A[16 * 8 * 4];    // 2 KiB: [16 pieces][8 tokens, swizzled][4 words]
            alignas(16) float B[8 * 16 * 8];       // 4 KiB: down tiles / up g (conflict-free swizzle)
            float xd[8 * 8];                       // 256 B: [group][token] scales
            float rsl[8 * HC];                     // 128 B: [token][stream] rms scales
            int xo[XB == 4 ? 8 * 8 : 1];           // (Q4_K) [group][token] activation sums
        } du;
    };
    __shared__ Once8Smem sm;
    uint32_t* const A = sm.du.A;
    float* const B = sm.du.B;
    float* const xd = sm.du.xd;
    float* const rsl = sm.du.rsl;
    int* const xo = sm.du.xo;
    float* const part = m.fold;
    float* const ip = part + 8 * 32 * LR;
    float* const sq = ip + 8 * 32;
    uint32_t* const lq = reinterpret_cast<uint32_t*>(sq + 8 * 64);
    float* const ls = reinterpret_cast<float*>(lq + 8 * 64);
    unsigned long long* const bar1 = reinterpret_cast<unsigned long long*>(m.bar + 6);    // 144 blocks (Phase 1 -> Fold)
    unsigned long long* const bar2 = reinterpret_cast<unsigned long long*>(m.bar + 10);   // 128 blocks (Fold -> Up)
    const int b = (int) blockIdx.x, t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const unsigned apm = m.apply;
    // ---- Inject blocks (b = 128..143): 8 half-streams x 2 groups of 4 tokens, arrive-only at bar1 and exit immediately
    if (b >= 128) {
        const int slice = (b - 128) >> 1, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
        const int to = ((b - 128) & 1) * 4;
        if (to < nt && m.w_inject != nullptr) {
            const int ir = wv & 3;
            const GrInj wb = inj_load<true>(m.w_inject, m.q8_inj != 0, ir, e0, lane);
            const float4 gn = *reinterpret_cast<const float4*>(m.w_norm + e0 + 4 * t);
            float4 r[4], bb[4]; float gi[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                if (to + x < nt) {
                    const GrRow8& a = m.a[to + x];
                    r[x] = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                    bb[x] = *reinterpret_cast<const float4*>(a.bo + h * H + 4 * t);
                    gi[x] = a.inj[c];
                }
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                if (to + x < nt) {
                    float4 q = r[x];
                    if ((apm >> (to + x)) & 1u) {
                        const float gw = 2.0f * sigm(gi[x] / (float) HC);
                        q.x = fmaf(bb[x].x, gw, q.x); q.y = fmaf(bb[x].y, gw, q.y); q.z = fmaf(bb[x].z, gw, q.z); q.w = fmaf(bb[x].w, gw, q.w);
                    }
                    *reinterpret_cast<float4*>(&sm.xsi[x][4 * t]) = make_float4(q.x * gn.x, q.y * gn.y, q.z * gn.z, q.w * gn.w);
                }
            }
            lds_barrier();
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                const int x = (wv >> 2) + 2 * y, k = to + x;
                if (k < nt) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = inj_dot(wb.v[qq], *reinterpret_cast<const float4*>(&sm.xsi[x][i]), *reinterpret_cast<const float4*>(&sm.xsi[x][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) ip[(k * 8 + slice) * 4 + ir] = s;
                }
            }
        }
        gr_bar_arrive(bar1);
        return;
    }
    // ---- Phase 1: Down pass (b = 0..127, 32 slices of 256 values x 4 groups of 64 rows), 1x NT r8_down load
    const int r16 = lane & 15, hi = lane >> 4, jn = r16;
    {
        const int sl = b >> 2, rg = b & 3, c = sl >> 3, e0 = sl * 256;
        const int half = wv & 1, el = half * 128 + 4 * lane;
        const int k0 = __builtin_amdgcn_readfirstlane(wv >> 1);
        const bool has0 = k0 < nt, has1 = (k0 + 4) < nt;
        const GrRow8& a0 = m.a[k0];
        const GrRow8& a1 = m.a[k0 + 4];
        const float* const aW = m.w_norm;
        const int8_t* const qd = m.r8_down;
        const float4 gn = *reinterpret_cast<const float4*>(aW + e0 + el);
        float4 sr0, sb0, sr1, sb1; float sg0 = 0.0f, sg1 = 0.0f;
        if (has0) {
            sr0 = *reinterpret_cast<const float4*>(a0.R + e0 + el);
            sb0 = *reinterpret_cast<const float4*>(a0.bo + (e0 & (N - 1)) + el);
            sg0 = a0.inj[c];
        }
        if (has1) {
            sr1 = *reinterpret_cast<const float4*>(a1.R + e0 + el);
            sb1 = *reinterpret_cast<const float4*>(a1.bo + (e0 & (N - 1)) + el);
            sg1 = a1.inj[c];
        }
        asm volatile("" ::: "memory");   // pin L2 staging loads ahead of DRAM r8_down loads (zero vmcnt(0) stall before staging)
        go4 wd4[4][2]; uint2 wds;
        {
            const int kh = wv >> 2;
            const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
            const size_t row = (size_t) rg * 64 + (wv & 3) * 16 + r16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int p = 0; p < 2; ++p) wd4[j][p] = go_load(qd + row * D + e0 + 128 * kh + 32 * j + 16 * p);
            wds = *reinterpret_cast<const uint2*>(sd + row * (D / 32) + e0 / 32 + 4 * kh);
        }
        const int pc = half * 8 + (lane >> 2), gg = pc >> 1;
        if (has0) {
            float4 r = sr0;
            const float gw = 2.0f * sigm(sg0 / (float) HC);
            const float4 ra = make_float4(fmaf(sb0.x, gw, r.x), fmaf(sb0.y, gw, r.y), fmaf(sb0.z, gw, r.z), fmaf(sb0.w, gw, r.w));
            if ((apm >> k0) & 1u) r = ra;
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &A[pc * 32 + ((k0 + pc) & 7) * 4 + (lane & 3)], &xd[gg * 8 + k0], (lane & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[k0 * 64 + sl * 2 + half] = ws;
            }
        }
        if (has1) {
            const int k1 = k0 + 4;
            float4 r = sr1;
            const float gw = 2.0f * sigm(sg1 / (float) HC);
            const float4 ra = make_float4(fmaf(sb1.x, gw, r.x), fmaf(sb1.y, gw, r.y), fmaf(sb1.z, gw, r.z), fmaf(sb1.w, gw, r.w));
            if ((apm >> k1) & 1u) r = ra;
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &A[pc * 32 + ((k1 + pc) & 7) * 4 + (lane & 3)], &xd[gg * 8 + k1], (lane & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[k1 * 64 + sl * 2 + half] = ws;
            }
        }
        lds_barrier();
        float v4[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gj = 4 * (wv >> 2) + j;
            go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pcj = 2 * gj + p;
                R = go_mma(wd4[j][p], *reinterpret_cast<const go4*>(&A[pcj * 32 + ((jn + pcj) & 7) * 4]), R);
            }
            const uint32_t sw = j < 2 ? wds.x : wds.y;
            float f[8]; go_scale((j & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
            const float ad = xd[gj * 8 + (jn & 7)];
#pragma unroll
            for (int i = 0; i < 8; ++i) v4[j][i] = gr_leaf(f[i] * ad, R[i]);
        }
        float dsum[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dsum[i] = (v4[0][i] + v4[1][i]) + (v4[2][i] + v4[3][i]);
            asm volatile("" : "+v"(dsum[i]));   // pin full-exec WMMA/scale/tree before jn < nt gate
        }
        if (jn < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) B[(wv * 16 + 2 * i + hi) * 8 + ((jn + i + (wv & 1)) & 7)] = dsum[i];
        }
        lds_barrier();
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int it = wv + 8 * x, k = it >> 1, row = (it & 1) * 32 + lane;
            if (k < nt) {
                const int col = (k + ((row & 15) >> 1) + ((row >> 4) & 1)) & 7;
                part[(k * 32 + sl) * LR + rg * 64 + row] = B[row * 8 + col] + B[(64 + row) * 8 + col];
            }
        }
    }
    // ---- Phase 2: Fold blocks (b = 64..127) sync on bar1, fold once (only active fb < 8*nt), arrive on bar2, and exit
    if (b >= UB2) {
        const int fb = b - UB2;
        if (fb >= 8 * nt) {
            gr_bar_arrive(bar1);
            if (t == 0) (void) __hip_atomic_fetch_add(bar2, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            return;
        }
        gr_bar_sync<144u, true>(bar1);
        if (t < 64) {
            const int k = fb >> 3, g8 = fb & 7;
            const GrRow8& a = m.a[k];
            if (t < 32) {
                float p[32], w[16];
#pragma unroll
                for (int s = 0; s < 32; ++s) p[s] = part[(k * 32 + s) * LR + g8 * 32 + lane];
#pragma unroll
                for (int s = 0; s < 16; ++s) w[s] = sq[k * 64 + (lane & 3) * 16 + s];
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) { s0 += w[s]; s1 += w[8 + s]; }
                const float r1 = rsqrtf((s0 + s1) / (float) N + m.eps);
                const float rr[4] = {STRATA_DPP(r1, 0x00), STRATA_DPP(r1, 0x55), STRATA_DPP(r1, 0xAA), STRATA_DPP(r1, 0xFF)};
                float s = 0.0f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) {
                    const float* q = p + 8 * cc;
                    s = fmaf(rr[cc], ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])), s);
                }
                const float y = s / (float) HC, v = y / (1.0f + __expf(-y));
                a.lo[g8 * 32 + lane] = v;
                float am = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                const float id = am > 0.0f ? 127.0f / am : 0.0f;
                reinterpret_cast<int8_t*>(lq)[k * LR + g8 * 32 + lane] = (int8_t) __float2int_rn(v * id);
                if (lane == 0) ls[k * 12 + g8] = am / 127.0f;
                if (g8 == 0 && lane < HC) { ls[k * 12 + 8 + lane] = r1; a.rs[lane] = r1; }
            } else if (g8 == 0 && m.w_inject != nullptr) {
                float w[16], q[8];
#pragma unroll
                for (int s = 0; s < 16; ++s) w[s] = sq[k * 64 + (lane & 3) * 16 + s];
#pragma unroll
                for (int s = 0; s < 8; ++s) q[s] = ip[(k * 8 + s) * 4 + ((lane >> 2) & 3)];
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s) { s0 += w[s]; s1 += w[8 + s]; }
                const float r1 = rsqrtf((s0 + s1) / (float) N + m.eps);
                const float rr[4] = {STRATA_DPP(r1, 0x00), STRATA_DPP(r1, 0x55), STRATA_DPP(r1, 0xAA), STRATA_DPP(r1, 0xFF)};
                float s = 0.0f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) s = fmaf(rr[cc], q[2 * cc] + q[2 * cc + 1], s);
                if (lane < 16 && (lane & 3) == 0) a.inject_out[lane >> 2] = s;
            }
        }
        gr_bar_arrive(bar2);
        return;
    }
    // ---- Phase 3: Up blocks (b = 0..63) arrive-only on bar1 (zero spin!), overlap 1x NT r8_up + R/bo/w_norm loads with Fold, then sync on bar2
    gr_bar_arrive(bar1);
    const int ub = b, wuc = wv & 3, wx = wv >> 2;
    const int ru = wuc * N + ub * UC2 + wx * 16 + hi, rb = ub * UC2 + wx * 16 + hi;
    go4 wu4[XB ? 1 : UQ][2]; uint4 wus;
    x6v4 x6w[XB ? 4 : 1][3]; uint32_t x6d = 0;
    {
        const int8_t* qu = m.r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const size_t row = (size_t) wuc * N + ub * UC2 + wx * 16 + r16;
        if constexpr (XB == 4) {
            const X4View v = x4_view(qu, D);
            x4_load16(v, row, x6w);
            wus = reinterpret_cast<const uint4*>(v.s)[row];
            x6d = v.d[row];
        } else if constexpr (XB == 6) {
            const X6View v = x6_view(qu, D);
            x6_load16(v, row, x6w);
            wus = reinterpret_cast<const uint4*>(v.s)[row];
            x6d = v.d[row];
        } else {
#pragma unroll
            for (int u = 0; u < UQ; ++u)
#pragma unroll
                for (int p = 0; p < 2; ++p) wu4[u][p] = go_load(qu + row * LR + 32 * u + 16 * p);
            wus = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
        }
    }
    float rv[8], bv[8], wn[8], gu = 0.0f;
    const bool ap = ((apm >> jn) & 1u) != 0;
    float* ro = nullptr;
    if (jn < nt) {
        const float *pR = m.a[0].R, *pI = m.a[0].inj, *pB = m.a[0].bo;
        ro = m.a[0].R_out;
#pragma unroll
        for (int jj = 1; jj < kFusedGrMaxT; ++jj)
            if (jn == jj) { pR = m.a[jj].R; pI = m.a[jj].inj; pB = m.a[jj].bo; ro = m.a[jj].R_out; }
        gu = pI[wuc];
        const float* pw = m.w_norm;
#pragma unroll
        for (int i = 0; i < 8; ++i) { bv[i] = pB[rb + 2 * i]; wn[i] = pw[ru + 2 * i]; rv[i] = pR[ru + 2 * i]; }
    }
    gr_bar_sync<128u, false>(bar2);
    {
        uint4 lqv{}; float lsv = 0.0f;
        const bool has_lq = t < nt * 16, has_ls = t < nt * 12;
        if (has_lq) lqv = reinterpret_cast<const uint4*>(lq)[t];
        if (has_ls) lsv = ls[t];
        if (has_lq) {
            *reinterpret_cast<uint4*>(&A[(t & 15) * 32 + (((t >> 4) + (t & 15)) & 7) * 4]) = lqv;
            if constexpr (XB == 4) {
                int o = dot8i(make_uint2(kX4One, kX4One), make_uint2(lqv.z, lqv.w), dot8i(make_uint2(kX4One, kX4One), make_uint2(lqv.x, lqv.y)));
                o += __shfl_xor(o, 1);
                if ((t & 1) == 0) xo[((t & 15) >> 1) * 8 + (t >> 4)] = o;
            }
        }
        if (has_ls) {
            const int k = t / 12, i = t - k * 12;
            if (i < 8) xd[i * 8 + k] = lsv; else rsl[k * 4 + i - 8] = lsv;
        }
    }
    lds_barrier();
    // Pre-fold R_out and r * w_norm * rs for ALL XB (0, 4, 6): frees 19 VGPRs (bv/wn/gu/ro) before up WMMA (bit-exact left-to-right mul order)
    if (jn < nt) {
        const float gw = ap ? 2.0f * sigm(gu / (float) HC) : 0.0f;
        const float rsv = rsl[jn * 4 + wuc];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r = rv[i];
            if (ap) { r = fmaf(bv[i], gw, r); ro[ru + 2 * i] = r; }
            rv[i] = r * wn[i] * rsv;
        }
    }
    float a2[8], st1[8], st2[8], st4[8];
    float xf[8], xm[XB == 4 ? 8 : 1]; uint32_t xs[8], xl[XB == 4 ? 8 : 1];
    if constexpr (XB != 0) go_scale(XB == 4 ? x6d & 0xffffu : x6d, hi, xf);
    if constexpr (XB == 4) go_scale(x6d >> 16, hi, xm);
#pragma unroll
    for (int u = 0; u < UQ; ++u) {
        const unsigned sw = u < 2 ? wus.x : u < 4 ? wus.y : u < 6 ? wus.z : wus.w;
        float f[8];
        if constexpr (XB == 4) { if ((u & 3) == 0) { x6_rows(u ? wus.y : wus.x, hi, xs); x6_rows(u ? wus.w : wus.z, hi, xl); } }
        else if constexpr (XB == 0) go_scale((u & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
        else if ((u & 1) == 0) x6_rows(sw, hi, xs);
        const float ld = xd[u * 8 + (jn & 7)];
        if constexpr (XB == 4) {
            go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pc = 2 * u + p;
                R = go_mma(x4_open16(x6w, u, p), *reinterpret_cast<const go4*>(&A[pc * 32 + ((jn + pc) & 7) * 4]), R);
            }
            const int sx = xo[u * 8 + (jn & 7)];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = x4_leaf(xf[i], xm[i], x4_byte(xs[i], u & 3), x4_byte(xl[i], u & 3), R[i], sx, ld);
                if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
                else st1[i] = v;
            }
            asm volatile("" ::: "memory");   // prevent hoisting u+4's ds_load_b128 (same base VGPR) across iterations (saves ~25 VGPRs)
            continue;
        }
        if constexpr (XB == 6) {
            go8 H[2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pc = 2 * u + p;
                H[p] = go_mma(x6_open16(x6w, u, p), *reinterpret_cast<const go4*>(&A[pc * 32 + ((jn + pc) & 7) * 4]), go8{0, 0, 0, 0, 0, 0, 0, 0});
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = gr_leaf(0.25f * xf[i] * ld, x6_join(x6_scale(xs[i], 2 * (u & 1)), H[0][i], x6_scale(xs[i], 2 * (u & 1) + 1), H[1][i]));
                if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
                else st1[i] = v;
            }
            asm volatile("" ::: "memory");   // prevent hoisting u+4's ds_load_b128 across iterations (keeps VGPRs <= 120 -> 6 blks/WGP)
            continue;
        }
        go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int pc = 2 * u + p;
            R = go_mma(wu4[u][p], *reinterpret_cast<const go4*>(&A[pc * 32 + ((jn + pc) & 7) * 4]), R);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = gr_leaf(f[i] * ld, R[i]);
            if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
            else st1[i] = v;
        }
        asm volatile("" ::: "memory");   // prevent hoisting u+4's ds_load_b128 across iterations (keeps VGPRs <= 120 -> 6 blks/WGP)
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(a2[i]));
    if (jn < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = wx * 16 + hi + 2 * i;
            B[(wuc * UC2 + col) * 8 + ((jn + (col >> 2)) & 7)] = rv[i] * sigm(a2[i]);
        }
    }
    lds_barrier();
    if (wv < nt) {   // single-pass q8_1 tail: wave k holds token k's 32 columns
        const int k = wv, col = lane;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += B[(cc * UC2 + col) * 8 + ((k + (col >> 2)) & 7)];
        const float xi = s / (float) HC;
        m.a[k].mixed[ub * UC2 + col] = xi;
        if (m.q8 != 0) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qv = q8_1_quant(xi, d, amax);
            RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8) + ub;
            y->qs[col] = qv;
            if (col == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}
#endif
#endif

__global__ void inj_check(const float* a, const float* b, const float* sa, const float* sb, int T, int apply, int inj, volatile float* rec) {
    if (threadIdx.x == 0) atomicAdd((int*) rec + 62, 1);
    for (int i = threadIdx.x; i < T * 2 * HC * PR; i += blockDim.x)
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
            const int n = atomicAdd((int*) rec, 1);
            if (n < 8) { rec[1 + n * 6] = T; rec[2 + n * 6] = apply; rec[3 + n * 6] = inj; rec[4 + n * 6] = i; rec[5 + n * 6] = a[i]; rec[6 + n * 6] = b[i]; }
        }
    for (int i = threadIdx.x; i < T * 2 * HC; i += blockDim.x)
        if (__float_as_uint(sa[i]) != __float_as_uint(sb[i])) atomicAdd((int*) rec + 63, 1);
}
static volatile float* inj_rec() {
    static volatile float* h = nullptr;
    if (!h) {
        void* p = nullptr;
        cudaHostAlloc(&p, 64 * 4, cudaHostAllocMapped);
        std::memset(p, 0, 256);
        h = (volatile float*) p;
        std::thread([] {
            int last = 0;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                const int n = *(volatile int*) h;
                std::fprintf(stderr, "INJCHK calls %d mismatches %d ss %d\n", ((volatile int*) h)[62], n, ((volatile int*) h)[63]);
                if (n != last) {
                    last = n;
                    std::fprintf(stderr, "INJCHK mismatches %d ss %d\n", n, ((volatile int*) h)[63]);
                    for (int j = 0; j < 8 && j < n; ++j) {
                        const int i = (int) h[4 + j * 6], T = (int) h[1 + j * 6];
                        std::fprintf(stderr, "INJCHK T%d apply%d inj%d i%d k%d slice%d row%d new %.9g old %.9g\n", T, (int) h[2 + j * 6],
                                     (int) h[3 + j * 6], i, i / (2 * HC * PR), (i / PR) % (2 * HC), i % PR, h[5 + j * 6], h[6 + j * 6]);
                    }
                }
            }
        }).detach();
    }
    static void* d = nullptr;
    if (!d) cudaHostGetDevicePointer(&d, (void*) h, 0);
    return (volatile float*) d;
}
// [claude 12-24] A grid-barrier kernel needs every one of its groups on the card at the same time, so the card must have clearly more places
// than the grid has groups: with few to spare, one kernel of another queue (or of another program) leaves holes no group fits, and the
// groups that did get a place wait at the barrier for good.  Measured beside a small kernel on a second queue (7900 XTX, some with WGPs
// masked off): 168 groups on 192 or 200 places, 160 on 192 and 144 on 160 or 168 stood still, 160 on 210 and 144 on 192 never did.
// Asked once per card from the built kernel's registers and local memory; a launch without room takes the form without a barrier (or with
// a smaller grid), which writes the same bytes.
bool gr_room_of(const void* kernel, int grid, int dev, const char* what) {
#if defined(STRATA_USE_HIP)
    // (not hipOccupancyMaxActiveBlocksPerMultiprocessor: it counts half of a WGP's local memory)
    int cus = 0, regs = 0, lds = 0, priv = 0;
    hipFunction_t f = nullptr;
    hipDeviceProp_t pr;
    if (cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || cus <= 0 || hipGetFuncBySymbol(&f, kernel) != hipSuccess ||
        hipFuncGetAttribute(&regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, f) != hipSuccess || hipFuncGetAttribute(&lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f) != hipSuccess ||
        hipFuncGetAttribute(&priv, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f) != hipSuccess || regs <= 0 || hipGetDeviceProperties(&pr, dev) != hipSuccess)
        return true;   // unknown: as before
    // a WGP: 4 SIMDs of 16 wave32 slots, 128 KiB of local memory; a SIMD's registers: 1536 in steps of 24, gfx1102 / gfx1103 1024 in steps of 16
    const bool small = std::strncmp(pr.gcnArchName, "gfx1102", 7) == 0 || std::strncmp(pr.gcnArchName, "gfx1103", 7) == 0;
    const int file = small ? 1024 : 1536, step = small ? 16 : 24, waves = std::min(16, file / ((regs + step - 1) / step * step)) * 4;
    const int per = std::min(waves / WV, lds > 0 ? (128 << 10) / ((lds + 1023) / 1024 * 1024) : 1 << 20);
    static const int test_cus = [] { const char* v = std::getenv("STRATA_TEST_GR_WGPS"); return v ? std::atoi(v) : 0; }();   // a smaller card, for the tests
    if (test_cus > 0) cus = test_cus;
    // (private memory, registers spilled: the runtime may run fewer waves at a time when the card has no room for it, and the barrier would stand)
    const bool ok = priv == 0 && (long long) grid * 100 <= (long long) cus * per * 77;
    static const bool log = std::getenv("STRATA_GR_ROOM_LOG") != nullptr;
    if (log || !ok) std::fprintf(stderr, "strata mixer: %s needs %d groups on the card at once, GPU %d holds %d x %d (%d registers, %d bytes, %d private): %s\n", what, grid, dev, cus, per, regs, lds, priv, ok ? "ok" : "too few to spare, the form without that barrier runs instead");
    return ok;
#else
    return true;
#endif
}
#define GR_ROOM(grid, ...) ([](int g_) { static signed char c_[64] = {}; int d_ = 0; if (cudaGetDevice(&d_) != cudaSuccess || d_ < 0 || d_ >= 64) return true; \
    if (c_[d_] == 0) c_[d_] = gr_room_of(reinterpret_cast<const void*>(&__VA_ARGS__), g_, d_, #__VA_ARGS__) ? 1 : 2; return c_[d_] == 1; }(grid))
#if __has_include("strata/core/geometry_selected.hpp")
template <int T, int XB>
static bool try_launch_once8(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si) {
    static const int once8_min = [] { const char* v = std::getenv("STRATA_GR_ONCE8_MIN"); return (v && v[0]) ? std::atoi(v) : 7; }();
    if (T < once8_min || m.a[0].f32_act) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] == nullptr || g_gr_fold[dev] == nullptr) return false;
    if (!GR_ROOM(ONCE8_GRID, rdna_gr_once8<XB>)) return false;
    RdnaGrOnce8 om{};
    for (int t = 0; t < kFusedGrMaxT; ++t) {
        const FusedGrArgs& x = m.a[t < T ? t : 0];
        if (t < T && (x.r8_down != m.a[0].r8_down || x.r8_up != m.a[0].r8_up || x.w_norm != m.a[0].w_norm ||
                      x.w_inject != m.a[0].w_inject || x.eps != m.a[0].eps || (x.q8_mixed != nullptr) != (m.a[0].q8_mixed != nullptr)))
            return false;
        GrRow8& r = om.a[t];
        r.R = x.R; r.R_out = x.R_out; r.bo = x.apply ? x.bo_prev : x.R; r.inj = x.apply ? x.inj_prev : x.R;
        r.lo = x.lo; r.rs = x.rs; r.inject_out = x.inject_out; r.mixed = x.mixed; r.q8 = x.q8_mixed;
        if (t < T && x.apply) om.apply |= 1u << t;
    }
    om.w_norm = m.a[0].w_norm; om.w_inject = m.a[0].w_inject; om.r8_down = m.a[0].r8_down; om.r8_up = m.a[0].r8_up;
    om.fold = g_gr_fold[dev]; om.bar = g_gr_bar[dev];
    om.n = T; om.eps = m.a[0].eps; om.q8 = m.a[0].q8_mixed != nullptr ? 1 : 0; om.q8_inj = m.a[0].q8_inj ? 1 : 0;
    rdna_gr_once8<XB><<<ONCE8_GRID, TH, 0, st>>>(om);
    if (sb) gpu_stamp(sb, si + 1, st);
    return true;
}
template <int T, int XB>
static bool try_launch_once(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si) {
    static const int once_min = [] { const char* v = std::getenv("STRATA_GR_ONCE_MIN"); return (v && v[0]) ? std::atoi(v) : 9; }();
    if (T < once_min) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] == nullptr || g_gr_fold[dev] == nullptr) return false;
    if (!GR_ROOM(ONCE_GRID, rdna_gr_once<GrNoRecv, false, XB>)) return false;
    RdnaGrOnce om{};
    for (int t = 0; t < kGrWideT; ++t) om.a[t] = m.a[t < T ? t : 0];
    om.n = T; om.fold = g_gr_fold[dev]; om.bar = g_gr_bar[dev];
    rdna_gr_once<GrNoRecv, false, XB><<<ONCE_GRID, TH, 0, st>>>(om, GrNoRecv{});
    if (sb) gpu_stamp(sb, si + 1, st);
    return true;
}
template <int T, int XB>
static bool try_launch_fused2h(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si) {
    static const bool half = [] { const char* v = std::getenv("STRATA_GR_HALF"); return v && v[0] == '1'; }();
    static const int half_min = [] { const char* v = std::getenv("STRATA_GR_HALF_MIN"); return (v && v[0]) ? std::atoi(v) : 2; }();
    static const bool half_odd = [] { const char* v = std::getenv("STRATA_GR_HALF_ODD"); return !(v && v[0] == '0'); }();
    static const bool gr_nt = [] { const char* v = std::getenv("STRATA_GR_NT"); return v && v[0] == '1'; }();
    if constexpr (T >= 2) {
        constexpr int TH_HALF = (T + 1) / 2;
        constexpr bool IS_ODD = (T % 2 != 0);
        if (!half || T < half_min || (IS_ODD && !half_odd)) return false;
        constexpr int GRID = gr2_nbx<TH_HALF>() * 2 * HC * 2;
        if (gr_nt) {
            if (!GR_ROOM(GRID, rdna_gr_fused2h<TH_HALF, XB, IS_ODD, true>)) return false;
            rdna_gr_fused2h<TH_HALF, XB, IS_ODD, true><<<GRID, TH, 0, st>>>(m);
        } else {
            if (!GR_ROOM(GRID, rdna_gr_fused2h<TH_HALF, XB, IS_ODD, false>)) return false;
            rdna_gr_fused2h<TH_HALF, XB, IS_ODD, false><<<GRID, TH, 0, st>>>(m);
        }
        if (sb) gpu_stamp(sb, si + 1, st);
        return true;
    }
    return false;
}
template <int T, int XB>
static void launch_stored(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si, int only) {   // [claude 12-28] a Q6_K up matrix: one order of sums, no switches
    if (only == 0 && m.bar != nullptr) {
        if (try_launch_once<T, XB>(m, st, sb, si)) return;
        if (try_launch_once8<T, XB>(m, st, sb, si)) return;
        if (try_launch_fused2h<T, XB>(m, st, sb, si)) return;
        if (GR_ROOM(gr2_nbx<T>() * 2 * HC, rdna_gr_fused2<T, XB>)) {
            rdna_gr_fused2<T, XB><<<gr2_nbx<T>() * 2 * HC, TH, 0, st>>>(m);
            if (sb) gpu_stamp(sb, si + 1, st);
            return;
        }
    }
    if (only != 2) rdna_gr_down_a8<T, 2, false><<<dim3(NBX, 2 * HC), TH, 0, st>>>(m);
    if (sb) gpu_stamp(sb, si + 1, st);
    if (only != 1) rdna_gr_up<T, true, true, XB><<<UB, TH, 0, st>>>(m);
    return;
}
#endif
template <int T>
void launch(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si) {
    static const int only = [] { const char* v = std::getenv("STRATA_GR_RDNA_ONLY"); return v ? std::atoi(v) : 0; }();   // bench: 1 down, 2 up
    static const int rw = [] { const char* v = std::getenv("STRATA_GR_RDNA_RW"); return v ? std::atoi(v) : 2; }();
    if (sb) gpu_stamp(sb, si, st);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q8xl-20261214: int8 down (a Q8_0 GGUF matrix, its own bytes) with a BF16 up (unsloth UD-Q8_K_XL keeps
    // hc_*_up in BF16, read as stored - no int8 copy of it): the down kernel of the Q8 path, the BF16 up kernel
    if (m.a[0].r8_down != nullptr && m.a[0].r8_up == nullptr && m.a[0].w_up != nullptr) {
        static const bool a8 = [] { const char* v = std::getenv("STRATA_GR_RDNA_A8"); return v && v[0] == '1'; }();
        if (only != 2) {
            if (m.a[0].q8_inj) rdna_gr_down_a8<T, 2, false><<<dim3(NBX, 2 * HC), TH, 0, st>>>(m);   // (only that form reads Q8_0 inject rows)
            else if (a8) rdna_gr_down_a8<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
            else rdna_gr_down_q8<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
        }
        if (sb) gpu_stamp(sb, si + 1, st);
        if (only != 1) rdna_gr_up<T><<<UB, TH, 0, st>>>(m);
        return;
    }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    if (m.a[0].up_bits != 0 && m.a[0].r8_down != nullptr && m.a[0].r8_up != nullptr) {   // [claude 12-28] an up matrix read as stored: one order of sums, no switches
        if (m.a[0].up_bits == 6) launch_stored<T, 6>(m, st, sb, si, only); else launch_stored<T, 4>(m, st, sb, si, only);
        return;
    }
#endif
    if (m.a[0].r8_down != nullptr && m.a[0].r8_up != nullptr) {   // STRATA_GR_RDNA_Q8
        static const bool a8_on = [] { const char* v = std::getenv("STRATA_GR_RDNA_A8"); return v && v[0] == '1'; }();
#if __has_include("strata/core/geometry_selected.hpp")
        const bool a8 = a8_on && !m.a[0].f32_act;
#else
        const bool a8 = a8_on;
#endif
        if (a8) {
            static const bool inj_up = [] { const char* v = std::getenv("STRATA_GR_INJ_UP"); return v && v[0] == '1'; }();
            static const bool fused = [] { const char* v = std::getenv("STRATA_GR_FUSED"); return v && v[0] == '1'; }();
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude 12-15] profiled too: the production kernel, its time in the "down" stamp ("up" ~0) - the profiler no longer
            // switches to the two-kernel read
            if (inj_up && fused && m.bar != nullptr) {
                static const bool gr2 = [] { const char* v = std::getenv("STRATA_Q4_GR2"); return !(v && v[0] == '0'); }();
                if (gr2) {
                    if (try_launch_once<T, 0>(m, st, sb, si)) return;
                    if (try_launch_once8<T, 0>(m, st, sb, si)) return;
                    if (try_launch_fused2h<T, 0>(m, st, sb, si)) return;
                    if (GR_ROOM(gr2_nbx<T>() * 2 * HC, rdna_gr_fused2<T>)) {
                        rdna_gr_fused2<T><<<gr2_nbx<T>() * 2 * HC, TH, 0, st>>>(m);
                        if (sb) gpu_stamp(sb, si + 1, st);
                        return;
                    }
                }
            }
#endif
            if (inj_up && fused && m.bar != nullptr && sb == nullptr && GR_ROOM(NBX * 2 * HC, rdna_gr_fused<T>)) {   // one launch (the profiler's stamps need two)
                rdna_gr_fused<T><<<NBX * 2 * HC, TH, 0, st>>>(m);
                return;
            }
            if (inj_up) {   // the inject rows in their own blocks: no float copy of the rows in the int8 blocks
                static const bool chk = std::getenv("STRATA_GR_INJ_CHECK") != nullptr;
                if (chk) {   // debug: the INJ kernel into a second part buffer, compared after the new one
                    RdnaGr m2 = m; m2.part = m.part + 22000; m2.ss = m2.part + (size_t) T * 2 * HC * PR;
                    rdna_gr_down_a8<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m2);
                    rdna_gr_down_a8<T, 2, false><<<dim3(NBX, 2 * HC), TH, 0, st>>>(m);
                    inj_check<<<1, 256, 0, st>>>(m.part, m2.part, m.ss, m2.ss, T, m.a[0].apply ? 1 : 0, m.a[0].w_inject != nullptr, inj_rec());
                } else
                if (only != 2) rdna_gr_down_a8<T, 2, false><<<dim3(NBX, 2 * HC), TH, 0, st>>>(m);
                if (sb) gpu_stamp(sb, si + 1, st);
                if (only != 1) rdna_gr_up<T, true, true><<<UB, TH, 0, st>>>(m);
                return;
            }
            if (only != 2) rdna_gr_down_a8<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
            if (sb) gpu_stamp(sb, si + 1, st);
            if (only != 1) rdna_gr_up<T, true, true><<<UB, TH, 0, st>>>(m);
            return;
        }
        if (only != 2) rdna_gr_down_q8<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        if (only != 1) rdna_gr_up<T, true><<<UB, TH, 0, st>>>(m);
        return;
    }
    if (only != 2) {
        if (rw == 1) rdna_gr_down<T, 1><<<dim3((PR + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
        else if (rw == 4) rdna_gr_down<T, 4><<<dim3((PR + 4 * WV - 1) / (4 * WV), 2 * HC), TH, 0, st>>>(m);
        else rdna_gr_down<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
    }
    if (sb) gpu_stamp(sb, si + 1, st);
    if (only != 1) rdna_gr_up<T><<<UB, TH, 0, st>>>(m);
}
}  // namespace


// ---- STRATA_GR_RDNA_Q8 with the canonical BF16 copies skipped: other readers (the prompt path, the single-token
// layer) get a BF16 image dequantized from hc_r8 into a per-device scratch, one per role (down / up), right before use
// on their own stream.  The scratch is allocated at load (never during a graph capture).
namespace {
__global__ void r8_to_bf16_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = (float) q[i] * h2f(sc[i >> 5]);
    const uint32_t u = __float_as_uint(v);
    out[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // round to nearest even
}
#if __has_include("strata/core/geometry_selected.hpp")
__global__ void x6_to_bf16_kernel(const int8_t* __restrict__ x, long long rows, uint16_t* __restrict__ out) {   // a block of 256: one row
    const long long r = blockIdx.x;
    const int t = threadIdx.x, g = t >> 4, i = t & 15;
    const X6View v = x6_view(x, (size_t) rows);
    const uint32_t* const b = reinterpret_cast<const uint32_t*>(v.p + r * kX6P) + 3 * g;
    const uint32_t w = i < 12 ? b[i >> 2] & kX6V : x6_last(b[0], b[1], b[2]);
    const int c = (int) (int8_t) (w >> (8 * (i & 3))) >> 2;
    const float f = h2f(v.d[r]) * (float) x6_scale(v.s[r * 4 + (g >> 2)], g & 3) * (float) c;
    const uint32_t u = __float_as_uint(f);
    out[r * 256 + t] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#endif
#if __has_include("strata/core/geometry_selected.hpp")
__global__ void x4_to_bf16_kernel(const int8_t* __restrict__ x, long long rows, uint16_t* __restrict__ out) {   // a block of 256: one row
    const long long r = blockIdx.x;
    const int t = threadIdx.x, u = t >> 5, i = t & 31;
    const X4View v = x4_view(x, (size_t) rows);
    const uint32_t w = reinterpret_cast<const uint32_t*>(v.p + r * kX4P)[(u >> 1) * 8 + (i >> 2)], d = v.d[r];
    const int c = (int) ((w >> (8 * (i & 3) + 4 * (u & 1))) & 15);
    const float s = h2f((uint16_t) d) * (float) x4_byte(v.s[r * 4 + (u >> 2)], u & 3), m = h2f((uint16_t) (d >> 16)) * (float) x4_byte(v.s[r * 4 + 2 + (u >> 2)], u & 3);
    const float f = fmaf(s, (float) c, -m);   // s has 17 bits, s c 21: exact, one rounding as in ggml's s c - m
    const uint32_t b = __float_as_uint(f);
    out[r * 256 + t] = (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
#endif
#if __has_include("strata/core/geometry_selected.hpp")
constexpr int kR8Roles = 5;   // [claude 12-28] 0 down, 1 up, 2 inject, 3 alpha, 4 beta: the prompt path's BF16 images
#else
constexpr int kR8Roles = 2;
#endif
uint16_t* g_r8_scratch[64][kR8Roles] = {};
}  // namespace

#if __has_include("strata/core/geometry_selected.hpp")
size_t hc_x4_bytes(size_t rows) { return rows * (kX4P + 20); }
void hc_x4_pack(const uint8_t* src, size_t rows, uint8_t* out) {   // ggml's block: d, dmin, 12 bytes of scales and mins, 128 of nibbles
    uint8_t *S = out + rows * kX4P, *Dv = S + rows * 16;
    for (size_t r = 0; r < rows; ++r, src += 144) {
        uint32_t a[3];
        std::memcpy(a, src + 4, 12);
        const uint32_t s[4] = {a[0] & 0x3f3f3f3fu, (a[2] & 0x0f0f0f0fu) | (((a[0] >> 6) & 0x03030303u) << 4),
                               a[1] & 0x3f3f3f3fu, ((a[2] >> 4) & 0x0f0f0f0fu) | (((a[1] >> 6) & 0x03030303u) << 4)};
        std::memcpy(S + r * 16, s, 16);
        std::memcpy(Dv + r * 4, src, 4);
        std::memcpy(out + r * kX4P, src + 16, kX4P);
    }
}
void hc_x4_unpack(const uint8_t* in, size_t rows, uint8_t* src) {
    const uint8_t *S = in + rows * kX4P, *Dv = S + rows * 16;
    for (size_t r = 0; r < rows; ++r, src += 144) {
        uint32_t s[4];
        std::memcpy(s, S + r * 16, 16);
        const uint32_t a[3] = {s[0] | (((s[1] >> 4) & 0x03030303u) << 6), s[2] | (((s[3] >> 4) & 0x03030303u) << 6), (s[1] & 0x0f0f0f0fu) | ((s[3] & 0x0f0f0f0fu) << 4)};
        std::memcpy(src, Dv + r * 4, 4);
        std::memcpy(src + 4, a, 12);
        std::memcpy(src + 16, in + r * kX4P, kX4P);
    }
}
size_t hc_x6_bytes(size_t rows) { return rows * (kX6P + 18); }
void hc_x6_pack(const uint8_t* src, size_t rows, uint8_t* out) {
    uint8_t *S = out + rows * kX6P, *Dv = S + rows * 16;
    std::memset(out, 0, rows * kX6P);
    for (size_t r = 0; r < rows; ++r, src += 210) {   // ql[128] qh[64] scales[16] d
        for (int i = 0; i < 256; ++i) {
            const int h = i >> 7, k = i & 127, l = k & 63;
            const int lo = (src[64 * h + l] >> (k >> 6 << 2)) & 15, hi = (src[128 + 32 * h + (k & 31)] >> (2 * (k >> 5))) & 3;
            const int c = (lo | hi << 4) ^ 32, j = i & 15;
            uint8_t* const b = out + r * kX6P + 12 * (i >> 4);
            if (j < 12) b[j] |= (uint8_t) (c << 2);
            else for (int e = 0; e < 3; ++e) b[4 * e + (j & 3)] |= (uint8_t) ((c >> (2 * e)) & 3);
        }
        std::memcpy(S + r * 16, src + 192, 16);
        std::memcpy(Dv + r * 2, src + 208, 2);
    }
}
void hc_x6_unpack(const uint8_t* in, size_t rows, uint8_t* src) {
    const uint8_t *S = in + rows * kX6P, *Dv = S + rows * 16;
    std::memset(src, 0, rows * 210);
    for (size_t r = 0; r < rows; ++r, src += 210) {
        for (int i = 0; i < 256; ++i) {
            const int h = i >> 7, k = i & 127, l = k & 63, j = i & 15;
            const uint8_t* const b = in + r * kX6P + 12 * (i >> 4);
            const int c = (j < 12 ? b[j] >> 2 : (b[j & 3] & 3) | (b[4 + (j & 3)] & 3) << 2 | (b[8 + (j & 3)] & 3) << 4) ^ 32;
            src[64 * h + l] |= (uint8_t) ((c & 15) << (k >> 6 << 2));
            src[128 + 32 * h + (k & 31)] |= (uint8_t) ((c >> 4) << (2 * (k >> 5)));
        }
        std::memcpy(src + 192, S + r * 16, 16);
        std::memcpy(src + 208, Dv + r * 2, 2);
    }
}
const uint16_t* rdna_x6_to_bf16(const int8_t* x6, long long rows, int role, void* stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    uint16_t* out = (dev >= 0 && dev < 64) ? g_r8_scratch[dev][role] : nullptr;
    if (out == nullptr) strata::kernels::launch_failed("rdna_x6_to_bf16: no scratch on device %d\n", dev);
    x6_to_bf16_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x6, rows, out);
    return out;
}
const uint16_t* rdna_x4_to_bf16(const int8_t* x4, long long rows, int role, void* stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    uint16_t* out = (dev >= 0 && dev < 64) ? g_r8_scratch[dev][role] : nullptr;
    if (out == nullptr) strata::kernels::launch_failed("rdna_x4_to_bf16: no scratch on device %d\n", dev);
    x4_to_bf16_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x4, rows, out);
    return out;
}
#endif

bool rdna_r8_scratch_init(long long elems) {
    if (std::getenv("STRATA_GR_INJ_CHECK")) (void) inj_rec();   // debug buffer: mapped at load, not during a capture
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (g_gr_bar[dev] == nullptr) {   // STRATA_GR_FUSED's barrier words
        if (cudaMalloc(&g_gr_bar[dev], 64) != cudaSuccess || cudaMemset(g_gr_bar[dev], 0, 64) != cudaSuccess) return false;
#if __has_include("strata/core/geometry_selected.hpp")
        if (cudaMalloc(&g_gr_fold[dev], kOnceFold * sizeof(float)) != cudaSuccess) return false;
        // rdna_gr_once32's fold buffer (1 MiB) only where windows pass 16 rows (STRATA_BATCH_ROWS): without it the head card of a 16-stream
        // IQ4 pair is at the edge of the short prompts' own read buffers - 2 MiB less free sent every 1K read through the loan.
        // (Not at the first such read: that is inside a stream capture, where an allocation fails the capture.)
        static const bool w32 = [] { const char* e = std::getenv("STRATA_BATCH_ROWS"); if (!(e && *e)) e = std::getenv("STRATA_BATCH_ROWS_MAX"); return e != nullptr && std::atoi(e) > kGrWideT; }();
        if (w32 && cudaMalloc(&g_gr_fold32[dev], kOnce32Fold * sizeof(float)) != cudaSuccess) return false;
#endif
    }
    for (int r = 0; r < 2; ++r)
        if (g_r8_scratch[dev][r] == nullptr && cudaMalloc(&g_r8_scratch[dev][r], (size_t) elems * 2) != cudaSuccess) return false;
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
bool rdna_r8_scratch_role(int role, long long elems) {
    int dev = 0;
    if (role < 2 || role >= kR8Roles || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static long long have[64][kR8Roles] = {};
    if (g_r8_scratch[dev][role] != nullptr) return have[dev][role] >= elems;   // every layer's matrix of a role has one shape
    if (cudaMalloc(&g_r8_scratch[dev][role], (size_t) elems * 2) != cudaSuccess) return false;
    have[dev][role] = elems;
    return true;
}
#endif
const uint16_t* rdna_r8_to_bf16(const int8_t* r8, long long rows, long long cols, int role, void* stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    uint16_t* out = (dev >= 0 && dev < 64) ? g_r8_scratch[dev][role] : nullptr;
    if (out == nullptr) {
        strata::kernels::launch_failed("rdna_r8_to_bf16: no scratch on device %d\n", dev);
    }
    const long long n = rows * cols;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(r8) + r8_soff((size_t) n));
    r8_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(r8, sc, out, n);
    return out;
}

bool rdna_gr_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_GR_RDNA"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// scratch: at least T * 2*HC * (PR + 1) floats (the caller's xn scratch, T * HC * N floats, is far larger)
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream, unsigned long long* sb, int si) {
    RdnaGr m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    for (int t = n_tok; t < kFusedGrMaxT; ++t) m.a[t] = a[0];
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) m.bar = g_gr_bar[dev];
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch<1>(m, st, sb, si); break;
        case 2: launch<2>(m, st, sb, si); break;
        case 3: launch<3>(m, st, sb, si); break;
        case 4: launch<4>(m, st, sb, si); break;
        case 5: launch<5>(m, st, sb, si); break;
        case 6: launch<6>(m, st, sb, si); break;
        case 7: launch<7>(m, st, sb, si); break;
        default: launch<8>(m, st, sb, si); break;
    }
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] STRATA_GR_WIDE=1: a 9..16-row window's hc read in ONE rdna_gr_fused2<T> pass instead of two 8-row slices.
// Only the production fused path (int8 down + up, A8, inject-up, fused, grid barrier, fused2); false = not taken (the caller
// slices as before).  Each row's arithmetic is fused2's (the same per row at any T): exact.
template <int T>
static void launch_wide(const RdnaGrWide& m, cudaStream_t st) { rdna_gr_fused2<T><<<gr2_nbx<T>() * 2 * HC, TH, 0, st>>>(m); }
#if defined(STRATA_GR2_TRACE)
__global__ void gr2_go_kernel(int us) { g_gr2_go = wall_clock64() + (unsigned long long) us * 100; }
void gr2_trace_go(int us, void* s) { gr2_go_kernel<<<1, 1, 0, (cudaStream_t) s>>>(us); }
void gr2_trace_read(unsigned long long* h) { cudaMemcpyFromSymbol(h, g_gr2_tr, sizeof(g_gr2_tr)); }   // harness only
#endif
template <int T>
static void launch_half_wide(const RdnaGrWide& m, cudaStream_t st) {
    if (m.a[0].up_bits == 6) rdna_gr_fused2h<T, 6><<<gr2_nbx<T>() * 2 * HC * 2, TH, 0, st>>>(m);
    else if (m.a[0].up_bits == 4) rdna_gr_fused2h<T, 4><<<gr2_nbx<T>() * 2 * HC * 2, TH, 0, st>>>(m);
    else rdna_gr_fused2h<T><<<gr2_nbx<T>() * 2 * HC * 2, TH, 0, st>>>(m);
}
static thread_local bool g_wide_q8 = false;
bool rdna_gr_wide_q8() { return g_wide_q8; }
const void* rdna_gr_barrier_words(int dev) { return dev >= 0 && dev < 64 ? g_gr_bar[dev] : nullptr; }
void gr_receive_attach(float* mine, long long n, const TpXArgs& tx) {
    if (t_recv_mine != nullptr) {   // the sum before was never taken in: the window's text would be wrong without a word
        strata::kernels::launch_failed("strata mixer: a sum over both cards is still to be received when the next one starts\n");
    }
    t_recv = GrRecv{tx.my_inbox, tx.my_flag, tx.epoch_d, tx.k, tx.rank, tx.vram};
    t_recv_mine = mine; t_recv_n = n;
}
void gr_receive_drop() { t_recv_mine = nullptr; }
bool gr_receive_pending() { return t_recv_mine != nullptr; }
void gr_receive_settle(void* stream) {
    if (t_recv_mine == nullptr) return;
    tp_exchange(t_recv_mine, nullptr, t_recv.in, nullptr, t_recv.flag, t_recv.epoch_d, t_recv.k, 0, reinterpret_cast<unsigned*>(t_recv_mine) /* unused */, t_recv_n, t_recv.rank, 3, stream, t_recv.vram);
    t_recv_mine = nullptr;
}
// whether the attached receive is exactly these rows' bo_prev
static bool gr_receive_takes(const FusedGrArgs* a, int n_tok, void*) {
    if (t_recv_mine == nullptr || t_recv_n != (long long) n_tok * N) return false;
    for (int t = 0; t < n_tok; ++t) if (!a[t].apply || a[t].bo_prev != t_recv_mine + (size_t) t * N) return false;
    return true;
}
// [claude 12-24] STRATA_GR_ONCE32 (default on): a 17..32-row window's hc read in ONE rdna_gr_once32 launch (rdna_gr_once.cuh's
// conditions).  false = not taken.  The rows' q8_1 images are written when row 0 names one (rdna_gr_wide_q8()).
template <int XB>
static bool launch_once32(const FusedGrArgs* a, int n_tok, const RdnaGrOnce32& m, void* stream) {
    if (gr_receive_takes(a, n_tok, stream) && GR_ROOM(ONCE32_GRID, rdna_gr_once32<GrRecv, XB>)) {
        rdna_gr_once32<GrRecv, XB><<<ONCE32_GRID, TH, 0, (cudaStream_t) stream>>>(m, t_recv);
        t_recv_mine = nullptr;
        return true;
    }
    gr_receive_settle(stream);
    rdna_gr_once32<GrNoRecv, XB><<<ONCE32_GRID, TH, 0, (cudaStream_t) stream>>>(m, GrNoRecv{});
    return true;
}
template <int XB>
static bool launch_once(const FusedGrArgs* a, int n_tok, const RdnaGrOnce& m, void* stream) {
    if (gr_receive_takes(a, n_tok, stream) && GR_ROOM(ONCE_GRID, rdna_gr_once<GrRecv, false, XB>)) {
        rdna_gr_once<GrRecv, false, XB><<<ONCE_GRID, TH, 0, (cudaStream_t) stream>>>(m, t_recv);
        t_recv_mine = nullptr;
        return true;
    }
    gr_receive_settle(stream);
    rdna_gr_once<GrNoRecv, false, XB><<<ONCE_GRID, TH, 0, (cudaStream_t) stream>>>(m, GrNoRecv{});
    return true;
}
bool rdna_gr_read_once32(const FusedGrArgs* a, int n_tok, void* stream) {
    g_wide_q8 = false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_ONCE32");
        if (v && v[0] == '0') return false;
        for (const char* k : {"STRATA_GR_HALF", "STRATA_GR_RDNA_A8", "STRATA_GR_INJ_UP", "STRATA_GR_FUSED"}) { const char* e = std::getenv(k); if (!(e && e[0] == '1')) return false; }
        for (const char* k : {"STRATA_GR_ONCE", "STRATA_GR_HALF16", "STRATA_Q4_GR2"}) { const char* e = std::getenv(k); if (e && e[0] == '0') return false; }
        const char* o = std::getenv("STRATA_GR_RDNA_ONLY");
        return !(o && std::atoi(o) != 0);
    }();
    if (!on || a[0].f32_act || n_tok <= kGrWideT || n_tok > kOnce32T || a[0].r8_down == nullptr || a[0].r8_up == nullptr) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] == nullptr) return false;
    const int bits = a[0].up_bits;
    if (!(bits == 6 ? GR_ROOM(ONCE32_GRID, rdna_gr_once32<GrNoRecv, 6>) : bits == 4 ? GR_ROOM(ONCE32_GRID, rdna_gr_once32<GrNoRecv, 4>) : GR_ROOM(ONCE32_GRID, rdna_gr_once32<GrNoRecv>))) return false;   // (two rdna_gr_once launches)
    if (g_gr_fold32[dev] == nullptr) return false;   // (rdna_r8_scratch_init: only where windows pass 16 rows)
    RdnaGrOnce32 m{};
    for (int t = 0; t < kOnce32T; ++t) {
        const FusedGrArgs& x = a[t < n_tok ? t : 0];
        if (x.r8_down != a[0].r8_down || x.r8_up != a[0].r8_up || x.w_norm != a[0].w_norm || x.w_inject != a[0].w_inject || x.eps != a[0].eps ||
            (x.q8_mixed != nullptr) != (a[0].q8_mixed != nullptr))
            return false;   // one layer's weights for every row (rdna_gr_once reads row 0's)
        GrRow32& r = m.a[t];
        r.R = x.R; r.R_out = x.R_out; r.bo = x.apply ? x.bo_prev : x.R; r.inj = x.apply ? x.inj_prev : x.R;
        r.lo = x.lo; r.rs = x.rs; r.inject_out = x.inject_out; r.mixed = x.mixed; r.q8 = x.q8_mixed;
        if (x.apply) m.apply |= 1u << t;
    }
    m.w_norm = a[0].w_norm; m.w_inject = a[0].w_inject; m.q8_inj = a[0].q8_inj ? 1 : 0; m.r8_down = a[0].r8_down; m.r8_up = a[0].r8_up;
    m.fold = g_gr_fold32[dev]; m.bar = g_gr_bar[dev]; m.n = n_tok; m.eps = a[0].eps; m.q8 = a[0].q8_mixed != nullptr ? 1 : 0;
    g_wide_q8 = m.q8 != 0;
    return bits == 6 ? launch_once32<6>(a, n_tok, m, stream) : bits == 4 ? launch_once32<4>(a, n_tok, m, stream) : launch_once32<0>(a, n_tok, m, stream);
}
bool rdna_gr_read_wide(const FusedGrArgs* a, int n_tok, float* scratch, void* stream) {
    g_wide_q8 = false;
    if (a[0].f32_act) return false;   // (slices of 8 with the float activation)
    static const bool on = [] { const char* v = std::getenv("STRATA_GR_WIDE"); return v != nullptr && v[0] == '1'; }();
    // [claude 12-19] STRATA_GR_HALF16 (default on; with STRATA_GR_HALF=1, which --batch sets): an even 10..16-row window's hc read in ONE
    // rdna_gr_fused2h<n/2> launch (two half-grids of fused2<n/2>'s blocks, one ticket barrier on its own counter) instead of two
    // 8-row slices of fused2h<4>.  The same 144-block grid as fused2h<4> (gr2_nbx does not depend on T), fused2<T>'s registers and
    // LDS; each row's arithmetic is fused2<T>'s (the same per row at any T): exact.  C16 profile: 110 launches a window, ~16 us each.
    static const bool half16 = [] { const char* v = std::getenv("STRATA_GR_HALF16"); return !(v && v[0] == '0'); }();   // default on: C16 +1.7%, C12 +3.2%, C10 +3.4%, identical
    static const bool half = [] { const char* v = std::getenv("STRATA_GR_HALF"); return v && v[0] == '1'; }();
    static const bool a8 = [] { const char* v = std::getenv("STRATA_GR_RDNA_A8"); return v && v[0] == '1'; }();
    static const bool inj_up = [] { const char* v = std::getenv("STRATA_GR_INJ_UP"); return v && v[0] == '1'; }();
    static const bool fused = [] { const char* v = std::getenv("STRATA_GR_FUSED"); return v && v[0] == '1'; }();
    static const bool gr2 = [] { const char* v = std::getenv("STRATA_Q4_GR2"); return !(v && v[0] == '0'); }();
    static const int only = [] { const char* v = std::getenv("STRATA_GR_RDNA_ONLY"); return v ? std::atoi(v) : 0; }();
    // 15-16 rows: fused2<T> needs > 192 VGPRs (4 waves/SIMD) and one pass is slower than two 8-row slices (harness hc_wide:
    // 16 rows 45.5 vs 38.0 us); 9-14 rows win (9: 21.2 vs 32.4, 12: 28.0 vs 41.4, 14: 31.3 vs 37.7 us), bitwise
    // [claude 12-19] odd 9..15 rows (STRATA_GR_ODD16, default on): padded to n + 1 with a copy of the last row whose every
    // output (R_out, mixed, inject_out, lo, rs) is scratch past the partials - rows never combine, so the real rows'
    // bytes are fused2<(n+1)/2>'s as for an even count (C9 profile: 8 + 1 slices cost +0.46 ms a window)
    static const bool odd16 = [] { const char* v = std::getenv("STRATA_GR_ODD16"); return !(v && v[0] == '0'); }();
    const bool odd = odd16 && n_tok % 2 == 1;
    // [claude 12-24] STRATA_GR_ONCE (default on): rdna_gr_once for 9..16 rows (one kernel, the count an argument)
    static const bool once = [] { const char* v = std::getenv("STRATA_GR_ONCE"); return !(v && v[0] == '0'); }();
    if (once && half16 && half && a8 && inj_up && fused && gr2 && only == 0 && (n_tok > kFusedGrMaxT || t_recv_mine != nullptr) && n_tok <= 16 && scratch != nullptr &&
        a[0].r8_down != nullptr && a[0].r8_up != nullptr &&
        (a[0].up_bits == 6 ? GR_ROOM(ONCE_GRID, rdna_gr_once<GrNoRecv, false, 6>) : a[0].up_bits == 4 ? GR_ROOM(ONCE_GRID, rdna_gr_once<GrNoRecv, false, 4>) : GR_ROOM(ONCE_GRID, rdna_gr_once<GrNoRecv>))) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_gr_bar[dev] != nullptr && g_gr_fold[dev] != nullptr) {
            RdnaGrOnce m{};
            for (int t = 0; t < kGrWideT; ++t) m.a[t] = a[t < n_tok ? t : 0];
            m.n = n_tok; m.fold = g_gr_fold[dev]; m.bar = g_gr_bar[dev];
            cudaStream_t st = (cudaStream_t) stream;
            g_wide_q8 = a[0].q8_mixed != nullptr;
            return a[0].up_bits == 6 ? launch_once<6>(a, n_tok, m, stream) : a[0].up_bits == 4 ? launch_once<4>(a, n_tok, m, stream) : launch_once<0>(a, n_tok, m, stream);
        }
    }
    // [claude 12-27] an 8-bit down with a BF16 up matrix (unsloth UD-Q8_K_XL): rdna_gr_once's form of it from STRATA_GR_ONCE_UF rows on (0: never),
    // bitwise the down and up launches it replaces, which read both matrices once per 8 rows and the BF16 one with 128 small blocks
    static const int uf = [] { const char* v = std::getenv("STRATA_GR_ONCE_UF"); return v && v[0] ? std::atoi(v) : 4; }();   // (1..3 rows: the two launches are as fast or faster)
    if (uf > 0 && once && a8 && only == 0 && (n_tok >= uf || t_recv_mine != nullptr) && n_tok <= 16 && scratch != nullptr && a[0].r8_down != nullptr && a[0].r8_up == nullptr &&
        a[0].w_up != nullptr && GR_ROOM(ONCE_GRID, rdna_gr_once<GrNoRecv, true>)) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_gr_bar[dev] != nullptr && g_gr_fold[dev] != nullptr) {
            RdnaGrOnce m{};
            for (int t = 0; t < kGrWideT; ++t) m.a[t] = a[t < n_tok ? t : 0];
            m.n = n_tok; m.fold = g_gr_fold[dev]; m.bar = g_gr_bar[dev];
            cudaStream_t st = (cudaStream_t) stream;
            g_wide_q8 = a[0].q8_mixed != nullptr;
            if (gr_receive_takes(a, n_tok, stream) && GR_ROOM(ONCE_GRID, rdna_gr_once<GrRecv, true>)) {
                rdna_gr_once<GrRecv, true><<<ONCE_GRID, TH, 0, st>>>(m, t_recv);
                t_recv_mine = nullptr;
                return true;
            }
            gr_receive_settle(stream);
            rdna_gr_once<GrNoRecv, true><<<ONCE_GRID, TH, 0, st>>>(m, GrNoRecv{});
            return true;
        }
    }
    if (half16 && half && a8 && inj_up && fused && gr2 && only == 0 && n_tok > kFusedGrMaxT && n_tok <= 16 && (n_tok % 2 == 0 || odd) &&
        scratch != nullptr && a[0].r8_down != nullptr && a[0].r8_up != nullptr &&
        (a[0].up_bits == 6 ? GR_ROOM(gr2_nbx<8>() * 2 * HC * 2, rdna_gr_fused2h<8, 6>) : a[0].up_bits == 4 ? GR_ROOM(gr2_nbx<8>() * 2 * HC * 2, rdna_gr_fused2h<8, 4>) : GR_ROOM(gr2_nbx<8>() * 2 * HC * 2, rdna_gr_fused2h<8>))) {
        const int np = n_tok + (odd ? 1 : 0);
        RdnaGrWide m;
        for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
        m.part = scratch;
        m.ss = scratch + (size_t) np * 2 * HC * PR;
        if (odd) {   // the caller's scratch holds n_tok * D floats (xn rows); partials np * (2 HC PR + 2 HC), then the dummy's outputs
            float* dz = m.ss + (size_t) np * 2 * HC;
            dz = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(dz) + 255) & ~(uintptr_t) 255);
            static_assert((size_t) 16 * (2 * HC * PR + 2 * HC) + D + N + LR + 2 * HC + N / 32 * 9 + 1024 <= (size_t) 9 * D, "odd-row scratch");
            FusedGrArgs z = a[n_tok - 1];
            z.R_out = dz; dz += D;
            z.mixed = dz; dz += N;
            z.lo = dz; dz += LR;
            z.rs = dz; dz += HC;
            z.inject_out = z.w_inject != nullptr ? dz : nullptr; dz += HC;
            dz = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(dz) + 255) & ~(uintptr_t) 255);
            z.q8_mixed = a[0].q8_mixed != nullptr ? reinterpret_cast<uint8_t*>(dz) : nullptr;   // N / 32 q8_1 groups (36 B), scratch
            z.q8_cnt = nullptr;
            m.a[n_tok] = z;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_gr_bar[dev] != nullptr) {
            m.bar = g_gr_bar[dev];
            cudaStream_t st = (cudaStream_t) stream;
            g_wide_q8 = a[0].q8_mixed != nullptr;
            gr_receive_settle(stream);
            switch (np / 2) {
                case 5: launch_half_wide<5>(m, st); break;
                case 6: launch_half_wide<6>(m, st); break;
                case 7: launch_half_wide<7>(m, st); break;
                default: launch_half_wide<8>(m, st); break;
            }
            return true;
        }
    }
    if (!on || !a8 || !inj_up || !fused || !gr2 || only != 0 || n_tok <= kFusedGrMaxT || n_tok > 14 || scratch == nullptr || !GR_ROOM(gr2_nbx<14>() * 2 * HC, rdna_gr_fused2<14>)) return false;
    if (a[0].r8_down == nullptr || a[0].r8_up == nullptr || a[0].up_bits != 0) return false;   // (an up matrix read as stored: slices of 8)
    RdnaGrWide m;
    for (int t = 0; t < n_tok; ++t) { m.a[t] = a[t]; m.a[t].q8_mixed = nullptr; }   // [claude 12-19] q8 image: the half path only
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] == nullptr) return false;
    m.bar = g_gr_bar[dev];
    cudaStream_t st = (cudaStream_t) stream;
    gr_receive_settle(stream);
    switch (n_tok) {
        case 9: launch_wide<9>(m, st); break;
        case 10: launch_wide<10>(m, st); break;
        case 11: launch_wide<11>(m, st); break;
        case 12: launch_wide<12>(m, st); break;
        case 13: launch_wide<13>(m, st); break;
        default: launch_wide<14>(m, st); break;
    }
    return true;
}
#endif
}  // namespace strata::kernels
