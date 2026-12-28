// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/kernels/launch_fail.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "moe_f16_kq.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

// [claude] q4pf: a geometry header was selected at configure time (cmake/strata_geometry.cmake; the Flash-Next default build
// selects none and compiles none of the q4pf host code below - its host .text and ISA stay the tip's)
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_FUSED_GEO_SEL 1
#else
#define STRATA_FUSED_GEO_SEL 0
#endif

namespace strata::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        strata::kernels::launch_failed("prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
    }
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww) { return 256 / ww; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
// [claude] q4pf: the widths from the compiled geometry (moe_fused.hpp; Flash-Next 2560 / 640 / 1280 / 2560, so its kernels are
// unchanged): K of gate/up (n_embd) and of down (n_ff); the weight rows of gate/up (2 n_ff) and of down (n_embd)
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
// every tiling assumption of this file's kernels: K of gate/up in whole 256-value super-blocks (the K-quant / IQ blocks)
// and 64-value stages; K of down in whole 64-value stages (and 32-value blocks); the weight rows in whole 128-row work items
// (NW_ROWS) and 256 / 128-row items (weight_rows(4 / 2)); the int8 H row (10 AB for Flash-Next) is D_ROWS_K / 64 blocks
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "native experts: K of gate/up whole super-blocks, K of down whole stages");
static_assert(GU_ROWS_N % 256 == 0 && D_ROWS_N % 256 == 0, "native experts: the weight rows are whole work items (128 and 256 rows)");
static_assert(GU_ROWS_N == 2 * D_ROWS_K && D_ROWS_N == GU_ROWS_K, "native experts: gate/up is 2 n_ff x n_embd, down n_embd x n_ff");

// the formats (ggml type ids)
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0,
              // [claude] q4pf: Qwen4-35B-A3B's down formats (Q5_K, Q6_K; K = n_ff 512 = two super-blocks), FP16 pair kernel only
              T_Q6_K = GGML_TYPE_Q6_K, T_Q3_K = GGML_TYPE_Q3_K, T_Q2_K = GGML_TYPE_Q2_K, T_IQ1_S = GGML_TYPE_IQ1_S, T_IQ1_M = GGML_TYPE_IQ1_M;
// [claude 12-28] the older types of 32-value blocks (one scale, four or five bits), read by the any-type kernel only
constexpr int T_Q4_0 = GGML_TYPE_Q4_0, T_Q4_1 = GGML_TYPE_Q4_1, T_Q5_0 = GGML_TYPE_Q5_0;
// not a type: native_h11p_kernel with each wave's type read from its geometry while it runs (T_ANY: the types without a
// code book, T_ANYB: all of them)
constexpr int T_ANY = -1, T_ANYB = -2;
__host__ __device__ constexpr bool any_t(int t) { return t < 0; }
static_assert(sizeof(block_q6_K) == 210, "the Q6_K block this file decodes");
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q6_K ? 210 : t == T_Q3_K ? 110 : t == T_Q2_K ? 84 : t == T_IQ1_S ? 50 : t == T_IQ1_M ? 56 : t == T_Q4_1 ? 20 : t == T_Q5_0 ? 22 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1 || t == T_Q4_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q6_K ? 18 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : t == T_Q3_K ? 18 : t == T_Q2_K ? 10 : t == T_Q5_0 ? 6 : any_t(t) ? 18 : 5;
}
// [claude] q4pf: the formats read a 256-value super-block at a time along K (a down in one of them needs n_ff % 256 == 0)
__host__ __device__ constexpr bool kq_sb(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_Q3_K || t == T_Q2_K; }
// [claude 12-19] iqd: IQ super-block formats taken as downs on the geometry builds (n_ff % 256 == 0)
__host__ __device__ constexpr bool iq_sb_down(int t) {
    return t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ4_XS || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_S || t == T_IQ1_M;
}
__host__ __device__ constexpr bool iq1(int t) { return t == T_IQ1_S || t == T_IQ1_M; }   // [claude 12-28] no sign table: codes 0..2 and a shift
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : iq1(t) ? 2048 * 4 : 0;
}
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages = ASTAGES) {
    return (size_t) 2 * weight_rows(ww) * (WLD + 16) + (size_t) astages * tile_rows(ww) * AB +
           (size_t) tile_rows(ww) * 4 + grid_bytes(t);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    uint8_t* out = xa + w * AB;
    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0, c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    out[lane] = (uint8_t) (int8_t) c0;
    out[32 + lane] = (uint8_t) (int8_t) c1;
    int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (STRATA_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.
// [claude] a sign entry is the two byte masks (8 bytes; the +1 of the two's complement is mask & 0x01 per byte): half the
// LDS of the 16-byte form, so IQ3_S's FP16 pair kernel fits three blocks a WGP (occupancy 4 -> 6); the same q
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__host__ __device__ constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.
#if defined(__HIPCC__) && !defined(STRATA_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q6_K) {
        // [claude] q4pf: sub-block ib (values 32 ib ..) of {ql[128], qh[64], scales[16] int8, d}: half n = ib / 4 of the
        // block, quarter j = ib % 4: ql bytes 64 n + 32 (j & 1) .. (nibble j / 2), qh bytes 128 + 32 n .. (bits 2 j, 2 j + 1),
        // scales 8 n + 2 j (values 0-15) and + 1 (16-31) - dequantize_row_q6_K's order.  w[16] = d | sc0 << 16 | sc1 << 24,
        // w[17] = the shifts (4 (j / 2)) | (2 j) << 8
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* ql = bp + 64 * n + 32 * (j & 1);
        const uint8_t* qh = bp + 128 + 32 * n;
#pragma unroll
        for (int k = 0; k < 8; ++k) { w[k] = ld32a(ql + 4 * k); w[8 + k] = ld32a(qh + 4 * k); }
        w[16] = ld16(bp + 208) | ((uint32_t) ld16(bp + 192 + 8 * n + 2 * j) << 16);
        w[17] = (uint32_t) (4 * (j >> 1)) | ((uint32_t) (2 * j) << 8);
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q4_0 || T == T_Q4_1 || T == T_Q5_0) {   // d [m] [qh] qs[16]
        constexpr int HD = T == T_Q4_0 ? 2 : T == T_Q4_1 ? 4 : 6;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + HD + 4 * k);
        w[4] = T == T_Q4_1 ? ld32(bp) : ld16(bp);
        if constexpr (T == T_Q5_0) w[5] = ld32(bp + 2);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else if constexpr (T == T_IQ1_S) {   // d, qs[32], qh[8] (u16)
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld16(bp + 34 + 2 * ib) | (ld16(bp) << 16);
    } else if constexpr (T == T_IQ1_M) {   // qs[32], qh[16], scales[4] (u16: two 6-bit scale pairs, d in the four top nibbles)
        w[0] = ld32(bp + 4 * ib);
        w[1] = ld16(bp + 32 + 2 * ib) | (((ld16(bp + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1))) & 63) << 16);
        w[2] = (ld16(bp + 48) >> 12) | ((ld16(bp + 50) >> 8) & 0x00F0) | ((ld16(bp + 52) >> 4) & 0x0F00) | (ld16(bp + 54) & 0xF000);
    } else if constexpr (T == T_Q3_K) {   // hmask[32], qs[64], scales[12], d
#pragma unroll
        for (int k = 0; k < 8; ++k) { w[k] = ld32a(bp + 32 + 32 * (ib >> 2) + 4 * k); w[8 + k] = ld32a(bp + 4 * k); }
        const uint8_t* sc = bp + 96;
        const int i0 = 2 * ib, i1 = i0 + 1;
        const uint32_t s0 = ((sc[i0 & 7] >> (4 * (i0 >> 3))) & 15) | (((sc[8 + (i0 & 3)] >> (2 * (i0 >> 2))) & 3) << 4);
        const uint32_t s1 = ((sc[i1 & 7] >> (4 * (i1 >> 3))) & 15) | (((sc[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        w[16] = ld16(bp + 108) | (s0 << 16) | (s1 << 24);
        w[17] = (uint32_t) ib;
    } else if constexpr (T == T_Q2_K) {   // scales[16] (scale | min << 4 a 16 values), qs[64], d, dmin
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(bp + 16 + 32 * (ib >> 2) + 4 * k);
        w[8] = ld32a(bp + 80);
        w[9] = ld16(bp + 2 * ib) | ((uint32_t) (2 * (ib & 3)) << 16);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const uint4* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_Q6_K) {
        // [claude] q4pf: q = (low nibble | 2 high bits << 4) - 32 per byte (0..63 - 32: no byte borrows from the next with
        // the 0x80 bits set first), scales d * sc (int8) per 16 values
        const uint32_t sl = w[17] & 255, sh = w[17] >> 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = ((w[k] >> sl) & 0x0F0F0F0Fu) | (((w[8 + k] >> sh) & 0x03030303u) << 4);
            q[k] = ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = half_at(w[16]);
        s0 = d * (float) (int8_t) (w[16] >> 16);
        s1 = d * (float) (int8_t) (w[16] >> 24);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q4_0 || T == T_Q4_1 || T == T_Q5_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t u = (w[k & 3] >> (4 * (k >> 2))) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_0) u |= ((((w[5] >> (4 * k)) & 0xF) * 0x00204081u) & 0x01010101u) << 4;
            if constexpr (T != T_Q4_1) u = ((u | 0x80808080u) - (T == T_Q4_0 ? 0x08080808u : 0x10101010u)) ^ 0x80808080u;
            q[k] = u;
        }
        s0 = s1 = half_at(w[4]);
        if constexpr (T == T_Q4_1) s1 = half_at(w[4] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else if constexpr (iq1(T)) {
        // w = d (2 sc + 1) (code - 1 +- 1/8): the int8 value 8 code - 8 +- 1 and an eighth of the scale, exactly
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t hi = T == T_IQ1_S ? (w[1] >> (3 * l)) & 7 : (w[1] >> (4 * l)) & 7;
            const uint32_t e = g[((w[0] >> (8 * l)) & 255) | (hi << 8)];
            const bool neg = T == T_IQ1_S ? (w[1] & 0x8000u) != 0 : ((w[1] >> (4 * l + 3)) & 1) != 0;
            const uint32_t sub = neg ? 0x09090909u : 0x07070707u;
            q[2 * l]     = ((((e & 0x0F0F0F0Fu) << 3) | 0x80808080u) - sub) ^ 0x80808080u;
            q[2 * l + 1] = (((((e >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - sub) ^ 0x80808080u;
        }
        if constexpr (T == T_IQ1_S) s0 = s1 = half_at(w[1] >> 16) * (float) (2 * ((w[1] >> 12) & 7) + 1) * 0.125f;
        else {
            s0 = half_at(w[2]) * (float) (2 * ((w[1] >> 16) & 7) + 1) * 0.125f;
            s1 = half_at(w[2]) * (float) (2 * ((w[1] >> 19) & 7) + 1) * 0.125f;
        }
    } else if constexpr (T == T_Q3_K) {   // (2 low bits | the high bit << 2) - 4
        const uint32_t ib = w[17], sl = 2 * (ib & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = ((w[k] >> sl) & 0x03030303u) | (((w[8 + k] >> ib) & 0x01010101u) << 2);
            q[k] = ((u | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        }
        const float d = half_at(w[16]);
        s0 = d * (float) ((int) ((w[16] >> 16) & 255) - 32);
        s1 = d * (float) ((int) (w[16] >> 24) - 32);
    } else if constexpr (T == T_Q2_K) {   // the minimum is per 16 values too: put() takes it from w[8], w[9]
        const uint32_t sl = w[9] >> 16;
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (w[k] >> sl) & 0x03030303u;
        const float d = half_at(w[8]);
        s0 = d * (float) (w[9] & 15);
        s1 = d * (float) ((w[9] >> 8) & 15);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
#if defined(__HIPCC__)
    else if constexpr (iq1(T)) return iq1s_grid_gpu;
#endif
    else return nullptr;
}
#endif

// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
template <int WT, bool GU, int WW>
__global__ void __launch_bounds__(THREADS, 1)
native_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TR = tile_rows(WW), WR = weight_rows(WW);
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * 4, ACT_STAGE = TR * AB;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;   // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;          // weight-row blocks per tile
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row: 3200 (a token), 800 (a row's H)
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][4] their scales per 16 values
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [ASTAGES_DEV][TR][AB] activations
    int* srow = (int*) (stages + ASTAGES_DEV * ACT_STAGE);                // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit (the first 2 WR threads): local weight row ur, sub-block uj of each stage
    const bool dec = tid < 2 * WR;
    const int ur = dec ? tid >> 1 : 0, uj = tid & 1;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        if ((row0 - tb.off[e]) % TR != 0) continue;              // a 64-row tile inside an earlier item's TR rows
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        // gate/up in Q2_0 (64-value blocks): a block per stage, as the down rows read theirs
        constexpr bool GU256 = GU && WT != T_Q2_0;
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if (GU256) return wrow + (s >> 2) * BS;
            return WT == T_IQ4_NL ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        // the weight bytes into L2 ahead of the register loads (one stage ahead only - less than a DRAM round trip):
        // gate/up PF super-blocks ahead (the row's two threads take a block's first and last line), down the whole row
        // slice at once (180 or 360 bytes a row)
        constexpr int PF = 2;
        constexpr int SBB = WT == T_Q2_0 ? 4 * BS : BS;              // bytes per 256 values of a row
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < GU_ROWS_K / 256) pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
        };
        if (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % ASTAGES_DEV) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += THREADS) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
        auto put = [&](const uint32_t (&raw)[5], int buf) {
            if (!dec) return;
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };
#pragma unroll
        for (int s = 0; s < ASTAGES_DEV - 1; ++s) {
            if (s < NS) load_act(s);
            cp_commit();
        }
        uint32_t raw[5] = {0, 0, 0, 0, 0};
        if (dec) load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (dec) load_unit<WT>(unit(1), sub(1), raw);
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        for (int s = 0; s < NS; ++s) {
            cp_wait<ASTAGES_DEV - 2>();
            __syncthreads();
            if (s + ASTAGES_DEV - 1 < NS) load_act(s + ASTAGES_DEV - 1);
            cp_commit();
            if (GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % ASTAGES_DEV) * ACT_STAGE;
                // the stage's scales: per weight row 4 (per 16 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(64 * wf + 16 * i + g) * 4], wb = S[(64 * wf + 16 * i + 8 + g) * 4];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];                            // {rows g, g + 8} x {bytes 0-15, 16-31}
                        ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                        const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (K16) {
                                // a scale per 16 weights: the two halves' dots, each times its scale, then d_x
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], bq[2 * n]);
                                mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]), (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                    acc[i][n][q] = fmaf(h ? dx[n][q & 1].y : dx[n][q & 1].x, v, acc[i][n][q]);
                                }
                            } else {
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (dec && s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
            }
        }
        if (!on0) continue;
        if (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = gt / (1.0f + __expf(-gt)) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * (D_ROWS_K / 64 * AB) + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * D_ROWS_N + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                    }
                }
        }
    }
#endif
}

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_NAT_W11 1
#else
#define STRATA_NAT_W11 0
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_NAT_W12 1
#else
#define STRATA_NAT_W12 0
#endif
#define STRATA_NAT_WMMA (STRATA_NAT_W11 || STRATA_NAT_W12)
#if STRATA_NAT_W12
#define NW_DROW(i, hi) (8 * (hi) + (i))
#else
#define NW_DROW(i, hi) (2 * (i) + (hi))
#endif
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against a clang before 22; clang 22
// (ROCm 7.10) computes wrong results with it (#1180: gfx1100, every run), so from clang 22 the cap is off - except for
// gfx1151 on clang 23, where the capped kernels give the same bits and take less time (measured with ROCm 7.14.1's
// clang 23, hip_prefill_fused_iq, one layer, 2048-8192 tokens: gate/up IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS with down
// Q2_0 / IQ4_NL 8-15%; IQ2_S / Q2_0 2-4%, from its Q2_0 down: IQ2_S's LDS leaves room for 3 blocks per WGP, so the
// compiler keeps its 238 VGPRs).  Two formats stay uncapped there: IQ2_XS gate/up spills 104 VGPRs under the cap and
// takes 61-66% more time, and Q8_0 down (18 spilled) took -1.9% to +1.9% time.  The test is the clang major version:
// other clang 23 builds are not measured, and clang 24 and newer keep the clang 22 rule.  NW_LB is the variant's
// template argument, the same in the host and every device pass (the launch names that instance); whether its cap
// applies is decided per architecture and format in the device pass (nw_capped).  -DSTRATA_W_LB=N sets the cap on
// every architecture and format.
#if defined(STRATA_W_LB)
constexpr int NW_LB = STRATA_W_LB;
#else
constexpr int NW_LB = 8;
#endif
constexpr bool nw_capped(int wt) {
#if defined(STRATA_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#elif defined(__gfx1151__) && __clang_major__ == 23
    return wt != T_IQ2_XS && wt != T_Q8_0;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
#if STRATA_NAT_W12
typedef uint2 nw_frag;
typedef nw_i2 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint2 v) { return nw_ab{(int) v.x, (int) v.y}; }
#else
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
#endif
__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif STRATA_NAT_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
template <int WT, bool GU, bool ALIAS = false, int LB = 0>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 && nw_capped(WT) ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_WMMA
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;     // work items per tile
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU && WT != T_Q2_0) return wrow + (s >> 2) * BS;   // (Q2_0 gate/up: 64-value blocks, one a stage, like its down)
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU && WT != T_Q2_0 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. (gfx12: this lane's 8 of them)
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                const uint2* p = reinterpret_cast<const uint2*>(brow[nt] + s * AB + 8 * hi);   // k 16 j + 8 hi .. + 7
                q[nt][0] = p[0]; q[nt][1] = p[2]; q[nt][2] = p[4]; q[nt][3] = p[6];
#else
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
#endif
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
            }
        };
        if (on) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
            __syncthreads();                                      // stage s's weights are in buffer s & 1
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
#if STRATA_NAT_W12
                        // k 32 h + 8 hi .. + 7 (A0) and 32 h + 16 + 8 hi .. + 7 (A1) of row rb + l16
                        const uint2* ap = reinterpret_cast<const uint2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[2]);
#else
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
#endif
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + NW_DROW(i, hi)][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                        // lane l: local rows rb + 8 hi + i = features 16 wm + 8 mt + 4 hi + j, gate (i = 2j) and up (2j + 1)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                            hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + 4 * hi + j] = gt / (1.0f + __expf(-gt)) * up;
                        }
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
#endif
                    }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * (D_ROWS_K / 64 * AB) + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
#if STRATA_NAT_W12
                            // columns rbase + 32 wm + 16 mt + 8 hi .. + 7: contiguous, 32-byte aligned (dm: 16, checked in experts_native)
                            float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * D_ROWS_N + rbase + 32 * wm + 16 * mt + 8 * hi);
                            d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                            d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                            float* d = dm + (size_t) (row0 + r) * D_ROWS_N + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// [claude] STRATA_PF_F16=1: the gfx11 native kernels with FP16 operands.  The int8 kernel above runs exact integer
// dots per 32 values and pays a VALU epilogue per WMMA pair for the two scales (weight row x token, ~3 ops per output
// per 32 values: ~40% of a stage's WMMA time, and RDNA3's WMMA shares the SIMD with that VALU).  Here the scales go into
// the operands: the weights are decoded to FP16 with their scale (and minimum) applied, once per stage for the 64
// tokens of the tile, and the activations / H are FP16 rows, so the WMMAs accumulate straight into FP32.  FP16 WMMA
// has the same peak as int8 on gfx11.  Numerics: FP16 activations (11-bit mantissa) are finer than int8 per 32; the
// weights round once to FP16 after the scale.  Not bitwise to the int8 path.
typedef _Float16 nh_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nh_h2 __attribute__((ext_vector_type(2)));
typedef float nh_f8 __attribute__((ext_vector_type(8)));
#ifndef STRATA_NH_NOPF
#define STRATA_NH_NOPF 1   // B fetched at its stage (no register prefetch: -64 VGPRs)
#endif
#ifndef STRATA_NH_COLSKIP
#define STRATA_NH_COLSKIP 1   // [claude] pair kernel: skip the matrix work of empty 16-token columns
#endif
#ifndef STRATA_NH_DPERM
#define STRATA_NH_DPERM 0     // [claude] (measured slower: 1-3%) pair kernel, down: A rows permuted so a lane's accumulators are 8 consecutive features
#endif
#ifndef STRATA_NH_Q2FAST
#define STRATA_NH_Q2FAST 1    // [claude] pair kernel: Q2_0 codes straight to FP16 (no int8 step)
#endif
#ifndef STRATA_NH_HGRID
#define STRATA_NH_HGRID 1     // [claude] pair kernel: IQ2/IQ3 codebooks as FP16 in LDS, signs as FP16 sign-bit masks
#endif
constexpr int HLD = 72;
// STRATA_PF_F16_CHECK=1 (debug): the largest |value| the FP16 rows see (activations and H, as float bits; FP16 saturates
// at 65504), reported after each prompt chunk's experts
__device__ unsigned int g_nh_absmax = 0;
__device__ __forceinline__ void nh_track(float v) {
    const unsigned int u = __float_as_uint(fabsf(v));
    if (u > 0x46000000u) atomicMax(&g_nh_absmax, u);   // only past 8192: the common case costs a compare
}   // halves per decoded weight row of a stage: 64 + 8 (the int8 kernel's bank spread)
__device__ __forceinline__ nh_f8 nh_wmma(nh_h16 a, nh_h16 b, nh_f8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    __builtin_trap();   // gfx11 only (the f16 path is not enabled elsewhere: f16_ok())
    return c;
#endif
}
__device__ __forceinline__ uint32_t nh_pack(float a, float b) {
    const nh_h2 v = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, v);
}
__device__ __forceinline__ nh_h16 nh_ld(const _Float16* p) {   // 16 halves, 32-byte aligned
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(nh_h16, t);
}

template <int WT, bool GU>
__global__ void __launch_bounds__(NW_THREADS)
native_h11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                  const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;                           // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;     // work items per tile
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(32) _Float16 wtbuf[2 * NW_ROWS * HLD];
    _Float16(*wt)[NW_ROWS][HLD] = reinterpret_cast<_Float16(*)[NW_ROWS][HLD]>(wtbuf);
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[kTileRows];
    static_assert((size_t) kTileRows * 65 * 4 <= sizeof(wtbuf), "H tile must fit the weight buffers");
    float(*hs)[65] = reinterpret_cast<float(*)[65]>(wtbuf);   // gate/up: the H tile, on the weight buffers
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
        // values 32 uj .. 32 uj + 31 of the stage for row ur, scaled, as FP16
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const float mn = has_min(WT) ? s1 : 0.0f;
            uint32_t hw[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float sc = (K16 && k >= 4) ? s1 : s0;
                const int v0 = (int) (int8_t) (q[k] & 255), v1 = (int) (int8_t) ((q[k] >> 8) & 255);
                const int v2 = (int) (int8_t) ((q[k] >> 16) & 255), v3 = (int) (int8_t) (q[k] >> 24);
                hw[2 * k] = nh_pack(fmaf((float) v0, sc, mn), fmaf((float) v1, sc, mn));
                hw[2 * k + 1] = nh_pack(fmaf((float) v2, sc, mn), fmaf((float) v3, sc, mn));
            }
            uint4* d = reinterpret_cast<uint4*>(&wt[buf][ur][32 * uj]);
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const _Float16* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * KD;
        nh_f8 acc[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};
        nh_h16 bq[2][4];   // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. + 15 of token column l16
        auto fetch_b = [&](int s, nh_h16 (&q)[2][4]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) q[nt][j] = nh_ld(brow[nt] + s * 64 + 16 * j);
        };
#if !STRATA_NH_NOPF
        if (on) fetch_b(0, bq);
#endif
        for (int s = 0; s < NS; ++s) {
            __syncthreads();                                      // stage s's weights are in buffer s & 1
#if STRATA_NH_NOPF
#ifdef STRATA_NH_NOB
            if (on && s == 0) fetch_b(s, bq);   // timing only: B loaded once
#else
            if (on) fetch_b(s, bq);
#endif
#else
            nh_h16 nbq[2][4];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq);
#endif
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const _Float16* ap = &wt[bf][32 * wm + 16 * mt + l16][32 * h];
                        const nh_h16 A0 = nh_ld(ap), A1 = nh_ld(ap + 16);
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt)
#ifdef STRATA_NH_NOMMA   // timing only: the loads stay live, no matrix work (results are wrong)
                            acc[mt][nt][0] += (float) A0[0] + (float) A1[3] + (float) bq[nt][2 * h][1] + (float) bq[nt][2 * h + 1][2];
#else
                            acc[mt][nt] = nh_wmma(A1, bq[nt][2 * h + 1], nh_wmma(A0, bq[nt][2 * h], acc[mt][nt]));
#endif
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                __syncthreads();
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
#if !STRATA_NH_NOPF
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                }
#endif
            }
        }
        if constexpr (GU) {
            __syncthreads();                                      // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) as FP16 (saturated), a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    uint32_t hw[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        nh_track(hs[r][32 * hh + 2 * j]);
                        nh_track(hs[r][32 * hh + 2 * j + 1]);
                        hw[j] = nh_pack(fminf(fmaxf(hs[r][32 * hh + 2 * j], -65504.0f), 65504.0f),
                                        fminf(fmaxf(hs[r][32 * hh + 2 * j + 1], -65504.0f), 65504.0f));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * D_ROWS_K + fb * 64 + 32 * hh);
#pragma unroll
                    for (int k = 0; k < 4; ++k) o4[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float* d = dm + (size_t) (row0 + r) * D_ROWS_N + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
                        }
                    }
            }
        }
    }
}

// [claude] STRATA_PF_F16=2: the FP16 kernel over 128-token work items (two consecutive 64-row tiles of one expert).
// Measured on the 64-token kernel (7900 XTX, IQ3 32K prompt, timing-only builds): without the WMMAs an item still took
// 1.75 of 3.05 s and without the B loads too 1.41 s - the weight decode (raw loads, convert, LDS writes, barriers) does
// not overlap the WMMAs on RDNA3 (both are SIMD work), so the lever is decode per FLOP: a 128-token item decodes each
// stage once for twice the tokens.  The B tile (128 tokens x 64 values) goes through LDS too: the 256 threads load it
// once a stage, a stage ahead in 16 VGPRs each (per-wave B fragments from global were loaded 4x - once per row wave -
// with their latency exposed, and prefetching them in registers spilled).  Weights and B are single-buffered (LDS:
// 2 x 18 KB + the grid / sign tables); the two barriers a stage are the same as before.  Waves: 4 along the rows
// (32 each) x 2 along the tokens (64 each, 4 WMMA columns).
// [claude] NT = 4 (STRATA_PF_F16_QUAD): 256-token work items on 512 threads - the 256 decode threads decode each stage
// once for twice the tokens of NT = 2 (the decode does not overlap the WMMAs on RDNA3, so decode per FLOP is the lever
// again), the other 256 threads only stage B; waves 4 along the rows x 4 along the tokens.  Per output the same WMMA
// sequence as NT = 2: bitwise the same H / down rows.
// [claude] A decode unit (32 values) straight to 16 words of packed FP16 (hw[m]: values 2 m, 2 m + 1), the scale
// applied - the same halves as convert() + the int8-to-FP16 step of native_h11p_kernel's put, with fewer VALU:
//  Q2_0: a code c (2 bits) goes into the half 0x6400 | c << 8 = 1024 + 256 c by one byte permute a value pair (the
//    0x64 bytes OR-ed into the masked code bytes, the low bytes zero), then (h / 256 - 5) = c - 1 = q exactly and q * d
//    rounds once, as before;
//  IQ2 / IQ3: the FP16 codebook entry XOR its FP16 sign mask is +-g exactly, times the scale rounds once, as before.
template <int T, bool SS = false>
__device__ __forceinline__ void put_fast(const uint32_t (&w)[raw_words(T)], const uint8_t* grid, const uint4* sgn,
                                         uint32_t (&hw)[16]) {
    const nh_h2 z2 = {(_Float16) 0.0f, (_Float16) 0.0f};
    if constexpr (T == T_Q2_0) {
        const _Float16 d = (_Float16) half_at(w[2]);
        const nh_h2 s2 = {d, d};
        const nh_h2 k256 = {(_Float16) 0.00390625f, (_Float16) 0.00390625f}, m5 = {(_Float16) -5.0f, (_Float16) -5.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = w[h];
            const uint32_t A = (x & 0x03030303u) | 0x64646464u, B = ((x >> 2) & 0x03030303u) | 0x64646464u;
            const uint32_t C = ((x >> 4) & 0x03030303u) | 0x64646464u, D = ((x >> 6) & 0x03030303u) | 0x64646464u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t sel = 0x0Cu | ((uint32_t) b << 8) | (0x0Cu << 16) | ((uint32_t) (4 + b) << 24);
                const nh_h2 p0 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(B, A, sel));
                const nh_h2 p1 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(D, C, sel));
                const nh_h2 q0 = p0 * k256 + m5, q1 = p1 * k256 + m5;
                hw[8 * h + 2 * b] = __builtin_bit_cast(uint32_t, q0 * s2 + z2);
                hw[8 * h + 2 * b + 1] = __builtin_bit_cast(uint32_t, q1 * s2 + z2);
            }
        }
    } else {
        float s0, s1;
        uint32_t gi[8], si[4];   // per 8-value group l: grid index (IQ3: two of 4 values each) and sign index
        if constexpr (T == T_IQ2_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = (w[0] >> (8 * l)) & 255; si[l] = (w[1] >> (7 * l)) & 127; }
            s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
        } else if constexpr (T == T_IQ2_XS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
                gi[l] = c & 511; si[l] = (c >> 9) & 127;
            }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 16;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
        } else if constexpr (T == T_IQ2_S) {
            const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = ((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300); si[l] = (w[1] >> (8 * l)) & 255; }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 24;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
        } else if constexpr (T == T_IQ3_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = (w[l >> 1] >> (16 * (l & 1))) & 255; gi[2 * l + 1] = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
                si[l] = (w[2] >> (7 * l)) & 127;
            }
            s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
        } else {   // IQ3_S
            const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = ((w[l >> 1] >> (16 * (l & 1))) & 255) | ((qh << (8 - 2 * l)) & 256);
                gi[2 * l + 1] = ((w[l >> 1] >> (16 * (l & 1) + 8)) & 255) | ((qh << (7 - 2 * l)) & 256);
                si[l] = (w[2] >> (8 * l)) & 255;
            }
            s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
        }
        const nh_h2 sa = {(_Float16) s0, (_Float16) s0}, sb = {(_Float16) s1, (_Float16) s1};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g[4];
            if constexpr (T == T_IQ3_XXS || T == T_IQ3_S) {   // 4 values an index: 8 bytes of halves
                const uint2 a = ((const uint2*) grid)[gi[2 * l]], b = ((const uint2*) grid)[gi[2 * l + 1]];
                g[0] = a.x; g[1] = a.y; g[2] = b.x; g[3] = b.y;
            } else {                                         // IQ2: 8 values an index
                const uint4 a = ((const uint4*) grid)[gi[l]];
                g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w;
            }
            uint4 sg;
            if constexpr (SS) {   // si[l] is the 8-bit sign byte: one 16-entry table per nibble
                const uint2 a = reinterpret_cast<const uint2*>(sgn)[si[l] & 15], b = reinterpret_cast<const uint2*>(sgn)[si[l] >> 4];
                sg = make_uint4(a.x, a.y, b.x, b.y);
            } else {
                sg = sgn[si[l]];
            }
            const nh_h2 sc = (per16(T) && l >= 2) ? sb : sa;
            hw[4 * l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[0] ^ sg.x) * sc + z2);
            hw[4 * l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[1] ^ sg.y) * sc + z2);
            hw[4 * l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[2] ^ sg.z) * sc + z2);
            hw[4 * l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[3] ^ sg.w) * sc + z2);
        }
    }
}

// the NT = 4 item's LDS: (128 + 256) rows x 72 halves + the grid and sign tables must stay under 64 KB (IQ2_S's 8 KB grid does not)
__host__ __device__ constexpr bool quad_fits(int t) { return grid_bytes(t) <= 4096; }
// [claude] STRATA_NH_WPE: the instances whose VGPRs (the compiler's choice, not a need) keep them from a third block a
// WGP get a cap of 6 waves a SIMD (<= 240 VGPRs): Q2_0 down (250)
#ifndef STRATA_NH_WPE
#define STRATA_NH_WPE 1
#endif
__host__ __device__ constexpr int nh_wpe(int t, bool gu, int nt) {
    return STRATA_NH_WPE && nt == 2 && ((!gu && t == T_Q2_0) || (STRATA_NH_WPE > 1 && gu && (t == T_IQ2_XXS || t == T_IQ2_XS))) ? 6 : 1;
}
// a decoded unit as 16 words of packed FP16, its scale (and minimum) applied: a code byte c (int8) as the half
// 1024 + (c ^ 128) by byte permute, minus 1152 (exact for |c| <= 128), then one packed FMA with the scale (and minimum) as
// halves - ~7 VALU per 4 values where the FP32 route took ~18 (the scale rounds once to FP16: <= 2^-11 relative, per block)
template <int T, int NW>
__device__ __forceinline__ void nh_halves(const uint32_t (&raw)[NW], const uint32_t (&q)[8], float s0, float s1, uint32_t (&hw)[16]) {
    constexpr bool K16 = per16(T) || T == T_Q6_K || T == T_Q3_K || T == T_Q2_K || T == T_IQ1_M;           // [claude] q4pf: Q6_K's scale per 16 values
    const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
    const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
    const _Float16 mh = (_Float16) (has_min(T) ? s1 : 0.0f);
    nh_h2 mn2 = {mh, mh}, mn3 = mn2;
    if constexpr (T == T_Q2_K) {
        const float dm2 = half_at(raw[8] >> 16);
        const _Float16 m0 = (_Float16) -(dm2 * (float) ((raw[9] >> 4) & 15)), m1 = (_Float16) -(dm2 * (float) ((raw[9] >> 12) & 15));
        mn2 = nh_h2{m0, m0}; mn3 = nh_h2{m1, m1};
    }
    const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t u = q[k] ^ 0x80808080u;
        const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);   // halves 1024 + u0, 1024 + u1
        const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);   // halves 1024 + u2, 1024 + u3
        const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
        const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo) + off, a1 = __builtin_bit_cast(nh_h2, hi) + off;
        const nh_h2 mn = k >= 4 ? mn3 : mn2;
        hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn);
        hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn);
    }
}
// [claude 12-28] T_ANY: what a wave needs of ITS type, chosen while it runs (a wave holds rows of one matrix, so the switch
// is one scalar jump).  Units are 32 values: s the 64-value stage, uj its half
#define NH_ANY_T(X) X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(20) X(23)
#define NH_ANY_B(X) X(16) X(17) X(18) X(19) X(21) X(22) X(29)
__host__ __device__ constexpr bool any_listed(int t) {
    return t == 2 || t == 3 || (t >= 6 && t <= 8) || (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29;
}
template <int T> __device__ __forceinline__ void any_load1(const uint8_t* row, int s, int uj, uint32_t (&raw)[18]) {
    if constexpr (kq_sb(T) || iq_sb_down(T)) load_unit<T>(row + (s >> 2) * block_bytes(T), 2 * (s & 3) + uj, raw);
    else load_unit<T>(row + (2 * s + uj) * block_bytes(T), 0, raw);
}
template <bool BOOK> __device__ __forceinline__ void any_load(int ty, const uint8_t* row, int s, int uj, uint32_t (&raw)[18]) {
#define X(T) case T: any_load1<T>(row, s, uj, raw); break;
    switch (ty) {
        NH_ANY_T(X)
        default: if constexpr (BOOK) switch (ty) { NH_ANY_B(X) default: break; } break;
    }
#undef X
}
template <bool BOOK> __device__ __forceinline__ void any_halves(int ty, const uint32_t (&raw)[18], const uint8_t* grid, const uint32_t (&kv)[4],
                                                                const uint4* sg7, const uint4* sg8, uint32_t (&hw)[16]) {
    uint32_t q[8];
    float s0, s1;
#define X(T) case T: convert<T>(raw, grid, kv, q, s0, s1, sign_entries(T) == 256 ? sg8 : sg7); nh_halves<T>(raw, q, s0, s1, hw); break;
    switch (ty) {
        NH_ANY_T(X)
        default: if constexpr (BOOK) switch (ty) { NH_ANY_B(X) default: break; } break;
    }
#undef X
}
__device__ __forceinline__ const uint32_t* any_grid_src(int t) {
    switch (t) {
        case T_IQ2_XXS: return (const uint32_t*) grid_src<T_IQ2_XXS>();
        case T_IQ2_XS: return (const uint32_t*) grid_src<T_IQ2_XS>();
        case T_IQ2_S: return (const uint32_t*) grid_src<T_IQ2_S>();
        case T_IQ3_XXS: return (const uint32_t*) grid_src<T_IQ3_XXS>();
        case T_IQ3_S: return (const uint32_t*) grid_src<T_IQ3_S>();
        default: return (const uint32_t*) grid_src<T_IQ1_S>();
    }
}

template <int WT, bool GU, int NT = 2>
__global__ void __launch_bounds__(128 * NT) __attribute__((amdgpu_waves_per_eu(nh_wpe(WT, GU, NT))))
native_h11p_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                   const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool ANY = any_t(WT), BOOK = WT == T_ANYB;
    // [claude] q4pf: the formats read a super-block at a time along K (gate/up; the K-quant downs of Qwen4's packs)
    // [claude 12-19] iqd: the IQ super-block downs (UD-IQ3_XXS: IQ3_S / IQ4_XS) read like their gate/up
    constexpr bool SB = (GU && WT != T_Q8_0) || kq_sb(WT) || iq_sb_down(WT);   // [claude 12-13] q8pf: Q8_0 gate/up has 32-value blocks
    static_assert(!SB || KD % 256 == 0, "a super-block format along K needs whole super-blocks");
    constexpr int GB = BOOK ? 16384 : grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;   // (two books of 8 KB at most)
    constexpr int TP = NT * kTileRows;                    // tokens of a work item
    constexpr int NTH = 128 * NT;                         // threads (NW_THREADS at NT = 2)
    __shared__ __align__(32) _Float16 smem[(NW_ROWS + TP) * HLD];
    _Float16(*wt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem);                   // the stage's weights [128][72]
    _Float16(*bt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem + NW_ROWS * HLD);   // the stage's B [128 tokens][72]
    // [claude] HG (STRATA_NH_HGRID, NT = 2): the codebook as FP16 values (twice its bytes) and a sign entry as the FP16
    // sign bits of its 8 values, so a code group is one XOR and one packed FMA a value pair: the values are the same
    // (+-g exactly, g a small integer) and so is the one rounding of +-g * scale - bitwise the int8 route's
    constexpr bool HG = STRATA_NH_HGRID && NT == 2 && grid_bytes(WT) > 0 && !iq1(WT);
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    // [claude] the 8-bit sign formats (IQ2_S, IQ3_S) under HG: one 16-entry table of 4-sign masks (two words) indexed by
    // each nibble - 128 B instead of 4 KB, so IQ3_S's item fits three blocks a WGP
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : BOOK ? 128 + 256 : 1;   // T_ANYB: the 7-bit formats' table, then the 8-bit ones'
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];                    // work pairs before each expert of the batch
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    // T_ANY: the wave's type; gate / up rows go to the waves by turns, so that a wave decodes one matrix
    int wty = 0, wgrid = 0;
#if STRATA_FUSED_GEO_SEL
    if constexpr (ANY) wty = GU ? ((wave & 1) ? geo.u_type : geo.gu_type) : geo.d_type;
    if constexpr (BOOK) {
        const int t0 = GU ? geo.gu_type : geo.d_type, t1 = GU ? geo.u_type : t0, b0 = grid_bytes(t0), b1 = t1 == t0 ? 0 : grid_bytes(t1);
        if (GU && (wave & 1) && t1 != t0) wgrid = b0;
        const uint32_t* gs = b0 ? any_grid_src(t0) : nullptr;
        for (int i = tid; i < b0 / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        gs = b1 ? any_grid_src(t1) : nullptr;
        for (int i = tid; i < b1 / 4; i += NTH) ((uint32_t*) (sgrid + b0))[i] = gs[i];
        for (int i = tid; i < SGN; i += NTH) ssign[i] = i < 128 ? sign_entry(i, true) : sign_entry(i - 128, false);
    }
#endif
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {   // byte i of the codebook -> half i
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1 && !ANY) {
        if constexpr (SS) {   // nibble n: values 0-3 of a group, {values 0-1, values 2-3}
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u, ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {   // value j of the 8 negated where bit j is set: 0x8000 in its half
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + NT - 1) / NT;   // items of expert tid
    __syncthreads();
    if (tid == 0) {   // the prefix over at most kMaxBatch counts, in LDS
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (ANY || WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    __syncthreads();
    // decode unit: row ur, values 32 uj ..; B: token ur, 32 uj ..
    const int ur = ANY && GU ? 2 * (16 * (wave >> 1) + (lane >> 1)) + (wave & 1) : tid >> 1, uj = tid & 1;
    const bool dec = NT == 2 || tid < NW_THREADS;         // NT = 4: threads 256.. stage B only
    const int nwork = spp[ne] * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;                         // the expert whose pairs hold p
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + NT * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const int ud = dec ? ur : 0;                      // the decode row (B-only threads: any valid row, unused)
#if STRATA_FUSED_GEO_SEL
        const size_t gu_row = ANY && (ud & 1) ? geo.u_row : geo.gu_row;
#else
        const size_t gu_row = geo.gu_row;
#endif
        const uint8_t* wrow = GU ? blob + ((ud & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ud >> 1)) * gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ud) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (SB) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return SB ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)]) {
            if (!dec) return;
            if constexpr (ANY) {
                uint32_t hw[16];
                any_halves<BOOK>(wty, raw, sgrid + wgrid, kv, ssign, ssign + (BOOK ? 128 : 0), hw);
                uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
                for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                return;
            } else {
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                uint32_t hw[16];
                put_fast<WT, SS>(raw, sgrid, ssign, hw);
                uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
                for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                return;
            }
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint32_t hw[16];
            nh_halves<WT>(raw, q, s0, s1, hw);
            uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
            }
        };
        auto load = [&](int s, uint32_t (&w)[raw_words(WT)]) {
            if constexpr (ANY) any_load<BOOK>(wty, wrow, s, uj, w);
            else load_unit<WT>(unit(s), sub(s), w);
        };
        __syncthreads();                                  // the previous item is done with the buffers
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);     // rows past the item's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        if (dec) load(0, raw);
        __syncthreads();                                  // srow
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[ur] * KD + 32 * uj);
        uint4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        uint4* bdst = reinterpret_cast<uint4*>(&bt[ur][32 * uj]);
        put(raw);
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        if (NS > 1) {
            if (dec) load(1, raw);
            b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];   // + 64 values
        }
        const bool on = 64 * wn < nrows;
        // [claude] STRATA_NH_DPERM, down: lane row l16 of an A tile reads weight row 8 (l16 & 1) + (l16 >> 1), so the
        // accumulator element i of half-wave hi (WMMA row 2 i + hi) is feature 8 hi + i - the store is two 16-byte rows
        // instead of eight scattered words; each output's products and sum are the same (rows only change places)
        const int ar = (!GU && STRATA_NH_DPERM) ? 8 * (l16 & 1) + (l16 >> 1) : l16;
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            __syncthreads();                              // stage s's weights and B are in LDS
            if (on) {
#if STRATA_NH_COLSKIP
                // [claude] the wave's 16-token columns past the item's rows do no matrix work (wave-uniform: the same rows
                // for the whole item); their accumulators stay 0 and are never stored - the stored rows are unchanged
                const int ncol = min(4, (nrows - 64 * wn + 15) >> 4);
                if (ncol == 4) {
#endif
#pragma unroll
                for (int q = 0; q < 4; ++q) {   // (an explicit LDS ping-pong forced with sched_barrier: 215 VGPRs, slower)
                    const nh_h16 B0 = nh_ld(&bt[64 * wn + l16][16 * q]), B1 = nh_ld(&bt[64 * wn + 16 + l16][16 * q]);
                    const nh_h16 B2 = nh_ld(&bt[64 * wn + 32 + l16][16 * q]), B3 = nh_ld(&bt[64 * wn + 48 + l16][16 * q]);
                    const nh_h16 A0 = nh_ld(&wt[32 * wm + ar][16 * q]), A1 = nh_ld(&wt[32 * wm + 16 + ar][16 * q]);
                    acc[0][0] = nh_wmma(A0, B0, acc[0][0]);
                    acc[0][1] = nh_wmma(A0, B1, acc[0][1]);
                    acc[0][2] = nh_wmma(A0, B2, acc[0][2]);
                    acc[0][3] = nh_wmma(A0, B3, acc[0][3]);
                    acc[1][0] = nh_wmma(A1, B0, acc[1][0]);
                    acc[1][1] = nh_wmma(A1, B1, acc[1][1]);
                    acc[1][2] = nh_wmma(A1, B2, acc[1][2]);
                    acc[1][3] = nh_wmma(A1, B3, acc[1][3]);
                }
#if STRATA_NH_COLSKIP
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const nh_h16 A0 = nh_ld(&wt[32 * wm + ar][16 * q]), A1 = nh_ld(&wt[32 * wm + 16 + ar][16 * q]);
#pragma unroll
                        for (int nt = 0; nt < 3; ++nt) {
                            if (nt < ncol) {
                                const nh_h16 Bn = nh_ld(&bt[64 * wn + 16 * nt + l16][16 * q]);
                                acc[0][nt] = nh_wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = nh_wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
#endif
            }
            if (s + 1 < NS) {
                __syncthreads();                          // every wave is done with stage s's buffers
                put(raw);
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) {
                    if (dec) load(s + 2, raw);
                    b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3];
                }
            }
        }
        if constexpr (GU) {
            // H straight from the accumulators (no LDS tile, no barriers): lane l < 16 holds, for token column l, the
            // gate of features 16 wm + 8 mt + i (i = 0..7) and gets their up rows from lane l + 16 - eight consecutive
            // FP16 features, one 16-byte store
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float hv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            hv[i] = gt / (1.0f + __expf(-gt)) * up;
                        }
                        const int r = 64 * wn + 16 * nt + l16;
                        if (hi == 0 && r < nrows) {
                            uint32_t hw[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                nh_track(hv[2 * j]);
                                nh_track(hv[2 * j + 1]);
                                hw[j] = nh_pack(fminf(fmaxf(hv[2 * j], -65504.0f), 65504.0f),
                                                fminf(fmaxf(hv[2 * j + 1], -65504.0f), 65504.0f));
                            }
                            *reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * D_ROWS_K + fb * 64 + 16 * wm + 8 * mt) =
                                make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
#ifdef STRATA_NH_NODM   // timing only: no down store (results are wrong)
                        if (r < nrows && acc[mt][nt][0] == 12345.678f) {
#else
                        if (r < nrows) {
#endif
#if STRATA_NH_DPERM
                            float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * D_ROWS_N + rbase + 32 * wm + 16 * mt + 8 * hi);
                            d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                            d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                            float* d = dm + (size_t) (row0 + r) * D_ROWS_N + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                        }
                    }
            }
        }
    }
}

__global__ void act_f16_kernel(const float4* __restrict__ x, uint2* __restrict__ y, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    nh_track(v.x); nh_track(v.y); nh_track(v.z); nh_track(v.w);
    auto c = [](float f) { return fminf(fmaxf(f, -65504.0f), 65504.0f); };
    y[i] = make_uint2(nh_pack(c(v.x), c(v.y)), nh_pack(c(v.z), c(v.w)));
}

// STRATA_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.
template <int WT, bool GU, int BN>
__global__ void __launch_bounds__(f16::THREADS)
native_f16_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    // (moe_fused_iq.cu has its own THREADS and AB: the f16 names are qualified where they collide)
    using namespace f16;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = GU ? GU_NFB : D_NFB;
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    constexpr int WLD8 = 80;   // bytes per weight row: 64 int8 codes + 16 (rows 80 bytes apart spread a fragment read)
    constexpr int W_BYTES = ROWS * WLD8 + 2 * ROWS * 4;   // the codes, then the (s0, s1) half2 per row and sub-block
    constexpr int STAGE_BYTES = W_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES && D_EPI_BYTES <= STAGE_BYTES, "the epilogues fit the stage");
    __shared__ __align__(16) uint8_t lds[STAGE_BYTES];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[BN];
    uint8_t* s_w = lds;
    auto* s_sc = reinterpret_cast<uint32_t*>(lds + ROWS * WLD8);
    auto* s_act = reinterpret_cast<uint4*>(lds + W_BYTES);
    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;

    int fb, e, row0, nrows;
    if (!work_item<BN, NFB>(b, tb.ts, tb.tiles, tb.off, blockIdx.x, fb, e, row0, nrows)) return;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += f16::THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += f16::THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;   // tokens; H by routed row
    __syncthreads();

    const int ur = tid >> 1, uj = tid & 1;   // this thread's decode unit: weight-tile row ur, sub-block uj of a stage
    const uint8_t* wrow = GU ? blob + (ur >= 64 ? geo.up_off : 0) + (size_t) (fb * 64 + (ur & 63)) * geo.gu_row
                             : blob + geo.down_off + (size_t) (fb * ROWS + ur) * geo.d_row;
    const auto unit = [&](int s) -> const uint8_t* {
        if (GU) return wrow + (s >> 2) * BS;
        return (WT == T_IQ4_NL || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
    };
    const auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
    uint32_t raw[RW];
    ActStage<BN> as;
    as.init(act, GU ? GU_ACT_LD : H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        load_unit<WT>(unit(s), sub(s), raw);
        as.fetch(s);
    };
    // the sub-block as int8 codes and its scales into the weight tile
    const auto commit_stage = [&]() {
        uint32_t q[8];
        float s0, s1;
        convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
        uint4* d = reinterpret_cast<uint4*>(s_w + ur * WLD8 + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        s_sc[uj * ROWS + ur] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, K16 ? s1 : s0));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // int8 codes to F16 per wave (gufo's Q8_0 decode): the sign bit flipped carries q + 128, a byte permute makes it
    // the mantissa of 1024 (exact), minus 1152 is q, then one packed multiply by the sub-block's scale
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f), zero2 = __floats2half2_rn(0.0f, 0.0f);
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4* wp = reinterpret_cast<const uint4*>(s_w + row * WLD8);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 c0 = wp[2 * kb], c1 = wp[2 * kb + 1];
            const __half2 sc = __builtin_bit_cast(__half2, s_sc[kb * ROWS + row]);
            const __half2 sc0 = __low2half2(sc), sc1 = __high2half2(sc);
            const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            uint32_t hw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // values 4i .. 4i + 3 (s0: values 0-15, s1: 16-31)
                const uint32_t c = words[i] ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(c, 0x64646464u, 0x01050004u);
                const uint32_t p1 = __builtin_amdgcn_perm(c, 0x64646464u, 0x03070206u);
                const __half2 s2 = i < 4 ? sc0 : sc1;
                hw[2 * i] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), s2, zero2));
                hw[2 * i + 1] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), s2, zero2));
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hw[0], 32);
            __builtin_memcpy(&a_hi, &hw[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (GU) gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
    else down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    bool t75 = false;   // Turing (STRATA_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    bool s120 = false;  // compute capability 12.0 (sm120_series.hpp): the default for the formats measured there
    int sms = 0, occ = 1;
};
std::mutex g_mu;
DevInfo g_dev[32];

#if !defined(__HIPCC__)
// the activation stages of native_kernel on the current device: its ASTAGES_DEV (2 below sm_80)
int host_astages() {
    static int per[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return ASTAGES; }
    if (!per[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        per[dev] = strata::cc_major_of(major) < 8 ? 2 : ASTAGES;
    }
    return per[dev];
}
template <int T, bool GU, int WW> bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW>) != cudaSuccess || fa.ptxVersion < 75) return false;
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW, host_astages())) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW>, THREADS, smem_bytes(T, WW, host_astages())) !=
            cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU> bool setup_one(int& occ) { return setup_ww<T, GU, 4>(occ) && setup_ww<T, GU, 2>(occ); }
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// STRATA_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    return w12 && gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
#if defined(STRATA_HIP_GFX906)
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
#elif defined(__HIPCC__)
    {   // gfx11 / gfx12 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        d.w12 = props && strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        // the arch lists of STRATA_NAT_W11 / STRATA_NAT_W12 (gfx_arch.hpp: never a prefix - another gfx11 / gfx12 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic / gfx12-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !(strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) || d.w12) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        cudaGetLastError();
        return d;
    }
#else
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    d.s120 = strata::sm120_default(major, minor);   // (takes the raw attributes, as is_sm120 does)
    major = strata::cc_major_of(major);   // STRATA_EMULATE_CC counts (tests)
    minor = strata::cc_minor_of(minor);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    // Turing (sm_75): the same kernels with plain copies and m8n8k16 MMAs, opt-in (STRATA_PF_FUSED_SM75=1)
    static const bool sm75 = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75"); return v != nullptr && v[0] == '1'; }();
    if (major < 8 && !(major == 7 && minor == 5 && sm75)) return d;
    int occ = 1 << 20;
    if (major < 8) {   // Turing: the canonical Q2_0 pack's kernels (the codebook formats' do not fit 64 KB at 4 warps a row)
        d.t75 = true;
        d.ok = setup_one<T_Q2_0, true>(occ) && setup_one<T_Q2_0, false>(occ);
        d.occ = d.ok ? occ : 1;
        cudaGetLastError();
        return d;
    }
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);   // (Q2_0 gate/up is the Turing opt-in's only)
    d.occ = d.ok ? occ : 1;
    cudaGetLastError();
#endif
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0; }
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().t75)   // the canonical Q2_0 pack's gate/up: Turing opt-in only (sm_80+ keeps MMQ for it)
#endif
#if defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().w12)   // gfx12: the native Q2_0 pack's gate/up on native_w11_kernel (64-value blocks)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
#endif
        ;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q8_0 && !d.w12 && f16::requested()) return true;
#endif
    (void) d;
    return d_covered(t);
}

#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#endif
template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages()), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages()), s>>>(b, g, tb, a, src, o, dm);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
int pick_ww(int64_t n, int n_expert) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    if (forced) return forced;
    const double avg = (double) n / std::max(n_expert, 1);
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

#if STRATA_FUSED_GEO_SEL
// [claude] q4pf: a shape other than Flash-Next's (q4_lite: n_embd 2048, n_ff 512) takes the fused experts on gfx11's FP16 pair kernels
// (native_h11p_kernel, STRATA_PF_F16=2, both products: STRATA_PF_F16_PAIRS unset or 3) for the pairs of Qwen4-35B-A3B's UD-Q4_K_M
// pack - gate/up Q4_K / Q5_K / IQ4_XS with a Q5_K / Q6_K down (whole super-blocks along n_ff); the widths are the compiled
// geometry's (GU_ROWS_* / D_ROWS_*).  STRATA_PF_FUSED=0 or STRATA_PF_FUSED_NATIVE=0: MMQ as before.
constexpr bool kKqDown = !strata::core::kFlashNextShape && D_ROWS_K % 256 == 0;
#if STRATA_FUSED_GEO_SEL
// [claude 12-20] fused pair capabilities: ONE list per side.  kq_pair_shape (the whitelist the prompt path checks) and the
// launch dispatch below both read these, so a format is added in one place - and a listed format always has its kernel
// (a gate/up type missing from the old switch fell to its IQ4_XS default).  Adding a type: its decode in native_h11p_kernel
// (super-block or 32-value blocks along K), then the list.  Q8_0 pairs are listed apart (Q8_0 gate/up only with a Q8_0 down,
// STRATA_PF_Q8_PAIRS).
template <int... Ts> struct KqTypes {
    static constexpr bool has(int t) { return ((t == Ts) || ...); }
    // f(std::integral_constant<int, T>) for the listed T == t; false when t is not listed
    template <class F> static bool launch(int t, F&& f) {
        return ((t == Ts ? (f(std::integral_constant<int, Ts>{}), true) : false) || ...);
    }
};
// [claude 12-28] every type of the published files, on both sides
using KqGuTypes = KqTypes<T_Q4_K, T_Q5_K, T_IQ4_XS, T_Q6_K, T_IQ3_XXS, T_IQ3_S, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_IQ1_M, T_IQ1_S, T_Q3_K, T_Q2_K>;
using KqDTypes = KqTypes<T_Q5_K, T_Q6_K, T_Q4_K, T_IQ3_S, T_IQ4_XS, T_IQ3_XXS, T_IQ2_S, T_IQ2_XS, T_IQ2_XXS, T_Q3_K, T_Q2_K>;
#endif
bool kq_pair_shape(int gu_type, int d_type) {
#if defined(__HIPCC__) && STRATA_FUSED_GEO_SEL
    if constexpr (!kKqDown) return false;
    static const bool q8 = [] { const char* v = std::getenv("STRATA_PF_Q8_PAIRS"); return v == nullptr || v[0] != '0'; }();
    if (q8 && gu_type == T_Q8_0 && d_type == T_Q8_0) return true;
    return any_listed(gu_type) && any_listed(d_type);   // [claude 12-28] a type without a kernel of its own runs in the any-type one
#elif defined(__HIPCC__)
    if constexpr (!kKqDown) return false;
    // [claude 12-14] q6pf: unsloth UD-Q6_K_XL keeps gate/up in Q6_K too (the down kernel's Q6_K decode, per-16 scales)
    // [claude 12-19] iqd: + IQ3_XXS / IQ3_S gate/up with IQ3_S / IQ4_XS downs (Unsloth UD-IQ3_XXS's pairs)
    const bool gu_ok = gu_type == T_Q4_K || gu_type == T_Q5_K || gu_type == T_IQ4_XS || gu_type == T_Q6_K ||
                       gu_type == T_IQ3_XXS || gu_type == T_IQ3_S;
    // [claude 12-19] + Q4_K downs: UD-IQ4_XS (IQ4_XS gate/up, Q4_K down) took MMQ for every pair (TP J=32 tiles: 1.05 s of a 24.5K prompt)
    const bool d_ok = d_type == T_Q5_K || d_type == T_Q6_K || d_type == T_Q4_K || d_type == T_IQ3_S || d_type == T_IQ4_XS;
    // [claude 12-13] q8pf: Qwen4 Q8_0 experts (gate/up and down Q8_0) on the same FP16 pair kernels (FP16 activations,
    // the weights decoded in the kernel - no int8 activation step)
    static const bool q8 = [] { const char* v = std::getenv("STRATA_PF_Q8_PAIRS"); return v == nullptr || v[0] != '0'; }();
    if (q8 && gu_type == T_Q8_0 && d_type == T_Q8_0) return true;
    return gu_ok && d_ok;
#else
    (void) gu_type; (void) d_type;
    return false;
#endif
}
bool kq_shape_supported(int gu_type, int d_type) {
#if defined(__HIPCC__)
    if (!kq_pair_shape(gu_type, d_type)) return false;
    static const bool on = [] {
        const char* n = std::getenv("STRATA_PF_FUSED_NATIVE");
        const char* f = std::getenv("STRATA_PF_FUSED");
        const char* h = std::getenv("STRATA_PF_F16");
        const char* m = std::getenv("STRATA_PF_F16_PAIRS");
        return !(n != nullptr && n[0] == '0') && !(f != nullptr && f[0] == '0') && h != nullptr && h[0] == '2' &&
               (m == nullptr || std::atoi(m) == 3);
    }();
    if (!on) return false;
    const DevInfo& d = dev_info();
    return d.ok && !d.w12;
#else
    (void) gu_type; (void) d_type;
    return false;
#endif
}
#endif

bool native_supported3(int g_type, int u_type, int d_type) {
    if (g_type == u_type) return native_supported(g_type, d_type);
#if STRATA_FUSED_GEO_SEL
    return kq_shape_supported(g_type, d_type) && kq_shape_supported(u_type, d_type);
#else
    return false;
#endif
}
bool native_supported(int gu_type, int d_type) {
#if STRATA_FUSED_GEO_SEL
    if constexpr (!strata::core::kFlashNextShape) return kq_shape_supported(gu_type, d_type);   // [claude] q4pf (above)
#else
    if constexpr (!strata::core::kFlashNextShape) return false;   // [claude] q4port: these kernels are written for 2560 x 640 experts
#endif
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S, IQ3_XXS and (148-amd) Q2_0 gate/up (R9700: prompt +13..+20%, first-token KL against the FP16
    // prompt path equal to MMQ's within noise, 96 prompts each; Q2_0: prompt 4K +16.7%, 20K +19.0%, teacher-forced KL 0.0004 / 0.0016,
    // tasks equal to MMQ's); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (off || env == 0 || !gu_covered(gu_type)) return false;
#if !defined(__HIPCC__)
    // CUDA: unset, on by default on a compute capability 12.0 card with 80+ SMs (sm120_series.hpp, STRATA_SM120_PERF=0 off) for the gate/up
    // formats measured there - the IQ3_S pack's IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS layers with IQ4_NL / Q2_0 down (RTX PRO 5000:
    // prompt +7.0% 4K, +5.2% 20K, +3.4% 98K; teacher-forced KL against MMQ 0.0002 over 5998 positions, 0.0010 over 1760 long
    // ones; first-token KL against the FP16 prompt path 0.01181 vs MMQ's 0.01236 over 48 prompts; HumanEval, reasoning,
    // agent, needles, CJK and tool calls the same).  IQ2_XXS / IQ2_XS gate/up (the IQ3_XXS and IQ2_XS packs) keep MMQ until
    // measured.  Every other CUDA card: opt-in as before.
    if (env < 0) {
        if (gu_type != T_IQ2_S && gu_type != T_IQ3_XXS && gu_type != T_IQ3_S && gu_type != T_IQ4_XS) return false;
        const DevInfo& d = dev_info();
        // 12.0 cards with 80+ SMs only (RTX PRO 5000 / 6000, RTX 5080 / 5090): on an RTX 5070 (48 SMs, IQ2_XS pack, experts
        // partly in RAM) the fused kernels were 4.7% slower on 20K prompts (0/6 pairs) - it keeps MMQ unless STRATA_PF_FUSED=1
        return d.ok && d.s120 && d.sms >= 80 && !d.t75 && d_covered_on(d_type, d);
    }
#endif
    // default: only these three; the Q2_0 one (148-amd) is on Linux only: on Windows it is opt-in (STRATA_PF_FUSED=1) until tested there
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && strata::core::kGfx12PromptDefaultsOn)) return false;
    const DevInfo& d = dev_info();
    if (!d.ok || !d_covered_on(d_type, d)) return false;
    if (d.t75 && (gu_type != T_Q2_0 || d_type != T_Q2_0)) return false;
    if (env < 0) return d.w12;
    return requested() || d.w12;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

static thread_local void (*g_mid_fn)(void*) = nullptr;   // (a thread each: two stages launch at once)
static thread_local void* g_mid_ctx = nullptr;
void set_mid_hook(void (*fn)(void*), void* ctx) {
    g_mid_fn = fn;
    g_mid_ctx = ctx;
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d)) {
        strata::kernels::launch_failed("prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0;
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL;
#endif
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            strata::kernels::launch_failed("prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels)
        const bool f16 = !d.w12 && f16::requested();
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q2_0: STRATA_NW_GU(T_Q2_0); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
        if (g_mid_fn) g_mid_fn(g_mid_ctx);
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s);
        else if (f16 && f16_d(g.d_type)) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else STRATA_NW_D(T_IQ4_NL);
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    const int ww = pick_ww(n, n_expert);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native");
}

bool f16_on() {
#if defined(__HIPCC__)
    static const bool req = [] {
        const char* v = std::getenv("STRATA_PF_F16");
        return v != nullptr && (v[0] == '1' || v[0] == '2');
    }();
    if (!req) return false;
    const DevInfo& d = dev_info();
    return d.ok && !d.w12;
#else
    return false;
#endif
}

void act_f16(const float* x, int64_t rows, int64_t cols, void* xh, void* stream) {
#if defined(__HIPCC__)
    const int64_t n4 = rows * cols / 4;
    if (n4 <= 0) return;
    act_f16_kernel<<<blocks(n4, 256), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(x),
                                                                       reinterpret_cast<uint2*>(xh), n4);
    ck(cudaGetLastError(), "act_f16");
#else
    (void) x; (void) rows; (void) cols; (void) xh; (void) stream;
#endif
}

#if defined(__HIPCC__)
// [claude] Resident blocks per WGP of a pair-kernel instance, from its own resources: 128 KB of LDS a WGP and 1536 VGPRs
// a SIMD in 24-register granules (gfx1100's; the compiler's -Rpass-analysis occupancy gives the same), two waves a SIMD
// a block; at most 3 (measured: 2 -> 3 blocks takes 7-12% off the Q4_K / IQ3_XXS / IQ4_XS gate/up items and ~7% off
// the down items at 160 rows an expert).  The grid was 2 blocks a WGP for every instance before.
template <int T, bool GU> int nh_blocks(int fixed) {
    if (fixed > 0) return fixed;
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h11p_kernel<T, GU>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        const int lds = std::max<int>(1, (int) fa.sharedSizeBytes);
        const int waves = std::min(16, 1536 / ((fa.numRegs + 23) / 24 * 24));
        const int nb = std::max(1, std::min({3, 131072 / lds, waves / 2}));
        if (std::getenv("STRATA_PF_F16_OCC_LOG"))
            std::fprintf(stderr, "prefill FP16 pair kernel %d/%d: %d VGPRs, %d B LDS -> %d blocks a WGP\n", T, (int) GU,
                         fa.numRegs, (int) fa.sharedSizeBytes, nb);
        return nb;
    }();
    return v;
}
#endif

#if defined(__HIPCC__)
constexpr bool h11_type(int t) { return !iq1(t) && t != T_Q3_K && t != T_Q2_K; }   // [claude 12-28] kq_shape_supported asks STRATA_PF_F16=2 for the others
#endif

void experts_native_f16(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xh,
                        const int32_t* src, void* hh, float* dm, void* stream) {
#if defined(__HIPCC__)
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
#if STRATA_FUSED_GEO_SEL
    if (!d.ok || d.w12 || !(kq_pair_shape(g.gu_type, g.d_type) || (gu_covered(g.gu_type) && d_covered(g.d_type)))) {   // [claude] q4pf
#else
    if (!d.ok || d.w12 || !gu_covered(g.gu_type) || !d_covered(g.d_type)) {
#endif
        strata::kernels::launch_failed("prefill fused experts (FP16): types %d / %d are not covered here\n", g.gu_type, g.d_type);
    }
    static const int occ = [] {   // blocks per WGP (STRATA_PF_F16_OCC, an experiment knob)
        const char* v = std::getenv("STRATA_PF_F16_OCC");
        return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : 2;
    }();
    // [claude] the pair kernels' grids: blocks a WGP from each instance's resources (nh_blocks) unless STRATA_PF_F16_OCC
    // (all) / STRATA_PF_F16_OCC_D (down) fix it; STRATA_PF_F16_OCC_AUTO=0 keeps the old 2
    static const int occ_fix = [] {
        const char* v = std::getenv("STRATA_PF_F16_OCC");
        if (v != nullptr && std::atoi(v) > 0) return std::atoi(v);
        const char* a = std::getenv("STRATA_PF_F16_OCC_AUTO");
        return a != nullptr && a[0] == '0' ? 2 : 0;
    }();
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS), (int64_t) d.sms * occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS), (int64_t) d.sms * occ);
    const _Float16* x = (const _Float16*) xh;
    _Float16* h = (_Float16*) hh;
    static const bool pairs = [] {   // STRATA_PF_F16=2: 128-token work items
        const char* v = std::getenv("STRATA_PF_F16");
        return v != nullptr && v[0] == '2';
    }();
    static const int pair_mask = [] {   // STRATA_PF_F16_PAIRS=1 gate/up only, 2 down only, 3 both (debug)
        const char* v = std::getenv("STRATA_PF_F16_PAIRS");
        return v != nullptr ? std::atoi(v) : 3;
    }();
    const bool pgu = pairs && (pair_mask & 1), pd = pairs && (pair_mask & 2);
    static const int occ_d = [] {   // [claude] blocks per WGP for the down pair kernel (STRATA_PF_F16_OCC_D, experiment knob)
        const char* v = std::getenv("STRATA_PF_F16_OCC_D");
        return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : 0;
    }();
    const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS), gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
#define STRATA_GP_GU(T) ((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh_blocks<T, true>(occ_fix)))
#define STRATA_GP_D(T) ((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks<T, false>(occ_d > 0 ? occ_d : occ_fix)))
    // [claude] STRATA_PF_F16_QUAD=M (with STRATA_PF_F16=2; unset or 0: off): 256-token items (native_h11p_kernel NT = 4,
    // 512 threads, one block a WGP) when the batch averages at least M routed rows an expert
    static const int64_t quad_min = [] {
        const char* v = std::getenv("STRATA_PF_F16_QUAD");
        return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) 0;
    }();
    const bool quad = pairs && quad_min > 0 && n >= quad_min * (int64_t) std::max(1, b.e1 - b.e0);
    static const int qocc = [] {   // blocks a WGP for the quad items (STRATA_PF_F16_QUAD_OCC, default 1)
        const char* v = std::getenv("STRATA_PF_F16_QUAD_OCC");
        return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : 1;
    }();
    const unsigned gq_gu = (unsigned) std::min<int64_t>((tiles / 4 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS), (int64_t) d.sms * qocc);
    const unsigned gq_d = (unsigned) std::min<int64_t>((tiles / 4 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS), (int64_t) d.sms * qocc);
#define STRATA_NH_GU(T) do { bool qd_ = false; \
                             if constexpr (quad_fits(T)) { if (quad && (pair_mask & 1)) { native_h11p_kernel<T, true, 4><<<gq_gu, 512, 0, s>>>(b, g, tb, x, src, h, nullptr); qd_ = true; } } \
                             if (qd_) {} else if (pgu) native_h11p_kernel<T, true><<<STRATA_GP_GU(T), NW_THREADS, 0, s>>>(b, g, tb, x, src, h, nullptr); \
                             else if constexpr (h11_type(T)) native_h11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, x, src, h, nullptr); } while (0)
#if STRATA_FUSED_GEO_SEL
    bool gu_listed = false;
    // [claude 12-28] STRATA_PF_ANY=2: every layer in the any-type kernels (a comparison); 1 (default): where no other kernel is
    static const int any_mode = [] { const char* v = std::getenv("STRATA_PF_ANY"); return v ? std::atoi(v) : 1; }();
    const bool mixed_gu = g.u_type >= 0 && g.u_type != g.gu_type;
    const bool any_gu = pgu && (any_mode == 2 || mixed_gu || !(g.gu_type == T_Q8_0 || KqGuTypes::has(g.gu_type)));
    const bool any_d = pd && (any_mode == 2 || !(g.d_type == T_Q8_0 || KqDTypes::has(g.d_type)));
    if (mixed_gu && !pgu) strata::kernels::launch_failed("prefill fused experts (FP16): gate %d and up %d need STRATA_PF_F16=2\n", g.gu_type, g.u_type);
    NativeGeom ga = g;
    if (ga.u_type < 0) { ga.u_type = g.gu_type; ga.u_row = g.gu_row; }
    if constexpr (kKqDown) if (any_gu) {
        gu_listed = true;
        if (grid_bytes(ga.gu_type) || grid_bytes(ga.u_type)) native_h11p_kernel<T_ANYB, true><<<STRATA_GP_GU(T_ANYB), NW_THREADS, 0, s>>>(b, ga, tb, x, src, h, nullptr);
        else native_h11p_kernel<T_ANY, true><<<STRATA_GP_GU(T_ANY), NW_THREADS, 0, s>>>(b, ga, tb, x, src, h, nullptr);
    }
    if constexpr (kKqDown) if (!gu_listed) {
        if (g.gu_type == T_Q8_0) { STRATA_NH_GU(T_Q8_0); gu_listed = true; }
        else gu_listed = KqGuTypes::launch(g.gu_type, [&](auto tc) { constexpr int TT = decltype(tc)::value; STRATA_NH_GU(TT); });
    }
    if (!gu_listed)
#endif
    switch (g.gu_type) {
        case T_IQ2_XXS: STRATA_NH_GU(T_IQ2_XXS); break;
        case T_IQ2_XS: STRATA_NH_GU(T_IQ2_XS); break;
        case T_IQ2_S: STRATA_NH_GU(T_IQ2_S); break;
        case T_IQ3_XXS: STRATA_NH_GU(T_IQ3_XXS); break;
        case T_IQ3_S: STRATA_NH_GU(T_IQ3_S); break;
        case T_Q4_K: STRATA_NH_GU(T_Q4_K); break;
        case T_Q5_K: STRATA_NH_GU(T_Q5_K); break;
#if STRATA_FUSED_GEO_SEL
        case T_Q6_K: if constexpr (kKqDown) { STRATA_NH_GU(T_Q6_K); break; } [[fallthrough]];   // [claude 12-14] q6pf
        case T_Q8_0: if constexpr (kKqDown) { STRATA_NH_GU(T_Q8_0); break; } [[fallthrough]];   // [claude 12-13] q8pf
#endif
        default: STRATA_NH_GU(T_IQ4_XS); break;
    }
#undef STRATA_NH_GU
    if (g_mid_fn) g_mid_fn(g_mid_ctx);
#define STRATA_NH_D(T) do { bool qd_ = false; \
                            if constexpr (quad_fits(T)) { if (quad && (pair_mask & 2)) { native_h11p_kernel<T, false, 4><<<gq_d, 512, 0, s>>>(b, g, tb, h, src, nullptr, dm); qd_ = true; } } \
                            if (qd_) {} else if (pd) native_h11p_kernel<T, false><<<STRATA_GP_D(T), NW_THREADS, 0, s>>>(b, g, tb, h, src, nullptr, dm); \
                            else if constexpr (h11_type(T)) native_h11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, h, src, nullptr, dm); } while (0)
#if STRATA_FUSED_GEO_SEL
    // [claude] q4pf: the K-quant downs (a generic lambda, so a shape without whole super-blocks along n_ff instantiates none)
    auto kq_down = [&](auto on) -> bool {
        if constexpr (decltype(on)::value) {
            // [claude 12-20] the down list (KqDTypes): Q5_K / Q6_K (UD-Q4_K_M, Q6), Q4_K (UD-IQ4_XS), IQ3_S / IQ4_XS (UD-IQ3_XXS)
            if (KqDTypes::launch(g.d_type, [&](auto tc) { constexpr int TT = decltype(tc)::value; STRATA_NH_D(TT); })) return true;
        }
        return false;
    };
    bool d_done = false;
    if constexpr (kKqDown) if (any_d) {
        d_done = true;
        if (grid_bytes(g.d_type)) native_h11p_kernel<T_ANYB, false><<<STRATA_GP_D(T_ANYB), NW_THREADS, 0, s>>>(b, ga, tb, h, src, nullptr, dm);
        else native_h11p_kernel<T_ANY, false><<<STRATA_GP_D(T_ANY), NW_THREADS, 0, s>>>(b, ga, tb, h, src, nullptr, dm);
    }
    if (d_done || kq_down(std::integral_constant<bool, kKqDown>{})) {}
    else
#endif
    if (g.d_type == T_Q2_0) STRATA_NH_D(T_Q2_0);
    else if (g.d_type == T_Q5_1) STRATA_NH_D(T_Q5_1);
    else if (g.d_type == T_Q8_0) STRATA_NH_D(T_Q8_0);
    else STRATA_NH_D(T_IQ4_NL);
#undef STRATA_NH_D
#undef STRATA_GP_GU
#undef STRATA_GP_D
    ck(cudaGetLastError(), "experts_native_f16");
    static const bool check = std::getenv("STRATA_PF_F16_CHECK") != nullptr;
    if (check) {
        unsigned int u = 0;
        cudaStreamSynchronize(s);
        (void) hipMemcpyFromSymbol(&u, HIP_SYMBOL(g_nh_absmax), sizeof u);
        static unsigned int last = 0;
        if (u != last) {
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof f);
            std::fprintf(stderr, "prefill FP16 experts: largest |activation or H| so far %.1f (FP16 max 65504)\n", f);
            last = u;
        }
    }
#else
    (void) b; (void) g; (void) n_expert; (void) n; (void) scratch; (void) xh; (void) src; (void) hh; (void) dm; (void) stream;
#endif
}

}  // namespace strata::prefill::fused
