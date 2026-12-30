// [claude 12-23] wide GEMV over a GGUF super-block type on gfx11 matrix cores: ONE body for every type, a type adds only its
// decode (Dec<FMT>: 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS).  Included by rdna_mmvq.cu (its Q81, ld32u, iq4_lut4) under
// geometry_selected.  Every output BITWISE rdna_kq_kernel's / rdna_q6k_kernel's, whose sum order all these types share:
//   lane L = 4 j + q holds the 8 weights q of the 32-value block j; acc_L = the chain over the super-blocks of one fma each;
//   y = the xor butterfly 1, 2, 4, 8, 16 over L.
// The 8-value dots are exact int32 from v_wmma_i32_16x16x16_iu8 (columns as q80_wmma.cuh: 8 activation columns x 2 segments);
// a wave runs one j (8 waves a block, 16 weight rows), the butterfly from LDS.
#pragma once
#if defined(STRATA_USE_HIP)
namespace kqw {
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8 __attribute__((ext_vector_type(8)));
// one row's block j: 32 weights as int8 (a: q 0-1, b: q 2-3), y += d8 * (f[half] * dot(w, x) - fm * sum(x))
struct Row { i4 a, b; float fa, fb, fm; };
struct Raw { uint32_t v[8], h[8], s[4]; };   // the bytes a row() needs: loaded for U super-blocks at once, so their latencies overlap
template <int FMT> struct Dec;
__device__ __forceinline__ __half2 as_half2(uint32_t v) { __half2 h; std::memcpy(&h, &v, 4); return h; }
__device__ __forceinline__ float h1(uint32_t v) { return __half22float2(as_half2(v)).x; }   // the half in the low 16 bits
template <int FMT, int BYTES, int QS> struct DecK {   // Q4_K, Q5_K
    static constexpr int B = BYTES; static constexpr bool MIN = true;
    __device__ __forceinline__ static void load(const uint8_t* b, int j, Raw& r) {
        const uint32_t* v = reinterpret_cast<const uint32_t*>(b + QS + (j >> 1) * 32);
        const uint32_t* h = reinterpret_cast<const uint32_t*>(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) { r.v[i] = v[i]; if constexpr (FMT == 13) r.h[i] = h[4 + i]; }
#pragma unroll
        for (int i = 0; i < 4; ++i) r.s[i] = h[i];
    }
    __device__ __forceinline__ static Row row(const Raw& w, int j) {
        Row r;
        const uint32_t *v = w.v, *h = w.h;
        const int ns = 4 * (j & 1);
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] = (v[i] >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) o[i] |= ((h[i] >> j) & 0x01010101u) << 4;
        }
        r.a = i4{(int) o[0], (int) o[1], (int) o[2], (int) o[3]}; r.b = i4{(int) o[4], (int) o[5], (int) o[6], (int) o[7]};
        const uint32_t s0 = w.s[1], s1 = w.s[2], s2 = w.s[3];
        const float2 dm = __half22float2(as_half2(w.s[0]));
        const int k = 8 * (j & 3);
        const uint32_t p0 = s0 >> k, p1 = s1 >> k, p2 = s2 >> k;
        const uint32_t sc = j < 4 ? p0 & 63 : (p2 & 0xF) | (((p0 >> 6) & 3) << 4), m = j < 4 ? p1 & 63 : ((p2 >> 4) & 0xF) | (((p1 >> 6) & 3) << 4);
        r.fa = r.fb = dm.x * (float) (int) sc; r.fm = dm.y * (float) (int) m;
        return r;
    }
};
template <> struct Dec<12> : DecK<12, 144, 16> {};
template <> struct Dec<13> : DecK<13, 176, 48> {};
template <> struct Dec<14> {
    static constexpr int B = 210; static constexpr bool MIN = false;
    __device__ __forceinline__ static void load(const uint8_t* b, int j, Raw& r) {
        const int n = j >> 2, qd = j & 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) { r.v[i] = ld32u(b + n * 64 + (qd & 1) * 32 + 4 * i); r.h[i] = ld32u(b + 128 + n * 32 + 4 * i); }
        const uint8_t* s = b + 192 + n * 8 + 2 * qd;
        r.s[0] = *reinterpret_cast<const uint16_t*>(s); r.s[1] = *reinterpret_cast<const uint16_t*>(b + 208);
    }
    __device__ __forceinline__ static Row row(const Raw& w, int j) {
        const int qd = j & 3, hs = 2 * qd, ns = qd >= 2 ? 4 : 0;
        Row r; uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = (w.v[i] >> ns) & 0x0f0f0f0fu;
            const uint32_t hi = ((w.h[i] >> hs) & 0x03030303u) << 4;
            o[i] = (((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        r.a = i4{(int) o[0], (int) o[1], (int) o[2], (int) o[3]}; r.b = i4{(int) o[4], (int) o[5], (int) o[6], (int) o[7]};
        const float d = h1(w.s[1]);
        r.fa = d * (float) (int) (int8_t) (w.s[0] & 0xff); r.fb = d * (float) (int) (int8_t) (w.s[0] >> 8); r.fm = 0.0f;
        return r;
    }
};
template <> struct Dec<23> {
    static constexpr int B = 136; static constexpr bool MIN = false;
    __device__ __forceinline__ static void load(const uint8_t* b, int j, Raw& r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.v[i] = ld32u(b + 8 + 16 * j + 4 * i);
        r.s[0] = ld32u(b); r.s[1] = ld32u(b + 4);
    }
    __device__ __forceinline__ static Row row(const Raw& w, int j) {
        Row r; uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = w.v[i];
            o[i] = iq4_lut4(v & 0x0f0f0f0fu); o[4 + i] = iq4_lut4((v >> 4) & 0x0f0f0f0fu);
        }
        r.a = i4{(int) o[0], (int) o[1], (int) o[2], (int) o[3]}; r.b = i4{(int) o[4], (int) o[5], (int) o[6], (int) o[7]};
        const int ls = ((w.s[1] >> (4 * j)) & 0xf) | ((((w.s[0] >> 16) >> (2 * j)) & 3) << 4);
        r.fa = r.fb = h1(w.s[0]) * (float) (ls - 32); r.fm = 0.0f;
        return r;
    }
};
// rows 2 i (lanes 0-15) / 2 i + 1 (lanes 16-31) of a per-row value held in lane r and lane 16 + r: the upper half turned by
// one lane first, then one row-share a value (folds into its user)
__device__ __forceinline__ float turn(float v, int hi) {
    const int t = __builtin_amdgcn_permlane16(0, __float_as_int(v), 0x87654321, 0x0fedcba9, false, false);
    return hi ? __int_as_float(t) : v;
}
template <int R> __device__ __forceinline__ float share(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x150 + R, 0xf, 0xf, true));
}
__device__ __forceinline__ void share8(float v, float (&o)[8]) {
    o[0] = share<0>(v); o[1] = share<2>(v); o[2] = share<4>(v); o[3] = share<6>(v);
    o[4] = share<8>(v); o[5] = share<10>(v); o[6] = share<12>(v); o[7] = share<14>(v);
}
__device__ __forceinline__ void lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
typedef uint32_t u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef uint32_t u32x4_a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef uint32_t u32x2_a2 __attribute__((ext_vector_type(2), aligned(2)));
template <bool NT, class P> __device__ __forceinline__ u32x4_a4 ld128_a4(P p) {
    const auto* gp = reinterpret_cast<const u32x4_a4 __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) return __builtin_nontemporal_load(gp);
    else return *gp;
}
template <bool NT, class P> __device__ __forceinline__ u32x4_a2 ld128_a2(P p) {
    const auto* gp = reinterpret_cast<const u32x4_a2 __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) return __builtin_nontemporal_load(gp);
    else return *gp;
}
template <bool NT, class P> __device__ __forceinline__ u32x2_a2 ld64_a2(P p) {
    const auto* gp = reinterpret_cast<const u32x2_a2 __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) return __builtin_nontemporal_load(gp);
    else return *gp;
}
template <bool NT, class P> __device__ __forceinline__ uint16_t ld16_a2(P p) {
    const auto* gp = reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
    if constexpr (NT) return __builtin_nontemporal_load(gp);
    else return *gp;
}
template <int FMT, int CT, int U>
__global__ void __launch_bounds__(256) kern(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                             int n_in, int n_out, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using D = Dec<FMT>;
    constexpr int NC = 8 * CT;
    __shared__ float V[8][16][NC];   // a wave's value of a row and column: its four lane sums, added in the lanes
    const int l = threadIdx.x & 31, jb = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4, h = (l & 15) >> 3, jn = l & 7;
    const int nsb = n_in / 256, xs = n_in / 32, row0 = blockIdx.x * 16;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;   // past the end: read a real row, written nowhere
    const uint8_t* __restrict__ wr = w + (size_t) row * nsb * D::B;
    float a1[CT][8], a2[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) { a1[t][i] = 0.0f; a2[t][i] = 0.0f; }
    struct Act { int q0, q1, q4, q5; float d8; };
    for (int s0 = 0; s0 < nsb; s0 += U) {
        Raw raw[U]; Act act[U][CT];
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || s0 + u < nsb) {
            D::load(wr + (size_t) (s0 + u) * D::B, jb, raw[u]);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 8 + jn;
                act[u][t] = Act{0, 0, 0, 0, 0.0f};
                if (c < ncols) {
                    const Q81* xb = x + (size_t) c * xs + (s0 + u) * 8 + jb;
                    const int* q = reinterpret_cast<const int*>(xb->qs) + 2 * h;
                    act[u][t] = Act{q[0], q[1], q[4], q[5], __low2float(xb->ds)};
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || s0 + u < nsb) {
            const Row r = D::row(raw[u], jb);
            float f1[8], f2[8], fm[8];
            share8(turn(r.fa, hi), f1);
            if constexpr (FMT == 14) share8(turn(r.fb, hi), f2);
            if constexpr (D::MIN) share8(turn(r.fm, hi), fm);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const Act& k = act[u][t];
                const i4 B1 = h == 0 ? i4{k.q0, k.q1, 0, 0} : i4{0, 0, k.q0, k.q1}, B2 = h == 0 ? i4{k.q4, k.q5, 0, 0} : i4{0, 0, k.q4, k.q5};
                const float d8 = k.d8;
                float m1 = 0.0f, m2 = 0.0f;
                if constexpr (D::MIN) {
                    m1 = (float) __builtin_amdgcn_sudot4(true, 0x01010101, true, k.q1, __builtin_amdgcn_sudot4(true, 0x01010101, true, k.q0, 0, false), false);
                    m2 = (float) __builtin_amdgcn_sudot4(true, 0x01010101, true, k.q5, __builtin_amdgcn_sudot4(true, 0x01010101, true, k.q4, 0, false), false);
                }
                const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.a, true, B1, z, false);
                const i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.b, true, B2, z, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (D::MIN) {
                        a1[t][i] = fmaf(d8, fmaf(f1[i], (float) D1[i], -(fm[i] * m1)), a1[t][i]);
                        a2[t][i] = fmaf(d8, fmaf(f1[i], (float) D2[i], -(fm[i] * m2)), a2[t][i]);
                    } else {
                        a1[t][i] = fmaf(d8 * f1[i], (float) D1[i], a1[t][i]);
                        a2[t][i] = fmaf(d8 * (FMT == 14 ? f2[i] : f1[i]), (float) D2[i], a2[t][i]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // (V0 + V1) + (V2 + V3): q 0 / 1 of a row lie 8 lanes apart (h), a1 holds q 0-1, a2 q 2-3; float addition commutes, so both halves agree
            const float p = a1[t][i] + __shfl_xor_sync(0xffffffffu, a1[t][i], 8), q = a2[t][i] + __shfl_xor_sync(0xffffffffu, a2[t][i], 8);
            if (h == 0) V[jb][2 * i + hi][t * 8 + jn] = p + q;
        }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, c = e % NC;
        if (c >= ncols || row0 + mr >= n_out) continue;
        float A[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) A[j] = V[j][mr][c];
        y[(size_t) c * n_out + row0 + mr] = ((A[0] + A[1]) + (A[2] + A[3])) + ((A[4] + A[5]) + (A[6] + A[7]));
    }
#endif
}
// [claude 12-23] the same product with the 32 values of a block summed as integers (one conversion a block and column instead of four): a wave holds
// 16 weight rows x CT tiles of 16 activation columns, both 16-value halves of a block in one int32 tile.  The order: per row the chain over the
// super-blocks for each block place j (8 waves), then ((0+1)+(2+3)) + ((4+5)+(6+7)).  Fewer roundings than the 8-value chains, not their bits.
template <int FMT, int CT, int U>
__global__ void __launch_bounds__(256) kern32(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out, int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using D = Dec<FMT>;
    constexpr int NC = 16 * CT;
    __shared__ float V[8][16][NC];
    const int l = threadIdx.x & 31, jb = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4;
    const int nsb = n_in / 256, xs = n_in / 32, g1 = (n_out + 15) / 16;
    int row0 = blockIdx.x * 16;
    if ((int) blockIdx.x >= g1) { row0 -= g1 * 16; w = w2; y = y2; n_out = n_out2; }   // [claude 12-24] a second matrix of the same input in one launch
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    const uint8_t* __restrict__ wr = w + (size_t) row * nsb * D::B;
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    struct Act { i4 a, b; float d8; };
    for (int s0 = 0; s0 < nsb; s0 += U) {
        Raw raw[U]; Act act[U][CT];
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || s0 + u < nsb) {
            D::load(wr + (size_t) (s0 + u) * D::B, jb, raw[u]);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + r16;
                act[u][t] = Act{i4{0, 0, 0, 0}, i4{0, 0, 0, 0}, 0.0f};
                if (c < ncols) {
                    const Q81* xb = x + (size_t) c * xs + (s0 + u) * 8 + jb;
                    const int* q = reinterpret_cast<const int*>(xb->qs);
                    act[u][t] = Act{i4{q[0], q[1], q[2], q[3]}, i4{q[4], q[5], q[6], q[7]}, __low2float(xb->ds)};
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || s0 + u < nsb) {
            const Row r = D::row(raw[u], jb);
            float f1[8], f2[8], fm[8];
            share8(turn(r.fa, hi), f1);
            if constexpr (FMT == 14) share8(turn(r.fb, hi), f2);
            if constexpr (D::MIN) share8(turn(r.fm, hi), fm);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const Act& k = act[u][t];
                const float d8 = k.d8;
                float m = 0.0f;
                if constexpr (D::MIN) {
                    int q = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) q = __builtin_amdgcn_sudot4(true, 0x01010101, true, k.b[i], __builtin_amdgcn_sudot4(true, 0x01010101, true, k.a[i], q, false), false);
                    m = (float) q;
                }
                const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                if constexpr (FMT == 14) {   // a scale covers 16 values
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.a, true, k.a, z, false);
                    const i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.b, true, k.b, z, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(d8, fmaf(f2[i], (float) D2[i], f1[i] * (float) D1[i]), acc[t][i]);
                } else {
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.b, true, k.b, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.a, true, k.a, z, false), false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (D::MIN) acc[t][i] = fmaf(d8, fmaf(f1[i], (float) D1[i], -(fm[i] * m)), acc[t][i]);
                        else acc[t][i] = fmaf(d8 * f1[i], (float) D1[i], acc[t][i]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + r16] = acc[t][i];
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, c = e % NC;
        if (c >= ncols || row0 + mr >= n_out) continue;
        y[(size_t) c * n_out + row0 + mr] = ((V[0][mr][c] + V[1][mr][c]) + (V[2][mr][c] + V[3][mr][c])) + ((V[4][mr][c] + V[5][mr][c]) + (V[6][mr][c] + V[7][mr][c]));
    }
#endif
}
// [claude 12-24] kern32 with a wave on P of a super-block's 8 places instead of one: the 8 waves of a group asked for the same 128-byte lines (the
// header and high bits by all of them).  A group holds P sets of 16 rows; every (row, place) chain and the final sum as in kern32: the same bits.
// Harness places: 5-bit 2048 -> 6144, 16 columns 23.2 -> 18.7 us, 32: 31.2 -> 28.7; 6-bit head 16 columns 201 -> 170 (P 4), 32: 281 -> 266 (P 2)
template <int FMT, int CT, int P>
__global__ void __launch_bounds__(256) kern32p(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out, int ncols,
                                               const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using D = Dec<FMT>;
    constexpr int NC = 16 * CT;
    __shared__ float V[P][8 / P][16][NC];   // P sets of 16 rows a group, a set's 8 places over 8 / P waves
    const int l = threadIdx.x & 31, wv = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5));
    const int set = wv / (8 / P), part = wv % (8 / P), jb = part * P, r16 = l & 15, hi = l >> 4;
    // the group's sets of 16 rows count on from the first matrix into the second (w2, the same input); a set past the end stores nothing
    const int n_first = n_out, g1 = (n_out + 15) / 16, sx = blockIdx.x * P + set;
    const bool two = sx >= g1;
    const int row0 = (two ? sx - g1 : sx) * 16;
    if (two) { w = w2 != nullptr ? w2 : w; n_out = w2 != nullptr ? n_out2 : n_out; }
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    float acc[P][CT][8];
#pragma unroll
    for (int p = 0; p < P; ++p)
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[p][t][i] = 0.0f;
    const int nsb = n_in / 256, xs = n_in / 32;
    const uint8_t* __restrict__ wr = w + (size_t) row * nsb * D::B;
    struct Act { i4 a, b; float d8; };
    for (int s0 = 0; s0 < nsb; ++s0) {
        Raw raw[P]; Act act[P][CT];
#pragma unroll
        for (int p = 0; p < P; ++p) D::load(wr + (size_t) s0 * D::B, jb + p, raw[p]);
#pragma unroll
        for (int p = 0; p < P; ++p)
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + r16;
                act[p][t] = Act{i4{0, 0, 0, 0}, i4{0, 0, 0, 0}, 0.0f};
                if (c < ncols) {
                    const Q81* xb = x + (size_t) c * xs + s0 * 8 + jb + p;
                    const int* q = reinterpret_cast<const int*>(xb->qs);
                    act[p][t] = Act{i4{q[0], q[1], q[2], q[3]}, i4{q[4], q[5], q[6], q[7]}, __low2float(xb->ds)};
                }
            }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const Row r = D::row(raw[p], jb + p);
            float f1[8], f2[8], fm[8];
            share8(turn(r.fa, hi), f1);
            if constexpr (FMT == 14) share8(turn(r.fb, hi), f2);
            if constexpr (D::MIN) share8(turn(r.fm, hi), fm);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const Act& k = act[p][t];
                const float d8 = k.d8;
                float m = 0.0f;
                if constexpr (D::MIN) {
                    int q = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) q = __builtin_amdgcn_sudot4(true, 0x01010101, true, k.b[i], __builtin_amdgcn_sudot4(true, 0x01010101, true, k.a[i], q, false), false);
                    m = (float) q;
                }
                const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                if constexpr (FMT == 14) {   // a scale covers 16 values
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.a, true, k.a, z, false);
                    const i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.b, true, k.b, z, false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[p][t][i] = fmaf(d8, fmaf(f2[i], (float) D2[i], f1[i] * (float) D1[i]), acc[p][t][i]);
                } else {
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.b, true, k.b, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, r.a, true, k.a, z, false), false);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if constexpr (D::MIN) acc[p][t][i] = fmaf(d8, fmaf(f1[i], (float) D1[i], -(fm[i] * m)), acc[p][t][i]);
                        else acc[p][t][i] = fmaf(d8 * f1[i], (float) D1[i], acc[p][t][i]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a[P];
#pragma unroll
            for (int p = 0; p < P; ++p) a[p] = acc[p][t][i];
#pragma unroll
            for (int h = P; h > 1; h >>= 1) for (int p = 0; p < h / 2; ++p) a[p] = a[2 * p] + a[2 * p + 1];
            V[set][part][2 * i + hi][t * 16 + r16] = a[0];
        }
    __syncthreads();
    for (int e = threadIdx.x; e < P * 16 * NC; e += 256) {
        const int z = e / (16 * NC), mr = (e / NC) % 16, c = e % NC, sy = blockIdx.x * P + z;
        const bool t2 = sy >= g1;
        const int rr = (t2 ? sy - g1 : sy) * 16 + mr, no = t2 ? (w2 != nullptr ? n_out2 : 0) : n_first;
        if (c >= ncols || rr >= no) continue;
        float a[8 / P];
#pragma unroll
        for (int p = 0; p < 8 / P; ++p) a[p] = V[z][p][mr][c];
#pragma unroll
        for (int h = 8 / P; h > 1; h >>= 1) for (int p = 0; p < h / 2; ++p) a[p] = a[2 * p] + a[2 * p + 1];
        (t2 ? y2 : y)[(size_t) c * no + rr] = a[0];
    }
#endif
}
// [dense-shared] Coalesced slc+dlc LDS-staged WMMA GEMV for Q5_K (FMT=13) & Q6_K (FMT=14):
//  - Eliminates 16-row strided loads (1408B/1680B stride = 16 cache lines per b128 -> 12.5% cacheline efficiency):
//    all 8 warps cooperatively stream 4 superblocks/row (704B Q5_K / 840B Q6_K) using 32-lane coalesced global_load_b128
//    slc dlc (512B = 4 full 128B cache lines per instruction, 100% cacheline efficiency, 0 L2/MALL pollution!) into
//    unioned LDS (11.5 KB Q5_K / 13.6 KB Q6_K -> full 4 CTAs/CU = 16 waves/SIMD!).
//  - Wave jb = 0..7 computes the exact kern32 per-place chain over s0 = 0..nsb-1 reading weights from 4B-aligned LDS and
//    activations from L0/L1 (branchless clamped column), then exact ((0+1)+(2+3)) + ((4+5)+(6+7)) reduction: BIT-EXACT!
template <int FMT, int CT, bool NT>
__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(CT == 1 ? 16 : 12, 16)))
kern32c(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, int ncols,
        const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    static_assert(FMT == 13 || FMT == 14);
    using D = Dec<FMT>;
    constexpr int NC = 16 * CT;
    constexpr int SB = 4;
    // 16B-aligned row strides with optimal 2-way ds_load_b128 bank mapping (r * 20 mod 32):
    //   Q5_K: 4*176 = 704 -> 720B (16*720 = 11,520B <= 16KB -> 4 CTAs/CU)
    //   Q6_K: 4*210 = 840 -> 848B (16*848 = 13,568B <= 16KB -> 4 CTAs/CU)
    constexpr int RS = FMT == 13 ? 720 : 848;
    __shared__ union {
        alignas(16) uint8_t s[16][RS];
        float v[8][16][NC];
    } smem;
    const int l = threadIdx.x & 31, jb = __builtin_amdgcn_readfirstlane(int(threadIdx.x >> 5));
    const int r16 = l & 15, hi = l >> 4;
    const int nsb = n_in / 256, xs = n_in / 32, g1 = (n_out + 15) / 16;
    int row0 = int(blockIdx.x) * 16;
    if (int(blockIdx.x) >= g1) { row0 -= g1 * 16; w = w2; y = y2; n_out = n_out2; }
    // Precompute the 2 contiguous global row bases loaded by this warp (rows 2*jb and 2*jb+1)
    const int gr0 = row0 + 2 * jb < n_out ? row0 + 2 * jb : n_out - 1;
    const int gr1 = row0 + 2 * jb + 1 < n_out ? row0 + 2 * jb + 1 : n_out - 1;
    const uint8_t* __restrict__ wr0 = w + (size_t) gr0 * nsb * D::B;
    const uint8_t* __restrict__ wr1 = w + (size_t) gr1 * nsb * D::B;
    uint8_t* const ds0 = smem.s[2 * jb];
    uint8_t* const ds1 = smem.s[2 * jb + 1];
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    int cc[CT];
#pragma unroll
    for (int t = 0; t < CT; ++t) {
        const int c = t * 16 + r16;
        cc[t] = c < ncols ? c : 0;
    }
    typedef i4 i4_a4 __attribute__((aligned(4)));
    for (int s0 = 0; s0 < nsb; s0 += SB) {
        const int nb_s = nsb - s0 < SB ? nsb - s0 : SB;
        const uint8_t* src0 = wr0 + (size_t) s0 * D::B;
        const uint8_t* src1 = wr1 + (size_t) s0 * D::B;
        if constexpr (FMT == 13) {
            if (nb_s == SB) {
                // Fast path (nsb % 4 == 0): 704B = 44 x 16B per row. Issue all global loads before LDS stores!
                const u32x4_a4 a0 = ld128_a4<NT>(src0 + l * 16);
                const u32x4_a4 b0 = ld128_a4<NT>(src1 + l * 16);
                u32x4_a4 a1{}, b1{};
                if (l < 12) {
                    a1 = ld128_a4<NT>(src0 + (32 + l) * 16);
                    b1 = ld128_a4<NT>(src1 + (32 + l) * 16);
                }
                *reinterpret_cast<u32x4_a4*>(ds0 + l * 16) = a0;
                *reinterpret_cast<u32x4_a4*>(ds1 + l * 16) = b0;
                if (l < 12) {
                    *reinterpret_cast<u32x4_a4*>(ds0 + (32 + l) * 16) = a1;
                    *reinterpret_cast<u32x4_a4*>(ds1 + (32 + l) * 16) = b1;
                }
            } else {
                const int n16 = nb_s * 11;
                for (int i = l; i < n16; i += 32) {
                    *reinterpret_cast<u32x4_a4*>(ds0 + i * 16) = ld128_a4<NT>(src0 + i * 16);
                    *reinterpret_cast<u32x4_a4*>(ds1 + i * 16) = ld128_a4<NT>(src1 + i * 16);
                }
            }
        } else {
            if (nb_s == SB) {
                // Fast path (nsb % 4 == 0): 840B = 52 x 16B + 8B per row. Issue all global loads before LDS stores!
                const u32x4_a2 a0 = ld128_a2<NT>(src0 + l * 16);
                const u32x4_a2 b0 = ld128_a2<NT>(src1 + l * 16);
                u32x4_a2 a1{}, b1{};
                u32x2_a2 at{}, bt{};
                if (l < 20) {
                    a1 = ld128_a2<NT>(src0 + (32 + l) * 16);
                    b1 = ld128_a2<NT>(src1 + (32 + l) * 16);
                } else if (l == 20) {
                    at = ld64_a2<NT>(src0 + 832);
                    bt = ld64_a2<NT>(src1 + 832);
                }
                *reinterpret_cast<u32x4_a4*>(ds0 + l * 16) = u32x4_a4{a0[0], a0[1], a0[2], a0[3]};
                *reinterpret_cast<u32x4_a4*>(ds1 + l * 16) = u32x4_a4{b0[0], b0[1], b0[2], b0[3]};
                if (l < 20) {
                    *reinterpret_cast<u32x4_a4*>(ds0 + (32 + l) * 16) = u32x4_a4{a1[0], a1[1], a1[2], a1[3]};
                    *reinterpret_cast<u32x4_a4*>(ds1 + (32 + l) * 16) = u32x4_a4{b1[0], b1[1], b1[2], b1[3]};
                } else if (l == 20) {
                    *reinterpret_cast<uint32_t*>(ds0 + 832) = at[0];
                    *reinterpret_cast<uint32_t*>(ds0 + 836) = at[1];
                    *reinterpret_cast<uint32_t*>(ds1 + 832) = bt[0];
                    *reinterpret_cast<uint32_t*>(ds1 + 836) = bt[1];
                }
            } else {
                const int nbytes = nb_s * 210, n16 = nbytes / 16, rem2 = (nbytes % 16) / 2;
                for (int i = l; i < n16; i += 32) {
                    const u32x4_a2 a = ld128_a2<NT>(src0 + i * 16);
                    const u32x4_a2 b = ld128_a2<NT>(src1 + i * 16);
                    *reinterpret_cast<u32x4_a4*>(ds0 + i * 16) = u32x4_a4{a[0], a[1], a[2], a[3]};
                    *reinterpret_cast<u32x4_a4*>(ds1 + i * 16) = u32x4_a4{b[0], b[1], b[2], b[3]};
                }
                if (l < rem2) {
                    *reinterpret_cast<uint16_t*>(ds0 + n16 * 16 + l * 2) = ld16_a2<NT>(src0 + n16 * 16 + l * 2);
                    *reinterpret_cast<uint16_t*>(ds1 + n16 * 16 + l * 2) = ld16_a2<NT>(src1 + n16 * 16 + l * 2);
                }
            }
        }
        lds_barrier();
        const uint8_t* const rbase = smem.s[r16];
#pragma unroll
        for (int u = 0; u < SB; ++u) {
            if (u >= nb_s) break;
            const uint8_t* b = rbase + u * D::B;
            if constexpr (FMT == 13) {
                const u32x4_a4 sv = *reinterpret_cast<const u32x4_a4*>(b);
                const u32x4_a4 h0 = *reinterpret_cast<const u32x4_a4*>(b + 16);
                const u32x4_a4 h1 = *reinterpret_cast<const u32x4_a4*>(b + 32);
                const u32x4_a4 v0 = *reinterpret_cast<const u32x4_a4*>(b + 48 + (jb >> 1) * 32);
                const u32x4_a4 v1 = *reinterpret_cast<const u32x4_a4*>(b + 64 + (jb >> 1) * 32);
                const int ns = 4 * (jb & 1);
                uint32_t o[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o[i]     = ((v0[i] >> ns) & 0x0f0f0f0fu) | (((h0[i] >> jb) & 0x01010101u) << 4);
                    o[4 + i] = ((v1[i] >> ns) & 0x0f0f0f0fu) | (((h1[i] >> jb) & 0x01010101u) << 4);
                }
                const i4 wa = i4{(int) o[0], (int) o[1], (int) o[2], (int) o[3]};
                const i4 wb = i4{(int) o[4], (int) o[5], (int) o[6], (int) o[7]};
                const float2 dm = __half22float2(as_half2(sv[0]));
                const int k = 8 * (jb & 3);
                const uint32_t p0 = sv[1] >> k, p1 = sv[2] >> k, p2 = sv[3] >> k;
                const uint32_t sc = jb < 4 ? (p0 & 63u) : ((p2 & 0xFu) | (((p0 >> 6) & 3u) << 4));
                const uint32_t mv = jb < 4 ? (p1 & 63u) : (((p2 >> 4) & 0xFu) | (((p1 >> 6) & 3u) << 4));
                const float tf1 = turn(dm.x * (float) (int) sc, hi);
                const float tfm = turn(dm.y * (float) (int) mv, hi);
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const Q81* xb = x + (size_t) cc[t] * xs + (s0 + u) * 8 + jb;
                    const uint16_t d8h = *reinterpret_cast<const uint16_t*>(&xb->ds);
                    const i4 aka = *reinterpret_cast<const i4_a4*>(xb->qs);
                    const i4 akb = *reinterpret_cast<const i4_a4*>(xb->qs + 16);
                    const float d8 = __half2float(__ushort_as_half(d8h));
                    int q = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        q = __builtin_amdgcn_sudot4(true, 0x01010101, true, akb[i],
                            __builtin_amdgcn_sudot4(true, 0x01010101, true, aka[i], q, false), false);
                    const float m = (float) q;
                    const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wb, true, akb,
                                  __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wa, true, aka, z, false), false);
#define KQW_C13(I) acc[t][I] = fmaf(d8, fmaf(share<2 * (I)>(tf1), (float) D1[I], -(share<2 * (I)>(tfm) * m)), acc[t][I])
                    KQW_C13(0); KQW_C13(1); KQW_C13(2); KQW_C13(3);
                    KQW_C13(4); KQW_C13(5); KQW_C13(6); KQW_C13(7);
#undef KQW_C13
                }
            } else {
                const int n = jb >> 2, qd = jb & 3, hs = 2 * qd, ns = qd >= 2 ? 4 : 0;
                const uint8_t* pql = b + n * 64 + (qd & 1) * 32;
                const uint8_t* pqh = b + 128 + n * 32;
                uint32_t ql[8], qh[8];
                if ((u & 1) == 0) {
                    const uint32_t* l32 = reinterpret_cast<const uint32_t*>(pql);
                    const uint32_t* h32 = reinterpret_cast<const uint32_t*>(pqh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { ql[i] = l32[i]; qh[i] = h32[i]; }
                } else {
                    const uint32_t* l32 = reinterpret_cast<const uint32_t*>(pql - 2);
                    const uint32_t* h32 = reinterpret_cast<const uint32_t*>(pqh - 2);
                    uint32_t lw[9], hw[9];
#pragma unroll
                    for (int i = 0; i < 9; ++i) { lw[i] = l32[i]; hw[i] = h32[i]; }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        ql[i] = (lw[i] >> 16) | (lw[i + 1] << 16);
                        qh[i] = (hw[i] >> 16) | (hw[i + 1] << 16);
                    }
                }
                const uint16_t sc16 = *reinterpret_cast<const uint16_t*>(b + 192 + n * 8 + 2 * qd);
                const uint16_t d16  = *reinterpret_cast<const uint16_t*>(b + 208);
                uint32_t o[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t lo = (ql[i] >> ns) & 0x0f0f0f0fu;
                    const uint32_t h  = ((qh[i] >> hs) & 0x03030303u) << 4;
                    o[i] = (((lo | h) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                }
                const i4 wa = i4{(int) o[0], (int) o[1], (int) o[2], (int) o[3]};
                const i4 wb = i4{(int) o[4], (int) o[5], (int) o[6], (int) o[7]};
                const float d = __half2float(__ushort_as_half(d16));
                const float tf1 = turn(d * (float) (int) (int8_t) (sc16 & 0xffu), hi);
                const float tf2 = turn(d * (float) (int) (int8_t) (sc16 >> 8), hi);
#pragma unroll
                for (int t = 0; t < CT; ++t) {
                    const Q81* xb = x + (size_t) cc[t] * xs + (s0 + u) * 8 + jb;
                    const uint16_t d8h = *reinterpret_cast<const uint16_t*>(&xb->ds);
                    const i4 aka = *reinterpret_cast<const i4_a4*>(xb->qs);
                    const i4 akb = *reinterpret_cast<const i4_a4*>(xb->qs + 16);
                    const float d8 = __half2float(__ushort_as_half(d8h));
                    const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                    const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wa, true, aka, z, false);
                    const i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, wb, true, akb, z, false);
#define KQW_C14(I) acc[t][I] = fmaf(d8, fmaf(share<2 * (I)>(tf2), (float) D2[I], share<2 * (I)>(tf1) * (float) D1[I]), acc[t][I])
                    KQW_C14(0); KQW_C14(1); KQW_C14(2); KQW_C14(3);
                    KQW_C14(4); KQW_C14(5); KQW_C14(6); KQW_C14(7);
#undef KQW_C14
                }
            }
        }
        lds_barrier();
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) smem.v[jb][2 * i + hi][t * 16 + r16] = acc[t][i];
    lds_barrier();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, c = e % NC;
        if (c >= ncols || row0 + mr >= n_out) continue;
        y[(size_t) c * n_out + row0 + mr] =
            ((smem.v[0][mr][c] + smem.v[1][mr][c]) + (smem.v[2][mr][c] + smem.v[3][mr][c])) +
            ((smem.v[4][mr][c] + smem.v[5][mr][c]) + (smem.v[6][mr][c] + smem.v[7][mr][c]));
    }
#endif
}
// few columns: kern32's bits from dot instructions, a wave a row: lane = (block j, 8 of its weights); the block's integer sum over its four lanes
template <int FMT, int NC, int UNR = (NC == 8 ? 1 : NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) kern32d(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out,
                                               int ncols, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) { STRATA_KACQ();
    constexpr int BB = Dec<FMT>::B;
#define KQW_X(v, c) __builtin_amdgcn_update_dpp(0, v, c, 0xf, 0xf, false)
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) { row -= n_out; w = w2; y = y2; n_out = n_out2; }
    if (row >= n_out) return;
    const int nsb = n_in / 256, xs = n_in / 32, j = lane >> 2, l0 = (lane & 3) * 8, qd = j & 3, n = j >> 2;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB;
        int w0, w1; float f1, fm = 0.0f;
        if constexpr (FMT == 14) {
            const int ns = qd >= 2 ? 4 : 0, hs = 2 * qd, o = n * 64 + (qd & 1) * 32 + l0, h = 128 + n * 32 + l0;
            const uint32_t v0 = ((ld32u(b + o) >> ns) & 0x0f0f0f0fu) | (((ld32u(b + h) >> hs) & 0x03030303u) << 4);
            const uint32_t v1 = ((ld32u(b + o + 4) >> ns) & 0x0f0f0f0fu) | (((ld32u(b + h + 4) >> hs) & 0x03030303u) << 4);
            w0 = (int) (((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u); w1 = (int) (((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            f1 = __half2float(*reinterpret_cast<const __half*>(b + 208)) * (float) (int) (int8_t) b[192 + n * 8 + (l0 >> 4) + 2 * qd];
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            w0 = (int) iq4_lut4((ld32u(b + 8 + 16 * j + (l0 & 15)) >> hl) & 0x0f0f0f0fu); w1 = (int) iq4_lut4((ld32u(b + 12 + 16 * j + (l0 & 15)) >> hl) & 0x0f0f0f0fu);
            const uint32_t h0 = ld32u(b), h1 = ld32u(b + 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) ((int) (((h1 >> (4 * j)) & 0xf) | (((h0 >> (16 + 2 * j)) & 3) << 4)) - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) { v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4; v1 |= ((ld32u(b + 20 + l0) >> j) & 0x01010101u) << 4; }
            w0 = (int) v0; w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            const int k = 8 * (j & 3);
            const uint32_t p0 = s0 >> k, p1 = s1 >> k, p2 = s2 >> k;
            const uint32_t sc = j < 4 ? p0 & 63 : (p2 & 0xF) | (((p0 >> 6) & 3) << 4), m = j < 4 ? p1 & 63 : ((p2 >> 4) & 0xF) | (((p1 >> 6) & 3) << 4);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(b));
            f1 = dm.x * (float) (int) sc; fm = dm.y * (float) (int) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb->qs) + (l0 >> 2);
            const float d8 = __low2float(xb->ds);
            int s1 = dot2(w0, w1, q, 0);
            s1 += KQW_X(s1, 0x161);
            if constexpr (FMT == 14) {   // lanes 2, 3 of a block: 16 values at their scale, onto the other 16's
                const float p = __int_as_float(KQW_X(__float_as_int(f1 * (float) s1), 0x162));
                acc[c] = fmaf(d8, fmaf(f1, (float) s1, p), acc[c]);
            } else {
                s1 += KQW_X(s1, 0x162);
                if constexpr (FMT == 23) acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
                else {
                    int s2 = dot2(0x01010101, 0x01010101, q, 0);
                    s2 += KQW_X(s2, 0x161); s2 += KQW_X(s2, 0x162);
                    acc[c] = fmaf(d8, fmaf(f1, (float) s1, -(fm * (float) s2)), acc[c]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
        v += __int_as_float(KQW_X(__float_as_int(v), 0x164)); v += __int_as_float(KQW_X(__float_as_int(v), 0x168));
        v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
        if (lane == 2) y[(size_t) c * n_out + row] = v;
    }
#undef KQW_X
}
// super-blocks whose reads overlap: 2 (1: 4096 inputs 8 cols 9 % slower; 4: 5-7 % slower; 8: twice the time at 16 cols, VGPRs)
constexpr int KQW_U = 2;
// the fewest columns where it beats the dot kernels (harness kqw, cold matrices, 2048 -> 4096); below it the same bits come from them
inline int min_cols(int type) {
    static const int v = [] { const char* e = std::getenv("STRATA_KQ_WMMA_MIN"); return e ? std::atoi(e) : 0; }();
    return v > 0 ? v : type == 14 ? 9 : type == 23 ? 7 : 5;
}
inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_KQ_WMMA");
        if (e != nullptr && e[0] == '0') return false;
        int dev = 0; hipDeviceProp_t p;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return v;
}
template <int FMT>
inline void go(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const unsigned g = (unsigned) ((n_out + 15) / 16);
    static const int wide = [] { const char* e = std::getenv("STRATA_KQ_WMMA_WIDE"); return e != nullptr && e[0] == '0' ? 16 : 32; }();   // columns a pass over the weights
    for (int c0 = 0; c0 < ncols; c0 += wide) {
        const int nc = ncols - c0 < wide ? ncols - c0 : wide;
        const Q81* xc = x + (size_t) c0 * (n_in / 32); float* yc = y + (size_t) c0 * n_out;
        if (nc > 24) kern<FMT, 4, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
        else if (nc > 16) kern<FMT, 3, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
        else if (nc > 8) kern<FMT, 2, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
        else kern<FMT, 1, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
    }
}
// [claude 12-23] STRATA_KQ_B32 (default on; 0 = the old order, other last bits): the 32-value integer sums at every column count (solo and batched the same bits), one or two matrices of one input
inline bool b32_on() { static const bool v = [] { const char* e = std::getenv("STRATA_KQ_B32"); return !(e != nullptr && e[0] == '0') && on(); }(); return v; }
template <int FMT>
inline void go32(const uint8_t* w, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s, const uint8_t* w2, float* y2, int n_out2) {
    // the fewest columns for matrix cores (harness kq32b, 2048 -> 1032 .. 4096)
    static const int least = [] { const char* e = std::getenv("STRATA_KQ_B32_MIN"); return e ? std::atoi(e) : FMT == 14 ? 7 : FMT == 23 ? 5 : FMT == 12 ? 3 : 2; }();
    // [claude 12-28] a 6-bit output matrix (248,320 rows): matrix cores already win from 4 columns (4 / 5 / 6: 0.63 / 0.71 / 0.81 -> 0.60 / 0.61 / 0.61 ms)
    const int from = FMT == 14 && n_out >= 16384 && least > 4 ? 4 : least;
    for (int c0 = 0; c0 < ncols;) {
        const int left = ncols - c0, nc = left >= from ? (left < 32 ? left : 32) : (left < 8 ? left : 8);
        const Q81* xc = x + (size_t) c0 * (n_in / 32); float *yc = y + (size_t) c0 * n_out, *yc2 = y2 + (size_t) c0 * n_out2;
        if (left >= from) {
            // [claude 12-24] both matrices in one launch (qkv + z, 16 rows: 25.4 -> 22.5 us); four super-blocks a pass for the
            // 6-bit head (engine: 403 -> 378 us) and for qkv + z (25.7 -> 23.5); a 5-bit qkv alone was slower with four (17.9 -> 18.4)
            const unsigned g = (unsigned) ((n_out + 15) / 16 + (w2 != nullptr ? (n_out2 + 15) / 16 : 0));
            static const bool places = [] { const char* e = std::getenv("STRATA_KQ_PLACES"); return !(e != nullptr && e[0] == '0'); }();
            static const int kcoal = [] { const char* e = std::getenv("STRATA_KQ_COAL"); return e ? std::atoi(e) : 1; }();
            static const int knt = [] { const char* e = std::getenv("STRATA_KQ_NT"); return e ? std::atoi(e) : 1; }();
            if constexpr (FMT == 13 || FMT == 14) if (places) {
                if (nc > 16) kern32p<FMT, 2, 2><<<(g + 1) / 2, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
                else if (kcoal > 0 && (kcoal >= 2 || (n_out <= 32768 && n_out2 <= 32768))) {
                    if (knt > 0) kern32c<FMT, 1, true><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
                    else         kern32c<FMT, 1, false><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
                }
                else if (FMT == 14) kern32p<FMT, 1, 4><<<(g + 3) / 4, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
                else kern32p<FMT, 1, 2><<<(g + 1) / 2, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
                c0 += nc;
                continue;
            }
            if (nc > 16) kern32<FMT, 2, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
            else if (FMT == 14 || (FMT == 13 && g > 256)) kern32<FMT, 1, 4><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
            else kern32<FMT, 1, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2);
        } else {
            const unsigned g = (unsigned) ((n_out + 7) / 8 + (w2 != nullptr ? (n_out2 + 7) / 8 : 0));
#define KQW_C(N) case N: kern32d<FMT, N><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc, w2, yc2, n_out2); break;
            switch (nc) { KQW_C(1) KQW_C(2) KQW_C(3) KQW_C(4) KQW_C(5) KQW_C(6) KQW_C(7) default: KQW_C(8) }
#undef KQW_C
        }
        c0 += nc;
    }
}
inline bool launch32(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2, int n_out2) {
    if (ncols < 1 || n_in <= 0 || n_in % 256 != 0 || n_out < 1 || (w2 != nullptr && n_out % 8 != 0) || !b32_on()) return false;
    const auto *W = static_cast<const uint8_t*>(w), *W2 = static_cast<const uint8_t*>(w2); const auto* X = static_cast<const Q81*>(xq); cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        case 12: go32<12>(W, X, y, n_in, n_out, ncols, s, W2, y2, n_out2); return true;
        case 13: go32<13>(W, X, y, n_in, n_out, ncols, s, W2, y2, n_out2); return true;
        case 14: go32<14>(W, X, y, n_in, n_out, ncols, s, W2, y2, n_out2); return true;
        case 23: go32<23>(W, X, y, n_in, n_out, ncols, s, W2, y2, n_out2); return true;
        default: return false;
    }
}
inline bool launch(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < min_cols(type) || ncols < 1 || n_in <= 0 || n_in % 256 != 0 || n_out < 1 || !on()) return false;
    const auto* W = static_cast<const uint8_t*>(w); const auto* X = static_cast<const Q81*>(xq); cudaStream_t s = (cudaStream_t) stream;
    switch (type) {
        case 12: go<12>(W, X, y, n_in, n_out, ncols, s); return true;
        case 13: go<13>(W, X, y, n_in, n_out, ncols, s); return true;
        case 14: go<14>(W, X, y, n_in, n_out, ncols, s); return true;
        case 23: go<23>(W, X, y, n_in, n_out, ncols, s); return true;
        default: return false;
    }
}
}  // namespace kqw
#endif
