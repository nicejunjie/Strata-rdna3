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
template <int FMT, int CT, int U>
__global__ void __launch_bounds__(256) kern(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
                                             int n_in, int n_out, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    using D = Dec<FMT>;
    constexpr int NC = 8 * CT;
    __shared__ float V[8][4][16][NC];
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
                        a1[t][i] = fmaf(d8, f1[i] * (float) D1[i] - fm[i] * m1, a1[t][i]);
                        a2[t][i] = fmaf(d8, f1[i] * (float) D2[i] - fm[i] * m2, a2[t][i]);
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
            V[jb][h][2 * i + hi][t * 8 + jn] = a1[t][i];
            V[jb][2 + h][2 * i + hi][t * 8 + jn] = a2[t][i];
        }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, c = e % NC;
        if (c >= ncols || row0 + mr >= n_out) continue;
        float A[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) A[j] = (V[j][0][mr][c] + V[j][1][mr][c]) + (V[j][2][mr][c] + V[j][3][mr][c]);
        y[(size_t) c * n_out + row0 + mr] = ((A[0] + A[1]) + (A[2] + A[3])) + ((A[4] + A[5]) + (A[6] + A[7]));
    }
#endif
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
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        const Q81* xc = x + (size_t) c0 * (n_in / 32); float* yc = y + (size_t) c0 * n_out;
        if (nc > 8) kern<FMT, 2, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
        else kern<FMT, 1, KQW_U><<<g, 256, 0, s>>>(w, xc, yc, n_in, n_out, nc);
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
