// src/kernels/cpu/q8_gpu_order.cpp - [claude 12-16] see include/strata/kernels/cpu/q8_gpu_order.hpp.  An AVX-512 unit
// (VNNI for the exact integer piece sums; the float part is one fma per lane per piece in the GPU's piece order, then
// the GPU's lane tree), compiled with contraction off: every float operation is written out.
#include "strata/kernels/cpu/q8_gpu_order.hpp"
#include "gpu_exp2.hpp"

#include <immintrin.h>
#if !defined(_WIN32)   // #44: the exception table is mapped with POSIX calls (q8g_load_table)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#pragma clang fp contract(off)

namespace strata::kernels::cpu {
namespace {

constexpr int kMaxT = 8, kMaxBlocks = 160;   // up to 8 tokens, rows of up to 5120 values
inline float h2f(const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return _cvtsh_ss(h); }
inline uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
inline float bitsf(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }

inline __m512i load2(const uint8_t* b0) {   // the 32 quants of blocks b0 and b0 + 1 (34-byte stride)
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (b0 + 2))),
                              _mm256_loadu_si256((const __m256i*) (b0 + 36)), 1);
}
// 4-value sums of two block pairs -> the 16 piece sums (lane 4b + p = block b's piece p): neighbours added
inline __m512i pieces(__m512i s01, __m512i s23) {
    const __m512i ev = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i od = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    return _mm512_add_epi32(_mm512_permutex2var_epi32(s01, ev, s23), _mm512_permutex2var_epi32(s01, od, s23));
}
inline float lane_tree(__m512 lo, __m512 hi) {   // v += v[l^16], ^8, ^4, ^2, ^1 (each add is symmetric)
    alignas(64) float v[16];
    _mm512_store_ps(v, _mm512_add_ps(lo, hi));
    float s8[8], s4[4];
    for (int i = 0; i < 8; ++i) s8[i] = v[i] + v[i + 8];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    const float a = s4[0] + s4[2], b = s4[1] + s4[3];
    return a + b;
}
// every block's fp16 scale as float, 4 times (one per piece)
inline void expand_d(const uint8_t* row, int nb, float* d4) {
    for (int b = 0; b < nb; ++b) { const float d = h2f(row + (size_t) b * 34); d4[4 * b] = d4[4 * b + 1] = d4[4 * b + 2] = d4[4 * b + 3] = d; }
}

template<int NT>
void rows_nt(const uint8_t* w, size_t row_bytes, int nb, const uint8_t* const* a, const float (*axd)[kMaxBlocks * 4],
             float* const* out, int r0, int r1, int out_off) {
    alignas(64) float wd[kMaxBlocks * 4];
    const __m512i z = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * row_bytes;
        expand_d(wr, nb, wd);
        __m512 lo[NT], hi[NT];
        for (int t = 0; t < NT; ++t) { lo[t] = _mm512_setzero_ps(); hi[t] = _mm512_setzero_ps(); }
        for (int g = 0; g < nb; g += 8) {
            const uint8_t* w0 = wr + (size_t) g * 34;
            __m512i aw[4]; __mmask64 neg[4];
            for (int k = 0; k < 4; ++k) { const __m512i v = load2(w0 + 68 * k); neg[k] = _mm512_movepi8_mask(v); aw[k] = _mm512_abs_epi8(v); }
            const __m512 wdl = _mm512_load_ps(wd + 4 * g), wdh = _mm512_load_ps(wd + 4 * g + 16);
            for (int t = 0; t < NT; ++t) {
                const uint8_t* a0 = a[t] + (size_t) g * 34;
                __m512i s[4];
                for (int k = 0; k < 4; ++k) { const __m512i v = load2(a0 + 68 * k); s[k] = _mm512_dpbusd_epi32(z, aw[k], _mm512_mask_sub_epi8(v, neg[k], z, v)); }
                const __m512 ddl = _mm512_mul_ps(wdl, _mm512_loadu_ps(axd[t] + 4 * g));
                const __m512 ddh = _mm512_mul_ps(wdh, _mm512_loadu_ps(axd[t] + 4 * g + 16));
                lo[t] = _mm512_fmadd_ps(ddl, _mm512_cvtepi32_ps(pieces(s[0], s[1])), lo[t]);
                hi[t] = _mm512_fmadd_ps(ddh, _mm512_cvtepi32_ps(pieces(s[2], s[3])), hi[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - out_off] = lane_tree(lo[t], hi[t]);
    }
}
void rows_any(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int out_off) {
    const int nb = n / 32;
    alignas(64) static thread_local float axd[kMaxT][kMaxBlocks * 4];
    const uint8_t* a[kMaxT];
    for (int t = 0; t < nt; ++t) { a[t] = (const uint8_t*) act[t]; expand_d(a[t], nb, axd[t]); }
    switch (nt) {
        case 1: rows_nt<1>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 2: rows_nt<2>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 3: rows_nt<3>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 4: rows_nt<4>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 5: rows_nt<5>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 6: rows_nt<6>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        case 7: rows_nt<7>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
        default: rows_nt<8>(w, row_bytes, nb, a, axd, out, r0, r1, out_off); break;
    }
}

// ---- [claude 12-21] Q6G: Q6_K rows in the GPU's order (row_dot<14> = vec_dot_q6_K_q8_1, results/rel21b-20261221/q6g/q6exact:
// 0 mismatches over the whole chain, normal + wide ranges).  Lane l of 32 takes iqs = l of every 256-block; per block and lane
// two 4-value integer dots i = 0, 1 (weights (ql >> 4i & 15 | qh bits << 4) - 32 at ql int l / qh int 8(l/16) + l%8 >> 2((l%16)/8),
// activations q8 block 8b + 4(l/16) + (l%16)/8 + 2i, int 4(l%8)), times scale sc[8(l/16) + (l%16)/4 + 4i];
//   sumf = d8_0 * f(I0 sc0); sumf = fma(d8_1, f(I1 sc1), sumf); a_l = fma(d, sumf, a_l)   then the lane tree.
// Group g = 32 i + l holds 4 bytes; the activations are put in group order once per call, the weights per row.
inline int q6_bq8(int l) { return 4 * (l / 16) + (l % 16) / 8; }
inline int q6_so(int l) { return 8 * (l / 16) + (l % 16) / 4; }
constexpr int kQ6MaxB = kMaxBlocks / 8;   // 256-blocks per row
struct Q6Act { alignas(64) int8_t x[kQ6MaxB][256]; alignas(64) int32_t sx[kQ6MaxB][64]; alignas(64) float d8[kQ6MaxB][64]; };
void q6_prep_act(const uint8_t* a, int nb, Q6Act& p) {   // a: Q8_0 blocks (34 bytes)
    for (int b = 0; b < nb; ++b)
        for (int g = 0; g < 64; ++g) {
            const int i = g / 32, l = g % 32;
            const uint8_t* xb = a + (size_t) (8 * b + q6_bq8(l) + 2 * i) * 34;
            const int8_t* q = (const int8_t*) (xb + 2 + 4 * (l % 8));
            int sx = 0;
            for (int j = 0; j < 4; ++j) { p.x[b][4 * g + j] = q[j]; sx += q[j]; }
            p.sx[b][g] = sx;
            p.d8[b][g] = h2f(xb);
        }
}
// one 210-byte block -> 256 unsigned weights (0..63, = value + 32) in group order, the 64 groups' scales, d.  Group order is
// 32-byte runs: bytes 32s + k (s = 0..3) of half i take ql[32s + k] (low nibble i = 0, high i = 1) and qh[32 (s/2) + k] bits
// 2 (s%2) + 4i .. +1 (derived from row_dot<14>'s ql int l / qh int 8(l/16) + l%8 >> 2((l%16)/8); the scalar form was the
// harness's c3 emulation, 0 mismatches)
inline void q6_decode_w(const uint8_t* blk, uint8_t* w, int32_t* sc, float& d) {
    const uint8_t* ql = blk; const uint8_t* qh = blk + 128;
    d = h2f(blk + 208);
    const __m256i m4 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
    const __m256i h0 = _mm256_loadu_si256((const __m256i*) qh), h1 = _mm256_loadu_si256((const __m256i*) (qh + 32));
    for (int sg = 0; sg < 4; ++sg) {
        const __m256i l = _mm256_loadu_si256((const __m256i*) (ql + 32 * sg));
        const __m256i h = (sg / 2) ? h1 : h0;
        const int sh = 2 * (sg % 2);
        const __m256i hb0 = _mm256_and_si256(_mm256_srli_epi16(h, sh), m3), hb1 = _mm256_and_si256(_mm256_srli_epi16(h, sh + 4), m3);
        const __m256i w0 = _mm256_or_si256(_mm256_and_si256(l, m4), _mm256_slli_epi16(hb0, 4));                       // < 64: no carry
        const __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l, 4), m4), _mm256_slli_epi16(hb1, 4));
        _mm256_store_si256((__m256i*) (w + 32 * sg), w0);
        _mm256_store_si256((__m256i*) (w + 128 + 32 * sg), w1);
    }
    // sc[g] = scales[8 (l/16) + (l%16)/4 + 4i], g = 32 i + l
    static const __m512i ix[4] = {
        _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0),
        _mm512_set_epi32(11, 11, 11, 11, 10, 10, 10, 10, 9, 9, 9, 9, 8, 8, 8, 8),
        _mm512_set_epi32(7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4),
        _mm512_set_epi32(15, 15, 15, 15, 14, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12)};
    const __m512i s32 = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (blk + 192)));
    for (int k = 0; k < 4; ++k) _mm512_store_si512(sc + 16 * k, _mm512_permutexvar_epi32(ix[k], s32));
}
template<int NT>
void q6_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const Q6Act* const* ac, float* const* out, int r0, int r1, int out_off) {
    alignas(64) uint8_t wq[256]; alignas(64) int32_t sc[64];
    const __m512i z = _mm512_setzero_si512();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * row_bytes;
        __m512 a0[NT], a1[NT];
        for (int t = 0; t < NT; ++t) { a0[t] = _mm512_setzero_ps(); a1[t] = _mm512_setzero_ps(); }
        for (int b = 0; b < nb; ++b) {
            float d;
            q6_decode_w(wr + (size_t) b * 210, wq, sc, d);
            const __m512 dv = _mm512_set1_ps(d);
            __m512i W[4], S[4];
            for (int k = 0; k < 4; ++k) { W[k] = _mm512_load_si512(wq + 64 * k); S[k] = _mm512_load_si512(sc + 16 * k); }
            for (int t = 0; t < NT; ++t) {
                __m512 T[4];
                for (int k = 0; k < 4; ++k) {
                    __m512i I = _mm512_dpbusd_epi32(z, W[k], _mm512_load_si512(ac[t]->x[b] + 64 * k));   // sum (w + 32) x
                    I = _mm512_sub_epi32(I, _mm512_slli_epi32(_mm512_load_si512(ac[t]->sx[b] + 16 * k), 5));  // - 32 sum x: exact
                    T[k] = _mm512_cvtepi32_ps(_mm512_mullo_epi32(I, S[k]));
                }
                const __m512 s0 = _mm512_fmadd_ps(_mm512_load_ps(ac[t]->d8[b] + 32), T[2], _mm512_mul_ps(_mm512_load_ps(ac[t]->d8[b]), T[0]));
                const __m512 s1 = _mm512_fmadd_ps(_mm512_load_ps(ac[t]->d8[b] + 48), T[3], _mm512_mul_ps(_mm512_load_ps(ac[t]->d8[b] + 16), T[1]));
                a0[t] = _mm512_fmadd_ps(dv, s0, a0[t]);
                a1[t] = _mm512_fmadd_ps(dv, s1, a1[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - out_off] = lane_tree(a0[t], a1[t]);
    }
}
void q6_rows_any(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int out_off) {
    const int nb = n / 256;
    static thread_local Q6Act acts[kMaxT];
    const Q6Act* ac[kMaxT];
    for (int t = 0; t < nt; ++t) { q6_prep_act((const uint8_t*) act[t], nb, acts[t]); ac[t] = &acts[t]; }
    switch (nt) {
        case 1: q6_rows_nt<1>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 2: q6_rows_nt<2>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 3: q6_rows_nt<3>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 4: q6_rows_nt<4>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 5: q6_rows_nt<5>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 6: q6_rows_nt<6>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        case 7: q6_rows_nt<7>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
        default: q6_rows_nt<8>(w, row_bytes, nb, ac, out, r0, r1, out_off); break;
    }
}
inline void rows_type(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int out_off) {
    if (type == 14) q6_rows_any(w, row_bytes, n, act, nt, out, r0, r1, out_off);
    else rows_any(w, row_bytes, n, act, nt, out, r0, r1, out_off);
}

// exp2f_ref for 8 values at once: the same double operations in the same order (floor, f, u, Horner, exact 2^n
// scaling, one rounding to float) -> the same bits as the scalar reference
inline __m256 exp2_ref8(__m256 xf) {
    const __m512d x = _mm512_cvtps_pd(xf);
    const __m512d n = _mm512_roundscale_pd(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512d u = _mm512_mul_pd(_mm512_sub_pd(x, n), _mm512_set1_pd(0.69314718055994530942));
    static constexpr double kInvFact[18] = {1.0 / 355687428096000.0, 1.0 / 20922789888000.0, 1.0 / 1307674368000.0,
        1.0 / 87178291200.0, 1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0,
        1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 1.0 / 2.0, 1.0, 1.0};
    __m512d p = _mm512_set1_pd(1.0 / 6402373705728000.0);
    for (int i = 0; i < 18; ++i) p = _mm512_add_pd(_mm512_mul_pd(p, u), _mm512_set1_pd(kInvFact[i]));
    return _mm512_cvtpd_ps(_mm512_scalef_pd(p, n));
}

// ---- the exp2 exception table: the file mapped read-only, (u32 x, i8 delta) records ascending by x ----
// idx: 2^20 + 1 u32 bucket starts by key >> 12 (~30 records a bucket), mapped from <table>.idx (built and written when the table
// is first checked) or built in memory: a lookup reads the bucket bounds and searches ~150 bytes
constexpr int kIdxShift = 12;
constexpr size_t kIdxN = (size_t(1) << (32 - kIdxShift)) + 1;
struct Table {
    const uint8_t* rec = nullptr; size_t n = 0; size_t bytes = 0;
    const uint32_t* idx = nullptr; bool idx_mapped = false;
    bool ready = false;
} g_tab;
std::atomic<uint64_t> g_elems{0}, g_checks{0}, g_lookups{0}, g_cyc{0}, g_cyc_res{0}, g_nres{0};

inline uint32_t rec_key(size_t i) { uint32_t k; std::memcpy(&k, g_tab.rec + 5 * i, 4); return k; }
inline int8_t table_delta(float t) {   // rare (a block where an int8 or the scale would move): a plain binary search
    const uint32_t tb = fbits(t);
    size_t lo = g_tab.idx[tb >> kIdxShift], hi = g_tab.idx[(tb >> kIdxShift) + 1];
    while (lo < hi) { const size_t m = lo + (hi - lo) / 2; if (rec_key(m) < tb) lo = m + 1; else hi = m; }
    return (lo < g_tab.n && rec_key(lo) == tb) ? (int8_t) g_tab.rec[5 * lo + 4] : 0;
}
inline float apply_delta(float rf, int8_t d) {
    if (d == 0) return rf;
    return rf == 0.0f && d == 1 ? bitsf(0x00800000u) : bitsf(fbits(rf) + (uint32_t) (int32_t) d);
}

// roundf (half away from zero) of 16 floats, exactly: trunc, then +-1 where the dropped fraction is >= 0.5 (x - trunc(x) is exact)
inline __m512 roundf16(__m512 v) {
    const __m512 t = _mm512_roundscale_ps(v, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m512 fr = _mm512_abs_ps(_mm512_sub_ps(v, t));
    const __mmask16 up = _mm512_cmp_ps_mask(fr, _mm512_set1_ps(0.5f), _CMP_GE_OQ);
    const __m512 one = _mm512_or_ps(_mm512_set1_ps(1.0f), _mm512_and_ps(v, _mm512_set1_ps(-0.0f)));   // copysign(1, v)
    return _mm512_mask_add_ps(t, up, t, one);
}
inline void quant_block(const float* x, uint8_t* o) {   // the GPU's q8_1_store on one 32-block (Q8_0 layout)
    const __m512 a = _mm512_loadu_ps(x), b = _mm512_loadu_ps(x + 16);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));   // max: order-free
    float d = amax / 127.0f;
    if (std::fabs(d) > 65504.0f) d = std::copysign(65504.0f, d);
    const uint16_t dh = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
    std::memcpy(o, &dh, 2);
    if (amax == 0.0f) { std::memset(o + 2, 0, 32); return; }
    const __m512 dv = _mm512_set1_ps(d), lim = _mm512_set1_ps(127.0f), nlim = _mm512_set1_ps(-127.0f);
    const __m512 qa = _mm512_min_ps(lim, _mm512_max_ps(nlim, roundf16(_mm512_div_ps(a, dv))));
    const __m512 qb = _mm512_min_ps(lim, _mm512_max_ps(nlim, roundf16(_mm512_div_ps(b, dv))));
    _mm_storeu_si128((__m128i*) (o + 2), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qa)));
    _mm_storeu_si128((__m128i*) (o + 18), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qb)));
}

}  // namespace

void q8g_quant(const float* x, void* dst, int n) {
    uint8_t* o = (uint8_t*) dst;
    for (int b = 0; b < n / 32; ++b) quant_block(x + (size_t) b * 32, o + (size_t) b * 34);
}

void q8g_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int type) {
    rows_type(type, w, row_bytes, n, act, nt, out, r0, r1, 0);
}

float q8g_gpu_exp2(float t) { return apply_delta(gpu_exp2_flush(exp2f_ref(t)), table_delta(t)); }

void q8g_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* h,
                 float* const* hl, float* const* hh, float* const* tt, int r0, int r1, int type) {
    const int R = r1 - r0;
    static thread_local std::vector<float> gb, ub;
    gb.resize((size_t) kMaxT * R + 8); ub.resize((size_t) kMaxT * R + 8);
    float* gp[kMaxT]; float* up[kMaxT];
    for (int t = 0; t < nt; ++t) { gp[t] = gb.data() + (size_t) t * R; up[t] = ub.data() + (size_t) t * R; }
    rows_type(type, blob, gu_row, n, act, nt, gp, r0, r1, r0);
    rows_type(type, blob + up_off, gu_row, n, act, nt, up, r0, r1, r0);
    const __m256 c = _mm256_set1_ps(bitsf(0xbfb8aa3bu));
    for (int t = 0; t < nt; ++t) {
        int i = 0;
        for (; i + 8 <= R; i += 8) {
            const __m256 g = _mm256_loadu_ps(gp[t] + i), u = _mm256_loadu_ps(up[t] + i);
            const __m256 ts = _mm256_mul_ps(g, c);
            __m256 rf = exp2_ref8(ts);
            rf = _mm256_mask_blend_ps(_mm256_cmp_ps_mask(_mm256_and_ps(rf, _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000))),
                                                         _mm256_setzero_ps(), _CMP_EQ_OQ), rf, _mm256_setzero_ps());   // GPU flush
            const __m256i rb = _mm256_castps_si256(rf);
            const __m256 rlo = _mm256_mask_blend_ps(_mm256_cmp_ps_mask(rf, _mm256_setzero_ps(), _CMP_EQ_OQ),
                                                    _mm256_castsi256_ps(_mm256_sub_epi32(rb, _mm256_set1_epi32(1))), rf);
            const __m256 rhi = _mm256_mask_blend_ps(_mm256_cmp_ps_mask(rf, _mm256_setzero_ps(), _CMP_EQ_OQ),
                                                    _mm256_castsi256_ps(_mm256_add_epi32(rb, _mm256_set1_epi32(1))),
                                                    _mm256_castsi256_ps(_mm256_set1_epi32(0x00800000)));   // 0 -> the smallest normal
            const __m256 one = _mm256_set1_ps(1.0f);
            _mm256_storeu_ps(h[t] + r0 + i, _mm256_mul_ps(u, _mm256_div_ps(g, _mm256_add_ps(one, rf))));
            _mm256_storeu_ps(hl[t] + r0 + i, _mm256_mul_ps(u, _mm256_div_ps(g, _mm256_add_ps(one, rlo))));
            _mm256_storeu_ps(hh[t] + r0 + i, _mm256_mul_ps(u, _mm256_div_ps(g, _mm256_add_ps(one, rhi))));
            _mm256_storeu_ps(tt[t] + r0 + i, ts);
        }
        for (; i < R; ++i) {
            const float g = gp[t][i], u = up[t][i], ts = g * bitsf(0xbfb8aa3bu);
            const float rf = gpu_exp2_flush(exp2f_ref(ts));
            const float rlo = rf == 0.0f ? 0.0f : bitsf(fbits(rf) - 1), rhi = rf == 0.0f ? bitsf(0x00800000u) : bitsf(fbits(rf) + 1);
            h[t][r0 + i] = u * (g / (1.0f + rf));
            hl[t][r0 + i] = u * (g / (1.0f + rlo));
            hh[t][r0 + i] = u * (g / (1.0f + rhi));
            tt[t][r0 + i] = ts;
        }
    }
}

void q8g_quant_h_blocks(const float* h, const float* hl, const float* hh, const float* tt, void* dst, int b_begin, int b_end,
                        const uint8_t* skip) {
    const uint64_t c0 = __rdtsc(); uint64_t cres = 0, nres = 0;
    uint8_t* o = (uint8_t*) dst;
    uint64_t checks = 0, lookups = 0;
    const __m512 lim = _mm512_set1_ps(127.0f), nlim = _mm512_set1_ps(-127.0f);
    int nq = 0;
    for (int b = b_begin; b < b_end; ++b) {
        if (skip != nullptr && skip[b] != 0) continue;
        ++nq;
        const int j0 = b * 32;
        const __m512 h0 = _mm512_loadu_ps(h + j0), h1 = _mm512_loadu_ps(h + j0 + 16);
        const __m512 l0 = _mm512_loadu_ps(hl + j0), l1 = _mm512_loadu_ps(hl + j0 + 16);
        const __m512 u0 = _mm512_loadu_ps(hh + j0), u1 = _mm512_loadu_ps(hh + j0 + 16);
        auto ne = [](__m512 x, __m512 y) { return _mm512_cmpneq_epi32_mask(_mm512_castps_si512(x), _mm512_castps_si512(y)); };
        const __mmask16 a0 = ne(h0, l0) | ne(h0, u0), a1 = ne(h1, l1) | ne(h1, u1);   // bitwise: a value that differs
        if ((a0 | a1) == 0) { quant_block(h + j0, o + (size_t) b * 34); continue; }
        ++checks;
        // the scale from the smallest and the largest possible amax must agree, and every value's int8 under it for all candidates
        const __m512 ah0 = _mm512_abs_ps(h0), ah1 = _mm512_abs_ps(h1), al0 = _mm512_abs_ps(l0), al1 = _mm512_abs_ps(l1);
        const __m512 au0 = _mm512_abs_ps(u0), au1 = _mm512_abs_ps(u1);
        const float amin = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_min_ps(ah0, _mm512_min_ps(al0, au0)),
                                                              _mm512_min_ps(ah1, _mm512_min_ps(al1, au1))));
        const float amaxc = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_max_ps(ah0, _mm512_max_ps(al0, au0)),
                                                               _mm512_max_ps(ah1, _mm512_max_ps(al1, au1))));
        auto dof = [](float am) { float d = am / 127.0f; if (std::fabs(d) > 65504.0f) d = std::copysign(65504.0f, d); return d; };
        bool resolve_all = fbits(dof(amin)) != fbits(dof(amaxc)) || amin == 0.0f;
        if (!resolve_all) {
            const __m512 dv = _mm512_set1_ps(dof(amin));
            auto q = [&](__m512 v) { return _mm512_min_ps(lim, _mm512_max_ps(nlim, roundf16(_mm512_div_ps(v, dv)))); };
            const __m512 q0 = q(h0), q1 = q(h1);
            resolve_all = (ne(q0, q(l0)) | ne(q0, q(u0)) | ne(q1, q(l1)) | ne(q1, q(u1))) != 0;
        }
        if (!resolve_all) { quant_block(h + j0, o + (size_t) b * 34); continue; }
        // The table decides only what can change the bytes (exact: a block's bytes are its scale d and each value's int8):
        // (1) the values that can be the block's amax (some candidate >= amin: the amax is one of them, as the value that
        // sets amin is among them and every other value stays below amin) -> d; (2) any other ambiguous value only if its
        // int8 under that d differs between its candidates.
        const uint64_t r0c = __rdtsc(); ++nres;
        // vector form (same arithmetic as quant_block: IEEE divide, roundf, clamp); max_ps(NaN-candidate, x) keeps x, as fmax
        alignas(64) float x[32];
        _mm512_store_ps(x, h0); _mm512_store_ps(x + 16, h1);
        auto pick = [&](int j) {
            ++lookups;
            const int8_t dl = table_delta(tt[j0 + j]);
            x[j] = dl == 0 ? h[j0 + j] : dl > 0 ? hh[j0 + j] : hl[j0 + j];
        };
        const __m512 top0 = _mm512_max_ps(au0, _mm512_max_ps(al0, ah0)), top1 = _mm512_max_ps(au1, _mm512_max_ps(al1, ah1));
        const __m512 vamin = _mm512_set1_ps(amin);
        const __mmask16 A0 = _mm512_cmp_ps_mask(top0, vamin, _CMP_GE_OQ), A1 = _mm512_cmp_ps_mask(top1, vamin, _CMP_GE_OQ);
        const uint32_t amb = (uint32_t) a0 | ((uint32_t) a1 << 16), Am = (uint32_t) A0 | ((uint32_t) A1 << 16);
        for (uint32_t m = amb & Am; m != 0; m &= m - 1) pick(__builtin_ctz(m));
        const __m512 x0 = _mm512_load_ps(x), x1 = _mm512_load_ps(x + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_maskz_mov_ps(A0, _mm512_abs_ps(x0)),
                                                               _mm512_maskz_mov_ps(A1, _mm512_abs_ps(x1))));
        if (amax != 0.0f) {
            const __m512 dv = _mm512_set1_ps(dof(amax));
            auto q = [&](__m512 v) { return _mm512_min_ps(lim, _mm512_max_ps(nlim, roundf16(_mm512_div_ps(v, dv)))); };
            const __m512 qh0 = q(h0), qh1 = q(h1);
            const uint32_t fl = (uint32_t) (ne(qh0, q(l0)) | ne(qh0, q(u0))) | ((uint32_t) (ne(qh1, q(l1)) | ne(qh1, q(u1))) << 16);
            for (uint32_t m = fl & amb & ~Am; m != 0; m &= m - 1) pick(__builtin_ctz(m));
        }
        cres += __rdtsc() - r0c;
        quant_block(x, o + (size_t) b * 34);
    }
    if (nq == 0) return;
    g_elems += (uint64_t) nq * 32; g_checks += checks; g_lookups += lookups;
    g_cyc += __rdtsc() - c0; g_cyc_res += cres; g_nres += nres;
}

void q8g_quant_h(const float* h, const float* hl, const float* hh, const float* tt, void* dst, int n, const uint8_t* skip) {
    q8g_quant_h_blocks(h, hl, hh, tt, dst, 0, n / 32, skip);
}
#if defined(_WIN32)
std::string q8g_load_table(const std::string& path, bool) { return "not on Windows: " + path; }   // (as with no table: the caller goes on without it)
#else
std::string q8g_load_table(const std::string& path, bool check_format) {
    if (g_tab.ready) return "";
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return "cannot open " + path;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size % 5 != 0 || st.st_size == 0) { ::close(fd); return "bad size " + path; }
    void* m = ::mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) return "mmap failed " + path;
    g_tab.rec = (const uint8_t*) m; g_tab.n = (size_t) st.st_size / 5; g_tab.bytes = (size_t) st.st_size;
    if (check_format) {   // the first start on a new table: ascending keys, deltas +-1 (a stamp skips this later)
        for (size_t i = 0; i < g_tab.n; ++i) {
            const int8_t d = (int8_t) g_tab.rec[5 * i + 4];
            if ((i > 0 && rec_key(i) <= rec_key(i - 1)) || (d != 1 && d != -1)) {
                ::munmap(m, g_tab.bytes); g_tab = Table{};
                return "table malformed at record " + std::to_string(i) + " " + path;
            }
        }
    }
    // the bucket index: <path>.idx when it fits this table (rebuilt on the first check of a table), else built and written
    const std::string ip = path + ".idx";
    const size_t ib = kIdxN * sizeof(uint32_t);
    if (!check_format) {
        const int fi = ::open(ip.c_str(), O_RDONLY);
        struct stat si{};
        if (fi >= 0 && ::fstat(fi, &si) == 0 && (size_t) si.st_size == ib) {
            void* mi = ::mmap(nullptr, ib, PROT_READ, MAP_SHARED, fi, 0);
            if (mi != MAP_FAILED) {
                const uint32_t* x = (const uint32_t*) mi;
                // of THIS table: every 4099th bucket starts where the table says (another table can have as many records)
                bool fits = x[0] == 0 && x[kIdxN - 1] == (uint32_t) g_tab.n;
                for (size_t b = 1; fits && b + 1 < kIdxN; b += 4099)
                    fits = x[b] <= g_tab.n && (x[b] == g_tab.n || (rec_key(x[b]) >> kIdxShift) >= b) &&
                           (x[b] == 0 || (rec_key(x[b] - 1) >> kIdxShift) < b);
                if (fits) { g_tab.idx = x; g_tab.idx_mapped = true; }
                else ::munmap(mi, ib);
            }
        }
        if (fi >= 0) ::close(fi);
    }
    if (g_tab.idx == nullptr) {
        uint32_t* x = new uint32_t[kIdxN];
        size_t i = 0;
        for (size_t b = 0; b + 1 < kIdxN; ++b) {   // x[b] = the first record whose key >> shift >= b
            while (i < g_tab.n && (rec_key(i) >> kIdxShift) < b) ++i;
            x[b] = (uint32_t) i;
        }
        x[kIdxN - 1] = (uint32_t) g_tab.n;
        g_tab.idx = x;
        const std::string tmp = ip + ".tmp" + std::to_string((long) ::getpid());
        const int fo = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        bool ok = fo >= 0 && ::write(fo, x, ib) == (ssize_t) ib;
        if (fo >= 0) ok = (::close(fo) == 0) && ok;
        if (ok) ok = ::rename(tmp.c_str(), ip.c_str()) == 0;
        if (!ok) ::unlink(tmp.c_str());
    }
    g_tab.ready = true;
    return "";
}
#endif
bool q8g_table_ready() { return g_tab.ready; }
static bool g_active = false;
void q8g_set_active(bool on) { g_active = on && g_tab.ready; }
bool q8g_active() { return g_active; }
void q8g_stats(uint64_t& e, uint64_t& c, uint64_t& l) { e = g_elems; c = g_checks; l = g_lookups; }
void q8g_prof(uint64_t& cyc, uint64_t& cyc_res, uint64_t& nres) { cyc = g_cyc; cyc_res = g_cyc_res; nres = g_nres; }

}  // namespace strata::kernels::cpu
