// [claude 12-28] a GGUF's Q6_K up projection read as stored (IQ4_XS keeps hc_attn_up / hc_ffn_up so), no int8 copy requantized from it.
// A row is LR = 256 values = one Q6_K superblock: value = d x scales[i / 16] x (q - 32), q 6 bits; 210 bytes.  The same bits, moved
// (hc_x6_pack, checked by hc_x6_unpack at load):
//   P [rows][16 groups of 16 values][3 dwords]: a byte's high six bits are one value, v = q - 32 as 4 v, byte b of dword h: value 4 h + b;
//     the low two bits of the three dwords' bytes b are value 12 + b (bits 0-1, 2-3, 4-5 of q ^ 32)
//   S [rows][16] the int8 scales;  D [rows] the fp16 d
// so a thread of a quarter loads 48 bytes for its 64 weights, a matrix-core lane 48 for its row's 64, and nobody loads what another uses.
// Decoded to int8 = 4 (q - 32) (nine operations for 16 values, d / 4 takes the 4 back); 16 products and two scales add up to less than 2^26 with
// two zero bits below: exact in float.  The weights are the file's own; only the activation is rounded, as for Q8_0.
#pragma once
constexpr size_t kX6P = 192;
__device__ __forceinline__ uint32_t x6_bfi(uint32_t m, uint32_t x, uint32_t y) { return (m & x) | (~m & y); }
__device__ __forceinline__ uint32_t x6_last(uint32_t a, uint32_t b, uint32_t c) { return x6_bfi(0x3c3c3c3cu, x6_bfi(0x0c0c0c0cu, a << 2, b << 4), c << 6) & 0xfcfcfcfcu; }
constexpr uint32_t kX6V = 0xfcfcfcfcu;
struct X6View { const uint8_t* p; const uint32_t* s; const uint16_t* d; };
__device__ __forceinline__ X6View x6_view(const int8_t* x, size_t rows) {
    const uint8_t* const p = reinterpret_cast<const uint8_t*>(x);
    return {p, reinterpret_cast<const uint32_t*>(p + rows * kX6P), reinterpret_cast<const uint16_t*>(p + rows * (kX6P + 16))};
}
/// Quarter q of a row into the first six of w's eight words; its four scales and d.
template <bool NT = true>
__device__ __forceinline__ void x6_load(const X6View& v, size_t row, int q, uint2 (&w)[8], uint32_t& s, uint32_t& d) {
    const uint4* const a = reinterpret_cast<const uint4*>(v.p + row * kX6P + 48 * q);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
        const uint4 t = NT ? ntload(a + u) : a[u];
        w[2 * u] = make_uint2(t.x, t.y);
        w[2 * u + 1] = make_uint2(t.z, t.w);
    }
    s = v.s[row * 4 + q];
    d = v.d[row];
}
/// In place: the quarter's 64 weights as int8, in order.
__device__ __forceinline__ void x6_open(uint2 (&w)[8]) {
#pragma unroll
    for (int g = 3; g >= 0; --g) {   // (from the end: group g's three dwords lie before its four)
        uint32_t d[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) { const int k = 3 * g + i; d[i] = (k & 1) ? w[k >> 1].y : w[k >> 1].x; }
        w[2 * g] = make_uint2(d[0] & kX6V, d[1] & kX6V);
        w[2 * g + 1] = make_uint2(d[2] & kX6V, x6_last(d[0], d[1], d[2]));
    }
}
__device__ __forceinline__ int x6_scale(uint32_t s, int i) { return (int) (int8_t) (s >> (8 * i)); }
/// Two sums of 16 under their scales (each below 2^19, the scales 8 bits).
__device__ __forceinline__ int x6_join(int s0, int a, int s1, int b) { return __mul24(s0, a) + __mul24(s1, b); }
// The matrix cores' form (rdna_gr_once*): lanes r and 16 + r hold row r; a group's four words are the operand's row.
typedef int x6v4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void x6_load16(const X6View& v, size_t row, x6v4 (&w)[4][3]) {
    const uint8_t* const a = v.p + row * kX6P;
#pragma unroll
    for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int i = 0; i < 3; ++i) w[q][i] = __builtin_nontemporal_load(reinterpret_cast<const x6v4*>(a + 48 * q + 16 * i));
}
/// 32-value group u's half p.
__device__ __forceinline__ x6v4 x6_open16(const x6v4 (&w)[4][3], int u, int p) {
    const int k = 3 * ((u & 1) * 2 + p);
    const uint32_t a = (uint32_t) w[u >> 1][k >> 2][k & 3], b = (uint32_t) w[u >> 1][(k + 1) >> 2][(k + 1) & 3], c = (uint32_t) w[u >> 1][(k + 2) >> 2][(k + 2) & 3];
    return x6v4{(int) (a & kX6V), (int) (b & kX6V), (int) (c & kX6V), (int) x6_last(a, b, c)};
}
/// Row r's word (lanes r and 16 + r) -> rows 2 i + hi in every lane (go_scale's exchange).
__device__ __forceinline__ void x6_rows(uint32_t v, int hi, uint32_t (&o)[8]) {
    const uint32_t t = (uint32_t) __builtin_amdgcn_permlane16(0, (int) v, 0x87654321, 0x0fedcba9, false, false), x = hi ? t : v;
#define X6_SH(R) (uint32_t) __builtin_amdgcn_update_dpp(0, (int) x, 0x150 + R, 0xf, 0xf, true)
    o[0] = X6_SH(0); o[1] = X6_SH(2); o[2] = X6_SH(4); o[3] = X6_SH(6); o[4] = X6_SH(8); o[5] = X6_SH(10); o[6] = X6_SH(12); o[7] = X6_SH(14);
#undef X6_SH
}
