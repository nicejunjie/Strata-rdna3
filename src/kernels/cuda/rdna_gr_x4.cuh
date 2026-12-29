// [claude 12-28] a GGUF's Q4_K up projection read as stored (IQ1_S / IQ2_XXS keep hc_attn_up / hc_ffn_up so), no int8 copy requantized from it.
// A row is LR = 256 values = one Q4_K superblock: value = d x ls[i / 32] x q - dmin x lm[i / 32], q 4 bits, ls / lm 6 bits; 144 bytes.  Moved
// (hc_x4_pack, checked by hc_x4_unpack at load):
//   Q [rows][128] the file's nibbles as they are: bytes 32 c .. 32 c + 31 hold group 2 c in their low halves, 2 c + 1 in their high ones
//   S [rows][8 ls bytes][8 lm bytes], each 0..63;  D [rows][d, dmin] fp16
// so a thread of a quarter (64 values) loads 32 bytes, a matrix-core lane the same, one load for two groups.
// A group's sum is d ls (sum q x) - dmin lm (sum x): sum q x < 32 x 15 x 127 and sum x are integers, x ls / lm exact in 24 bits.  sum x is the
// activation's own (one per token and group), made where the activation is rounded.
#pragma once
constexpr size_t kX4P = 128;
constexpr uint32_t kX4V = 0x0f0f0f0fu;
struct X4View { const uint8_t* p; const uint32_t* s; const uint32_t* d; };
__device__ __forceinline__ X4View x4_view(const int8_t* x, size_t rows) {
    const uint8_t* const p = reinterpret_cast<const uint8_t*>(x);
    return {p, reinterpret_cast<const uint32_t*>(p + rows * kX4P), reinterpret_cast<const uint32_t*>(p + rows * (kX4P + 16))};
}
/// Quarter q of a row (groups 2 q, 2 q + 1): 32 bytes into w[0..3]; s = {ls 2q, ls 2q+1, lm 2q, lm 2q+1} bytes; d = {d, dmin}.
__device__ __forceinline__ void x4_load(const X4View& v, size_t row, int q, uint2 (&w)[8], uint32_t& s, uint32_t& d) {
    const uint2* const a = reinterpret_cast<const uint2*>(v.p + row * kX4P + 32 * q);
#pragma unroll
    for (int u = 0; u < 4; ++u) w[u] = ntload2(a + u);
    const uint32_t l = v.s[row * 4 + (q >> 1)], m = v.s[row * 4 + 2 + (q >> 1)];
    const int sh = 16 * (q & 1);
    s = ((l >> sh) & 0xffffu) | ((m >> sh) << 16);
    d = v.d[row];
}
/// In place: the quarter's 64 weights as int8 0..15, in order.
__device__ __forceinline__ void x4_open(uint2 (&w)[8]) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        w[4 + u] = make_uint2((w[u].x >> 4) & kX4V, (w[u].y >> 4) & kX4V);
        w[u] = make_uint2(w[u].x & kX4V, w[u].y & kX4V);
    }
}
__device__ __forceinline__ int x4_byte(uint32_t s, int i) { return (int) ((s >> (8 * i)) & 0xffu); }
/// One group: `dot` = sum q x, `sx` = sum x, ld the activation's scale.  Every form of the kernel writes it so (the same order, the same bits).
__device__ __forceinline__ float x4_leaf(float d, float dm, int ls, int lm, int dot, int sx, float ld) {
    const float m = dm * (float) __mul24(lm, sx);
    return fmaf(ld, fmaf(d, (float) __mul24(ls, dot), -m), 0.0f);   // (+ 0.0f as in gr_leaf: never contracted into the tree's adds)
}
constexpr uint32_t kX4One = 0x01010101u;
// The matrix cores' form (rdna_gr_once*): lanes r and 16 + r hold row r; chunk c's half p in w[c][p], group 2 c low, 2 c + 1 high.
__device__ __forceinline__ void x4_load16(const X4View& v, size_t row, x6v4 (&w)[4][3]) {
    const uint8_t* const a = v.p + row * kX4P;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int p = 0; p < 2; ++p) w[c][p] = __builtin_nontemporal_load(reinterpret_cast<const x6v4*>(a + 32 * c + 16 * p));
}
__device__ __forceinline__ x6v4 x4_open16(const x6v4 (&w)[4][3], int u, int p) {
    const x6v4 x = w[u >> 1][p];
    x6v4 o;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = (int) (((uint32_t) x[i] >> (4 * (u & 1))) & kX4V);
    return o;
}
