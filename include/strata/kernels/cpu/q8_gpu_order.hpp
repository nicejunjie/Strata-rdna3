// include/strata/kernels/cpu/q8_gpu_order.hpp - [claude 12-16] the CPU pool's Q8_0 expert rows in the GPU's order,
// BITWISE equal to gfx1100's mode-0 decode expert kernels (native_gu_kernel<8> / native_down_kernel<8> +
// swiglu_q8_1_entries_kernel + q8_1_store), so a miss computed on the CPU gives the same reply as a hit
// (results/ms-20261214 STATUS "Q8 reproducibility"; harness q8exact / exp2tab: 0 mismatches).
//   dot  : lane l of 32 takes pieces k = l, l+32, .. (8 values: block k/4, ints 2*(k%4)..+1); per piece
//          dd = d_w * d_x, s = fma(dd, (float) sumi, s); then the lanes v += v[l^16], ^8, ^4, ^2, ^1
//   silu : t = g * -log2(e) (one product), e = v_exp_f32(t) (exp2f_ref + the exception table), q = g / (1 + e), h = u * q
//   quant: amax, d = amax / 127 (clamped to +-65504), q = roundf(x / d) clamped to +-127, stored d = half(d)
// Activations stay in ggml's Q8_0 layout (34-byte blocks: fp16 d, 32 int8) - the pool's buffers are unchanged.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels::cpu {

/// x (n values, n % 32 == 0) -> Q8_0 blocks, the GPU's q8_1_store arithmetic
void q8g_quant(const float* x, void* dst, int n);
/// rows r0..r1 of a Q8_0 matrix (row stride `row_bytes`, n values) . nt Q8_0 activations -> out[t][r] (n % 256 == 0)
void q8g_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1, int type = 8);
/// [claude 12-21] Q6G: type 14 = Q6_K rows (n % 256 == 0) in the GPU's row_dot<14> order, same Q8_0 activations
inline int q8g_type(int gu_type, int d_type) { return gu_type == d_type && (gu_type == 8 || gu_type == 14) ? gu_type : 0; }
/// gate/up rows r0..r1 of a Q8_0 expert -> h[t][r] = silu(g) * u with exp2 = exp2f_ref (flushed), and the two
/// candidates the GPU's exp2 may give instead: hl (one ulp below), hh (above), and t = g * -log2(e) for the table
void q8g_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* h,
                 float* const* hl, float* const* hh, float* const* tt, int r0, int r1, int type = 8);
/// h -> Q8_0 blocks as the GPU's q8_1_store; where a candidate would change an int8 or the block scale, the exception
/// table decides which value the GPU had (needs q8g_table_ready() for such blocks)
// skip (optional, n / 32 bytes): blocks already quantized (non-zero) are left as they are
void q8g_quant_h(const float* h, const float* hl, const float* hh, const float* tt, void* dst, int n, const uint8_t* skip = nullptr);
// blocks [b_begin, b_end) only (a pool worker's whole blocks, right after it computed their rows)
void q8g_quant_h_blocks(const float* h, const float* hl, const float* hh, const float* tt, void* dst, int b_begin, int b_end,
                        const uint8_t* skip = nullptr);

/// The exp2 exception table (x bits ascending u32, then one i8 delta each; written by exp2tab), mapped read-only.
/// Returns "" on success, else why not (the caller keeps the old rows and warns).
std::string q8g_load_table(const std::string& path, bool check_format);
bool q8g_table_ready();
/// v_exp_f32(t) as the GPU computes it (needs the table)
float q8g_gpu_exp2(float t);
/// set once at start-up after the table loaded and every card validated; the pool takes these rows only then
void q8g_set_active(bool on);
bool q8g_active();
/// counters for the log: elements, candidate checks, table lookups
void q8g_stats(uint64_t& elems, uint64_t& checks, uint64_t& lookups);
void q8g_prof(uint64_t& cyc, uint64_t& cyc_res, uint64_t& nres);   // q8g_quant_h TSC cycles: all, the resolve path; blocks resolved

}  // namespace strata::kernels::cpu
