// include/strata/kernels/dflash2.hpp - the small kernels of the DFlash2 drafter (core/dflash2.hpp) for Qwen3.8-Flash-Next.
//
// The drafter's matrices run through the engine's multi-column MMVQ (native_q8_0_mmvq); what is here is everything between
// them: the grouped dynamic 2-tap convolution, the per-head RMS norm + rotary rotation, the windowed non-causal attention over a
// K/V ring, the top-16 selection over the head's logits and the selector's left-to-right walk.  All launches are asynchronous on
// the given stream, allocate nothing and are graph-capturable.  Layouts are row-major f32 unless noted.
#pragma once

#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;            ///< block rows (the anchor + 7 masks) and the most context rows one update takes
constexpr int kDf2Kv = 8;              ///< K/V heads
constexpr int kDf2Gqa = 4;             ///< query heads per K/V head
constexpr int kDf2Hd = 128;            ///< head dim
constexpr int kDf2Chunk = 128;         ///< keys per attention block
constexpr int kDf2MaxChunks = 17;      ///< ceil((2047 context keys + 8 block keys) / kDf2Chunk)
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;      ///< partial top-k blocks per row (a block holds at most 4096 logits)

/// out[b][c] = sum_{o < 2, b - o >= 0} (base[o][c] + dyn[b * dyn_stride + o * groups + c / group]) * x[(b - o) * H + c]  (+ resid[b][c] when
/// resid != null; out may equal resid).  x is [rows][H]; base is [2][H]; `dyn` points at this convolution's [2][groups] slice of row 0.
void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H,
              int group, void* stream);

/// table[r][0][i], table[r][1][i] = cos, sin of pos[r] * theta^(-2 i / 128) for i < 64 (the angle reduced in double first, so a large
/// position keeps its precision under fast math).  table: [rows][2][64].
void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream);

/// Per (row, head): out = rope(rmsnorm(in) * gamma).  `in` rows are `in_stride` floats apart (heads * 128 contiguous per row).  The
/// rotation is the neox/rotate_half one over the whole head dim with row r's entry of `rope_table` (null: the norm only).  The result of row r goes to
/// out + slot(r) * heads * 128 with slot(r) = (slot_mod > 0 ? pos[r] % slot_mod : r).  `rope` false: the norm only.
void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream);

/// out[slot(r)][c] = in[r][c], slot as above (the value half of the ring write).
void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream);

/// Attention of the block's 8 query rows (q: [8][32][128], already normed and rotated) over the context ring (kring, vring:
/// head-major [8][ring_slots][128]) and the block's own keys (kblk, vblk: [8][8][128]).  Row i at position s + i sees context position j when
/// s + i - j < window (j in [max(0, s - window + 1), s - 1], slot j % ring_slots) and every block key.  `s` is read from *anchor_pos
/// on the device.  Partials in `part` ([kDf2MaxChunks][8][32][130] floats) are combined and the 8 output rows (4096 wide) written planar-quantized to xq / xd.
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream);

/// [claude] df2q4: df2_attention for a drafter of `kv_heads` K/V heads with `gqa` query heads each: q [8][kv_heads * gqa][128], kblk / vblk
/// [8][kv_heads][128], the rings head-major [kv_heads][ring_slots][128]; the output rows are kv_heads * gqa * 128 wide.  A block of the kernel
/// still takes 32 queries of one K/V head (one key tile shared by them); a K/V head with more than 32 queries (gqa * 8 rows) is split over
/// gqa * 8 / 32 blocks.  part: kDf2MaxChunks x (kv_heads * gqa * 8) x 130 floats.
///   (8, 4)  Qwen3.8-Flash-Next's drafter: exactly df2_attention (the same kernels, the same launch).
///   (2, 8)  Qwen4-35B-A3B's drafter (RadixArk/Qwen4-35B-A3B-Dflash2: 16 heads, 2 K/V heads, 64 queries per K/V head = 2 blocks): compiled
///           only into a build whose geometry is not Flash-Next's (-DSTRATA_GEOMETRY=q4_lite), so the default build's code objects are unchanged.
/// df2_attention_supported says whether this build has the pair; df2_attention_gqa throws for one it does not have.
bool df2_attention_supported(int kv_heads, int gqa);
void df2_attention_gqa(int kv_heads, int gqa, const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                       const int32_t* anchor_pos, int ring_slots, int window, float* part, void* xq, float* xd, void* stream);
/// [claude 12-18] the (2, 8) attention of n batched slots in one launch pair (STRATA_DF2_ATTN_Z=0: off); false: not taken, run it per slot
bool df2_attention_qwen4_many(int n, const float* q, long long q_st, const float* const* kring, const float* const* vring, const float* kblk,
                              const float* vblk, long long kv_st, const int32_t* const* anchor, int ring_slots, float* const* part, void* xq, long long xq_st, float* xd,
                              long long xd_st, void* stream);
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-22] the same with every group's ring addresses read on the device: rings[g] its keys, rings[8 + g] its values (this layer);
/// anchor + 32 g its position words, part[g] scratch.  One captured launch serves any drafting slots.
bool df2_attention_qwen4_rings(int n, const float* q, long long q_st, const unsigned long long* rings, const float* kblk, const float* vblk, long long kv_st,
                               const int32_t* anchor, int ring_slots, float* const* part, void* xq, long long xq_st, float* xd, long long xd_st, void* stream, int block_rows = kDf2Rows);
#endif

/// The Q8 GEMM the drafter's matrices run on.  A weight matrix is TILED (see the layout note in dflash2.cu; df2_q8_tile makes it from GGUF Q8_0 blocks):
/// the int8 plane at `w` (n_out * n_in bytes) then the fp16 scale plane.  Activations are planar (df2_quant_rows and the fused quantizers below):
/// xq is int8 [col][n_in] (8 columns of n_in bytes), xd float [col][n_in / 32].  Up to 3 matrices that share the input run in one launch; y (matrix i)
/// is [ncols][n_out].  n_in a multiple of 512, n_out of 16, ncols 1..8 (the other columns of xq are read and dropped).
/// Bench only: pick a GEMM kernel variant (0 = the default).
void df2_gemm_variant(int v);
/// Bench only: attention variants (bit 0 skips Q K^T, bit 1 skips P V).
void df2_attention_variant(int v);
struct Df2Mat { const void* w; float* y; int n_out; };
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);
/// Planar quantization of rows x[ncols][K].
void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream);
/// RMS norm (weights gamma) of `rows` rows of N, written to xn (optional) and quantized.
void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream);
/// df2_conv without residual, then quantized.
void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream
#if __has_include("strata/core/geometry_selected.hpp")
                    , int slot_rows = kDf2Rows   // [claude 12-23] rows a slot when several slots' rows are in one launch
#endif
                    );
/// silu(gate) * up of `rows` rows of I, quantized.
void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream);
/// GGUF Q8_0 blocks (34 bytes) of a matrix with rows of n_in -> the tiled qs plane and the tiled d plane (count = rows * n_in / 32 blocks).
void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);

/// h += conv(x) (the finish convolution with the residual), then the RMS norm of the new h (weights gamma) -> xn (optional) and the planar quantization.
/// rows <= 8, H <= 3072 (H a multiple of 32).
void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream
#if __has_include("strata/core/geometry_selected.hpp")
                    , int slot_rows = kDf2Rows   // [claude 12-23] rows a slot when several slots' rows are in one launch
#endif
                    );
/// The block's q (q_heads x 128) and k (k_heads x 128) per row: RMS norm and rope with the table of the block's positions -> qo, ko (row-major).
void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream);
/// The context update's write: K (norm + rope) and V of `rows` rows into the head-major rings at slot pos[r] % slots.
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream);

/// Top-16 per row of logits [rows][n] (value-descending; ties to the lower index).  idx_map (optional) maps a column to a token id.
/// scratch: rows * kDf2TopBlocks * 16 * 2 words.  Outputs val[rows][16] and tok[rows][16].  n <= 4096 * kDf2TopBlocks.
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream);

#if __has_include("strata/core/geometry_selected.hpp")
/// [claude] q4tp2 (selected-geometry builds only): the draft head split over a tensor-parallel pair.  df2_topk's first pass over the
/// blocks [blk0, blk0 + nblk) of a row of n logits (kDf2TopBlocks blocks of ceil(n / kDf2TopBlocks)); the logits of row r start at
/// logits + r * ld and hold columns from blk0's first on.  The partials go to `scratch` in df2_topk's layout (values, then global indices).
void df2_topk_part_range(const float* logits, int64_t ld, int n, int blk0, int nblk, int rows, uint32_t* scratch, void* stream);
/// df2_topk's merge over the partials of blocks [0, split) in scratch_a and [split, kDf2TopBlocks) in scratch_b (may be mapped host
/// memory): the same picks as df2_topk over the whole row.
void df2_topk_merge2(const uint32_t* scratch_a, const uint32_t* scratch_b, int split, const int32_t* idx_map, int rows, float* val, int32_t* tok,
                     void* stream);

/// [claude] q4dfuse (selected-geometry builds only): a drafter GEMM (df2_gemm's arithmetic) and the elementwise step after it in one
/// launch, bitwise the separate launches.  The GEMM reads xq_in / xd_in (planar, 8 columns unless noted); the step writes xq / xd, which
/// must not overlap xq_in / xd_in.  `cnt`: launch-private counters, zero before the launch and zero after it (a K/V head or quant block each).
bool df2_fused_supported(int n_in, int H, int group, int I);
/// akp / mkp (n_out = 4 * H / group: [2 taps][groups] prepare, then finish) -> m.y, then df2_conv_quant(x, m.y, 4 * H / group, base, 8, H, group).
void df2_gemm_conv_quant(const Df2Mat& m, const void* xq_in, const float* xd_in, int n_in, const float* x, const float* base, int H, int group, void* xq,
                         float* xd, void* stream);
/// gate, up (n_out I each) -> gate.y / up.y, then df2_swiglu_quant(gate.y, up.y, 8, I).  cnt: I / 32 words.
void df2_gemm_swiglu_quant(const Df2Mat& gate, const Df2Mat& up, const void* xq_in, const float* xd_in, int n_in, uint32_t* cnt, void* xq, float* xd,
                           void* stream);
/// q, k, v -> their y, then df2_norm_rope_qk(q.y, k.y, gq, gk, table, qo, ko, 8, q heads, k heads).  cnt: q heads + k heads words.
void df2_gemm_qkv_norm_rope(const Df2Mat& q, const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, const float* gq, const float* gk,
                            const float* table, float* qo, float* ko, float eps, uint32_t* cnt, void* stream);
/// The context's k, v (ncols columns) -> their y, then df2_kv_ring(k.y, v.y, gk, pos, table, kring, vring, slots, ncols, heads).  cnt: heads words.
void df2_gemm_kv_ring(const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, int ncols, const float* gk, const int32_t* pos,
                      const float* table, float* kring, float* vring, int slots, float eps, uint32_t* cnt, void* stream);
#endif

/// The candidate selector's walk: for row i = 0..rows-1 the 16 candidates' scores are unary[i][j] + dot(succ[tok[i][j]],
/// pred[prev] * hp[i]) over `rank` values (codebooks are bf16 rows of `rank`), the pick is the argmax, prev = the pick.  Writes
/// out_tok[i] and out_prob[i] (the softmax probability of the pick among the 16).  `prev0` is read from *anchor_tok on the device.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream);
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-23] df2_topk + df2_select for a batched round's slots (up to 8) in three launches instead of three a slot; the same values
inline constexpr int kDf2BatchSlots = 16;   ///< [claude 12-23] drafting slots of one batched round (was 8)
struct Df2PickSlots {
    const float* logits[kDf2BatchSlots]; int n[kDf2BatchSlots]; uint32_t* scratch[kDf2BatchSlots]; float* val[kDf2BatchSlots]; int32_t* tok[kDf2BatchSlots];
    const float* hp[kDf2BatchSlots]; const int32_t* anchor[kDf2BatchSlots]; int32_t* out_tok[kDf2BatchSlots]; float* out_prob[kDf2BatchSlots];
    const int32_t* idx_map; const uint16_t* pred_cb; const uint16_t* succ_cb;
    int rank, rows;
    float first_below = 2.0f;         ///< ... taken where the selector's own pick has a smaller probability than this
    const int32_t* first = nullptr;   ///< [claude 12-24] a slot's first draft given (another drafter's; -1: the selector's own): the later ones follow it
};
/// `before_select`: called when the candidates are queued, before the selector (which reads `first`) is
void df2_pick_slots(const Df2PickSlots& z, int slots, void* stream, void (*before_select)(void*) = nullptr, void* arg = nullptr);
/// [claude 12-25] the picks of a round whose head two cards share: each card's partial top-k over its blocks for all slots (slot i's logits at
/// + i * slot_stride, its partials at + i * scratch_stride), then on the head card the merge of both and the selector.  The values of df2_pick_slots
void df2_topk_part_range_slots(const float* logits, int64_t slot_stride, int64_t ld, int n, int blk0, int nblk, int rows, int slots, uint32_t* scratch,
                               int64_t scratch_stride, void* stream);
void df2_pick_slots_split(const Df2PickSlots& z, int slots, const uint32_t* own, int64_t own_stride, const uint32_t* peer, int64_t peer_stride, int split, void* stream,
                          void (*before_select)(void*) = nullptr, void* arg = nullptr);
/// [claude 12-23] the batched round's context rows of all slots together: a row's taps, its position and its slot; `rings`: [slot] keys, [kDf2BatchSlots + slot]
/// values of one layer.  df2_quant_rows / df2_kv_ring, row by row the same values.
struct Df2CtxRow { unsigned long long taps; int32_t pos, slot; };
void df2_quant_rows_at(const Df2CtxRow* rows, int K, int ncols, void* xq, float* xd, void* stream);
void df2_kv_ring_at(const float* kin, const float* vin, const float* gk, const Df2CtxRow* rows, const unsigned long long* rings, const float* table, int slots,
                    int nrows, int heads, float eps, void* stream);
#endif

/// The verify window's tap: out[r][d] = mean over the hc streams c of (R[r][c][d] + bo[r][d] * 2 * sigmoid(inject[r][c] / hc)) - the layer output with
/// its pending FFN write (gr_write) applied, averaged over the streams.  R rows are `R_stride` floats apart, bo rows `bo_stride`, inject rows
/// `inj_stride`, out rows `out_stride`.
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream);

/// out[r][:n_embd] = the mean of the hc streams of row r of R ([rows][hc][n_embd]) written to out + r * out_stride (a tap slot).
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);


#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-15] the Q8_0 draft head over up to 32 q8_1 columns in one pass over its weights.  Columns come in `groups` groups of
/// `cols_per_group` (a batch slot's draft rows): column j of group g reads its q8_1 row at x0 + g * x_group_bytes + j * (n_in / 32)
/// blocks and writes its logits at y0 + g * y_group_bytes (bytes) + j * ld_y floats, rows [0, rows)
void df2_head_wide(const void* w_q80, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_y, int rows,
                   int n_in, int groups, int cols_per_group, void* stream);
/// [claude 12-23] the wide head by its type: Q8_0 (8) or Q6_K (14, gfx11 matrix cores only); _takes: this card can
bool df2_head_wide_takes(int type);
bool df2_head_wide_mixed_t(int type, const void* w, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_part, int rows,
                           int n_in, int groups, int cols_per_group, unsigned full_mask, int64_t ld_full, int rows_part, void* stream);
void df2_head_wide_t(int type, const void* w, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_y, int rows,
                     int n_in, int groups, int cols_per_group, void* stream);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-15] df2_gemm for up to 64 columns in one launch (gfx11 WMMA; the batched drafter round). False: not run (another card)
bool df2_gemm_wide(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);
/// [claude 12-15] the wide head (gfx11 WMMA, one weight pass) over `rows` rows: groups in `full_mask` write all rows at pitch ld_full,
/// the others their first rows_part rows at pitch ld_part.  False: not run (another card / shape)
bool df2_head_wide_mixed(const void* w_q80, const void* x0, int64_t x_group_bytes, float* y0, int64_t y_group_bytes, int64_t ld_part, int rows,
                         int n_in, int groups, int cols_per_group, unsigned full_mask, int64_t ld_full, int rows_part, void* stream);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-19] the draft head's context ring: n (slot, token) pairs (device-readable): each token's row of full_head to its slot's row
/// of head, and vocab[slot] = token
void df2_ring_scatter(const void* full_head, int64_t row_bytes, const int32_t* pairs, int n, void* head, int32_t* vocab, void* stream);
#endif
}  // namespace strata::kernels
