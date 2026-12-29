// include/strata/kernels/fused_gr.hpp - plan v0.3 P3: the hyper-connection read in TWO kernels, with the
// previous half's write folded in.
//
// The native path spends six kernels per `gr_read` (norm, down MMVF, silu, up MMVF, gate+mean, inject MMVF) and
// one per `gr_write`, 96 + 96 times per token, and its up projection (10240 rows of 320) runs one 160-thread
// block per row: 20.6 us for 6.5 MB.  Here:
//
//   fused_gr_down : R' = R + bo_prev * 2 sigmoid(inj_prev / hc)  (only when `apply`, computed on the fly)
//                   rs[c] = rsqrt(mean(R'[c]^2) + eps),  xn = R' * w_norm * rs
//                   lo[k] = silu((w_down[k] . xn) / hc)          k < hc_lr
//                   inject[c] = w_inject[c] . xn                 when w_inject is given
//   fused_gr_up   : R <- R' in place for this block's columns (when `apply`)
//                   mixed[d] = mean_c  xn[c,d] * sigmoid(w_up[c*n_embd + d] . lo)
//
// FP32 activations and BF16 weights, like the native MMVF contract; the summation order differs from it (G-C
// judges the result).  Geometry is the artifact's: n_embd 2560, hc 4, hc_lr 320.  `inj_prev` and `inject_out`
// must be different buffers (every block reads the former while one block writes the latter).
#pragma once

#include <cstdint>

namespace strata::kernels {

struct FusedGrArgs {
    const float* R = nullptr;          ///< (hc, n_embd), read by `down`; `up` updates it in place when apply
    float* R_out = nullptr;            ///< == R for the in-place update
    bool apply = false;                ///< fold the previous half's gr_write
#if __has_include("strata/core/geometry_selected.hpp")
    int up_bits = 0;                   ///< [claude 12-28] r8_up holds a GGUF's own matrix: 6 = Q6_K (rdna_gr_x6.cuh), 4 = Q4_K (rdna_gr_x4.cuh); 0 = int8 + fp16 scales
    bool f32_act = false;              ///< [claude 12-28] r8_down / r8_up against the float activation (the last mixer: nothing rounded), not its int8 image
    bool q8_inj = false;               ///< [claude 12-28] w_inject holds a GGUF's Q8_0 rows (int8 [hc][hc*n_embd] + fp16 scales, r8_down's layout), not BF16
#endif
    const float* bo_prev = nullptr;    ///< that half's block output, n_embd
    const float* inj_prev = nullptr;   ///< that half's injection, hc
    const float* w_norm = nullptr;     ///< (hc * n_embd) f32
    const uint16_t* w_down = nullptr;  ///< bf16 [hc_lr][hc*n_embd]
    const uint16_t* w_up = nullptr;    ///< bf16 [hc*n_embd][hc_lr]
    const uint16_t* w_inject = nullptr;///< bf16 [hc][hc*n_embd], or null (the final mixer)
    float eps = 1e-6f;
    float* lo = nullptr;               ///< workspace, hc_lr floats
    float* rs = nullptr;               ///< workspace, hc floats
    float* inject_out = nullptr;       ///< hc floats (when w_inject)
    float* mixed = nullptr;            ///< n_embd
    /// S23 experiment (STRATA_HC_Q8=1): the GGUF's Q8_0 projections (null: the BF16 ones above); fused_gr_read_multi
    /// only
    const uint8_t* q8_down = nullptr;  ///< Q8_0 [hc_lr][hc*n_embd]
    const uint8_t* q8_up = nullptr;    ///< Q8_0 [hc*n_embd][hc_lr]
    const uint8_t* q8_inject = nullptr;///< Q8_0 [hc][hc*n_embd]
    /// S26 STRATA_QFUSE=1 (fused_gr_read_multi, the default and Q8_0 reads): also write `mixed`'s q8_1 image here (the
    /// bytes native_quantize_q8_1 would write); q8_cnt = n_embd / 32 zeroed counters owned by the caller (token 0's)
    uint8_t* q8_mixed = nullptr;
    unsigned* q8_cnt = nullptr;
    const int8_t* r8_down = nullptr;   ///< STRATA_GR_RDNA_Q8: int8 [hc_lr][hc*n_embd] + fp16 scales (rdna_gr.cu layout)
    const int8_t* r8_up = nullptr;     ///< int8 [hc*n_embd][hc_lr] + fp16 scales
    /// STRATA_HC_Q8: non-null when w_down / w_up hold int8 codes (same [row][col] layout) with one fp32 scale per
    /// 32 contiguous values here ([row][col / 32]).  w_inject stays bf16.
    const float* s_down = nullptr;
    const float* s_up = nullptr;
};

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);
/// STRATA_HC_Q8: n int8 codes with one fp32 scale per 32 -> bf16 (the prompt path's GEMMs take bf16).
void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream);
void fused_gr_read(const FusedGrArgs& a, void* stream);
/// STRATA_HC_Q8 on a bf16 pack: `out` (n_blocks * 34 bytes) = the Q8_0 blocks (fp16 d = amax / 127, round(x / d), ggml's
/// reference rounding) of `n_blocks * 32` bf16 values on the device.
/// The inverse for a path with no Q8 kernel: bf16 (round to nearest even) of d * q for `n_blocks` Q8_0 blocks.
void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream);
void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream);

#if __has_include("strata/core/geometry_selected.hpp")
struct TpXArgs;
/// [claude 12-24] the next fused_gr_read_multi of this thread takes in an all-reduce this card has only sent (mode 1): `mine` holds its
/// own sums of the rows' bo_prev (row t at bo_prev = mine + t * n_embd), n floats, tx the exchange (my_inbox, my_flag, epoch, rank).  The
/// 9..16-row read loads its weights first, then waits for the peer and adds as it reads; every other form is preceded by a kernel that
/// waits and adds.  The same bits as an all-reduce before it (`mine` itself may keep the partial sums).
void gr_receive_attach(float* mine, long long n, const TpXArgs& tx);
bool gr_receive_pending();
void gr_receive_drop();
/// wait and add now, when one is attached (a reader other than the mixer read comes next)
void gr_receive_settle(void* stream);
#endif

/// Plan v0.3 P6: the same read for up to 8 tokens that share the weights (a verify window): the weights are read
/// once for all of them.  `a[t]` is token t's arguments (its own R, pending write, lo, rs, inject, mixed; the four
/// weight pointers and eps must be the same for every t); `xn_scratch` is n_tok * hc * n_embd floats.  Every
/// token's outputs are bitwise `fused_gr_read(a[t])`.
constexpr int kFusedGrMaxT = 8;
/// Returns true when it also wrote the q8_1 images (every token's q8_mixed set and this read supports it).
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

/// The bench only: the AMD latency-hidden kernels on (1) or off (0); -1 = STRATA_GR_FAST.
bool rdna_gr_enabled();
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-15] STRATA_GR_WIDE=1: a 9..16-row hc read in one rdna_gr_fused2 pass (the production fused path only);
/// false = not taken. The q8_1 image is never written (the caller quantizes), as with the sliced read.
bool rdna_gr_read_wide(const FusedGrArgs* a, int n_tok, float* scratch, void* stream);
const void* rdna_gr_barrier_words(int dev);   // [claude 12-24] a card's grid barrier counters (16 words; null: none)
bool rdna_gr_wide_q8();   // [claude 12-19] the last rdna_gr_read_wide that ran wrote the rows' q8_1 images (the half path)
bool rdna_gr_read_once32(const FusedGrArgs* a, int n_tok, void* stream);   // [claude 12-24] 17..32 rows in one launch (rdna_gr_once32.cuh); false = not taken
#endif
bool rdna_r8_scratch_init(long long elems);
#if __has_include("strata/core/geometry_selected.hpp")
bool rdna_r8_scratch_role(int role, long long elems);   // [claude 12-28] roles 2 inject, 3 alpha, 4 beta: their images' buffers, made at load
#endif
/// a BF16 image of an hc_r8 matrix (rows x cols, row-major as stored) in this device's scratch for `role` (0 down, 1 up)
const uint16_t* rdna_r8_to_bf16(const int8_t* r8, long long rows, long long cols, int role, void* stream);
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-28] a GGUF's Q6_K up projection (rows of 256: one superblock each) in rdna_gr_x6.cuh's layout, its bits moved and nothing else;
/// unpack gives the file's bytes back (the loader compares them); the same BF16 image as above for the prompt path.
size_t hc_x6_bytes(size_t rows);
void hc_x6_pack(const uint8_t* src, size_t rows, uint8_t* out);
void hc_x6_unpack(const uint8_t* in, size_t rows, uint8_t* src);
const uint16_t* rdna_x6_to_bf16(const int8_t* x6, long long rows, int role, void* stream);
size_t hc_x4_bytes(size_t rows);   // the same for Q4_K (rdna_gr_x4.cuh)
void hc_x4_pack(const uint8_t* src, size_t rows, uint8_t* out);
void hc_x4_unpack(const uint8_t* in, size_t rows, uint8_t* src);
const uint16_t* rdna_x4_to_bf16(const int8_t* x4, long long rows, int role, void* stream);
#endif
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

void fused_gr_set_fast(int on);
/// The multi read's variants (#315; not main's opt-in STRATA_GR_V3 read, which sums in another order), all computing
/// every output with the plain read's operations in its order, so bitwise the plain read's and the single-token
/// read's: plain (0.1.31's default: the norm one block per token, the down projection on 41 blocks), split (the norm
/// one block per token and stream, then the plain down projection) and staged (split's norm, and the down
/// projection's activations staged ahead by cp.async, two half-stream tiles in flight, bank-conflict-free).
/// `fused_gr_check` runs all of them and the single-token read on the current card with random weights and inputs
/// (1..8 tokens, with and without the pending write) and from then on uses there the newest one that agrees with the
/// plain read bit for bit; STRATA_HC_SPLIT=0 keeps the plain read, =1 stops at split.  It runs once per card
/// (Verifier::init calls it) and prints which one runs.  On a card it has not checked, `fused_gr_variant` is the
/// plain read unless STRATA_HC_SPLIT=1 or 2 names a variant.
void fused_gr_check();
int fused_gr_variant();

/// Opt-in STRATA_HC_PERSIST=1 (HIP): the multi read as one persistent kernel (80 resident blocks, the down projection
/// split by column slices, two grid barriers).  Another summation order (not bitwise).
/// `fused_gr_persist_init` checks residency and the result against the default read once per card (Verifier::init);
/// `fused_gr_read_persist` returns false when it did not run (off, too many tokens, a Q8 / QFUSE read) - then the caller
/// runs `fused_gr_read_multi`.  Only for reads on a stream no other persistent read runs on concurrently (the verifier's).
void fused_gr_persist_init();
bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream);

}  // namespace strata::kernels
