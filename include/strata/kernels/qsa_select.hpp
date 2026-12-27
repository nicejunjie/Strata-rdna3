// include/strata/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On sm_90+
//                      a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// Batch windows: query q's own indexer keys - pooled[q], dead[q] (q < n <= 8).
struct QsaScoreRows {
    const float* pooled[8] = {};
    const float* dead[8] = {};
    int n = 0;
};
/// qsa_block_scores for up to 8 queries of DIFFERENT sequences in one launch (the multi kernel, per query its own
/// keys; the same arithmetic in the same order: bit-identical scores).
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1);   ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)

/// qsa_block_scores for `nq` queries of different slots, query i scoring its own slot's keys (pooled[i], dead[i]; host
/// arrays of device pointers): one launch whose blocks each compute exactly what the single-query call computes.
/// False (nothing launched) where that call would run another kernel (nq > 8, STRATA_SCORES_MULTI=0): loop instead.
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream);
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-24] the single-query scores of up to 32 rows, each with its own slot's keys, in one launch: bit for bit the one-row calls.
inline constexpr int kScoreRowsMax = 32;
/// pages: the keys lie in the shared K/V pool's key arena (`pooled`), block b of row z in arena row pages[z][b]; null: `pooled` is the slot's own array.
bool qsa_block_scores_window(const float* const* pooled, const float* const* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                             int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, const int32_t* const* pages = nullptr);
#endif
/// QSAROWS (docs/QSAROWS.md): block_scores_multi_kernel's scores for a call of up to 4 queries, bit for bit, with the
/// queries in registers and the four heads reduce-scattered (six shuffles instead of twenty a block and query).
/// qsa_block_scores takes it with STRATA_QSA_ROWS=1; false (nothing launched) above 4 queries or on another geometry.
/// For qsa_rows_bench's parity and timing it is callable on its own.
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);

/// [claude 12-27] the prompt path's keys in the shared K/V pool: block b's key lies in row key_page[b] of `pooled` (QsaIndexerBuffers::key_page; null: row b).
/// The selected geometries only.
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_KEYPAGE_ARG , const int32_t* key_page
#define STRATA_KEYPAGE_DEF , const int32_t* key_page = nullptr
#else
#define STRATA_KEYPAGE_ARG
#define STRATA_KEYPAGE_DEF
#endif

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
/// On AMD it is the gfx12 (RDNA4) WMMA kernel (a three-way bf16 split, six products); false on any other AMD target.
/// On CUDA below sm_80 (no TF32 tensor cores) it is an FP32 tiled kernel, also not bitwise, and only with STRATA_SELECT_SIMT=1 (otherwise false).
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks STRATA_KEYPAGE_DEF);

/// The same scores on AMD tensor cores (ROCWMMA 16x16x16, FP16 operands with FP32 accumulation: FP16-level input
/// accuracy and another summation order; the tail block n_bid is still the warp kernel's arithmetic).  HIP/gfx1100
/// only; false (nothing launched) on another geometry, architecture or build, so callers keep their fallbacks.
/// Keys and queries are converted to FP16 per call into an internal scratch - that conversion is part of the arm's
/// cost.  Scores may differ from the warp kernel's by at most the bound recorded in PORTING.md 18:
/// B(qi,b) = 2^-9.5 * S(qi,b) + 8 * 2^-24 * |score|, with S the absolute product sum of the entry.
bool qsa_block_scores_wmma(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
/// [claude] while true (set by the verifier around a long-context graph capture), decode top-k calls take the multi-CTA
/// split kernels (the same ids); see STRATA_TOPK_SPLIT_MIN in verify.hpp
void qsa_topk_split_capture(bool on);
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                   ///< CUDA uses the bound only on sm_75; HIP keeps its existing policy.
                                                   ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (sm_90+, CUDA; S19). qsa_block_topk takes it for calls
/// of up to 16 queries unless STRATA_QSA_CLUSTER=0. False (nothing launched) where it cannot run: HIP, a card or a
/// build below sm_90, or a capacity whose keys do not fit one cluster's shared memory. Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// STRATA_TOPK_OLD=1: the same ids.
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude] q4ctx: > 0 - no uncounted call's query has more blocks than this (the elastic K/V's mapped indexer rows)
void qsa_topk_set_decode_reach(int64_t blocks);
void qsa_topk_set_capture_reach(int64_t cells);   // [claude] q4ctx cycle: a short-window capture's reach (0: off)
/// [claude 12-22] a query below this position fits the small register kernel (33 x 1,024 blocks of 4 cells = 135,168 cells)
constexpr int64_t kTopkSmallCells = 135000;
/// [claude q4reg 12-10] true once a multi-CTA (STRATA_TOPK_SPLIT_MIN) capture's top-k fell back to a kernel the decode reach
/// picks; while false those graphs read no reach (the split kernels size by the capacity), so a grown K/V keeps them
bool qsa_topk_split_used_reach();
/// [claude] qsa-wmma-20261210: STRATA_QSA_SELREC=<dir> - record a prompt select batch (keys, dead, queries, steps, ids) for
/// the standalone scorer harness.  STRATA_QSA_SELREC_MIN_ACTIVE (0), _EVERY (1: every eligible call), _MAX (16) records.
void qsa_selrec(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                int64_t max_blocks, int64_t cap, const int32_t* ids, int64_t active_blocks, void* stream);
/// [claude] qsa-wmma-20261210: the prompt selection (scores + ids) with an exact pre-filter - an fp16 one-product WMMA
/// bound, then the production WMMA scorer's arithmetic on the candidate blocks only and block_topk_kernel's rule over
/// them: the same ids as qsa_block_scores_tc + qsa_block_topk.  gfx1100 with STRATA_SELECT_WMMA (its arm), prompt calls of
/// at least STRATA_QSA_PREFILTER_MIN (20480) active blocks; false (nothing launched) otherwise or with
/// STRATA_QSA_PREFILTER=0.  `scores` [nq, max_blocks] is used as scratch (it ends holding exact scores for the candidates).
bool qsa_block_select_prefilter(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                                int64_t max_blocks, int64_t cap, const QsaShapes& s, float* scores, int32_t* ids, void* stream,
                                int64_t active_blocks STRATA_KEYPAGE_DEF);
/// [claude lctx-20261211] DPF: the decode selection (scores of the candidates + ids) with an exact int8 pre-filter: a per-state
/// shadow of the pooled keys (`shadow` [max_blocks][144 B]: 128 int8 codes, float scale, float sum |code|) bounds every block's
/// score, and only the blocks that can reach a row's top-k (bounded with the exact scores of `list`, the previous window's
/// candidates) are rescored with the decode scorer's arithmetic: the same ids as qsa_block_scores + qsa_block_topk.  `list`
/// [max_blocks] and `ctl` [4] (W, count, epoch seen) persist per state; `epoch` (device, read by the kernels): a value other than
/// the one `ctl` saw means the pooled keys may have changed elsewhere - every live shadow row is converted and the old list is
/// dropped.  `bits` [(max_blocks + 31) / 32], `L` [8] scratch; `hist` [8 * 65536] int32 scratch, all zero on entry (left zero).
/// nq <= 8.  false (nothing launched) with STRATA_QSA_DPF=0.
/// [claude qsasplit] `L` holds kQsaDpfLFloats floats: L[8] plus the queries' int8 quantization (thr_kernel -> mark_kernel).
constexpr int64_t kQsaDpfLFloats = 1200;
/// [claude qsasplit] `bits` words: the candidate bits, then one int per mark CTA (256 blocks) - its candidate count.
inline int64_t qsa_dpf_bits_words(int64_t max_blocks) { return (max_blocks + 31) / 32 + (max_blocks + 255) / 256; }
bool qsa_decode_select_dpf(const float* pooled, const float* dead, uint8_t* shadow, const float* q_idx, const int32_t* steps,
                           int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, float* scores, int32_t* ids,
                           int32_t* list, int32_t* ctl, const int32_t* epoch, uint32_t* bits, float* L, int32_t* hist,
                           void* stream);
#endif
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

}  // namespace strata::kernels
