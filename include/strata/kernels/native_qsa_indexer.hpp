#pragma once
#include "strata/kernels/qsa.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/kv_stream.hpp"
#endif
#include "strata/kernels/rope_scaling.hpp"

namespace strata::kernels {

// Configure before session construction/capture. Disabled independently of the
// native QSA norm/gate switch; existing captures retain their selected kernels.
void native_qsa_indexer_set_enabled(bool enabled);
bool native_qsa_indexer_enabled();

// Pinned F16 raw-key cache / F32 pooling / weighted RMSNorm / text IMRoPE.
// Fixed single-sequence geometry: idx_dim=128, idx_block=4, n_rot=64.
// Uses the existing buffers: tail[3,128] stores half-rounded raw values expanded
// to F32; dead[128] is the repeated-cell0 spare key; pooled[max_cells/4+1,128]
// contains completed blocks followed by the spare; block_pos[1] changes only on
// completion and records that block's first absolute position.
//
// relative_pos_device is a cell index, advancing 0..max_cells-1 (use kStepPos,
// not the absolute RoPE position vector). The sequence is text,
// contiguous, with nonnegative pos_base divisible by four. Clear state before
// starting a new sequence. Completed block b rotates at pos_base+4*b; the spare
// always rotates at zero, including nonzero sequence bases, as in the oracle.
// Under rope scaling (rope_scaling.hpp) the zero angle keeps the spare's
// rotation an identity; YaRN's mscale rides in through cos(0) on both the pooled
// keys and the indexer queries, so selection is unchanged.
//
// Explicit nonnull stream; no allocation or synchronization. All spans must be
// aligned and disjoint, remain valid through replay, and contain finite values;
// raw values must round to finite F16 and epsilon must be finite and positive.
// max_cells is a positive fixed capacity; pos_base+max_cells must fit int32.
// Out-of-range device positions are ignored defensively, not host-validated.
// This adapter does not alter score accumulation, top-k, or finite 1e9 tail bias.
// perf-review C-2: the appends of cells [p0, p0 + n) at once, leaving the buffers exactly as n calls of the
// single append in order would (the prompt path appends a chunk before any query reads the state). raw [n, 128].
// Host-side positions (not for a captured graph).
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream);

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device,
                               int32_t pos_base, const float* gamma, float epsilon,
                               const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                               int64_t max_cells, const RopeScaling& scaling, void* stream);

void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& buffers, const QsaShapes& shapes,
                                     int64_t max_cells, const RopeScaling& scaling, void* stream);

// engine-latency: the commit's append of the same window rows into several QSA layers in one launch.  Layer i reads
// raw0 + i * raw_stride and its own gamma/buffers; with tail_src[i] set its tail is first restored from there (the
// commit's snapshot, mapped memory), as copy_from_mapped did before the per-layer append.  Bitwise the per-layer calls.
struct QsaIndexerLayers {
    static constexpr int kMax = 16;
    const float* gamma[kMax] = {};
    const float* tail_src[kMax] = {};
    float* tail[kMax] = {};
    float* dead[kMax] = {};
    float* pooled[kMax] = {};
    int32_t* block_pos[kMax] = {};
#if __has_include("strata/core/geometry_selected.hpp")
    const int32_t* key_page[kMax] = {};   ///< QsaIndexerBuffers::key_page
#endif
};
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& shapes,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream);

#if __has_include("strata/core/geometry_selected.hpp")
/// [claude] q4fuse (not in the Flash-Next shape): kv_append_q8_steps (int8 K/V, no hybrid), the indexer tail's
/// copy_from_mapped snapshot (snap != nullptr) and native_qsa_indexer_append_steps (pos_base 0) in ONE launch, bitwise.
struct Q4QsaAppendArgs {
    int8_t* k_q = nullptr; int8_t* v_q = nullptr; uint16_t* k_scale = nullptr; uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr; const int32_t* kv_step = nullptr; int kv_step_stride = 0;
    const float* kcur = nullptr; const float* vcur = nullptr; int cur_stride = 0;
    int kv_heads = 0, head_dim = 0, page_size = 0;
    KvHostPools host{};
    const float* raw = nullptr; const int32_t* pos_dev = nullptr; int pos_stride = 0; int n_steps = 0;
    const float* gamma = nullptr; float eps = 0.0f; QsaIndexerBuffers ib{}; int max_cells = 0;
    float* snap = nullptr; int snap_n = 0;
};
/// a.raw == nullptr: only whether it is on (STRATA_Q4_APPEND=0 turns it off).  False: not applicable, nothing launched.
bool q4_qsa_append(const Q4QsaAppendArgs& a, const QsaShapes& s, const RopeScaling& scaling, void* stream);
/// [claude] q4dec4: q4_norm_rope3 (groups: the keys first, written to a.kcur) and q4_qsa_append in ONE launch, bitwise the
/// two: each key row's block quantizes and stores its own row's int8 K cells right after its norm + RoPE.  False: not
/// applicable (STRATA_Q4_NRAP=0, other shapes), nothing launched.  Declared with native_rope.hpp's Q4NormRopeGroup.
struct Q4NormRopeGroup;
bool q4_nr_append(const Q4NormRopeGroup* groups3, int n_rot, float epsilon, const Q4QsaAppendArgs& a, const QsaShapes& s,
                  const RopeScaling& scaling, void* stream);
/// [claude ms-20261214] q4_nr_append over a batch window: the rows [first[i], first[i + 1]) are slot i's steps and append
/// to as[i]'s state (its kv_step / kcur / vcur / raw / pos_dev at its first row; a slot's kcur = as[0].kcur + first[i] rows).
/// groups3 as q4_nr_append's over all the rows.  Bitwise q4_nr_append on each slot's rows.  False: not applicable
/// (STRATA_Q4_NRAP_SLOTS=0, more than kQ4SlotsMax slots, other shapes), nothing launched.
inline constexpr int kQ4SlotsMax = 8;
bool q4_nr_append_slots(const Q4NormRopeGroup* groups3, int n_rot, float epsilon, const Q4QsaAppendArgs* as, const int* first,
                        int n_slots, const QsaShapes& s, const RopeScaling& scaling, void* stream,
                        const int64_t* rope0 = nullptr);   // rope0[i]: slot i's first cell in the position table (mrope.hpp)
#endif
} // namespace strata::kernels
