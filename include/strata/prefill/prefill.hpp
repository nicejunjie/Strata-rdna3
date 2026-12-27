// include/strata/prefill/prefill.hpp - plan v0.3 P5: batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks of `chunk` tokens through all 48 layers, leaving
// the session state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path
// would have left it; the decode loop then continues with the next token.  Per layer: the projections are
// tensor-core GEMMs (quantized weights dequantized to FP16 on the fly, BF16 weights as they are), the recurrences
// walk the chunk inside one kernel, and the routed experts are grouped by expert: resident ones are read from the
// VRAM tier, the others streamed from the host arena through a pinned ring on a copy stream.
//
// Requires the native weights (`--native`): every quantized projection must carry its GGUF blocks.
#pragma once
#include <cstdio>

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"

#include <cstdint>
#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <string>

namespace strata::core { class PeerExperts; }
namespace strata::kernels::cpu { class ExpertPool; }

namespace strata::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time staging non-resident experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> device
    int64_t experts_dma = 0;        ///< ...of which straight from the pinned arena (no CPU copy)
    int64_t experts_resident = 0;   ///< expert-layer groups served from the VRAM tier
    int64_t experts_direct = 0;     ///< ...of which MMQ read in their cache slots, not gathered (STRATA_MMQ_DIRECT=1)
    int64_t experts_cpu = 0;        ///< ...computed on the CPU pool instead of streamed (STRATA_PREFILL_CPU_SHARE)
    double cpu_share = 0;           ///< ...the share of the streamed ones it took last (measured by default)
    double ms_ple = 0;
};

}  // namespace strata::prefill
namespace strata::core { class MtpDrafter; }
namespace strata::prefill {

/// HIP: one tiny BF16 and one tiny FP16 product on a private handle, so the first prompt does not pay hipBLAS's one-time
/// library loads (about 2.5 s on an R9700); once per device, later calls wait for the first and return.  Safe to call from a
/// thread before the expert arena loads.  STRATA_PREFILL_WARM=0 makes it a no-op.  Nothing on CUDA / SYCL.
void warm_gemm_libraries(int device);


class Prefill {
public:
    /// E-9: the draft layer's K/V for prompt cells [cell0, cell0 + n) from their final residual rows `R_rows`
    /// (device) and `next_tokens` (host: the token at cell+1), in batches through this path's GEMMs and its idle
    /// scratch - call it from on_chunk.  false with `err` empty: not applicable here (a ring or hybrid K/V, another
    /// device, too little scratch; STRATA_MTP_BATCH=0), the caller runs the drafter's own pass.  Not bit-identical to
    /// that pass (FP16 GEMMs instead of Q8_1 activations): the drafts may differ, never the target's tokens' logits.
    /// `why` (optional): on a decline (false, `err` empty) the reason, a static string.
    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// Frees every buffer, stream and event `init` made (as the destructor does) and starts over empty, so `init` can
    /// run again - with a smaller chunk when the first one did not fit.  The stage range (`set_stage`) and the
    /// callbacks stay.  The device `init` ran on must be current.
    void reset();

    /// `host_res`: the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.
    /// `borrow`/`borrow_bytes`: device memory to carve every buffer from (the top slots of the expert cache,
    /// lent for the prompt and refilled after it); null = allocate normally.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0,
              bool borrow_spill = false);

    /// With borrowed buffers: lay them out again for chunks of `chunk` tokens (at most `init`'s) in `borrow` - a
    /// request lends only the slots its prompt needs.  The stream must be idle (between prompts).
    /// [claude 12-24] Waits for every stream of this object that may still touch its buffers.  false: a stream failed.
    bool settle();
    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);
    int64_t chunk() const;

    /// The share of the streamed experts' bytes DMA-able straight from pinned RAM (1 = all).  Sizes the streamed
    /// ring (a big one only pays when the copy engine, not the host copies, is the limit); set before bytes_needed.
    static void set_pinned_share(double share);
    static double pinned_share();
    /// The chunk size from which a chunk streams every expert the GPU does not hold, routed or not; a smaller one
    /// stages only the experts it routes to.  1024, or STRATA_PREFILL_STREAM_MIN, or the CPU share's limit once that
    /// is armed (3072 when STRATA_PREFILL_CPU_SHARE is set).
    static int64_t stream_all_min_tokens();
    /// [claude] planner step 1b: the part's plan sets the staged threshold (the chunk size from which a chunk streams every
    /// expert: stream_all_min_tokens) and the routed walk's limit (STRATA_FUSED_ROUTED_MAX) for the part's layout and
    /// read; 0 = none (today's rule: STRATA_PREFILL_STREAM_MIN, the CPU share's limit, 1024; FUSED_ROUTED_MAX, 2048).
    /// The threshold a layout was laid out with is recorded (layout_stream_min) and run() refuses a part whose
    /// threshold differs from it (review 1 M1: the fused layouts keep MMQ buffers for stream_all_min - 1 rows only).
    static void set_part_stream_min(int64_t tokens);
    /// [claude] planner rev 5: a staged chunk's per-expert routed-token counts per layer go to f (developer flag --dump-prompt-counts)
    static void set_count_dump(std::FILE* f);
    /// [claude] planner rev 5 apply: the load's derived staged limit (the CPU share's limit) from here on
    static void set_derived_stream_min(int64_t tokens);
    static int64_t legacy_stream_min_tokens();   ///< the threshold without a part's plan (today's rule)
    static void set_part_walk_max(int64_t tokens);
    static int64_t walk_max_tokens();            ///< the routed walk's limit in force (the part's plan, else today's)
    static int64_t legacy_walk_max_tokens();
    int64_t layout_stream_min() const;
    bool layout_stream_min_forced() const;
    /// --prefill-pipe (opt-in): the chunk a layer split's first stage reads an `n`-token prompt in, for `stages`
    /// stages, chunks of at most `cap` (the buffers' size) and a stage-chunk cost of b + a C with b/a = `ratio` tokens
    /// (0: unknown - STRATA_PREFILL_EQUAL's rule: the same chunk count as `cap` gives, evened out when its last chunk
    /// has stream_all_min tokens or more): the chunk count with the pipeline's least time, see the definition. `cap`
    /// when that is today's split or not 3% better than it. A function of its arguments only.
    static int64_t pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio);
    /// --prefill-pipe for this run: 0 off (the buffers' chunks), 1 today's chunk count evened out (STRATA_PREFILL_EQUAL's
    /// rule), a number > 1 the rig's b/a in tokens (setup's --calibrate measures it). Default: STRATA_PREFILL_PIPE, else 0.
    static void set_pipe(double value);
    /// The same for the next prompts only (the `pipe=` request key, setup's calibration); < 0 = the run's own value.
    static void set_pipe_request(double value);
    /// The --prefill-pipe value in force (the request's, else the run's).
    static double pipe_setting();
    /// What a --prefill-pipe value plans by: -1 off, 0 today's chunk count evened out, else b/a in whole tokens (two
    /// spellings of one value, e.g. a request key and the flag, compare equal).
    static int64_t pipe_key(double value);
    /// The stages of the prompt path from this one on (1 without a layer split).
    int stage_count() const;
    /// --prefill-pipe on a layer split's first stage: the chunk an `n`-token segment is read in when it is read whole
    /// (pipeline_chunk over chunk(), the stage count and pipe_setting()), or 0 when the pipe is off here (one stage,
    /// value 0, or a later stage) and the buffers' chunk applies.  The engine plans a segment once, on its whole
    /// length, and reads every part of it with force_chunk, so its chunks do not depend on how it is cut into runs.
    int64_t plan_chunk(int64_t n) const;
    /// The next run on this (first) stage only: chunks of `chunk` tokens (at most chunk()) instead of a plan, from
    /// its first token; `single`: the segment is one chunk (the stage helper may bind); `planned`: the chunks came
    /// from a --prefill-pipe plan (such a read takes no CPU share: its chunks overlap on the stages by design).
    void force_chunk(int64_t chunk, bool single, bool planned);
    /// One log line for a planned segment (the same as a whole read logs when its plan differs from chunk()).
    static void log_plan(int64_t n, int64_t chunk, int stages);
    /// The expert blobs this stage and the later ones copied host -> device so far (PrefillStats::experts_streamed).
    int64_t chain_experts_streamed() const;
    /// #340: the streamed ring's slot count for chunks that stream every expert, instead of the pinned-share rule
    /// (0 = that rule). Set before any `bytes_needed`/`init` (both count the ring); STRATA_PREFILL_RING still wins.
    static void set_ring_override(int slots);
    /// #583: the auto chunk scan's byte-budget ring, for chunks above `small_max` (0.1.39's auto chunk: a prompt that
    /// fits it keeps 0.1.39's ring).  0 slots = none.  A layer split's set_ring_override and STRATA_PREFILL_RING win.
    static void set_ring_budget(int slots, int64_t small_max);

    /// Device bytes `init` needs for a chunk of `chunk` tokens (what a borrowed region must hold).  `src`: init gets an
    /// ExpertSource (carve picks the fused MoE layout only then).
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool src = true);

    /// The same without the streamed ring: what the chunk's own buffers cost.  The auto chunk scan sizes the chunk
    /// first and hands the ring what the chunk leaves over, so it needs the chunk priced on its own.
    /// What `init` allocates when the prompt path OWNS its buffers: each cudaMalloc rounded up to a 2 MiB page and the
    /// ring as one allocation (the startup sizing of a cache without a loan).
    static uint64_t bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                       bool src = true);
    static uint64_t bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                         bool src = true);

    /// The streamed ring's byte budget as a slot count for this pack (the measured slot count x Q2_0's blob, over
    /// max_blob, never past ring_cap()):
    /// what the auto chunk scan treats as a full ring.  A slot is one whole blob, so a pack with bigger blobs than
    /// Q2_0's gets fewer of them for the same bytes - 384 on Q2_0, 199 on a 2.54 MiB-blob IQ3_S pack.
    static int64_t ring_max_slots();
    /// 0.1.39's ring for this PC (1024 fused / 384 pinned / 96), within ring_cap().
    static int64_t ring_default_slots();
    /// #583: the ring the auto scan keeps full, given the chunk 0.1.39's rule picked: its byte budget where that rule's
    /// chunk was small (< 6144), else 0.1.39's ring (measured: shrinking it for a bigger chunk lost there).
    static int64_t ring_cap_for(int64_t old_chunk);

    /// What the ring actually resolves to for a chunk of `chunk` tokens, after the override, STRATA_PREFILL_RING
    /// and the pinned-share rule - the slot count `init` lays out.  The engine reports it on its INFO line so the
    /// Monitor tab shows the pair the run really got, not what it asked for.
    static int64_t ring_slots_for(int64_t chunk);

    /// 0.1.39b (#583, the default): the ring as a byte budget, the loan's corrected count and the auto chunk scan that
    /// keeps the ring full.  STRATA_RING_BYTES=0: 0.1.39's ring, loan and chunk list.
    static bool ring_bytes_enabled();

    /// STRATA_MMQ_DIRECT: the guard each sized expert-cache slot keeps after its blob (ExpertCache::set_slot_guard),
    /// so the prompt MMQ can read a resident expert in its slot.  0 unless STRATA_MMQ_DIRECT is 1 or 2 on a CUDA
    /// build with the pointer-table MMQ (STRATA_MMQ_TAB).
    static size_t slot_guard_bytes();

    /// Positions [pos0, pos0 + n) holding `tokens`; `ss.ple_prev` must be the two tokens before pos0 (oldest
    /// first, -1 for none) and is advanced to the last two of these.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-27] sessions that are views of the shared K/V pool (docs/MULTISTREAM-SOLO-POOL.md 14, 15): called on a quiet pair before a read of [a, b) begins
    /// (what the read needs of the other card's K/V head comes over) and after a layer-split one (what the other card needs of it goes there).  `pair`: run_tp.
    enum class ViewStep { split_begin, split_end, pair_begin, pair_end };   // (an _end also after a read that failed: b = a)
    static std::function<bool(ViewStep, int64_t a, int64_t b, std::string&)> on_view;
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-24] read-ahead of a layer split: run_ahead reads a one-chunk prompt through this (first) stage only and keeps
    /// its rows; run_rest hands them to the stage after it and waits for the end.  Together they are run().  In between the
    /// session of this stage holds that prompt's layers, and the later stage may still be reading the prompt before it.
    /// Only where ahead_ready(n): both cards' helps have buffers of their own for n tokens.
    bool run_ahead(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool run_rest(std::string& err);
    bool ahead_held() const { return held_.on; }
    void ahead_drop() { held_.on = false; }
    bool ahead_ready(int64_t n) const;
    /// called by run() when this stage is done with the prompt and the later one still reads it
    std::function<void()> on_first_stage;
#endif

    const PrefillStats& stats() const { return stats_; }

    /// multi-GPU: the experts the peer GPU holds are computed THERE for every prompt chunk (up to `cap_rows` routed
    /// rows per layer; the rest of the peer's experts are read by this GPU over P2P).  Allocates the peer's buffers for
    /// chunks of up to init's `chunk` tokens.  Needs P2P between the two cards.
    bool set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err);

    /// Plan v0.3 P6: called after every chunk with the chunk's final multi-stream residual rows (device,
    /// T x hc*n_embd, valid until the next chunk) and the chunk's first position; the MTP draft layer builds its
    /// K/V from them.  The prefill stream is synchronized before the call.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;
    /// DFlash2 prompt taps (CUDA / HIP, single stage): before `run`, ask for the completed output of each layer in `layers` (zero-based; the
    /// mean of the hc streams) for the prompt rows at positions >= `first_pos`, at most `cap_rows` rows per chunk (a staging buffer of
    /// cap_rows x layers x n_embd floats is allocated at the first chunk).  After each chunk that has such rows, on_taps(taps
    /// [rows][layers][n_embd] device, rows, first position, err) runs with the stream synchronized.  clear_taps frees the staging.
    /// `block_input` (--draft-tap block-input, core/tap_plan.hpp): each id names the block input of the layer after it (the attention input
    /// after the hyper-connection mix and per-stream norm: `mixed`) instead of the layer's completed output - the same tensor the verifier taps.
    void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows, bool block_input = false) {
        tap_layers_ = layers; tap_first_ = first_pos; tap_cap_ = cap_rows; tap_block_ = block_input;
    }
    void clear_taps();
    /// [claude] df2q4 serve: allocate the tap staging (cap_rows x n_taps x n_embd floats) now, before the expert cache takes the VRAM,
    /// instead of at the first chunk that taps.  A later set_taps with cap_rows at most this keeps it.
    bool reserve_taps(int64_t n_taps, int64_t cap_rows, int64_t n_embd, std::string& err);
    std::function<bool(const float* taps, int64_t rows, int64_t pos0, std::string& err)> on_taps;
    /// [claude] df2q4 TP: a layer split's stage taps its own layers too (off: only a path that reads every layer taps).  Each stage then
    /// calls on_taps with the slots of the layers it read (tap_mask(): bit i = tap i), the earlier stage before it hands the chunk on;
    /// the caller puts the stages' slots together.
    void set_tap_partial(bool on) { tap_partial_ = on; }
    uint32_t tap_mask() const { return tap_mask_; }

    /// Layer split: called by every stage when it has read a chunk, with the position reached, while its own state
    /// is still at that chunk's end (its stream synchronized; the last stage calls it just before `on_chunk`).  An
    /// earlier stage is a chunk or more ahead of the last one by the time `on_chunk` runs, so this is where a
    /// mid-prompt checkpoint takes each stage's part.  Runs on that stage's thread, with its device current.
    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    /// [claude] DP (run_dp): called on this path's thread once its share of the prompt is read and its device is
    /// idle - the other path still reading.  Its prompt buffers are free from here (the hand-off pushes, the other
    /// path never reads them), so the caller can give their slots back while the other GPU finishes.
    std::function<bool(std::string& err)> on_dp_done;
#if STRATA_QSA_DPF_LAYOUT
    /// [claude lctx-20261211] TP prefill (run_tp, set on its first path): called on a helper thread while the prompt is
    /// read, with the prompt cells whose K/V the read has finished on both GPUs (every chunk up to there written and its
    /// streams past it) - the host K/V pages below are final, so the caller can copy them to the TP sessions beside
    /// the read (the decode-start hand-over then copies only the pages from there).  Never after run_tp returns.
    std::function<void(int64_t cells)> on_tp_final;
#endif

    /// Checked before every chunk: true stops the prompt early (`run` returns false with err "cancelled").
    std::function<bool()> should_stop;
    /// The first stage only, checked before every chunk but the first: true ends the run there as if the prompt
    /// ended there.  `run` returns true once every stage has read the tokens before that chunk, and `stopped_at()`
    /// says how many of the run's tokens that is (-1 when the run read them all).  A read beside the batch slots
    /// (STRATA_PIPED_CONCURRENT) gives way to a waiting shorter request there.
    std::function<bool()> stop_at_chunk;
    /// 149-prefetch (STRATA_RAM_ADAPT2): a layer's routed expert ids (T x k, -1 = none) after the prompt path downloaded them
    /// for its grouping on the host; a policy may count them. Not called on the paths that keep the ids on the GPU.
    std::function<void(int64_t layer, const int32_t* ids, int64_t n)> on_routes;
#if __has_include("strata/core/geometry_selected.hpp")
    /// run_tp only, on its first path: asked once before every chunk but the first (its offset in the run); true ends the read there on both
    /// cards, as if the prompt ended there.  run_tp returns true and stopped_at() says how many tokens it read (-1: all of them).
    std::function<bool(int64_t c0)> tp_stop;
    /// [claude 12-25] run_tp only, on its first path: a pause between two layers of a chunk.  tp_pause_due is asked at every layer (by either
    /// path's thread, under the link's lock: it only looks); true: both cards finish what they were given, tp_pause runs on run_tp's own thread
    /// (decode windows for the running replies), and the read goes on.  Chunks and arithmetic stay as they are.  false of tp_pause ends the read
    /// with its error.
    std::function<bool()> tp_pause_due;
    std::function<bool(std::string&)> tp_pause;
#endif
    int64_t stopped_at() const { return stopped_at_; }
    /// Grows this stage's (and the later stages') pinned upload slots to what a text chunk of `T` tokens uploads, so
    /// a run of such chunks allocates no pinned memory (STRATA_PIPED_CONCURRENT: an allocation or free on the read's
    /// thread takes the driver's lock).  Before the run, with nothing of this path in flight.  False: a slot could
    /// not be had (it then grows at first use, as before).
    bool reserve_uploads(int64_t T);

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// LAYER SPLIT (multi-GPU): this prompt path runs layers [layer_begin, layer_end) (-1: to the last) on the
    /// device `init` runs on.  A stage that does not start at layer 0 reads each chunk's residual rows from the
    /// previous stage instead of embedding the tokens; a stage that does not end at the last layer copies its rows
    /// to pinned host buffers (two, allocated by `init`) and runs `next` on them - on a thread, so the next stage
    /// reads chunk c while this one reads chunk c + 1.  `on_chunk` belongs on the last stage.  Set before `init`.
    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end; next_ = next;
    }

    /// LAYER SPLIT: `helper` is another stage's prompt path (another GPU).  A prompt of one chunk runs the stages one
    /// after the other, so while this stage reads it the helper's GPU idles: it then streams a share of this stage's
    /// non-resident experts over its own PCIe link into its own (lent) prompt buffers, computes their rows, and sends
    /// them back - the --peer-device peer's streaming, without P2P (activations and rows through mapped host memory,
    /// read by copy kernels).  Only on the MMQ prompt path, only for chunks of stream_all_min() tokens and more, up to
    /// the size where the measured share stops paying.  Opt-in: STRATA_PREFILL_HELP=1 (not bit-identical to the default).  Both stages must have
    /// run `init`.
    bool set_stage_helper(Prefill* helper, std::string& err);

    /// The CPU expert pool (decode's, idle while a prompt is read). With STRATA_PREFILL_CPU_SHARE set, a chunk below
    /// stream_all_min() tokens - an agent's tool output - hands it the non-resident experts routed by at most MAXT of
    /// its tokens, fewest first, up to a share of the experts it would stream (`auto`: measured, where both sides end
    /// together). The CPU reads them from RAM (the arena, the page-locked copy, or the mapped experts.bin's pages)
    /// while the rest come over PCIe; their rows go to Dm's tail, as a peer's do. Not bit-identical to the GPU's rows
    /// (the CPU's own activation format). Unset (default) or null: every expert on the GPU. Only for a pool no other
    /// thread runs meanwhile (no batch slots); on a layer split every stage may have it - one stage at a time takes it
    /// for a chunk. Set before `init`.
    void set_cpu_pool(kernels::cpu::ExpertPool* pool);
    /// [claude] the prompt's routing counts, per (layer, expert) [n_layers * n_expert], summed over every chunk this
    /// path read since the last `route_hist_reset` (on: a tiny histogram kernel after each layer's router, one 96 KB
    /// download a chunk).  generate.cpp refills a long prompt's lent cache slots in this order (STRATA_REFILL_OVERLAP).
    void route_hist_enable(bool on) { route_hist_on_ = on; }
    const std::vector<int32_t>& route_hist() const { return route_hist_; }
    /// [claude] planner step 1: what the last run() / run_impl() really did per chunk (the decisions made inside the
    /// prompt kernels), for the per-part plan log line next to the planned values.  Accumulated over every run_impl of
    /// this instance (a DP / TP read calls it per chunk); the serve loop resets it before each part.  Read only.
    struct RunFacts {
        int32_t chunks = 0;        ///< chunks read
        int32_t stream_all = 0;    ///< chunks that streamed every non-resident expert
        int32_t staged = 0;        ///< chunks staged after their routing (the CPU share's range)
        int32_t walk = 0;          ///< chunks on the routed walk (STRATA_FUSED_ROUTED)
        int32_t helped = 0;        ///< chunks with the layer split's help (the idle stage streams a share)
        int32_t ring = 0;          ///< the ring slots the layout holds (m.ring)
        int64_t first_chunk = 0;   ///< the first chunk's tokens
    };
    const RunFacts& run_facts() const { return run_facts_; }
    void reset_run_facts() { run_facts_ = RunFacts{}; }
    void route_hist_reset() { std::fill(route_hist_.begin(), route_hist_.end(), 0); }
    /// With STRATA_PREFILL_CPU_SHARE set and `applies` (a pool will be set): the chunks staged after their routing - the
    /// only ones the share applies to - go up to STRATA_PREFILL_CPU_SHARE_MAX tokens (default 3072) instead of 1024.
    /// Before any `bytes_needed` (the ring and the small-chunk buffers follow the limit); `init` also sets it.
    /// `by_default`: this path is one the share was measured on (CUDA, one GPU, no batch slots), so with the variable unset
    /// the share is on for chunks below 1024 tokens (STRATA_PREFILL_CPU_SHARE=0 turns it off).
    static void arm_cpu_share(bool applies, bool by_default = false);

    /// [claude] DUAL DATA-PARALLEL prompt path (STRATA_DP_PREFILL, docs/DP_PREFILL_DESIGN.md).  Two prompt paths on two
    /// GPUs both run ALL layers, each on every other chunk of a long prompt; chunk k+1 at layer l waits (cross-device
    /// event) for chunk k's state of layer l, which the GPU that ran chunk k copies into the other GPU's state buffers
    /// (GDN state, indexer rows and tail, PLE history; the K/V go through the streamed layers' shared host copy).
    /// `foreign`: this GPU's session for the layers it does not own in decode (the owned ones stay in init's `ss`);
    /// `own_lb`/`own_le`: the layers whose experts this GPU's cache holds (the others are streamed).  Both paths must
    /// have run `init` with chunk >= the DP chunk.  `index` 0 / 1.
    struct DpLink;
    /// [claude] TP by id (--tensor-parallel 2): this path's residency table maps its own card's cache for EVERY layer
    /// (each card holds half of every layer's hot experts), so a DP prompt reads every layer's resident experts from
    /// it instead of only its layer-split half's (32K: ~2,500 fewer experts streamed a card).
    void set_dp_full_residency(bool on) { dp_full_res_ = on; }
    /// [claude] STRATA_TP_SHARE_DP: the foreign session's VRAM is the TP session's too; run_dp zeroes it before use
    void set_dp_foreign_shared(bool on) { dp_foreign_shared_ = on; }
    /// [claude] TP by id: the layer split's stage helper (set_stage_helper) holds its own card's half of THIS stage's
    /// layers' hot experts in its cache (its table maps its own cache for every layer): a helped one-chunk prompt has
    /// the helper compute those experts from its cache instead of this card streaming them (STRATA_HELP_PEER_RES=0: off)
    void set_help_peer_residency(bool on) { help_peer_res_ = on; }
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-23] pinned owners: the card that computes each expert ([layer * n_expert + e], this path's card = `me`), also in a helped read: an
    // expert no card holds is streamed to its owner.  By turns, as before, the split followed what was in VRAM, and with it the rounding.
    void set_expert_owner(std::vector<uint8_t> own, uint8_t me) { expert_owner_ = std::move(own); owner_me_ = me; }
#endif
    void set_dp(Prefill* peer, core::SessionState* foreign, int64_t own_lb, int64_t own_le, std::shared_ptr<DpLink> link,
                int index);
    bool dp_ready() const { return dp_link_ != nullptr; }
    /// Read [pos0, pos0 + n) on `a` and `b` together in chunks of up to `chunk` tokens; the last chunk runs on `b` (the
    /// drafter's GPU) and is at least `min_last` tokens when the prompt allows.  `b`'s on_chunk reports b's chunks.
    static bool run_dp(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                       int64_t min_last, std::string& err);
    static std::shared_ptr<DpLink> make_dp_link(int n_layers, int dev_a, int dev_b, std::string& err);

    /// [claude] TENSOR-PARALLEL prompt path (STRATA_TP_PREFILL=1, docs/STRATA_TP_PREFILL_DESIGN_20261101.txt).  The two DP
    /// paths (set_dp, the same link and foreign sessions) read the SAME chunks together, every layer on both GPUs: each
    /// owns half of a chunk's tokens (a: the first) for the per-token work, the GDN layers run by head half over all the
    /// chunk's tokens, the QSA layers by query half (both append every K/V cell), the routed experts by id (each GPU the
    /// experts its cache holds and its share of the others, for every token; FP16 partial sums back to the owners).
    /// Chunks of up to `chunk` tokens (and the layouts').  The drafter's GPU (b) reports at least the prompt's last
    /// `min_last` positions through its on_chunk.  false with err "prefill TP: ..." before anything ran: not applicable
    /// (the caller reads the prompt another way).
    /// `exact`: chunks of `chunk` as it is (a part of a read whose chunk was evened out over the whole: segment_plan::tp_even_chunk).
    static bool run_tp(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                       int64_t min_last, std::string& err, bool exact = false);
#if __has_include("strata/core/geometry_selected.hpp")
    static bool run_tp_pair(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                       int64_t min_last, std::string& err, bool exact);   // run_tp without on_view
#endif
    /// [claude 12-21] the TP read's exchange stream and its events, made now (run_tp made them at the first read: a first
    /// read at 256K with streamed batch slots came after the K/V switch had taken the VRAM, and hipStreamCreate
    /// crashed inside the runtime, SIGSEGV).  Called once at serve start-up, on the card's device.
    bool tp_warm(std::string& err);
    /// [claude 12-23] after the streams' queues are probed (READY): tp_warm's exchange stream leaves the hardware queue of this card's prompt
    /// stream (an exchange behind the next layer's kernels waits for them) and stays, instead of a new one with a new queue at every read
    /// [claude 12-27] beside: (one request at a time) the card's expert-adapt stream, whose hardware queue the exchange stream then takes: that queue is
    /// apart from the windows', the prompt's and the drafter's already, and idle while a prompt is read
    void tp_settle(cudaStream_t beside = nullptr);
    /// STRATA_TP_PREFILL=1 (default off)
    static bool tp_prefill_env();
#if __has_include("strata/core/geometry_selected.hpp")
    static int64_t tp_rows(int64_t chunk);   ///< [claude 12-22] the most rows of a chunk one card computes in a TP read
#endif
    /// [claude] STRATA_TP_PREFILL_OWNROWS=1: a TP layout holds only its own rows (no other read may use it)
    static bool tp_ownrows_env();
    /// The layouts init / relayout / bytes_needed make from here on carve the TP exchange buffers (a TP read's loan) or
    /// not (every other read's: no TP bytes in their loans); tp_layout_now: this path's current layout has them
    static void set_tp_layout(bool on);
    bool tp_layout_now() const;
    /// [claude] loan-20261128: the most prompt rows the drafter's K/V batch takes (--mtp-window + 64; 0: no drafter;
    /// -1: unknown = every row).  A compact TP region keeps room for that batch at the size the earlier layout gave it.
    static void set_mtp_rows(int64_t rows);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude] q4pf2-20261206 PROMPT POOL (a selected geometry only): extra VRAM copies of experts this path's cache does
    /// not hold (a TP-by-id card holds half of every layer; its layer split stage's other half lives here, so the layer
    /// split prompt streams nothing).  `map[l * n_expert + e]`: index into `ptrs`, or -1.  The prompt path reads its
    /// residency as the decode table it was given (init's host_res, read live at every prompt) plus these.
    void set_prompt_pool(std::vector<int32_t> map, std::vector<const uint8_t*> ptrs);
    int64_t prompt_pool_size() const;
    /// [claude] q4ctx C3 TP: a staging pool of `pages` pages for a session switched to KV streaming after this path's
    /// buffers were carved (its own VRAM, taken before the K/V grows); 0 pages: the pool is given back
    bool kv_stage_reserve(int64_t pages, std::string& err);
    /// [claude] q4ctx C3 TP: the staging pool (all pages) in caller-owned memory [base, base + bytes) - the K/V's own chunks,
    /// mapped into a range of the caller's; kv_stage_reserve(0) lets it go
    bool kv_stage_attach(uint8_t* base, uint64_t bytes, std::string& err);
    /// [claude] q4ctx: the TP-by-id decode deal ([l * n_expert + e] = 1: this card's half, as its cache held it at load).  Set,
    /// the TP prompt computes every expert on the card that owns it in the deal, held or not (a K/V that took expert slots
    /// streams them there): the same two partial sums - so the same bits - whatever the K/V took
    void set_tp_deal(std::vector<uint8_t> deal) { tp_deal_ = std::move(deal); }
    /// [claude] q4ctx C6: the cells this request's prompt reaches - the selection scores' rows (and so the loan) hold that
    /// reach in one batch row (elastic K/V; below its start size nothing changes).  Opt-in: STRATA_Q4_SEL_REACH=1
    static void set_sel_reach(int64_t cells);
    static bool sel_reach_on();
#endif

private:
    static uint64_t bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool owned_pages, bool src);
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;   ///< set_cpu_pool
    bool route_hist_on_ = false;                     ///< route_hist_enable
    RunFacts run_facts_;                             ///< [claude] planner step 1: run_facts()
    std::vector<int32_t> route_hist_;                ///< route_hist
    // Stage-1 pipeline: intermediate stages return after handing their chunk to
    // the direct successor. The public run() drains the chain once at prompt end.
    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool run_chunks(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);   ///< run_impl's body; may throw
    bool drain_pipeline(std::string& err);
    std::atomic<int64_t> kv_reach_{0};   ///< the cell the prompt being read ends at

    int64_t stage_lb_ = 0, stage_le_ = -1;
    // [claude] DP: see set_dp
    Prefill* dp_peer_ = nullptr;
    core::SessionState* dp_foreign_ = nullptr;
    int64_t dp_own_lb_ = 0, dp_own_le_ = 0;
    bool dp_full_res_ = false;   // [claude] this card's table maps its own cache for every layer (TP by id)
    bool help_peer_res_ = false; // [claude] set_help_peer_residency
#if __has_include("strata/core/geometry_selected.hpp")
    std::vector<uint8_t> expert_owner_;   // set_expert_owner; empty: off
    uint8_t owner_me_ = 0;
#endif
    bool dp_foreign_shared_ = false;   // [claude] set_dp_foreign_shared
    std::shared_ptr<DpLink> dp_link_;
    int dp_index_ = 0;
    struct DpChunk { int64_t c0, T, k; int who; };
  public:
    /// [claude] the DP read in flight (or the last one): the first position of its last chunk (the second path's); every
    /// position before it is final once the first path is done (on_dp_done).  -1: no DP read yet
    int64_t dp_last_start() const { return dp_last_p0_; }
  private:
    int64_t dp_last_p0_ = -1;
    std::vector<DpChunk> dp_plan_;      ///< set by run_dp for one prompt: every chunk, and who reads it
    std::vector<int32_t> dp_res_;       ///< this GPU's residency view for one prompt (foreign layers -1)
    bool dp_active_ = false;
    bool dp_wait(int64_t l, int64_t k, std::string& err);
    // [claude] TP prefill (run_tp): this run's mode, the chunk counter the exchanges are numbered by, the drafter's tail,
    // which experts this GPU computes ([l * n_expert + e] = 1), the GDN head halves' hand-back
    bool tp_active_ = false;
#if __has_include("strata/core/geometry_selected.hpp")
    bool run_stages(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);   // run() without on_view
    bool run_rest_stages(std::string& err);
#endif
    int64_t tp_chunk_ = 0;
    int64_t tp_report_from_ = 0;            // the first prompt position the drafter's path reports (n - min_last)
#if STRATA_QSA_DPF_LAYOUT
    struct TpFinal;                         // [claude lctx-20261211] run_tp's chunk-done events (on_tp_final)
    TpFinal* tp_final_ = nullptr;
#endif
    std::vector<uint8_t> tp_mine_;
#if __has_include("strata/core/geometry_selected.hpp")
    std::vector<uint8_t> tp_deal_;          // [claude] q4ctx: set_tp_deal (empty: residency decides, as before)
#endif
    bool tp_post(int64_t l, int x, std::string& err);                    // this GPU's exchange x of layer l is sent
    bool tp_take(int64_t l, int x, void* stream, std::string& err, int64_t want = -1);   // the other GPU's has landed
                                                                                          // (for chunk `want`, -1: this one)
    bool tp_send(int64_t l, int x, void* dst, const void* src, size_t bytes, std::string& err);
    bool tp_gdn_back(std::string& err);                                  // each GDN layer's other head half to its owner
    bool dp_publish(int64_t l, int64_t k, int64_t p0, int64_t T, std::string& err);
    std::vector<int> tap_layers_;
    bool tap_block_ = false;            ///< set_taps(..., block_input)
    bool tap_partial_ = false;          ///< set_tap_partial
    uint32_t tap_mask_ = 0;             ///< the taps this read writes (the layers of its stage range)
    int64_t tap_first_ = 0, tap_cap_ = 0;
    float* tap_dev_ = nullptr;
    Prefill* next_ = nullptr;
    Prefill* helper_ = nullptr;         ///< set_stage_helper
    bool single_chunk_ = false;         ///< a later stage: the prompt is one chunk (set by the stage before)
#if __has_include("strata/core/geometry_selected.hpp")
    bool tp_stop_here(int64_t c0);      ///< tp_stop's answer for this chunk, the same on both paths
    bool tp_pause_here(int64_t l, std::string& err);   ///< before layer l: the pause, if one is due
#endif
    int64_t stopped_at_ = -1;           ///< stop_at_chunk ended the last run after this many tokens (-1: it read all)
    bool pipe_chunked_ = false;         ///< a later stage: the chunks came from a --prefill-pipe plan (set likewise)
    int64_t force_chunk_ = 0;           ///< force_chunk, for the next run (0: none)
    bool force_single_ = false, force_planned_ = false;
    bool bind_stage_helper(int64_t T);  // binds the helper's buffers for a one-chunk prompt of T tokens
    bool bind_fused_helper(int64_t T);  // [claude] the same on the fused int8 kernels
    bool make_stage_helper(Prefill* helper, std::string& err);  // [claude] set_stage_helper's streams and events
    const float* hand_in_ = nullptr;    ///< the previous stage's rows of the chunk being read (host, pinned)
    /// STRATA_HANDOFF_PIPE: the previous stage's per-piece "landed in hand_in_" events (cudaEvent_t[hand_pieces_],
    /// on its device) when it copies the chunk in pieces without a host wait; null with the one-copy hand-off
    const void* hand_ev_ = nullptr;
    int hand_pieces_ = 0;

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    struct Held { bool on = false, single = false, chunked = false; int64_t T = 0, p0 = 0, tap_rows = 0, tap_t0 = 0; int buf = 0; };
    Held held_;
    std::atomic<int64_t> help_own_T_{0};   ///< the tokens this stage's help can take with buffers and streams of its own (a running read holds the help itself elsewhere)
    bool hold_ = false;                 ///< run_impl stops before the hand-over (run_ahead)
    std::vector<int64_t> held_tokens_;
#endif

    bool carve(std::size_t T, void* alloc);   // the device buffers of a chunk (prefill.cpp's Alloc)
    void release();                          // the destructor's cleanup (also `reset`'s)
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}  // namespace strata::prefill
