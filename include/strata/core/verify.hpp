// include/strata/core/verify.hpp - plan v0.3 P6: the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU (measured on decode traces: 1.75x one token's misses for T=2, 2.4x for 3, 3.05x for 4).
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include "strata/core/batch_fail.hpp"
#include "strata/kernels/verify_kernels.hpp"   // [claude 12-15] W16: kVerifyMaxT sizes the per-row arrays
#include <cstdio>

#include "strata/core/expert_source.hpp"
#include "strata/core/host_graph_launch.hpp"   // #12: the window launch off the serving thread
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// 0.1.43 (STRATA_ADAPT_OVERLAP): the adaptive tier's copies still landing while a decode window runs.  The window's
/// residency tables are the baseline's (the swapped-in experts are resident from the window's first layer), but their
/// bytes arrive layer by layer: `run` holds a layer's plan (the first thing that lets the GPU read the layer's expert
/// slots) back until `landed >= layer` for a layer with a swap (`has[layer]`).  Set `active` only around one window.
struct AdaptGate {
    struct Tick { AdaptGate* gate; int32_t layer; };
    std::atomic<int32_t> landed{-1};      ///< the highest layer whose swap copies have landed (n_layers: all of them)
    std::atomic<bool> active{false};
    std::vector<uint8_t> has;             ///< per layer: a swap copies into this layer's slots
    std::vector<Tick> ticks;              ///< host-function contexts, one per layer and the final one (stable storage)
    const int32_t* dvals = nullptr;       ///< device [0..n_layers]: the source of those copies
    volatile int32_t* hland = nullptr;   ///< pinned host int the copy stream writes (a D2H copy of the layer number), instead of a host function; null: host functions
    int32_t reached() const {
        const int32_t a = landed.load(std::memory_order_acquire);
        if (hland == nullptr) return a;
        const int32_t b = *hland;
        return a > b ? a : b;
    }
};

class NativeHead;
class RemoteExpertOpt;
#if __has_include("strata/core/geometry_selected.hpp")
class OwnDispatch;   // [claude] q4aql: own_dispatch.hpp
#endif

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   ///< E-6: host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;                  ///< E-6: how many (for the device copy)
    int64_t blob = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude] q4ctx: virtual slots n_slots + i (i = layer * n_expert + expert): host [n_virt] offsets from cache_base to the
    /// expert's mapped host blob.  A residency table entry n_slots + i plans the expert like a hit, read over PCIe in place
    const uint64_t* virt_off = nullptr;
    int64_t n_virt = 0;
    /// [claude 12-13] set by the owner while this card's table leaves its lost experts -1 (the host rings, a Q8_0 TP pair past
    /// STRATA_Q8_VIRT_MAX): the doorbell graph must then run although the virtual slots exist
    const std::atomic<bool>* virt_rings = nullptr;
#endif
};

class Verifier {
public:
    Verifier() = default;
    ~Verifier();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_remote_expert_opt(RemoteExpertOpt* opt) { remote_opt_ = opt; } // before init/capture

    /// The watchdog's view of the window in flight (issue #31): the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// #649 (STRATA_VERIFY_TRACE=1, opt-in): the last windows' host-side handshake events and the GPU's breadcrumbs
    /// (in mapped memory, so they read while the GPU hangs).  Nothing when the trace is off.
    void trace_dump(std::FILE* f) const;

    /// #267: raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU
    /// cannot finish drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the
    /// paths that give up on the engine (a timed-out window, the serve watchdog): the window then ran on whatever
    /// the flags guarded, so this verifier refuses every later window.  True when the streams finished.
    bool release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyMaxT.  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Diagnostics: row `t` of the last window's head logits (n_vocab floats) to the host. Valid after run().
    bool copy_logits(int t, float* host) const;
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-22] row t's logits over the vocabulary rows EVERY window computes on the head card, for digests: with the TP head
    /// split a greedy window writes rows of [0, row0) packed at row0 floats each (a sampled one whole rows), and copy_logits reads
    /// whole rows - another row's or an earlier window's values.  Returns the count copied (0: failed).
    int64_t copy_fresh_logits(int t, float* host) const;
#endif
    /// [claude 12-29] row t's logits over the whole vocabulary, also when each card of the pair holds its part of the rows.
    bool copy_whole_logits(int t, float* host) const;
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    /// #879 GUARD: the first row of the last finished window (run, run_slot_rows, batch_poll, pl_finish) whose head
    /// logits held a NaN or an infinity, else -1; nonfinite_pos() is that row's position.  Every window graph
    /// checks its T rows on the device beside the greedy pick (logits_nonfinite_rows into mapped flags, read after
    /// the sync the window already does: no extra sync).  On the stage with the head (a layer split asks the last
    /// stage).  STRATA_NAN_GUARD=0: off (always -1).  STRATA_NAN_INJECT=<n>[,<n>...] (debug): the n-th window the
    /// guard checks in this process (counted from 1 over every stage-with-head verifier: prompt-tail windows, decode
    /// windows and batch windows alike) reports row 0 as non-finite, so the whole response can be tested.
    int nonfinite_row() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_row() : nf_row_; }
    int64_t nonfinite_pos() const { return next_ != nullptr && !last_stage() ? next_->nonfinite_pos() : nf_pos_; }
    /// Row t of the last window (a batch window: each slot's own rows) held a non-finite logit.
    bool nonfinite_in(int t) const {
        if (next_ != nullptr && !last_stage()) return next_->nonfinite_in(t);
        return t >= 0 && t < 32 && ((nf_mask_ >> t) & 1u) != 0;
    }
    static bool nan_guard_on();
    /// The most tokens one window holds (`init`'s `max_t`; 0 before it).
    int max_t() const { return max_t_; }
    /// The sampling the verify window's head applies (temperature / top_p / top_k / seed).  Set per
    /// request; greedy by default.  The sampling itself runs OUTSIDE the captured graph - its
    /// parameters would otherwise be baked forever - so this can change between requests freely.
    void set_sampling(const strata::kernels::SamplerParams& sp) {
        sampling_ = sp;   // row t of a window at pos0 draws Philox(seed, pos0 + t): see run()
        sampling_.logit_bias = logit_bias_host_.empty() ? nullptr : logit_bias_device_;
        if (next_) next_->set_sampling(sp);
    }
    // One request's fixed vocabulary bias. Empty clears it; copied only when changed, on the final stage's device.
    bool set_logit_bias(const std::vector<float>& bias, std::string& err);

    /// The penalty histories for `sampling_.penalty_last_n`: ONE ROW PER WINDOW ROW, T rows of `history_len`
    /// int32 slots at that stride (`strata::kernels::penalty_rows` builds them), most recent token LAST, unused
    /// front slots -1 (the kernel reads only the tail window).  Row t follows the window's drafts 1..t - staging
    /// row 0 alone (before 0.1.19) left the drafted rows with unwritten histories.  Null disables the penalties
    /// entirely - the neutral run's sampling call is byte-for-byte what it was.  The engine re-uploads the rows
    /// before every window; the buffer must hold kVerifyMaxT rows and stay alive across the request.
    void set_history(const int32_t* history, int history_len) {
        hist_d_ = history;
        hist_len_ = history_len;
        if (next_) next_->set_history(history, history_len);
    }
    /// PROBABILISTIC DRAFT ACCEPTANCE (core/spec_prob.hpp, STRATA_SPEC_PROB=1): for the NEXT run() only, judge the
    /// window's first `n_q` drafts against the drafter's distributions `q` (host memory, n_q rows of kSpecQStride
    /// int32: ids, -1 terminated, then probabilities as float bits) with rejection sampling instead of exact match; the
    /// drafts past `n_q` (a lookup chain's tail) are point masses.  Has no effect on a greedy request, a window of one
    /// token, or where the split sampler cannot run - those take the exact-match path.  Cleared by run().
    void set_spec_q(const int32_t* q, int n_q) {
        spec_q_ = q;
        spec_nq_ = n_q;
        if (next_) next_->set_spec_q(q, n_q);
    }
    /// Counters of the rejection path (windows judged, drafts kept / offered over its rows with a q list).
    int64_t spec_windows = 0;

    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose
    /// picks are discarded - a prompt read through windows commits every token - so they cost no sampler launch
    /// or sync and never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }
    /// [claude] N2: capture_all also captures the long-context twins (STRATA_TOPK_SPLIT_MIN) - the pipelined decode's
    /// verifiers; off where the stage verifiers never decode past the threshold pipelined (tensor parallel)
    void set_eager_long(bool on) { eager_long_ = on; }
    /// [claude lctx-20261211] DPF: the pooled keys may have changed outside this verifier's windows (a new request, a restored
    /// or handed-over state): the next long window converts the whole shadow and starts without a candidate list
#if STRATA_QSA_DPF_LAYOUT
    void dpf_invalidate() { dpf_prev_long_ = false; }
#endif

    /// LAYER SPLIT (multi-GPU): this verifier runs layers [layer_begin, layer_end) of every window.  A stage that
    /// does not start at layer 0 takes its residual from `handoff_in` instead of embedding the tokens; a stage that
    /// does not end at the last layer writes its residual to `handoff_out` and has no head.  The hand-off holds,
    /// per token, the residual R (hc x n_embd), the last layer's pending write bo (n_embd) and inject (hc): the next
    /// stage folds that write into its first read exactly as the unsplit window does, so the split is bit-exact.
    /// Both pointers must be device-visible (mapped pinned memory, portable when the stages are on two devices).
    /// Set before `init`.  Default: the whole model, no hand-off.
    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out) {
        lb_ = layer_begin; le_ = layer_end; hand_in_ = handoff_in; hand_out_ = handoff_out;
    }
    /// The rows the hand-off buffers of `set_stage` hold (0: kVerifyMaxT, the default).  More than --batch's 8 slots on a
    /// layer split: the pipelined slot groups write their rows at hbase = group * rows-per-group, one row per slot.
    void set_handoff_rows(int rows) { handoff_rows_ = rows; }
    /// Is the zero-doorbell graph the one a batch window would run now (every expert of the stage in VRAM by the host
    /// table)?  Looks at the table, as each window does.  (STRATA_ADMIT_MERGE_FIRST's gate.)
    bool ar_live() { refresh_ar(); return ar_on(); }
    /// STRATA_SPLIT_OVERLAP=1 (opt-in; stages on DIFFERENT devices only): the hand-off carries a ready flag (one
    /// mapped word per hand-off buffer: host and device addresses).  The writing stage raises it from the GPU when
    /// its hand-off is out (handoff_publish); the reading stage's window graph waits on it (wait_flag_ge) - so the
    /// next stage's graph is launched while this stage is still running, and the host no longer syncs between the
    /// stages.  Null (the default): the old order - sync, then launch the next stage.  Set before `init`.
    void set_handoff_flags(uint32_t* in_host, uint32_t* in_dev, uint32_t* out_host, uint32_t* out_dev) {
        hflag_in_h_ = in_host; hflag_in_d_ = in_dev; hflag_out_h_ = out_host; hflag_out_d_ = out_dev;
    }
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.
    bool commit(int n_keep, std::string& err);
    /// commit() for this card alone (TP: the caller commits the peer itself, e.g. on another thread).
    bool commit_one(int n_keep, std::string& err);
    /// [claude] issue #18: a phase of the last window's persistent kernel (STRATA_MEGAKERNEL) never completed (another
    /// process held CUs): true once, and the stall word is cleared, this verifier's and its TP peer's.  The caller then
    /// ends the request without that window's tokens, as for non-finite logits (#879).
    /// STRATA_TEST_MK_STALL=<n> (tests only): the n-th window with the persistent kernel reports a stall.
    bool megakernel_stall_take();
    /// [claude] issue #18: the persistent kernel off for the rest of the process; this verifier's and its TP peer's window
    /// graphs are dropped, so the next window is captured with the plain kernels
    void megakernel_off();
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude] q4ctx C3: every captured window goes (this verifier and its TP peer); the next window of each size is
    /// captured again - after the session's K/V changed how it is held (qsa_stream_begin / qsa_stream_end)
    void drop_graphs();
    /// [claude] q4ctx cycle: only the long twins (STRATA_TOPK_SPLIT_MIN's windows) go - after the K/V grew past the reach they
    /// were captured for; the short windows are captured with the fixed reach below the threshold and stay
    void drop_long_graphs();
    /// [claude] q4ctx cycle: the window sizes whose short (below the threshold) zero-doorbell graph is captured (bit T)
    unsigned base_mask() const;
    /// [claude] q4ctx cycle: capture those short windows now (this verifier and its TP peer), as their first use would at
    /// position 0 - so the request after a K/V switch captures nothing.  Never with a window in flight.
    bool precapture_base(unsigned mask, std::string& err);
#endif

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds S INDEPENDENT sequences, one token each: row s is slot s, at slot s's own position,
    // reading and writing slot s's own state (GDN recurrence and conv history, QSA K/V and indexer, PLE history),
    // which lives in `slots[s]` - a session carved like this verifier's own (same layer range, same max_cells).
    // Everything that is per row already (hyper-connections, dense projections, router, shared expert, the
    // routed experts on the GPU and the CPU, the head) runs once over the S rows, so the weights are read once
    // per window for all the sequences.  Row s's arithmetic is the single-token window's, so a slot's greedy
    // tokens are its solo greedy tokens (modulo the multi-token CPU kernel choice: STRATA_IQ_MT_MIN=1).
    //
    // Greedy only, no drafts (MTP) in a batch window.  `init_slots` once after `init` (S <= max_t); a layer
    // split's stages each get their own sessions, and run_slots/commit_slots continue into the next stage.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-22] --vision: the slots' own position table on this card (mrope.hpp, int32 [cells][3]), slot b's cells from off[b] on.  The batch
    /// windows and their commits read it; everything else keeps the request's.  One table for all let an image request turn the positions of every
    /// stream beside it, and the next text request its own.  Before the first batch window.
    void set_slot_rope(const int32_t* tab, std::vector<int64_t> off) { slot_rope_tab_ = tab; slot_rope0_ = std::move(off); }
#endif
    int n_slots() const { return (int) slots_.size(); }
    /// One batch window over slots [0, S): tokens[s] at positions pos[s]; out[s] = the greedy pick after it.
    bool run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err);
    /// The same over the S slots `rows` (row t is slot rows[t], any distinct slots in any order): the slots not
    /// listed are not touched, so an idle slot keeps its state (a finished conversation it may continue later).
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-15] TP batch: run_slot_rows on a tensor-parallel pair (call on rank 0): both cards' batch graphs (each card's
    /// slot sessions, init_slots on both), the head card's picks.  The whole head on the head card (tp_hs_mode(false)).
    bool run_slot_rows_tp(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                          int32_t* out, std::string& err);
#endif
    bool run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user,
                       int32_t* out, std::string& err, bool concurrent_read = false);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-24] of the last run_slot_rows / run_slot_rows_tp that returned false (batch_fail.hpp), and with BatchFail::slot whose row it was
    BatchFail batch_fail() const { return bf_; }
    int batch_fail_slot() const { return bf_slot_; }
    bool gpu_released() const { return released_.load(); }   ///< the waits of a window that hung were let go: this verifier runs no more
#endif
    /// Keep every row of the last batch window.
    bool commit_slots(std::string& err);
    /// Commit an accepted prefix in each contiguous slot group of the last window. `keep` has
    /// one entry per slot (indexed by slot ID), each in 1..that slot's group length.
    bool commit_slot_prefixes(const int* keep, std::string& err);
    /// --batch-mtp: slot rotation makes many row layouts, so bound the captured batch graph pairs (LRU). 0 = unbounded.
    void set_batch_graph_limit(size_t n) { batch_graph_limit_ = n; }
#if __has_include("strata/core/geometry_selected.hpp")
    uint64_t made_tapes = 0, made_graphs = 0;   ///< batch layouts recorded as a list of launches / captured as a HIP graph so far (statistics)
    bool batch_deep() const { return b_deep_; }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-22] VRAM the captured window graphs leave free: below it the least recently used batch layouts go before a new one is made.  They
    /// used to go only when an allocation had failed: a card with many mixed requests ended with 12 MiB, and the next allocation is anybody's.
    /// [claude 12-23] How many layouts are kept is a number (64, least recently used first) and their room is set aside before the K/V pool is filled:
    /// 54 layouts took less than 124 MiB of a card, 2.3 MiB each.  With a floor of 768 MiB a full card kept ONE and captured again and again.
    static constexpr size_t kBatchGraphs = 64;
    static constexpr uint64_t kBatchGraphsBytes = kBatchGraphs * (3ull << 20);
    static constexpr uint64_t kGraphFloorBytes = 128ull << 20;
#endif

    // ---- The stages of a layer split as a PIPELINE.  A batch window over the slot GROUP
    // [base, base + S) is launched on ONE stage with its commit right behind it on the stage's stream (a batch window
    // keeps every row, so the commit needs no host decision), and the host serves the rings of every stage that has
    // a window in flight from one thread (batch_poll does not block).  Stage k can then run group g while stage k+1
    // runs group g-1.  Rows of group `base` use hand-off rows [base, base + S), so groups never share a hand-off row.
    bool batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err);
    /// 1 = this stage's window and commit are done (the last stage's picks are in batch_out), 0 = still running,
    /// -1 = an error (err).  Serves every layer that has rung so far.
    int batch_poll(PoolMultiFn pool, void* user, std::string& err);
    bool batch_busy() const { return b_running_.load(std::memory_order_acquire); }
    /// Serves the layers of this stage's window that have rung (the CPU pool and the flags), with no CUDA call: 1 once
    /// every layer is served (or the window raises no host doorbells), 0 while one is still to ring.  batch_poll
    /// calls it, unless set_external_serve(true) moved it to a thread of its own (STRATA_PIPED_CONCURRENT: a CUDA
    /// call can wait for the driver's lock while another thread holds it waiting for the GPU, whose window waits
    /// for its doorbell, #31); batch_poll then makes no CUDA call before every layer is served.
    int batch_serve(PoolMultiFn pool, void* user);
    void set_external_serve(bool on) { ext_serve_.store(on, std::memory_order_release); }
    /// A slot's sampling (temperature / top_p / top_k / min_p / seed; penalties are not applied in batch windows):
    /// its row is drawn again on the last stage with Philox(seed, position), as a solo window draws it.  Greedy by
    /// default.  Set on the first stage, it reaches the last.
    void set_slot_sampling(int slot, const strata::kernels::SamplerParams& sp) {
        if (slot >= 0 && slot < (int) slot_sp_.size()) slot_sp_[(size_t) slot] = sp;
        if (next_) next_->set_slot_sampling(slot, sp);
    }
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-22] a slot's penalty histories: `h` tokens a row at that stride, one row per window row of the slot (penalty_rows: row j follows
    /// the slot's earlier rows of the window), on the last stage's device.  Null / 0: no penalties.  Set at admission; the caller uploads the
    /// rows before every window.  A logit bias comes with the slot's SamplerParams (its own device vector).
    void set_slot_history(int slot, const int32_t* rows, int h) {
        if (slot_hist_.size() < slot_sp_.size()) slot_hist_.resize(slot_sp_.size());
        if (slot >= 0 && slot < (int) slot_hist_.size()) slot_hist_[(size_t) slot] = SlotHist{h > 0 ? rows : nullptr, rows != nullptr ? h : 0};
        if (next_) next_->set_slot_history(slot, rows, h);
    }
#endif
    const int32_t* batch_out() const { return b_out_; }
    bool last_stage() const { return g_ != nullptr && (tp_ ? tp_head_ : le_ == g_->n_layers); }

    // ---- TENSOR PARALLEL (core/tp.hpp, docs/STRATA_TP_DESIGN_20261022.txt): two cards, every layer on both at half
    // the heads.  This verifier's geometry, session and weight table are the half's (tp_geometry / TpWeights); after
    // each out-projection and after each layer's MoE the two cards exchange the block output through the pinned pages
    // of `TpLink` inside the window graph (tp_exchange).  The routed experts of layers [own_lb, own_le) are this card's
    // (its expert cache, its doorbells); the other card receives those layers' block output.  `head`: this card runs
    // the head (the other ends after the last layer's write).  run() / commit() on rank 0 drive both cards (the peer is
    // `next_`, so the head-side accessors forward to it as a layer split's do).  Before init.
    struct TpLink {
        int rank = 0;
#if __has_include("strata/core/geometry_selected.hpp")
        float* inbox[4] = {};        ///< this card's inboxes (device addresses), by exchange slot k % kTpSlots (tp.hpp)
        float* peer_inbox[4] = {};   ///< the peer card's inboxes, as this device addresses them
#else
        float* inbox[2] = {};        ///< this card's inboxes (device addresses of pinned pages), by exchange parity
        float* peer_inbox[2] = {};   ///< the peer card's inboxes, as this device addresses them
#endif
        uint32_t* flag = nullptr;    ///< this card's flag: the peer raises it when its partial is in my inbox
        uint32_t* flag_h = nullptr;  ///< ... its host address (the watchdog releases it)
        uint32_t* peer_flag = nullptr;
        int flag_dev = -1;           ///< [claude] STRATA_TP_INBOX=vram: `flag` is a word in this device's VRAM (flag_h null)
    };
    /// `mode` 1: the routed experts of layers [own_lb, own_le) are this card's (M1); 2 (by id, M2): every layer's
    /// experts are split between the two cards' caches - rank 0 rings the host for every layer (the CPU rows, the
    /// shared expert; the other card's experts are "elsewhere" to its pool), rank 1 plans its resident experts on the
    /// device and adds its partial in the layer's second exchange, now a true all-reduce.
    bool set_tp(const TpLink& link, int64_t own_lb, int64_t own_le, bool head, Verifier* peer, std::string& err,
                int mode = 1);
    /// TP head split (STRATA_TP_HEAD_SPLIT=1, greedy windows): the head card computes vocabulary rows [0, row0) and
    /// the other card (`half`, rows [row0, n_vocab), on its own device) the rest from the head card's q8_1 image;
    /// the picks are combined on the head card.  Call on both cards (the head card passes half = nullptr) before
    /// the first capture.  A sampled or penalized request gets the full logits again in finish_head.
    void set_tp_head_split(const NativeHead* half, int64_t row0) { tp_head_half_ = half; tp_head_row0_ = row0; }
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude] q4tp2: the head split for greedy windows only - a window whose request samples or penalizes (finish_head's full-logits
    /// case) runs graphs captured with the whole head on the head card.  Call on both cards after set_tp_head_split; run_tp picks the
    /// set per window (tp_hs_mode) and keeps the other set aside (both sets are dropped wherever the window graphs are).
    void tp_hs_init() { hs_avail_ = tp_head_half_ != nullptr || tp_head_row0_ > 0; hs_half_ = tp_head_half_; hs_row0_ = tp_head_row0_; hs_mode_ = true; }
    bool tp_hs_wants_split() const;
    void tp_hs_mode(bool split);
#endif
    bool tp() const { return tp_; }
    int tp_rank() const { return tpl_.rank; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.  STRATA_COMMIT_SYNC=1 keeps the wait.
    /// `tp`: the tensor-parallel verifiers commit asynchronously too (each card's window follows its commit on its own stream).
    static void set_commit_async(bool on, bool tp = false);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);

    // ---- PIPELINED WINDOWS (--pipeline-windows, a layer split on two GPUs).  One conversation's windows with the
    // stages overlapped: stage 0 runs window K+1 while stage 1 still runs window K.  The same window as `run`, driven
    // without blocking the host, so one host thread keeps a window in flight on each stage (the batch pipeline's
    // pattern, batch_launch / batch_poll, for one sequence with drafts).  Two verifiers per stage (one per window
    // parity) share the stage's stream and each has its own hand-off.  `pl_launch` stages and launches (it never
    // captures: `capture_all` first, with nothing in flight), `service` serves the layers whose doorbells have rung
    // and returns at once, `done` polls the window's completion, `pl_finish` reads the picks, `pl_commit_async`
    // queues the commit.  Nothing chains to `next_`: the caller drives every stage.
    /// The compute stream to use instead of a private one (the two verifiers of one stage share it).  Before `init`.
    void set_stream(cudaStream_t s) { ext_stream_ = s; }
    /// Every layer copies the token rows to the host (doorbell_publish), not only the layers with a routed expert
    /// outside the VRAM tier by the device's residency table: with windows in flight the adaptive tier marks an
    /// expert evicted on the host (the pool then computes it on the CPU) before the device table follows.  Also turns
    /// the device-planned layers (E-6) off, which read the device table this mode lets lag.  Before the first window
    /// (its graphs are captured there).
    void set_always_publish(bool on) {
        always_publish_ = on;
        if (on) device_plan_ = false;
    }
    /// 0.1.43: the adaptive tier's overlap gate (see AdaptGate).  Refused (false) with the device-planned layers (E-6),
    /// which never ask the host.  The pointer must outlive the verifier's windows.
    bool set_adapt_gate(AdaptGate* g) {
        if (g != nullptr && device_plan_) return false;
        adapt_gate_ = g;
        return true;
    }
    double ms_gate = 0;   ///< host time spent holding a layer's plan for the adaptive copies (decode timing prints it)
    cudaStream_t stream() const { return cs_; }
    int device() const { return device_; }
    /// Capture every window size and the commit graph now (a capture syncs the stream: never with a window in flight).
    bool capture_all(std::string& err);
    /// [claude] planner9: capture ONE window size now, as its first use in run() does at the start of a conversation: the graph
    /// variant chosen for position 0 (refresh_ar / refresh_long), the window, then the commit graph (review-fable-planner9 condition 3).
    /// A no-op for what is captured already.  Never with a window in flight.
    bool capture_window(int T, std::string& err) {
        refresh_ar();
        refresh_long(0);
        return capture(T, err) && capture_commit(err);
    }
    bool pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    /// Stage a window ahead of its launch (positions, and the PLE rows from `ple_prev` = the two tokens before the
    /// window as they WILL be, their pages prefetched).  A later `pl_launch` of the same window (T, pos0, tokens, and
    /// `ss.ple_prev` equal to `ple_prev` by then) skips the staging; anything else stages again.
    bool prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err);
    /// 1: every layer served; 0: the GPU has not reached the next layer yet; -1: an error (`err`).
    int service(PoolMultiFn pool, void* user, std::string& err);
    bool in_flight() const { return fl_active_; }
    /// The window's graph (and its profile copy) completed; false while it runs.  An error sets `err`.
    bool done(std::string& err);
    /// After `done`: the profile, the last stage's host sampling and picks (`out` may be null on an earlier stage).
    bool pl_finish(int32_t* out, std::string& err);
    /// The commit without a host sync; `ss.ple_prev` advances now (host side).  A second call for the same window
    /// (after its state was restored) replays it with another count.
    bool pl_commit_async(int n_keep, std::string& err);
    /// Fold another verifier's counters and GPU profile into this one's (the two verifiers of one stage report once).
    void absorb_stats(Verifier& o);
    /// The watchdog's line for a pipelined verifier: in flight, layers served, the GPU's ring and flags, its events.
    void diag_pipelined(std::FILE* f, const char* name) const;

    /// Measurement hook (STRATA_LOGPOS): after run(), write one line per row t of the last window's head -
    /// "pos target logprob top top_logprob hit extra_logprob target_logprob_without_extra" - where row t is the
    /// distribution at pos0 + t, targets[t] is the token at pos0 + t + 1, extra_logprob is the log-probability of
    /// `extra_id` in the same row, and the last column is the target's log-probability in that row renormalized
    /// over every token but `extra_id` (both nan when they do not apply).  A layer split's earlier stage forwards
    /// to the stage that holds the head.
    bool window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                         std::string& err);

    /// Token t's residual after the last layer, (hc, n_embd) on the device, valid until the next `run`.
    const float* final_R(int t) const;
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }
    /// This card's own residual rows and the stream its windows write them on (final_R_all() forwards to the head card; the cards of a
    /// tensor-parallel pair hold the same rows)
    const float* own_R_all() const { return R_; }
    cudaStream_t own_stream() const { return cs_; }
    /// DFlash2 (before init): keep the tensor of these target layers for every row of each window in a device buffer,
    /// tap_dev() = [max_t][n_taps][n_embd] floats, valid until the next window.  `block_input` (--draft-tap block-input, upstream
    /// bd90b8c52): each id names the block input of the layer after it (after the hyper-connection mix and per-stream norm, before
    /// attention: the RadixArk/Qwen4 tap) instead of the layer's own completed output (the default, the mean of the hc streams: the
    /// incoai/Flash-Next tap).  Single-stage verifiers only; STRATA_TAP_FILE (research dump) turns the same buffer on without this
    /// call.  See core/tap_plan.hpp for the mapping.
    void set_taps(const std::vector<int>& layers, bool block_input = false) { tap_req_ = layers; tap_block_ = block_input; }
    const float* tap_dev() const { return tap_dev_; }
    bool tapping() const { return tap_on_; }
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude ms-20261214] G4b: batch windows tap their rows (block-input taps only), before their graphs are captured
    void set_batch_taps(bool on) { batch_taps_ = on; }
    bool batch_taps_ = false;
#endif
    bool tap_block_input() const { return tap_block_; }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }
    /// Plan v0.3 P6: split the window into two token groups and pipeline the CPU experts of one with the GPU work
    /// of the other (default on).  Set before the first `run`.
    void set_split(bool on) { split_ = on; }
    /// Plan v0.3 P6: how the PCIe share of the misses reaches the GPU: 0 = DMA into staging (the copy engine works
    /// beside the CPU; best when the CPU is compute-bound, the i-quants), 1 = the grouped kernel reads the mapped
    /// arena directly, 2 = a copy kernel stages it inside the graph (no API calls on the pool's thread; best when
    /// the CPU is RAM-bound, Q2_0).  Set before the first `run`.
    void set_pcie_mode(int mode) { sink_.pcie_mode = mode; }
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-28] at READY, this card current: the missed experts' copy stream on a hardware queue apart from the windows' (false: still shared)
    bool settle_copy();
#endif
    /// Called before every window this verifier launches (run, the batch and pipelined launches): the device's
    /// residency table catches up with the host's (the adaptive tier's evictions while its copies are in flight).
    /// It gets this verifier's stream; false (with the message in `err`) fails the launch.
    void set_pre_launch(std::function<bool(cudaStream_t cs, std::string& err)> f) { pre_launch_ = std::move(f); }
    /// the pool plans no PCIe share (--pcie-frac 0): the window graphs leave that path out (no flag-B wait, no staging copy).
    /// The choice is captured INTO the window graphs, so a change destroys the ones already captured (drop_window_graphs)
    /// and each shape captures again at its next window.  A request can set its own share (the `pcie_frac` tuning key,
    /// #23), so serve calls this again per request; the value only changes when that share crosses 0.  False (with the
    /// message in `err`, when given) while a window is in flight: the old graphs stay and so does the old choice.
    bool set_pcie_off(bool off, std::string* err = nullptr);
    bool pcie_off() const { return pcie_off_; }

    /// The PCIe count of each layer from measured costs (PcieModel) instead of a fixed share: the spin kernels stamp
    /// each step's GPU work (the plan's arrival, the PCIe part's start, the wait for the CPU's rows; GPU clock), the host
    /// times its pool, and after each window *model (the dispatch's) takes the costs. One GPU, no batch slots. Set
    /// before `init` (the stamps are captured). `paused`: a request's own --pcie-frac holds meanwhile.
    void set_pcie_balance(PcieModel* model) { bal_ = model; }
    void pause_pcie_balance(bool paused) {
        bal_paused_ = paused;
        if (bal_ != nullptr && m_bal_ != nullptr) bal_->on = !paused;
    }
    bool pcie_balance_on() const { return bal_ != nullptr && m_bal_ != nullptr; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    double ct_launch_ = 0, ct_event_ = 0, ct_query_ = 0; long long ct_n_ = 0;   // STRATA_COMMIT_TIMING
    double ms_launch = 0;   ///< TP: the host time of the window graphs' launches (both cards)
    int64_t windows = 0;
    /// STRATA_VERIFY_PROFILE=1 - GPU stage times of the windows since the last call (ms per
    /// window), as one line; empty when off.
    std::string profile_report();
    /// STRATA_VERIFY_PROFILE: the same stage split, one line per window size T (bench: with STRATA_SPEC_T_CYCLE). Resets.
    std::string profile_by_t_report();
    /// STRATA_ROUTE_STATS=1: per window size, the routed experts per layer: distinct, and new per row (not in the rows before it). Resets.
    std::string route_stats_report();

private:
    RemoteExpertOpt* remote_opt_ = nullptr;
    bool capture(int T, std::string& err);
    // tensor parallel (set_tp)
    bool tp_ = false, tp_head_ = false;
    int tp_mode_ = 1;                            ///< set_tp's mode
    bool tp_gpu_only_ = false;                   ///< mode 2, rank 1: no doorbells; the resident experts planned on the device
    bool tp_dev_plan_ = false;                   ///< mode 2, rank 0: its resident experts planned on the device too (the host's plan unused; only the CPU rows are waited for)
    TpLink tpl_;
    int64_t tp_lb_ = 0, tp_le_ = 0;              ///< the layers whose routed experts are this card's
    Verifier* tp_peer_ = nullptr;
    uint32_t tp_epoch_ = 0;                      ///< the window's epoch (rank 0's value, written to both cards' words)
    uint32_t* h_tp_epoch_ = nullptr; uint32_t* m_tp_epoch_ = nullptr;   // mapped: the host's epoch word
    uint32_t* tp_epoch_d_ = nullptr;             ///< device: the graph's copy of it (tp_window_begin)
    unsigned* tp_cnt_ = nullptr;                 ///< device: the publishing blocks' counter
    cudaStream_t tp_flag_cs_ = nullptr;          ///< [claude] STRATA_TP_INBOX=vram: the host's writes of the VRAM flag word
    uint32_t* h_ple_flag_ = nullptr; uint32_t* m_ple_flag_ = nullptr;   // the PLE rows are in h_ple_ (raised to epoch + 1)
    bool tp_own(int64_t l) const { return !tp_ || tp_gpu_only_ || (l >= tp_lb_ && l < tp_le_); }
    bool run_tp(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// run()'s tail on the stage with the head (the window synced): the host-side sampling, the picks, the NaN check.
    bool finish_head(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err);
    /// run()'s per-layer service loop over this verifier's rings (the CPU experts, the plan, the flags); with
    /// `ple_peer` the PLE rows gathered at the first ring are copied to it and both PLE flags raised.
    bool serve_rings(int T, PoolMultiFn pool, void* user, bool do_ple, const uint32_t* ple_rows, Verifier* ple_peer,
                     std::string& err);
    // batch windows (see init_slots)
#if __has_include("strata/core/geometry_selected.hpp")
    const int32_t* slot_rope_tab_ = nullptr;
    std::vector<int64_t> slot_rope0_;
    int64_t rope0(int b) const { return slot_rope_tab_ != nullptr && (size_t) b < slot_rope0_.size() ? slot_rope0_[(size_t) b] : 0; }
#endif
    std::vector<SessionState*> slots_;
    bool batch_rec_ = false;               ///< record_window is capturing a batch window
#if __has_include("strata/core/geometry_selected.hpp")
    bool b_deep_ = false;                  ///< [claude 12-22] the batch window has a row at or past kTopkSmallCells (set by stage_batch; part of bkey)
    uint64_t b_facts_ = 0;                 ///< [claude 12-24] what the capture reads of the rows' slot states besides their positions (window_facts.hpp; part of bkey)
    bool b_fit_ = false;                   ///< [claude 12-24] every row of the batch window fits the selection width: the selection is 0, 1, 2, ..., no scores needed (part of bkey)
    int fit_sel_from_ = -1, fit_sel_to_ = -1;   ///< the rows whose identity selection this capture has already launched (one a window, not one a layer)
#endif
    int row_base_ = 0;                     ///< ... its hand-off rows start here (a pipeline group's own rows)
    int brow_[strata::kernels::kVerifyMaxT] = {};                     ///< ... and row t is slot brow_[t]
    bool last_batch_ = false;              ///< the last run was a batch window (set_plan_slot: one group)
#if __has_include("strata/core/geometry_selected.hpp")
    std::map<std::vector<int>, bool> lazy_bm_;   ///< [claude 12-24] layouts whose graph leaves recurrence updates pending (kernels/cuda/gdn_lazy.cuh)
    std::vector<std::weak_ptr<SessionState::GdnLazy>> lazy_seen_;   ///< [claude 12-24] the slots whose updates went onto this verifier's stream
    bool ple_later_ = false;   ///< [claude 12-24] stage_batch keeps the n-gram rows (pl_ple_rows_), the caller reads the table after the launch
    bool rec_lazy_ = false;
    std::map<std::vector<int>, bool> lazy_multi_bm_;   ///< [claude 12-24] of those, the windows with drafts (gdn_step_lazy_multi_kernel)
    bool rec_lazy_multi_ = false;
#endif
    std::map<std::vector<int>, cudaGraphExec_t> exec_bm_, commit_bm_;   ///< full row layout avoids slot-ID collisions
    std::map<std::vector<int>, uint64_t> bm_used_;   ///< last use of each captured layout (LRU)
    uint64_t bm_tick_ = 0;
    size_t batch_graph_limit_ = 0;         ///< 0: keep every captured batch graph (0.1.39); N: LRU-evict beyond N layouts
    int last_rows_[strata::kernels::kVerifyMaxT] = {};                ///< the slots of the last batch window's rows
    std::vector<int> bkey(const int* rows, int S, int hbase) const {   // #871: the doorbell variant has its own graphs
        std::vector<int> k = batch_key(rows, S, hbase);
        k.push_back(ar_off_ ? 1 : 0);
#if __has_include("strata/core/geometry_selected.hpp")
        k.push_back(tp_ && hs_avail_ && hs_mode_ ? 1 : 0);   // [claude 12-15] a TP batch window's head mode (run_slot_rows_tp)
        k.push_back(b_deep_ ? 1 : 0);   // [claude 12-22] a row past the small top-k kernel's reach
        k.push_back(b_fit_ ? 1 : 0);
        k.push_back((int) (uint32_t) b_facts_);
        k.push_back((int) (uint32_t) (b_facts_ >> 32));
#endif
        return k;
    }
    static std::vector<int> batch_key(const int* rows, int S, int hbase) {
        std::vector<int> k;
        k.reserve((size_t) S + 1);
        k.push_back(hbase);
        for (int t = 0; t < S; ++t) k.push_back(rows[t]);
        return k;
    }
    // batch_launch / batch_poll (with external serving, batch_serve runs on another thread: running and the served
    // layer count are atomics, set by batch_launch before running)
    std::atomic<bool> b_running_{false};
    std::atomic<int64_t> b_k_{0};
    int64_t b_steps_ = 0;
    std::atomic<bool> ext_serve_{false};
    // when a layer was last served (steady clock ticks): the serving thread writes it, batch_poll's checks read it
    std::atomic<int64_t> b_last_{0};
    void ring_now() {
        b_last_.store((int64_t) std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_release);
    }
    std::chrono::steady_clock::time_point last_ring() const {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(b_last_.load(std::memory_order_acquire)));
    }
    std::chrono::steady_clock::time_point ext_checked_{};   ///< batch_poll's last check with external serving
    int32_t b_out_[strata::kernels::kVerifyMaxT] = {};
    std::vector<strata::kernels::SamplerParams> slot_sp_;
#if __has_include("strata/core/geometry_selected.hpp")
    struct SlotHist { const int32_t* rows = nullptr; int h = 0; };
    std::vector<SlotHist> slot_hist_;      ///< per slot: the penalty histories of its rows in the next window (set_slot_history)
    /// the row's pick is drawn by the host-launched sampler (sample_rows), as a solo window's is: sampled, penalties or a bias
    bool slot_draws(int b) const {
        const strata::kernels::SamplerParams& sp = slot_sp_[(size_t) b];
        return !(sp.greedy || sp.temperature <= 0.0f) || sp.logit_bias != nullptr ||
               ((size_t) b < slot_hist_.size() && slot_hist_[(size_t) b].h > 0);
    }
#endif
    bool sample_rows(int S, std::string& err);   ///< the sampled slots' rows of the last batch window
    int32_t* h_commitb_ = nullptr; int32_t* m_commitb_ = nullptr;   // per slot [1, 0, pos, -1 ..], stride 2 + max_t
    int32_t* commitb_ = nullptr;
    float* tail_snap_b_ = nullptr;         ///< per (slot, QSA layer) indexer tail snapshot
    void* arena_b_ = nullptr;
    int64_t last_pos_b_[strata::kernels::kVerifyMaxT] = {};
    bool capture_batch(const int* rows, int S, int hbase, std::string& err);
    /// Free the graph pair of the least recently used batch layout other than `keep` (`evicted`: there was one).
    bool evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err);
    /// cudaGraphInstantiate; out of VRAM, batch layouts other than `key` are evicted (LRU) until it fits.
    /// #23: destroy every captured window graph (the per-T windows, all variants, and the batch layouts' window and commit
    /// pairs, which eviction keeps together; `commit_exec_` stays - it does not read pcie_off_).  Each is captured again at
    /// its next use.  Refuses while a window is prelaunched or in flight.  `dropped`: how many graphs were destroyed.
    bool drop_window_graphs(int& dropped, std::string& err);
    bool instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key, const char* what,
                              std::string& err);
    void collect_profile();   ///< STRATA_VERIFY_PROFILE: add the last window's stamps to prof_sum_
    void accumulate_profile(const unsigned long long* stamps);
    void accumulate_profile_inner(const unsigned long long* stamps);   ///< one window's stamps (host copy) into prof_sum_
    // pipelined windows (pl_launch ...)
    cudaStream_t ext_stream_ = nullptr;   ///< set_stream: the stage's shared stream (not destroyed here)
    bool always_publish_ = false;
    bool adapt_gate_wait(int32_t layer, std::string& err);
    AdaptGate* adapt_gate_ = nullptr;     ///< 0.1.43: STRATA_ADAPT_OVERLAP's gate (null: off)
    void pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]);
    cudaEvent_t ev_done_ = nullptr, ev_commit_ = nullptr;
    unsigned long long* prof_pin_ = nullptr;   ///< pinned host copy of the stamps (pipelined windows)
    bool fl_active_ = false, fl_prof_ = false, fl_ple_ = false, commit_live_ = false, pl_prestaged_ = false;
    int fl_T_ = 0;
    int64_t fl_k_ = 0, fl_total_ = 0;
    double fl_since_ms_ = 0, fl_flush_ms_ = 0, fl_launch_ms_ = 0;
    int32_t pl_prev_[2] = {-1, -1};
    std::vector<uint32_t> pl_ple_rows_;   ///< the window's PLE rows (T x PLE_N_HEADS), gathered when layer 0 is served
    bool capture_commit_batch(const int* rows, int S, int hbase, std::string& err);
    bool stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-24] stage_batch's first half: the checks and the layout's graphs.  Changes nothing a later window reads, so a pair does it on both
    /// cards before either stages (b_prepared_: stage_batch need not again)
    bool prepare_batch(const int* rows, int S, int hbase, const int64_t* pos, std::string& err);
    bool b_prepared_ = false;
    BatchFail bf_ = BatchFail::none;
    int bf_slot_ = -1;
#endif
    strata::kernels::SamplerParams sampling_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();   ///< greedy by default; per-request via set_sampling
    const int32_t* hist_d_ = nullptr;   ///< penalty-history row (set_history); null = no penalties apply
    const int32_t* spec_q_ = nullptr;   ///< set_spec_q: the drafter's q rows for the next window (host)
    int spec_nq_ = 0;
    int32_t* d_spec_ = nullptr;          ///< device: kVerifyMaxT draft ids, then kVerifyMaxT q rows
    int hist_len_ = 0;
    bool head_sampling_ = true;          ///< set_head_sampling
#if defined(STRATA_GPU_METAL)
    void* metal_ = nullptr;              ///< the Metal decode window (metal/src/engine/window.cpp): init/run/commit go there
#endif
    std::vector<float> logit_bias_host_;
    float* logit_bias_device_ = nullptr;
    int device_ = -1;                    ///< the device `init` ran on: run/commit switch to it (layer split)
    std::atomic<bool> released_{false};  ///< #267: release_gpu_waits ran (maybe on the watchdog thread): no more windows
    /// #12: the window graph's launcher (launch_window): inline, or on its persistent worker when the launch may block
    /// (HIP, a graph that may not fit the hardware queue).  While a threaded launch is pending the stream cs_ is
    /// locked by the runtime, so the serving code polls with window_query() and joins (window_launched) before it
    /// syncs or enqueues on cs_.  Null until the first launch.
    std::unique_ptr<GraphLauncher> launcher_;
    std::map<cudaGraphExec_t, size_t> graph_nodes_;   ///< #12: each instantiated graph's node count (launch_threaded)
#if __has_include("strata/core/geometry_selected.hpp")
    OwnDispatch* od_ = nullptr;   ///< [claude] q4aql: the window's own-packet dispatch (own_dispatch.hpp); null until used, ~Verifier deletes it
#endif
    bool launch_pending() const { return launcher_ != nullptr && launcher_->pending(); }
    cudaError_t launch_window(cudaGraphExec_t graph, cudaGraphExec_t then = nullptr, bool force_worker = false);
    cudaError_t window_query();
    cudaError_t window_launched();
    cudaError_t window_sync();                       ///< window_launched, then cudaStreamSynchronize(cs_)
    /// The end of a window whose layers are all served: window_sync, but one that does not end within gpu_stall_s() is given up (its waits, and the
    /// other card's, are let go).  False: `err` says what happened, after `who`.
    bool window_end(const char* who, std::string& err, Verifier* other = nullptr);
    cudaError_t stream_op(std::function<cudaError_t()> fn);   ///< a cs_ operation behind a pending launch (its thread)
    cudaError_t commit_launch(cudaGraphExec_t graph);         ///< stream_op(the commit graph)
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    cudaError_t commit_exec(cudaGraphExec_t graph);   ///< [claude 12-24] a batch commit as own packets
#endif
    bool all_resident_ = false;           ///< 100% of experts in [lb_, le_) resident in VRAM: zero-doorbell graph
    /// #871: the zero-doorbell graph plans from the device residency table alone, so it is only right while every
    /// expert of the stage is in VRAM.  A prompt loan, a VRAM shrink or an adaptive swap marks some -1 for a while:
    /// every window then runs the doorbell graph (exec_nr_ / the batch key's top bit), the same as a stage that never
    /// was all-resident.  refresh_ar() looks at the host table before each window.
    bool ar_off_ = false;
    bool ar_on() const { return all_resident_ && !ar_off_; }
    void refresh_ar();
    uint32_t* h_plan_err_ = nullptr; uint32_t* m_plan_err_ = nullptr;   // set by resident_plan on a -1 (all-resident graph)
    const int32_t* h_res_ = nullptr;      ///< the host residency table (VerifyHits::h_res)
    bool device_plan_ = false;            ///< E-6: resident-only layers planned on the device (STRATA_VERIFY_DEVICE_PLAN)
    uint32_t* skip_ = nullptr;            ///< E-6: per group, the ring whose plan the device built (0: the host's)
    unsigned* qcnt_ = nullptr;             ///< S26 STRATA_QFUSE: the HC read's q8_1 group counters (n_embd / 32)
    unsigned long long* slot_off_d_ = nullptr;   ///< E-6: the slot offsets on the device
    int64_t lb_ = 0, le_ = -1;           ///< set_stage: the layers this verifier runs (-1: to the last)
    int handoff_rows_ = 0;               ///< set_handoff_rows (0: kVerifyMaxT)
    const float* hand_in_ = nullptr;
    float* hand_out_ = nullptr;
    uint32_t* hflag_in_h_ = nullptr;     ///< set_handoff_flags: the incoming hand-off's ready word (host / device)
    uint32_t* hflag_in_d_ = nullptr;
    uint32_t* hflag_out_h_ = nullptr;    ///< ... and the outgoing one's
    uint32_t* hflag_out_d_ = nullptr;
    uint32_t* hcount_d_ = nullptr;       ///< handoff_publish's block counter (device memory)
    uint32_t* herr_h_ = nullptr;         ///< the bounded hand-off wait gave up (mapped; the reading stage's)
    uint32_t* herr_d_ = nullptr;
    uint32_t* hdrop_h_ = nullptr;        ///< STRATA_TEST_HANDOFF_DROP: the writing stage withholds its flag (mapped)
    uint32_t* hdrop_d_ = nullptr;
    bool handoff_failed(std::string& err) const;   ///< the bounded hand-off wait timed out in the last window
    int prelaunched_ = 0;                ///< prelaunch ran for a window of this size: run skips staging + launch
    /// The overlapped split: stage this window's inputs and launch its graph now (the graph waits on the hand-off
    /// flag); `run` then only serves the host side.  Called on a helper thread while the previous stage runs.
    bool prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool chain_overlap() const;          ///< this stage hands off through a flag to a next stage that waits on it
    Verifier* next_ = nullptr;
    void* next_user_ = nullptr;
    bool ple_stage() const { return lb_ <= 1 && 1 < le_; }   ///< holds layer 1, where the PLE block runs
    void stage_inputs(int T, const int32_t* tokens, int64_t pos0);
    bool staged_ = false;
    bool copy_used_ = false;
    bool capture_commit(std::string& err);
    bool record_window(int T, cudaStream_t cs, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    bool record_window_body(int T, cudaStream_t cs, std::string& err);
#endif
    // #649: STRATA_VERIFY_TRACE=1 - a host event ring (trace_ev) and GPU breadcrumbs: the profiler's stamp points,
    // per layer and token group, written to mapped memory (null when the trace is off)
    void trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const;
    unsigned long long* trace_h_ = nullptr;
    unsigned long long* trace_m_ = nullptr;
    size_t trace_n_ = 0;
    static constexpr int kProfPer = 33;              // stamps per layer (32 left the hc-read second
                                      // half's up-stamp at slot 32 = the next layer's slot 0: D8)
    bool prof_on_ = false;
    unsigned long long* prof_ = nullptr;              // device: n_layers * kProfPer + 4 stamps
    std::vector<unsigned long long> prof_h_;
    double prof_sum_[2][kProfPer] = {};   // [GDN / QSA layers][stage]
    int64_t prof_windows_ = 0;
    double prof_t_sum_[strata::kernels::kVerifyMaxT + 1][2][kProfPer] = {};   // the same per window size T (1..8), for profile_by_t_report
    int64_t prof_t_win_[strata::kernels::kVerifyMaxT + 1] = {};
    bool rs_on_ = false;                      // STRATA_ROUTE_STATS
#if __has_include("strata/core/geometry_selected.hpp")
    static constexpr int kRouteLogMost = 65536;
    uint32_t* rl_log_ = nullptr;              // STRATA_ROUTE_LOG=FILE (with STRATA_ROUTE_STATS=1): [n_layers][windows][8 words] in pinned host RAM
    int* rl_n_ = nullptr;                     // [n_layers] windows logged
#endif
    unsigned long long* rs_dev_ = nullptr;    // [9 T][n_layers][8 rows]: experts of row r that no earlier row of the window routed to
    int64_t rs_win_[strata::kernels::kVerifyMaxT + 1] = {};
#if __has_include("strata/core/geometry_selected.hpp")
    double rs_ms_[strata::kernels::kVerifyMaxT + 1] = {};   // [claude 12-21] H2(ii): stage-to-stage ms of each T's windows
    int rs_prev_t_ = 0;
    std::chrono::steady_clock::time_point rs_prev_at_{};
#endif

    const WeightTable* wt_ = nullptr;
    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    VerifyHits hits_;
    const NativeHead* head_ = nullptr;
    int max_t_ = 0;
    float* ple_key_ = nullptr;   ///< STRATA_PLE_BATCH: the window rows' PLE key / value projections
    float* ple_val_ = nullptr;
    int last_t_ = 0;
    int64_t last_pos0_ = 0;
    int32_t last_tokens_[strata::kernels::kVerifyMaxT] = {};
    int64_t n_vocab_ = 0;
    cudaStream_t cs_ = nullptr;
    cudaStream_t sh_cs_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    bool virt_ = false;   // [claude] q4ctx: VerifyHits::virt_off is on the device: a table's -1 never stops the zero-doorbell graph
    const std::atomic<bool>* virt_rings_ = nullptr;   // [claude 12-13] VerifyHits::virt_rings
    // [claude q4reg] with virtual slots: every routed (layer, expert) entry of a window counted on the device (the fused top-k
    // plan), so the adaptive tier - blind on the zero-doorbell graph - learns what the decode reads (usage_counts())
    uint32_t* usage_d_ = nullptr;
public:
    const uint32_t* usage_counts() const { return usage_d_; }
    /// [claude 12-27] a tensor-parallel pair: this card counts too (one card is enough, both plan the same routing).  Before the first window
    void set_usage_tp(bool on) { usage_tp_ = on; }
    bool usage_tp_ = false;
    /// [claude 12-27] an expert out of this card's cache is copied into VRAM beside the resident ones' work and computed after them, instead of
    /// being read in place over PCIe (the same bits; two launches more a layer).  Before the first window
    void set_cold_copy(bool on) { cold_copy_ = on && virt_ && staging_ != nullptr; }
    bool cold_copy_ = false;
private:
#endif
    // STRATA_DF_BRANCH: a layer's mixer work that reads only the layer's input, captured as parallel graph branches
    // on these side streams (record_window); the same kernels on the same inputs, only their order is freer
    bool df_branch_ = false;
    cudaStream_t df_side_[2] = {};
    cudaEvent_t df_fork_ = nullptr;
    cudaEvent_t df_join_[2] = {};
    bool mk_in_graph_ = false;   // [claude] #18: a captured window graph holds the persistent kernel (tests: STRATA_TEST_MK_STALL)
    cudaGraphExec_t exec_[strata::kernels::kVerifyMaxT + 1] = {};
    cudaGraphExec_t exec_nr_[strata::kernels::kVerifyMaxT + 1] = {};   // #871: the doorbell variant of a stage that is all-resident otherwise
    bool launched_[strata::kernels::kVerifyMaxT + 1] = {}, launched_nr_[strata::kernels::kVerifyMaxT + 1] = {};   ///< this graph has been launched once (early_ple_flag: a cold first launch raises the PLE flag first)
    // [claude] STRATA_TOPK_SPLIT_MIN=P: windows starting at position >= P run graphs captured with the multi-CTA decode
    // top-k (the same ids; captured on first use); below it the graphs above.  0 / unset: off (one set, as before)
    cudaGraphExec_t exec_l_[strata::kernels::kVerifyMaxT + 1] = {}, exec_nr_l_[strata::kernels::kVerifyMaxT + 1] = {};
    bool launched_l_[strata::kernels::kVerifyMaxT + 1] = {}, launched_nr_l_[strata::kernels::kVerifyMaxT + 1] = {};
    bool long_ = false;
    bool eager_long_ = true;
    void refresh_long(int64_t pos0);
    cudaGraphExec_t& ex(int T) { return long_ ? (ar_off_ ? exec_nr_l_[T] : exec_l_[T]) : (ar_off_ ? exec_nr_[T] : exec_[T]); }
    bool& lau(int T) { return long_ ? (ar_off_ ? launched_nr_l_[T] : launched_l_[T]) : (ar_off_ ? launched_nr_[T] : launched_[T]); }
    // fork 34a35db (STRATA_SIDE_MIXER=1): the GDN gates and the QSA indexer on a branch of the window's graph beside the
    // mixer's projections, joined before the recurrence / the attention
    cudaStream_t side_ = nullptr;
    cudaEvent_t mfork_ = nullptr, mjoin_ = nullptr;
    // fork b063c13 (STRATA_SIDE_MIXER=2): a second branch for the GDN gate projection and the QSA queries' chain
    cudaStream_t side2_ = nullptr;
    cudaEvent_t pfork_ = nullptr, pjoin_ = nullptr;
    cudaGraphExec_t commit_exec_ = nullptr;

    // mapped staging (host pointer, device alias)
    int32_t* h_tok_ = nullptr;   int32_t* m_tok_ = nullptr;     // T
    int32_t* h_step_ = nullptr;  int32_t* m_step_ = nullptr;    // T * kStepCount
    int32_t* h_pos_ = nullptr;   int32_t* m_pos_ = nullptr;     // T * n_head
    int32_t* h_commit_ = nullptr; int32_t* m_commit_ = nullptr; // [n_keep, n_keep-1, pos_0 .. pos_{T-1}]
    float* h_ple_ = nullptr;     float* m_ple_ = nullptr;       // T * n_embd
    int32_t* h_out_ = nullptr;   int32_t* m_out_ = nullptr;     // T argmax ids
    // STRATA_TAP_FILE (off by default; nothing is allocated or captured without it): the DFlash2 experiment's hook.
    // After each layer in STRATA_TAP_LAYERS (default 5,15,25,35,45) the window copies the layer's completed output
    // (the residual with its pending FFN write applied, the mean of the hc streams) per row; run() appends
    // (pos, token, taps) records to the file.
    bool tap_on_ = false;
    bool tap_block_ = false;                      ///< set_taps(..., block_input): the next layer's input (core/tap_plan.hpp), not the layer output
    std::vector<int> tap_req_;                    ///< set_taps
    std::vector<int> tap_layers_;                 ///< the tapped layer ids (zero-based; completed outputs, or block inputs of that layer)
    std::vector<int> tap_slot_;                   ///< layer -> slot in tap_layers_, or -1
    float* tap_dev_ = nullptr;                    ///< [max_t][n_taps][n_embd]
    float* tap_scratch_ = nullptr;                ///< one row's streams, [hc][n_embd]
    float* h_tap_ = nullptr;     float* m_tap_ = nullptr;       ///< the mapped copy of tap_dev_
    std::FILE* tap_file_ = nullptr;
    void tap_write(int T, const int32_t* tokens, int64_t pos0);
    uint32_t* h_nf_ = nullptr;   uint32_t* m_nf_ = nullptr;     // #879: kVerifyMaxT * kNonfiniteBlocks flags
    int nf_row_ = -1;                     ///< nonfinite_row()
    int64_t nf_pos_ = -1;                 ///< nonfinite_pos()
    uint32_t nf_mask_ = 0;                ///< nonfinite_in(): bit t = row t
    void note_nonfinite(int T, const int64_t* pos_b);   ///< the window's flags (+ STRATA_NAN_INJECT) -> nf_row_
    float* h_x_ = nullptr;       float* m_x_ = nullptr;         // doorbell payload: T * n_embd
    int32_t* h_ids_ = nullptr;   int32_t* m_ids_ = nullptr;     // T * k
    float* h_w_ = nullptr;       float* m_w_ = nullptr;         // T * k
    uint32_t* h_seq_ = nullptr;  uint32_t* m_seq_ = nullptr;
    uint32_t* h_flag_ = nullptr; uint32_t* m_flag_ = nullptr;
    uint32_t* h_flagA_ = nullptr; uint32_t* m_flagA_ = nullptr;  // the GPU plan is in place
    uint32_t* h_flagB_ = nullptr; uint32_t* m_flagB_ = nullptr;  // the PCIe share's DMA copies have landed
    bool pcie_off_ = false;                                       // no PCIe share ever (--pcie-frac 0)
    // set_pcie_balance: per step (layer x group, stride 2 groups) the GPU's clock as the plan arrives, as the PCIe
    // part starts and as it waits for the CPU rows (4 words a step); the pool's ms, its experts, the PCIe ones, and
    // whether the step had a plan
    unsigned long long* h_bal_ = nullptr; unsigned long long* m_bal_ = nullptr;
    std::vector<double> bal_p_;
    std::vector<int32_t> bal_nc_, bal_np_;
    std::vector<char> bal_ok_;
    PcieModel* bal_ = nullptr;
    bool bal_paused_ = false;
    void pcie_balance_window(int64_t steps, int G);
    cudaEvent_t commit_done_ = nullptr;   // recorded after an async commit (set_commit_async); see wait_commit
    bool commit_pending_ = false;
    cudaStream_t copy_ = nullptr;                                 // the copy engine's stream (DMA of missed experts)
    struct FlagSet { uint32_t* flag; uint32_t value; };
    FlagSet flag_sets_[2 * 64 * 2] = {};                          // host-function arguments, one per (layer, group)
    static void fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes);
    static void raise_flag(uint32_t* flag, uint32_t value);
    int32_t* h_plan_ = nullptr;  int32_t* m_plan_ = nullptr;     // counts | start | dst | tok | ptr (as int32 pairs)
    int64_t plan_i32_ = 0;                                        // int32 words in the plan block
    GpuPlanSink sink_;
    uint32_t cur_layer_ = 0;
    static void publish_plan(void* ctx);
    void set_plan_slot(int grp);
    bool split_ = false;   // opt-in (--spec-split): exact but slower, see the overlap study
    std::function<bool(cudaStream_t, std::string&)> pre_launch_;   // set_pre_launch
    int groups_[strata::kernels::kVerifyMaxT + 1] = {};
#if __has_include("strata/core/geometry_selected.hpp")
    bool serve_one_group_ = false;   // [claude 12-15] serve_rings for a batch window (one group)
#endif
    float* peer_rows_ = nullptr;
    int32_t* h_peer_kind_ = nullptr; int32_t* m_peer_kind_ = nullptr;
    float* h_ymiss_ = nullptr;   float* m_ymiss_ = nullptr;     // T * k * n_embd
    // STRATA_TEST_L3_PF (opt-in): the next layer's predicted non-resident experts - its router logits, the predicted
    // ids and their per-token ready flags (host-mapped).  Recorded inline right after each layer's doorbell; the CPU
    // dispatch of that layer reads them after its own experts.  Unset: never allocated.
    float* pf_log_ = nullptr;
    int32_t* h_pf_ = nullptr; int32_t* m_pf_ = nullptr;     // [n_layers][max_t_][kRouteProbeP]
    int32_t* h_pfr_ = nullptr; int32_t* m_pfr_ = nullptr;   // [n_layers][max_t_] ready flags

    // device
    void* arena_ = nullptr;
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *commit_ = nullptr;
    float *ple_ = nullptr, *emb_ = nullptr, *R_ = nullptr, *mixed_ = nullptr, *bo_ = nullptr;
    float *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *xn_ = nullptr;
    uint8_t* xq_ = nullptr;                                   // T columns of q8_1
    unsigned *h_mk_stall_ = nullptr, *m_mk_stall_ = nullptr;   // STRATA_MEGAKERNEL: a phase that never completed (mapped)
    unsigned* mk_counters_ = nullptr;
    const NativeHead* tp_head_half_ = nullptr;   // set_tp_head_split
    int64_t tp_head_row0_ = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    bool hs_avail_ = false, hs_mode_ = true;      // [claude] q4tp2: tp_hs_init / tp_hs_mode
    const NativeHead* hs_half_ = nullptr;
    int64_t hs_row0_ = 0;
    cudaGraphExec_t hs_alt_[4][strata::kernels::kVerifyMaxT + 1] = {};           // the other head mode's exec_, exec_nr_, exec_l_, exec_nr_l_
    bool hs_alt_lau_[4][strata::kernels::kVerifyMaxT + 1] = {};
    void hs_drop_alt();
#endif
    float *hv_own_ = nullptr, *hv_peer_ = nullptr;   // the split head's picks (T x 4 floats each)
    int32_t *h_hchk_ = nullptr, *m_hchk_ = nullptr;   // STRATA_TP_HEAD_CHECK: the full-vocabulary pick beside the split one (mapped)
    long long hchk_rows_ = 0, hchk_bad_ = 0;                         // STRATA_MEGAKERNEL: the persistent kernel's phase counters
    uint8_t* xil_ = nullptr;                                  // fork F4: the interleaved copy of xq_'s 2-4 columns
    uint8_t* sh_xq_ = nullptr;                                // T columns of q8_1 for shared expert branch
    float *qkv_L_ = nullptr, *h_L_ = nullptr, *gate_L_ = nullptr, *beta_L_ = nullptr;   // per GDN layer
    float *z_ = nullptr, *y_ = nullptr, *y_dummy_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *idx_raw_L_ = nullptr;
    float *qidx_ = nullptr, *scores_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr, *attn_scratch_ = nullptr;
    float* tail_snap_ = nullptr;                              // per QSA layer
    int32_t* sel_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *hit_out_ = nullptr;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr;
    int32_t* plan_ = nullptr;                                     // device copy of the plan block
    uint8_t* staging_ = nullptr;                                  // VRAM slots for the PCIe share of the misses
    static constexpr int64_t kStagingBlobs = 16;
    static constexpr int64_t kPcieGroupRows = 4;                  // the PCIe call's groups side by side (of <= 16)
    uint8_t* hit_xq_ = nullptr;
    uint8_t* nat_xq_ = nullptr;   // plan v0.3 P6: q8_1 activations for a native pack's grouped experts
    float* nat_xr_ = nullptr;     // APR: the Hadamard-rotated expert input (the shared expert and the CPU keep xm); nullptr
                                  // unless some layer's gate/up is folded
    const float* had_sx_ = nullptr;   // APR: device sign vectors for x (n_embd) and h (n_ff); nullptr = identity
    const float* had_sh_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float *head_mixed_ = nullptr, *head_inj_ = nullptr, *head_logits_ = nullptr;
    uint16_t* sh_bf16_ = nullptr;
    uint8_t* arg_scratch_ = nullptr;   ///< argmax_rows' partials and counters
    int32_t* one_ = nullptr;           ///< device {1}: the n_keep of a one-token window, which commits itself
    float *sh_gate_ = nullptr, *sh_up_ = nullptr, *sh_g_ = nullptr;
    float* hist_snap_ = nullptr;                              // T * NG_HIST * NG_HC_DIM
    int64_t cap_ = 0, max_blocks_ = 0, attn_scratch_floats_ = 0;
#if STRATA_QSA_DPF_LAYOUT
    // [claude lctx-20261211] DPF (qsa_decode_select_dpf): per QSA layer a list [max_blocks] and control ints [4]; one bit row and
    // the 8 bounds (scratch); the host epoch (staged after the positions) and the last staged window it was decided for
    int32_t* dpf_list_ = nullptr;
    int32_t* dpf_ctl_ = nullptr;
    uint32_t* dpf_bits_ = nullptr;
    float* dpf_L_ = nullptr;
    int32_t* dpf_hist_ = nullptr;   ///< [8][65536] the rows' score histograms (zero between calls)
    int32_t dpf_epoch_ = 0;
    int64_t dpf_prev_pos0_ = -1;
    bool dpf_prev_long_ = false;
#endif
};

}  // namespace strata::core
