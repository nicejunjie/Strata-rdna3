// include/strata/core/dflash2.hpp - the DFlash2 drafter for Qwen3.8-Flash-Next on the GPU (CUDA and HIP).
//
// incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0) is a block drafter: 5 transformer layers of hidden 2560 that read the target's hidden
// states (the mean of the 4 hyper-connection streams after layers 5, 15, 25, 35, 45) as context and, from the last accepted token plus
// 7 mask tokens, produce 7 draft tokens in one forward pass.  A candidate selector (the head's top-16 per row, a rank-256 bilinear
// score between the previous pick and each candidate) picks the path left to right.  tools/dflash2_pack.py packs it as Q8_0.
//
//   context    taps (5 x 2560 per accepted row) -> fc (12800 -> 2560) -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % R
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's keys stay outside
// it, so a rejected draft leaves nothing to roll back.  One CUDA graph per context-row count n = 1..8 holds the context update and the
// block; the host stages the positions and the anchor and waits for the 7 drafts.
//
// [claude] df2q4: the same drafter also runs RadixArk/Qwen4-35B-A3B-Dflash2 (hidden 2048, 16 heads over 2 K/V heads, inter 6144, the same 5
// layers / conv / selector; taps of layers 19, 23, 27, 31, 35 read as block inputs, --draft-tap block-input).  load() accepts exactly these
// two shapes, and the pack's hidden must be the compiled target's n_embd (kCompiledGeometry), so the Qwen4 pack loads in the q4_lite build only.
#pragma once

#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/dflash2.hpp"   // [claude] q4dfuse: Df2Mat
#include <memory>
#include <mutex>
#endif

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers (about 0.8 GB).
    bool load(const std::string& pack_path, int device, std::string& err);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err);
    /// Tests: an embedding callback and a head given as raw rows of `head_type` (a native_mmvq type).
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, cudaStream_t)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);

    /// A new request: the ring is empty again.
    void reset() { have_ctx_ = 0; floor_ = 0; ring_pos_.assign((size_t) kRing, -1); seq_.clear(); }

    /// [claude] df2q4 serve: the token sequence the ring was built from and the position each ring slot holds (host-side), so a later
    /// request that reuses a prefix of the session (the live conversation, a checkpoint, a parked conversation) can tell which ring rows
    /// still belong to it.  Call after every context row the ring took: n tokens at positions pos0 ... (those whose taps were written).
    void note_rows(const int32_t* tok, int64_t n, int64_t pos0);
    void note_rows(const int64_t* tok, int64_t n, int64_t pos0);
    /// A serve request whose session already holds positions [0, resume) of `ids` (those rows are not read again): keeps the ring rows
    /// of the longest prefix the ring's own sequence shares with `ids` (a row's taps depend on every token before it), drops the rest,
    /// and returns the first position of the unbroken run of kept rows that ends at resume - 1 (0: the whole window is there).  Ring rows below that position are never attended to: until the window has moved past it, a round
    /// runs without its graph with a window that starts there (draft()).  resume == 0: a fresh start.
    int64_t begin_request(const int64_t* ids, int64_t n_ids, int64_t resume);
    int64_t floor() const { return floor_; }
    int device() const { return device_; }
    /// [claude] df2q4 TP: requests whose first round found prompt rows of its window without taps (a prompt path that did not tap
    /// them): the floor went above them, as for a restored prefix
    int64_t missing_floors = 0;
    int64_t eager_rounds = 0;   ///< rounds run without their graph because the ring's valid rows started above the window's start
    /// Context rows without a draft: `n` rows of taps (device, [n][5 * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-19] context() without its host wait (n <= kRows): the same kernels on the same stream, then ctx_event() recorded,
    /// all on `s` - the stream that next writes `taps_dev` (no cross-stream wait: 12-19 one C16 run hung with one); this drafter's next call that stages
    /// h_meta_ waits for it on the host (ctx_wait) - by then long done.  --batch plain windows: the GPU no longer idles for it.
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, cudaStream_t s, std::string& err);   // on stream s
    cudaEvent_t ctx_event() const { return ctx_ev_; }
    /// [claude 12-19] also every clone's pending pass (clones share this drafter's scratch: Fable review 12-19)
    static void ctx_many_wait();   ///< [claude 12-24] the last context_many()'s pass is over
    void ctx_wait() {
        ctx_many_wait();
        if (ctx_pending_) { cudaEventSynchronize(ctx_ev_); ctx_pending_ = false; }
        for (Dflash2Drafter* c : clones_) if (c->ctx_pending_) { cudaEventSynchronize(c->ctx_ev_); c->ctx_pending_ = false; }
        if (parent_ != nullptr && !wide_) const_cast<Dflash2Drafter*>(parent_)->ctx_wait();   // a clone without its own scratch: its siblings' passes too
    }
#endif
    /// One round: the new context rows (n_new in 1..8: the committed window rows, taps device [n_new][5 * n_embd], positions pos0 ...),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries (the
    /// selector's pick and its probability).  The taps pointer must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);

#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude] q4tp2 (selected-geometry builds, tensor parallel): the draft head's rows [row0, R) run on the other card `dev` while
    /// this card runs [0, row0): this card sends the head's q8_1 rows over mapped host memory, each card takes the top-16 partials of
    /// its blocks, and this card merges them (df2_topk_part_range / df2_topk_merge2: the picks df2_topk gives over the R rows).
    /// Two row counts R: set 0 the round's usual head (draft_head_rows(0): the prefix, or the whole head with no prefix), set 1 the
    /// whole head of the prefix's whole-head rounds (draft_head_rows(1), 0 without a prefix).  For set i the other card holds rows
    /// [row0[i], R_i) at w[i] (a NativeHead's load_rows, type `type`); row0[i] = draft_head_row0(i), the middle top-k block edge.
    /// Needs the head read in place (no gathered draft vocabulary); false (and `err`) otherwise, the drafter then runs as before.
    /// Call after prepare(); the round graphs are captured again.
    bool set_head_peer(int dev, int type, const void* const w[2], std::string& err);
    int64_t draft_head_rows(int set) const { return set == 0 ? n_dvocab_ : n_full_; }
    static int64_t draft_head_row0(int64_t rows) { return rows <= 0 ? 0 : (rows + kDf2HeadBlocks - 1) / kDf2HeadBlocks * (kDf2HeadBlocks / 2); }
    static constexpr int kDf2HeadBlocks = 64;   ///< df2_topk's blocks a row (kDf2TopBlocks)
    bool head_peer_on() const { return hs_on_; }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude ms-20261214] G4b, after upstream f70368b99 (Niko1221/Strata, "per-slot drafters sharing the pack and head ... solo<->slot
    /// ring handoff"; adapted to this drafter's ring_pos_ / seq_ / floor_ / prefix head): a batch slot's drafter shares this one's pack,
    /// embedding, draft head AND its round scratch (every round of a clone runs on draft_many's one stream, never beside the parent's)
    /// and owns only its ring (at `ring_mem`, ring_bytes(): the caller's memory - the batch slots' cache slots), its round staging,
    /// RoPE tables, streams and graphs.  After the parent's bind; then prepare(taps) on the clone's own taps buffer.
    bool clone_from(const Dflash2Drafter& parent, uint8_t* ring_mem, std::string& err);
    uint64_t ring_bytes() const { return (uint64_t) L_ * 2 * kRing * NKV_ * HD_ * 4; }
    /// The other drafter's context exactly (ring rows, ring_pos_, seq_, floor_, the prefix head's last high position): a request that
    /// moves between the solo session and a batch slot.  Same card and shape; both streams finish first.
    bool copy_state_from(Dflash2Drafter& src, std::string& err);
    /// [claude ms-20261214] G4b's one draft pass: the rounds of several drafters on ONE stream (each its round graph, the first drafter's
    /// stream), one wait for all.  Per drafter as its draft(); n == 1: draft() itself.  Each drafter's graph was captured on its own
    /// taps buffer (taps[i]).
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-23] `most`: how many drafts a drafter the next window can take.  The head, the top-k and the selector then run over those
    /// rows only (the same first `most` drafts, the rest come back as -1); more than 8 drafters go in rounds of up to 8.
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-24] the waiting rows of up to 16 slots (at most 64) into their rings in one pass on `cs`, no drafts, no host wait
    /// The first drafts of the next draft_many() by another drafter: called once its candidates are queued, with where its drafters
    /// begin in the caller's list (0, or a chunk's first), their number and the list to fill in their order (-1: DFlash2's own).  Not called on a head path that cannot take them.  Empty: off.
    static std::function<void(int, int, int32_t*)> first_drafts;
    /// [claude 12-25] the other card's own queue while it is free behind its part of the round: a short round's head is then shared (its rows [row0, R)
    /// computed there, in that queue: nothing of a second queue runs beside a window's grid barriers).  null: such a head on one card
    static void* peer_queue;
    static bool context_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0, cudaStream_t cs, std::string& err);
#endif
    static bool draft_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0,
                           const int32_t* anchor, int32_t* const* drafts, float* const* probs, std::string& err, int most = kDrafts);
#else
    static bool draft_many(Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0,
                           const int32_t* anchor, int32_t* const* drafts, float* const* probs, std::string& err);
#endif
    /// [claude 12-15] the wide head (STRATA_BATCH_DF2_WIDE, default on): a clone's head input rows and logits live after its ring in
    /// its slot's memory (wide_bytes()), and its round graph stops before the head (its selector projection done); draft_many runs ONE
    /// df2_head_wide over every slot's rows (slot idx's area at idx * stride from slot 0's), then each clone's post graph (top-k +
    /// selector).  A round that reads the whole head (use_full_) keeps its whole graph.  After clone_from, before prepare.
    static bool wide_on();
    /// `max_rows`: an upper bound of the head's rows known before bind (the target's vocabulary); set_wide checks the bound head fits
    uint64_t wide_bytes(int64_t max_rows) const;
    bool set_wide(int idx, uint64_t stride, int64_t max_rows, std::string& err);
#if __has_include("strata/core/geometry_selected.hpp")
    /// [claude 12-19] the batch slots' cache slots are the batch's (true) or the experts' (false): STRATA_DF2_SLOT_GUARD=1 checks slot drafters' writes
    static void set_slots_owned(bool owned);
    bool capture_ctx_once(int n, std::string& err);   ///< [claude 12-19] one attempt of capture_ctx
#endif
#endif
    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    cudaStream_t stream() const { return cs_; }
    /// Diagnostics (STRATA_DF2_DUMP): the final normalized block rows of the last draft(), host copy.
    bool debug_rows(std::vector<float>& rows, std::string& err);

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const void* q8(const std::string& name) const { return blob_ + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// planar Q8 matrices (1..3 of them, same input width) times the planar activations in xqp_ / xdp_ (ncols columns)
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err);
    bool record_block(cudaStream_t cs, std::string& err);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err);
    struct Prof;
    Prof* prof_ = nullptr;
    void stamp(const char* name);
    void prof_collect();
    void prof_report() const;
    void prof_free();

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
#if defined(STRATA_USE_HIP) && __has_include("strata/core/geometry_selected.hpp")
    struct CloneStreams {   // [claude 12-23] the stream pair all slot clones of one parent run on
        cudaStream_t a = nullptr, b = nullptr;
        ~CloneStreams() { if (a) cudaStreamDestroy(a); if (b) cudaStreamDestroy(b); }
    };
    mutable std::shared_ptr<CloneStreams> clone_streams_;   ///< a parent's, made by its first clone
    std::shared_ptr<CloneStreams> own_streams_;             ///< a clone's: cs_ and cs2_ are this pair
#endif
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    uint64_t vram_ = 0;
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    int round_window_ = 2048;       ///< the attention window of the round being recorded (window_; less only in a round below floor_)
    bool check_ring_ = false;       ///< begin_request: the first round checks that every row of its window was written
    int64_t floor_ = 0;             ///< begin_request: ring rows below this position do not belong to the session (0: none)
    std::vector<int64_t> ring_pos_; ///< per ring slot: the position whose row it holds (-1: none known)
    std::vector<int64_t> seq_;      ///< the tokens of the session the ring rows belong to (position = index)
    int dyn_stride_ = 640;          ///< a block row's dynamic conv kernels: [prepare, finish] x 2 taps x (N_ / group_) groups (640 Flash-Next, 512 Qwen4)
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    bool bound_ = false;

    // device buffers
    int32_t* d_meta_ = nullptr;     ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [24..31] block tokens
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;      ///< pinned: 7 draft tokens then 7 probabilities
    float* hp_out_ = nullptr;
    float *kring_[8] = {}, *vring_[8] = {};
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update, which runs beside the block
    float* xdc_ = nullptr;
    cudaStream_t cs2_ = nullptr;    ///< the context update's branch of the round graph
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_ctx_[8] = {};
    bool fork_ = false;             ///< recording the forked graph: layer l's attention waits for ev_ctx_[l]
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    cudaGraphExec_t exec_[kRows + 1] = {};
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4lat: the prefix draft head (bind): the round reads the head's first n_dvocab_ rows unless a token at or past them
    // is in the last kHighWindow positions of the session, when it reads all n_full_ rows (exec_full_, the same round's graphs)
    static constexpr int64_t kHighWindow = 512;
    friend class MtpBatch;   // (kSpecialFrom)
    static constexpr int32_t kSpecialFrom = 248044;   ///< Qwen4's control / added tokens (token_type != 1): the chat template's, not text
    bool high(int64_t tok) const { return tok >= n_dvocab_ && tok < kSpecialFrom; }
    int64_t n_full_ = 0;            ///< the whole head's rows when the prefix is in use (0: no prefix)
    int64_t last_high_ = -1;        ///< the last session position whose token is >= n_dvocab_
    bool use_full_ = false;         ///< recording / running the whole-head round
    cudaGraphExec_t exec_full_[kRows + 1] = {};
    bool wide_ = false;                     ///< [claude 12-15] set_wide
    int wide_idx_ = 0;
    uint64_t wide_stride_ = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    void leave_batch();
#endif
    cudaGraphExec_t exec_post_ = nullptr;   ///< top-k + selector over this clone's logits (wide rounds)
    // [claude 12-19] the draft head's context ring (STRATA_DF2_RING=R with a vocabulary file): the gathered head holds the file's
    // tokens + the control tokens (static) and R slots that take the tokens the session sees (prompt and replies), oldest out.
    // Shared by a drafter and its clones; the rows move in ring_flush, on the round's stream, before its graph.
    struct Ring {
        std::mutex mu;
        std::vector<int32_t> slot_of;    ///< token -> slot (-1: not in the head)
        std::vector<int32_t> slot_tok;   ///< slot -> token
        std::vector<int32_t> pend;       ///< (slot, token) pairs not on the GPU yet
        int64_t n_static = 0, cap = 0, next = 0, moved = 0;
        const void* full = nullptr;      ///< the whole head (rows by token id)
        int64_t row_bytes = 0;
        int32_t* h_pairs = nullptr;      ///< pinned, mapped: the pairs the scatter reads
        int32_t* d_pairs = nullptr;
        cudaEvent_t done = nullptr;      ///< the last scatter finished reading h_pairs
    };
    std::shared_ptr<Ring> ring_;
    void ring_note(const int32_t* tok, int64_t n);
    bool ring_flush(cudaStream_t s);
public:
    int64_t full_rounds = 0;        ///< rounds that read the whole head
private:
#endif
    const float* graph_taps_ = nullptr;
    int64_t have_ctx_ = 0;
    cudaEvent_t ev_a_ = nullptr, ev_b_ = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    cudaEvent_t ctx_ev_ = nullptr;   // [claude 12-19] context_async's completion
    bool ctx_pending_ = false;
    mutable std::vector<Dflash2Drafter*> clones_;   // [claude 12-19] the slot drafters cloned from this one (their passes share its scratch)
    const Dflash2Drafter* parent_ = nullptr;
#endif
    bool timing_ = false;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4tp2: the draft head split (set_head_peer)
    bool hs_on_ = false;
    int hs_dev_ = -1;
    int hs_split_[2] = {};                  ///< per set (0: the round's usual head, 1: the prefix's whole-head rounds): the split block
    int64_t hs_row0_[2] = {};
    const void* hs_w_[2] = {};
    int hs_type_ = -1;
    int hs_set() const { return use_full_ && n_full_ > 0 ? 1 : 0; }
    int64_t hs_rows(int f) const { return f == 1 ? n_full_ : n_dvocab_; }
    cudaStream_t hs_cs_ = nullptr;          ///< the other card's stream
    cudaGraphExec_t hs_exec_[2] = {};       ///< the other card's part of a round, per set: wait, copy the q8_1 rows, its rows of the head, its partials, publish
    class OwnDispatch* od_ = nullptr;      ///< [claude] q4aql: own-packet dispatch of the round graphs (own_dispatch.hpp); ~Dflash2Drafter deletes it
    uint8_t* hs_xq0_ = nullptr;             ///< (other card) the head's q8_1 rows
    float* hs_logits0_ = nullptr;           ///< (other card) [kDrafts][R - row0], the larger set's
    uint32_t* hs_scr0_ = nullptr;           ///< (other card) its partials, df2_topk's scratch layout
    uint32_t* hs_cnt0_ = nullptr;           ///< (other card) handoff_publish's block counter
    uint32_t* hs_cnt1_ = nullptr;           ///< (this card) the same
    uint8_t *hs_hd1_ = nullptr, *hs_hd0_ = nullptr;   ///< hs_host_'s device addresses on this card and on the other
    uint8_t* hs_host_ = nullptr;            ///< mapped, portable: [0] q8_1 flag, [1] partials flag, [2] this card's wait error, [3] the other's; +64 the q8_1 rows; then the partials
    size_t hs_xq_bytes_ = 0;
    void hs_record_peer(cudaStream_t cs, int f);
    void hs_free();
    // [claude] q4dfuse: the fused GEMM + elementwise launches (kernels/dflash2.hpp df2_gemm_*; STRATA_DF2_FUSE=0 turns them off)
    bool fused_ = false;
    int fmask_ = 0;
    bool shared_ = false;                   ///< [claude ms-20261214] a clone: blob_, dvocab_, dhead_ are the parent's
    /// draft() split for draft_many: stage the round (pre: graph, staging; false + err on failure), launch it on `cs`, read it back
    bool round_stage(const float* taps, int n_new, int64_t pos0, int32_t anchor, bool& eager, std::string& err);
    bool round_launch(cudaStream_t cs, int n_new, std::string& err);
    void round_finish(int n_new, int64_t pos0, int32_t* drafts, float* probs);
    kernels::Df2Mat mat(const std::string& name, float* out) const;
    uint8_t* xqp2_ = nullptr;               ///< the second planar activation buffer (a fused launch reads one and writes the other)
    // [claude 12-15] the batched round (draft_many, STRATA_DF2_BATCH): every wide slot's block rows through each GEMM once
    struct Batch;
    static Batch* batch_of(int device, bool create);
#if __has_include("strata/core/geometry_selected.hpp")
    static bool batch_alloc(Batch* bt, std::string& err);   ///< [claude 12-19] its buffers + capture stream, at startup
#endif
    cudaGraphExec_t ctx_exec_[kRows + 1] = {};   ///< the round's context part alone (meta copy + record_context), per n_new
    bool capture_ctx(int n, std::string& err);
    bool full_head_tail(cudaStream_t cs, std::string& err, bool do_head);
#if __has_include("strata/core/geometry_selected.hpp")
    static bool record_block_batched(Batch& b, int G, cudaStream_t cs, std::string& err, int block_rows);
#else
    static bool record_block_batched(Batch& b, int G, cudaStream_t cs, std::string& err);
#endif
    float* xdp2_ = nullptr;
    uint32_t* fcnt_ = nullptr;              ///< the fused launches' unit counters: [0, 256) the block's, [256, 512) the context's
    const Dflash2Drafter* hparent_ = nullptr;   ///< [claude 12-17] a clone's parent (its head split: the batched head's other half)
#if __has_include("strata/core/geometry_selected.hpp")
    static bool batch_head_split(Batch& b, Dflash2Drafter* const* ds, int n, const Dflash2Drafter* w0, int gmax, cudaStream_t cs, std::string& err, int kd);
    /// [claude 12-23] every slot's context rows in one pass (each GEMM once, not once a slot).  False + empty err: not here (the slots' own graphs)
    static bool batch_context(Batch& b, Dflash2Drafter* const* ds, int n, const float* const* taps, const int* n_new, const int64_t* pos0, cudaStream_t cs, std::string& err);
#else
    static bool batch_head_split(Batch& b, Dflash2Drafter* const* ds, int n, const Dflash2Drafter* w0, int gmax, cudaStream_t cs, std::string& err);
#endif
#endif
};

}  // namespace strata::core
