// include/strata/core/mtp_batch.hpp - one draft for each of up to 16 streams in one pass over the MTP layer (src/core/mtp_batch.cpp).
//
// The weights are a loaded MtpDrafter's (its projections tiled once more for the wide multiply).  A slot's K/V of the layer is a ring of
// its last W cells here: no page table, no host copy, nothing shared with the solo drafter's K/V.  A round takes every slot's newly
// committed rows (final residual row + the token after it), appends their K/V, and drafts one token from each drafting slot's last row.
// Only committed rows are written, so there is nothing to undo after a rejected draft.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>

namespace strata::core {
class MtpDrafter;
class OwnDispatch;

class MtpBatch {
public:
    static constexpr int kSlots = 16, kRows = 32;
    struct Row { int32_t token, slot, cell, src; };   ///< src: the residual row in `hidden`; token: the one at cell + 1
    MtpBatch() = default;
    ~MtpBatch();
    MtpBatch(const MtpBatch&) = delete;
    MtpBatch& operator=(const MtpBatch&) = delete;
    /// On the drafter's card, after its load and bind.  False: this card / pack / memory does not take it (err says why; nothing is kept).
    bool init(MtpDrafter& d, int slots, int window, std::string& err);
    /// The stream the rounds run on: the one that writes `hidden`, i.e. this card's windows.  A round is then ordered behind the window and its commit
    /// by the hardware queue itself, with no wait between queues (1.4 ms through HIP), and never beside another kernel that holds the whole
    /// card for its grid barrier.  Before each round (nothing happens while it stays the same); without it: a stream of its own.
    bool run_on(cudaStream_t s);
    bool ready() const { return ready_; }
    uint64_t vram_bytes() const { return vram_; }
    int window() const { return W_; }
    void reset(int slot) { first_[slot] = next_[slot] = 0; }      ///< an empty ring
    int32_t next_cell(int slot) const { return next_[slot]; }     ///< the cell the ring continues at (0 with an empty one: anywhere)
    /// `hidden`: residual rows, hc * n_embd floats each (this card).  rows[0, S): the drafting slots' last rows, one a slot; rows[S, T): the
    /// other new rows.  A slot's rows continue its ring; a gap empties it first.  out / prob: S drafts.  S == 0: the K/V only.
    bool round(const float* hidden, const Row* rows, int T, int S, int32_t* out, float* prob, std::string& err);
    /// round() in two halves: begin() returns once the round is launched, finish() with its S drafts.  One round at a time.
    bool begin(const float* hidden, const Row* rows, int T, int S, std::string& err);
    bool finish(int32_t* out, float* prob, std::string& err);
    cudaStream_t stream() const { return cs_; }
private:
    bool record(int T, int S, const float* hidden, std::string& err);
    void release();
    MtpDrafter* d_ = nullptr;
    bool ready_ = false;
    int device_ = 0, slots_ = 0, W_ = 0;
    uint64_t vram_ = 0;
    bool own_stream_ = false;
    int live_ = 0;   ///< the launched round's drafts
    cudaStream_t cs_ = nullptr;
    OwnDispatch* od_ = nullptr;
    struct Key { int T, S; const float* h; bool operator<(const Key& o) const { return T != o.T ? T < o.T : S != o.S ? S < o.S : h < o.h; } };
    std::map<Key, cudaGraphExec_t> execs_;
    int32_t first_[kSlots] = {}, next_[kSlots] = {};
    // the round's integers, mapped and on the card: tok, src, slot, cell [kRows] each, then posk, posq, dslot, dlast, dfirst
    static constexpr int kTok = 0, kSrc = 32, kSlot = 64, kCell = 96, kPosK = 128, kPosQ = 256, kDSlot = 768, kDLast = 784, kDFirst = 800, kInts = 816;
    int32_t *h_in_ = nullptr, *m_in_ = nullptr, *in_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;
    void *arena_ = nullptr, *ring_ = nullptr;
    uint8_t* tiles_[6] = {};   ///< fc_embedding, fc_hidden, q, k, v, o: int8 tiles, then FP16 scales (df2_q8_tile)
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr, *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr;
    float *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr, *xn_ = nullptr, *xd_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qf_ = nullptr, *q_ = nullptr;
    float *part_ = nullptr, *attn_ = nullptr, *gated_ = nullptr, *rl_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    float *sg_ = nullptr, *su_ = nullptr, *sgate_ = nullptr, *logits_ = nullptr, *prob_ = nullptr, *dinj_ = nullptr;
    int8_t* xi_ = nullptr;
    uint8_t *xq_ = nullptr, *sq_ = nullptr, *esc_ = nullptr, *asc_ = nullptr;
    unsigned* qcnt_ = nullptr;
    int32_t *ids_ = nullptr, *edst_ = nullptr, *etok_ = nullptr, *gstart_ = nullptr, *gcnt_ = nullptr, *oid_ = nullptr;
    unsigned long long* gptr_ = nullptr;
};
}  // namespace strata::core
#endif
