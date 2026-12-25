#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <functional>
#include <string>

namespace strata::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index);
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error);
// conversation_kv_save(from) + conversation_kv_restore(to) without a host image, for two states of the same layout.
// The copies are complete on return; the residency refresh is queued on the legacy stream like the restore's.
// `queued`: the copies are only queued on the private copy stream, the refresh is ordered after them on the device,
// and the caller synchronizes the device before it reads or writes either state.
// `from_page` (states of the shared K/V pool only): pages [0, from_page) are the same on both sides already and are not copied
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error, bool queued = false,
                          int64_t from_page = 0);
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude 12-25] what conversation_kv_save calls on this thread after every piece it copied (16 MiB at most); empty: nothing.  It may not touch the
/// state being saved or the conversation cache, and leaves the current device as it was
extern thread_local std::function<void()> g_kv_save_between;
/// Test: how many of the pages [0, pages) differ between the two states (every pool, byte for byte); -1: could not compare
int64_t conversation_kv_differ(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, int64_t pages);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-23] the indexer's keys of the first `upto` tokens alone: for two sessions of one shared K/V pool, where the cells change hands by their
// runs.  Queued: the caller synchronizes the device before and after.
bool conversation_index_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto, std::string& error);
#endif
// The first `upto` tokens of an image captured at `captured` tokens: the leading bytes of each buffer (cells come
// first in the identity layout, as conversation_kv_save takes them), the image untouched.  Cells and indexer rows
// past `upto` in the restored pages hold the image's later tokens until a request writes them, as after a whole
// restore followed by a rewind to a checkpoint.
bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);
// Disk save without a host copy: the layer's authoritative K/V as a streamed source (same bytes and metadata as
// conversation_kv_save).  Caller synchronizes the device first and keeps the state untouched while it is read.
bool conversation_kv_source(SessionKvSource& source, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, std::string& error);
// The bytes of each K/V part (k, v, k_scale, v_scale, pooled) a snapshot of `upto` tokens holds: no state read.
bool conversation_kv_part_sizes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index,
                                std::array<uint64_t, 5>& sizes, std::string& error);
// Disk sessions: the read limits this session can ever restore - its geometry and layer range, at most
// min(max_tokens, its cells) tokens, `max_checkpoints` checkpoints, the exact running-state sizes and the K/V part
// sizes at that many tokens - so session_file_read refuses an oversized or foreign file before it allocates.
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& session, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve (#216): `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// (d, exitfix-20261121) at load, on the thread that will issue this session's checkpoint copies and with the session's
/// device current: everything a save and a restore of this session make on first use today - the device's staging area 0
/// at the exact size of this session's save, the device's helper thread, the device's bounce buffers and events, and the
/// calling thread's private copy stream - so the first requests do not pay for it.  Staging area 1 stays lazy.  The
/// state after it is the state after the first save and the first restore.  False + error when a part could not be made;
/// the copies then make it on first use, as before.  A no-op (true) where there is no staging (not HIP).
/// area0_bytes (optional): the size of the device's staging area 0 after it (0 where there is none).
bool conversation_checkpoint_prepare(const SessionState& session, const ModelGeometry& g, std::string& error,
                                     size_t* area0_bytes = nullptr);
/// P1 (crashfix-20261117): the checkpoint copies a save handed to the helper threads are held until this is called (the serve
/// loop after the last late join; a reader at a pending block, a save with both staging areas busy and the request's scope
/// release them too).  A no-op where there is no helper.
/// `point`: where the serve loop is.  The default releases at the first of the decode start with no late refill part left and the
/// late join that leaves none (and at the request's end); STRATA_TEST_CKPT_RELEASE=decode_start|request_end (tests only) moves it.
enum class CkptRelease { late_join_done, decode_start, request_end };
void conversation_checkpoint_release_held(CkptRelease point = CkptRelease::request_end, bool no_late_left = true);
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-24] the model layers [lo, hi) a state copy on this thread moves (tp_state_move, conversation_checkpoint_copy);
// every layer unless a stage hands over its own half.  Set through StateLayersScope.
struct StateLayers { int64_t lo = 0, hi = INT64_MAX; };
inline thread_local StateLayers t_state_layers;
struct StateLayersScope {
    StateLayers was = t_state_layers;
    StateLayersScope(int64_t lo, int64_t hi) { t_state_layers = {lo, hi}; }
    ~StateLayersScope() { t_state_layers = was; }
    StateLayersScope(const StateLayersScope&) = delete;
    StateLayersScope& operator=(const StateLayersScope&) = delete;
};
// the same range in a session's own rows: GDN [g0, g1), QSA [q0, q1); `first`: it has layer 0 (the PLE history goes with it)
struct StateOrds { bool part = false, first = true; int64_t g0 = 0, g1 = 0, q0 = 0, q1 = 0; };
inline StateOrds state_ords(const SessionState& ss, const ModelGeometry& g) {
    StateOrds o;
    o.part = t_state_layers.lo > 0 || t_state_layers.hi < g.n_layers;
    o.first = t_state_layers.lo == 0;
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool q = is_qsa_layer(g, l);
        (q ? qi : gi) += 1;
        if (l < t_state_layers.lo) (q ? o.q0 : o.g0) += 1;
        if (l < t_state_layers.hi) (q ? o.q1 : o.g1) += 1;
    }
    const auto own = [](int64_t v, int64_t ord0, int64_t n) { v -= ord0; return v < 0 ? (int64_t) 0 : v > n ? n : v; };
    o.g0 = own(o.g0, ss.gdn_ord0, ss.gdn_alloc); o.g1 = own(o.g1, ss.gdn_ord0, ss.gdn_alloc);
    o.q0 = own(o.q0, ss.qsa_ord0, ss.qsa_alloc); o.q1 = own(o.q1, ss.qsa_ord0, ss.qsa_alloc);
    return o;
}
#endif
// conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) of `ids` without a host image, for two
// sessions carved alike on the same device; the caller synchronizes the device before (as for the restore).
// `queued`: the copies are only queued (the private copy stream), and the caller synchronizes the device after too.
bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued = false);

struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
// Disk save without capturing the K/V on the host: `meta` gets everything but the K/V (running state copied,
// checkpoints as given by the view), `sources` one streamed source per QSA layer then the draft.  Caller has
// synchronized and must not run the session until the file is written.
bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& session,
                                   const ModelGeometry& g, const QsaState& draft, std::string& error);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);
// The K/V of the image's first `upto` tokens (main layers and the draft layer), not its running state: the caller
// mounts a checkpoint taken at `upto`.  For a checkpoint of a parked conversation that a new conversation starts
// with, while the parked one stays where it is (ConversationCache::borrows).  Same failure contract as above.
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error);
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& session, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error);

} // namespace strata::core
