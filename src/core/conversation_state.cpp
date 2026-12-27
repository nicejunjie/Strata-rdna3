#include "strata/core/conversation_snapshot.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <array>
#include <limits>

namespace strata::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

using conversation_detail::HostSide;
// `side`: which end is the checkpoint's own (pageable) host vector - see conversation_copy.hpp, crashfix-20261117
bool copy(void* dst, const void* src, size_t bytes, std::string& error, HostSide side, bool queued = false) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = conversation_detail::copy_nonblocking(dst, src, bytes, queued, side);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = strata::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
/// the staging layout of a save (gdn | ple | tails | dead | block_pos, the layers' parts contiguous as in the blocks)
struct StagingLayout {
    size_t n_ple = 0, n_t = 0, n_d = 0, n_b = 0, off_ple = 0, off_t = 0, off_d = 0, off_b = 0, total = 0;
    StagingLayout(const SessionState& ss, const ConversationStateSizes& z, size_t layers)
        : n_ple(ss.ple_hist ? z.ple : 0), n_t(layers * z.tail), n_d(layers * z.dead), n_b(layers * z.block_pos),
          off_ple(z.gdn), off_t(off_ple + n_ple), off_d(off_t + n_t), off_b(off_d + n_d), total(off_b + n_b) {}
};
#endif

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!add(total, n)) return false;
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {strata::kernels::NG_HIST, strata::kernels::NG_HC_DIM, sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c.gdn.size() != z.gdn || c.ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c.tails.size() != layers * z.tail || c.dead.size() != layers * z.dead ||
        c.block_pos.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

#if defined(STRATA_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
// the running state lives in the Metal decode window (metal/src/engine/window.cpp), not in the session's buffers
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, std::string& error);
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c, std::string& error);
}  // namespace strata::metal_engine
namespace strata::core {
#endif

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
#if defined(STRATA_GPU_METAL)
    (void) ss; (void) g;
    return strata::metal_engine::window_checkpoint_save(c, error);
#endif
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    {   // O (crashfix-20261117): the state into a pinned staging area (direct DMA), the blocks filled by the device's helper
        // thread (pending until then); layout gdn | ple | tails | dead | block_pos, the layers' parts contiguous as in the blocks
        const StagingLayout lay(ss, z, layers);
        const size_t n_ple = lay.n_ple, n_t = lay.n_t, n_d = lay.n_d, n_b = lay.n_b;
        const size_t off_ple = lay.off_ple, off_t = lay.off_t, off_d = lay.off_d, off_b = lay.off_b, total = lay.total;
        int dev = 0;
        if (total && cudaGetDevice(&dev) == cudaSuccess) {
            auto& h = conversation_detail::ckpt_helper(dev);
            const int slot = conversation_detail::ckpt_acquire(h, total);
            if (slot >= 0) {
                auto* a = static_cast<uint8_t*>(h.area[slot]);
                bool ok = copy(a, STRATA_GDN_FLAT(ss), z.gdn, error, HostSide::none, true) &&
                          copy(a + off_ple, ss.ple_hist, n_ple, error, HostSide::none, true);
                for (size_t j = 0; ok && j < layers; ++j) {
                    const auto& st = owned(ss, j);
                    ok = copy(a + off_t + j * z.tail, st.idx_tail, z.tail, error, HostSide::none, true) &&
                         copy(a + off_d + j * z.dead, st.idx_dead, z.dead, error, HostSide::none, true) &&
                         copy(a + off_b + j * z.block_pos, st.idx_block_pos, z.block_pos, error, HostSide::none, true);
                }
                cudaStream_t s = nullptr;
                if (ok && conversation_detail::private_stream(s) == cudaSuccess) {
                    const cudaError_t e = cudaStreamSynchronize(s);
                    if (e != cudaSuccess) { ok = false; error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(e); }
                } else if (ok) ok = fail(error, "no private copy stream");
                if (!ok) {
                    cudaStream_t s2 = nullptr;
                    if (conversation_detail::private_stream(s2) == cudaSuccess) (void) cudaStreamSynchronize(s2);   // nothing in flight
                    conversation_detail::ckpt_release(h, slot);
                    c.gdn.clear(); c.ple.clear(); c.tails.clear(); c.dead.clear(); c.block_pos.clear();
                    return false;
                }
                std::vector<conversation_detail::CkptPart> parts{
                    {c.gdn.begin_pending(z.gdn), 0, z.gdn}, {c.ple.begin_pending(n_ple), off_ple, n_ple},
                    {c.tails.begin_pending(n_t), off_t, n_t}, {c.dead.begin_pending(n_d), off_d, n_d},
                    {c.block_pos.begin_pending(n_b), off_b, n_b}};
                conversation_detail::ckpt_submit(h, slot, std::move(parts));
                return true;
            }
        }
    }
#endif
    // L (crashfix-20261117): every byte is overwritten from the GPU below, so the blocks are fresh and unfilled; a failed copy
    // clears them (h: no half-written checkpoint stays readable), and every caller drops the checkpoint on false
    c.gdn.assign_for_overwrite(z.gdn); c.ple.assign_for_overwrite(ss.ple_hist ? z.ple : 0);
    c.tails.assign_for_overwrite(layers * z.tail); c.dead.assign_for_overwrite(layers * z.dead);
    c.block_pos.assign_for_overwrite(layers * z.block_pos);
    auto failed = [&] { c.gdn.clear(); c.ple.clear(); c.tails.clear(); c.dead.clear(); c.block_pos.clear(); return false; };
    const auto D = HostSide::dst;
    if (!copy(c.gdn.mutable_data(), STRATA_GDN_FLAT(ss), c.gdn.size(), error, D) ||
        !copy(c.ple.mutable_data(), ss.ple_hist, c.ple.size(), error, D)) return failed();
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(c.tails.mutable_data() + j * z.tail, st.idx_tail, z.tail, error, D) ||
            !copy(c.dead.mutable_data() + j * z.dead, st.idx_dead, z.dead, error, D) ||
            !copy(c.block_pos.mutable_data() + j * z.block_pos, st.idx_block_pos, z.block_pos, error, D)) return failed();
    }
    return true;
}

bool conversation_checkpoint_prepare(const SessionState& ss, const ModelGeometry& g, std::string& error, size_t* area0_bytes) {
    if (area0_bytes) *area0_bytes = 0;
#if (defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)) && !defined(STRATA_GPU_METAL)
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, 0, z, error)) return false;   // the save's own sizes (they do not depend on the prompt)
    const StagingLayout lay(ss, z, owned_qsa(ss));
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) { error = std::string("conversation checkpoint setup: no current device: ") + cudaGetErrorString(e); return false; }
    cudaStream_t s = nullptr;
    if ((e = conversation_detail::private_stream(s)) != cudaSuccess) {   // this thread's copy stream on the device
        (void) cudaGetLastError();
        error = std::string("conversation checkpoint setup: private stream: ") + cudaGetErrorString(e);
        return false;
    }
    bool ok = true;
    auto& h = conversation_detail::ckpt_helper(dev);
    if (lay.total && !conversation_detail::ckpt_prepare(h, lay.total)) {
        ok = fail(error, "staging area 0 could not be allocated (the first save allocates it)");
    }
    if (area0_bytes) { std::lock_guard<std::mutex> lk(h.mu); *area0_bytes = h.cap[0]; }   // (the trace line's bytes)
    if ((e = conversation_detail::bounce_prepare()) != cudaSuccess) {
        (void) cudaGetLastError();
        error = std::string("conversation checkpoint setup: bounce buffers: ") + cudaGetErrorString(e);
        ok = false;
    }
    return ok;
#else
    (void) ss; (void) g; (void) error; (void) area0_bytes;
    return true;
#endif
}

void conversation_checkpoint_release_held(CkptRelease point, bool no_late_left) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // STRATA_TEST_CKPT_RELEASE (tests only): decode_start = at the decode start whatever is left to join; request_end = at the
    // request's end only (the deadlock releases still apply).  Unset: the first of decode start with nothing left and the last join.
    static const int mode = [] {
        const char* e = std::getenv("STRATA_TEST_CKPT_RELEASE");
        if (!e) return 0;
        return std::string(e) == "decode_start" ? 1 : std::string(e) == "request_end" ? 2 : 0;
    }();
    bool go = point == CkptRelease::request_end;
    if (mode == 0) go = go || point == CkptRelease::late_join_done || (point == CkptRelease::decode_start && no_late_left);
    if (mode == 1) go = go || point == CkptRelease::decode_start;
    if (go) conversation_detail::ckpt_release_held();
#else
    (void) point; (void) no_late_left;
#endif
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
#if defined(STRATA_GPU_METAL)
    (void) g;
    if (!strata::metal_engine::window_checkpoint_restore(c, error)) return false;
    ss.ple_prev[0] = c.ids.size() >= 2 ? c.ids[c.ids.size() - 2] : -1;
    ss.ple_prev[1] = c.ids.size() >= 1 ? c.ids[c.ids.size() - 1] : -1;
    return true;
#endif
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    // STRATA_TRACE (d, exitfix-20261121): one line per restore with its parts - the device sync, the wait for the helper's
    // latch (a pending block), the bounce buffers' allocation and the event / stream creation (first use only), the copies
    const bool trace = conversation_detail::copy_trace_on();
    using TClock = std::chrono::steady_clock;
    const TClock::time_point t0 = TClock::now();
    if (!sync(error)) return false;   // the copies below no longer ride the legacy stream's implicit ordering
    double sync_ms = 0.0, latch_ms = 0.0;
    if (trace) {
        sync_ms = conversation_detail::ms_since_(t0);
        const TClock::time_point t1 = TClock::now();
        (void) c.gdn.data(); (void) c.ple.data(); (void) c.tails.data(); (void) c.dead.data(); (void) c.block_pos.data();
        latch_ms = conversation_detail::ms_since_(t1);   // (each data() waits for its block's latch; the copies below then do not)
        conversation_detail::copy_split() = {};
    }
    const TClock::time_point t2 = TClock::now();
    const auto S = HostSide::src;
    if (!copy(STRATA_GDN_FLAT(ss), c.gdn.data(), c.gdn.size(), error, S) ||
        !copy(ss.ple_hist, c.ple.data(), c.ple.size(), error, S)) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c.tails.data() + j * z.tail, z.tail, error, S) ||
            !copy(st.idx_dead, c.dead.data() + j * z.dead, z.dead, error, S) ||
            !copy(st.idx_block_pos, c.block_pos.data() + j * z.block_pos, z.block_pos, error, S)) return false;
        if (!c.ids.empty()) {
            const size_t row = c.ids.size() / strata::kernels::qsa_real_shapes().idx_block;
#if __has_include("strata/core/geometry_selected.hpp")
            if (st.kv_pages == nullptr)   // (a shared pool's keys: completed blocks only)
#endif
            if (!copy(st.idx_pooled + row * g.idx_key_dim, c.dead.data() + j * z.dead, z.dead, error, S)) return false;
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    const bool ok = sync(error);
    if (trace) {
        const conversation_detail::CopySplit sp = conversation_detail::copy_split();
        const double copy_ms = conversation_detail::ms_since_(t2), total_ms = conversation_detail::ms_since_(t0);
        int dev = -1;
        (void) cudaGetDevice(&dev);
        const size_t bytes = c.gdn.size() + c.ple.size() + c.tails.size() + c.dead.size() + c.block_pos.size();
        // (d trace) the copy part's absolute start / end on the shared trace clock (trace_clock.hpp; the request trace's
        // "@ ms" stamps), and the restore's own start: the durations are as before
        const double at_end = trace_ms();
        std::fprintf(stderr, "strata trace: checkpoint restore on device %d: %.2f MB, sync %.2f ms, latch wait %.2f ms, bounce "
                             "allocation %.2f ms, event/stream creation %.2f ms, copy (DMA) %.2f ms, total %.2f ms; "
                             "start @%.2f ms, copy @%.2f-@%.2f ms\n",
                     dev, bytes / 1e6, sync_ms, latch_ms, sp.alloc_ms, sp.create_ms,
                     copy_ms - sp.alloc_ms - sp.create_ms, total_ms, trace_ms(t0), trace_ms(t2), at_end);
    }
    return ok;
}

bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued) {
    // conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) without the host image, for two
    // sessions carved alike on the same device (a stage's own session and its batch slots): the same bytes into
    // the same places, through copy() like the restore (the private non-blocking stream, complete on return unless
    // `queued`: then the caller synchronizes the device).
    ConversationStateSizes zf, zt;
    if (!checkpoint_targets(from, g, ids.size(), zf, error) || !checkpoint_targets(to, g, ids.size(), zt, error))
        return false;
    if (zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead || zf.block_pos != zt.block_pos ||
        owned_qsa(from) != owned_qsa(to) || (from.ple_hist != nullptr) != (to.ple_hist != nullptr))
        return fail(error, "direct copy between differently carved sessions");
    auto acopy = [&](void* dst, const void* src, size_t bytes) { return copy(dst, src, bytes, error, HostSide::none, queued); };
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] a part of the layers (t_state_layers; all of them unless a stage hands over its own half)
    const StateOrds so = state_ords(from, g);
    if (so.part) {
        const size_t gb = from.gdn_alloc > 0 ? zf.gdn / (size_t) from.gdn_alloc : 0;
        if (!acopy((uint8_t*) STRATA_GDN_FLAT(to) + (size_t) so.g0 * gb, (const uint8_t*) STRATA_GDN_FLAT(from) + (size_t) so.g0 * gb,
                   (size_t) (so.g1 - so.g0) * gb)) return false;
        if (so.first && !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    } else
#endif
    if (!acopy(STRATA_GDN_FLAT(to), STRATA_GDN_FLAT(from), zf.gdn) ||
        !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    for (size_t j = 0; j < owned_qsa(from); ++j) {
        const auto& a = owned(from, j);
        const auto& b = owned(to, j);
#if __has_include("strata/core/geometry_selected.hpp")
        if (so.part && ((int64_t) j < so.q0 || (int64_t) j >= so.q1)) continue;
#endif
        if (!acopy(b.idx_tail, a.idx_tail, zf.tail) || !acopy(b.idx_dead, a.idx_dead, zf.dead) ||
            !acopy(b.idx_block_pos, a.idx_block_pos, zf.block_pos)) return false;
        if (!ids.empty()) {   // restore writes the saved `dead` row into the pooled row the next token fills
            const size_t row = ids.size() / strata::kernels::qsa_real_shapes().idx_block;
#if __has_include("strata/core/geometry_selected.hpp")
            if (b.kv_pages == nullptr)   // (a shared pool's keys: completed blocks only)
#endif
            if (!acopy(b.idx_pooled + row * g.idx_key_dim, a.idx_dead, zf.dead)) return false;
        }
    }
    const size_t tokens = ids.size();
    to.ple_prev[0] = tokens >= 2 ? ids[tokens - 2] : -1;
    to.ple_prev[1] = tokens >= 1 ? ids[tokens - 1] : -1;
    return true;
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes)) return false;
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes)) return false;
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState& draft, std::string& error) {
    if (!view_validate(view, ss, g, error) || !sync(error)) return false;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    std::vector<SessionKvSource> out(layers + 1);
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(out[j], owned(ss, j), g, upto, true, error)) return false;
    if (!conversation_kv_source(out.back(), draft, g, upto, false, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    const uint64_t tokens = std::min<uint64_t>(max_tokens, (uint64_t) ss.max_cells);
    const size_t layers = owned_qsa(ss);
    if ((owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!product(tails, {layers, z.tail}) || !product(dead, {layers, z.dead}) ||
        !product(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    SessionReadLimits l = limits;   // keeps the caller's admit / progress / max_file_bytes
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + 1;
    l.geometry = geometry_key(g);
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
    l.max_kv_bytes.assign(layers + 1, {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        const int64_t upto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(st.max_cells, 0));
        if (!conversation_kv_part_sizes(st, g, upto, true, l.max_kv_bytes[j], error)) return false;
    }
    const int64_t dupto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(draft.max_cells, 0));
    if (!conversation_kv_part_sizes(draft, g, dupto, false, l.max_kv_bytes.back(), error)) return false;
    limits = std::move(l);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
            return ConversationRestore::transfer_failed;
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error) {
    // a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) {
        fail(error, "a layer split's image restored as a single session");
        return ConversationRestore::invalid;
    }
    return conversation_snapshot_restore_prefix(image, upto, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error) {
    // [claude 12-27] a layer split's or a pair's image too: the caller restores this part and every stage image up to `upto`
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    const int64_t captured = (int64_t) image.live.ids.size();
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return ConversationRestore::invalid;
    }
    if (!sync(error)) return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore_prefix(image.kv[j], owned(ss, j), g, captured, upto, true, error))
            return ConversationRestore::transfer_failed;
    if (draft && !conversation_kv_restore_prefix(image.kv.back(), *draft, g, captured, upto, false, error))
        return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}
} // namespace strata::core
