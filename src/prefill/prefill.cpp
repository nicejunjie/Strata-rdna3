// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/prefill.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/dsv41/hip_extra.h"
#endif
#include "strata/prefill/tp_gdn_layout.hpp"   // [claude] tpq4-20261206: the GDN head-half index math (any shape)
#include "strata/artifact/gguf_reader.hpp"   // [claude] TP prefill: block_geometry (native_rows)
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#include "strata/core/tap_plan.hpp"
#endif
#include "strata/prefill/warm_policy.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_PF_POOL 1   // [claude] q4pf2: the prompt pool (Prefill::set_prompt_pool), selected geometries only
#endif
#if STRATA_PF_POOL
#include "strata/kernels/kv_q8.hpp"   // [claude] q4pf3: KV_Q8_GROUP (run_tp's resident foreign K/V)
#define PF_SLOT(m, s) (m).slot_ptr(s)
#else
#define PF_SLOT(m, s) (m).cache->device_slot(s)
#endif
#include <atomic>
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1   // #1488: std::atomic::wait / notify_all are a GCC 11 library feature; GCC 10 spins instead
#endif
#include "mmq_resident_sort.hpp"
#include "wmma_gemm.h"
#include "strata/core/mtp.hpp"
#include "strata/core/pinned_ring.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/on_device.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/program/segment_plan.hpp"   // [claude 12-25] tp_read_step (a TP read never leaves a last chunk under 256)
#if defined(__linux__)
#include <sched.h>
#endif

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifndef STRATA_PREFILL_MMQ
// A build without the llama.cpp sources (no STRATA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace strata::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*, float*) {}
bool fp4_activations(int) { return false; }
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*, void*, size_t) {}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t, void*, size_t,
                         void*, size_t) { return false; }
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void swiglu_quantize(const float*, float*, void*, int, int64_t, int64_t, bool, void*) {}
void swiglu_scaled(const float*, float*, int64_t, int64_t, const int32_t*, int, const float*, int64_t, void*) {}
void down_row_scales(float*, const int32_t*, int, const float*, int64_t, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool tab_built() { return false; }
bool tab_fits(int, int64_t) { return false; }
size_t overread_bytes(int, int64_t) { return 0; }
bool whole_tiles(int, int64_t, int) { return false; }
int direct_mode() { return 0; }
size_t direct_slot_guard() { return 0; }
void prep_group(const GuardTab&, size_t, void*, void*, size_t, void*) {}
}  // namespace strata::prefill::mmq
#endif
#ifndef STRATA_PREFILL_FUSED
// #136: the fused int8 experts are CUDA-only (HIP and builds without MMQ keep the MMQ / FP16 paths)
namespace strata::prefill::fused {
bool built() { return false; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) {}
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) {}
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {}
bool native_supported(int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) {}
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                    float*, void*) {}
void set_mid_hook(void (*)(void*), void*) {}
bool f16_on() { return false; }
void act_f16(const float*, int64_t, int64_t, void*, void*) {}
void experts_native_f16(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*, void*,
                        float*, void*) {}
}  // namespace strata::prefill::fused
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend reads a prompt through its decode window (metal/src/engine/window.cpp): init keeps the chunk, run
// hands over, draft_kv declines (the MTP hook reads the window's rows itself).
namespace strata::metal_engine {
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
}  // namespace strata::metal_engine
#endif

#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_PF_HEAD_STRIDE(st) , (st).kv_head_stride   // kv_append: a view of the shared K/V pool
#else
#define STRATA_PF_HEAD_STRIDE(st)
#endif
namespace strata::prefill {
#if __has_include("strata/core/geometry_selected.hpp")
static int64_t g_sel_reach = 0;   // [claude] q4ctx C6: Prefill::set_sel_reach
#endif
namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr, K = strata::core::kCompiledGeometry.n_expert_used, NE = strata::core::kCompiledGeometry.n_expert;
constexpr int64_t C = strata::core::kCompiledGeometry.ssm_conv_channels, ZV = strata::core::kCompiledGeometry.ssm_value_dim, HV = strata::core::kCompiledGeometry.ssm_v_heads;
constexpr int kEmbd = (int) strata::core::kCompiledGeometry.n_embd, kFF = (int) strata::core::kCompiledGeometry.n_ff, kFF2 = 2 * kFF;
constexpr int kNHead = (int) strata::core::kCompiledGeometry.n_head, kNKv = (int) strata::core::kCompiledGeometry.n_head_kv, kHeadDim = (int) strata::core::kCompiledGeometry.head_dim;
constexpr int kQW = kNHead * kHeadDim, kQFull = 2 * kQW, kKvW = kNKv * kHeadDim;
constexpr int kIdxQHeads = (int) strata::core::kCompiledGeometry.idx_q_heads, kIdxK = (int) strata::core::kCompiledGeometry.idx_key_dim, kIdxQW = kIdxQHeads * kIdxK;
constexpr int kNLayer = (int) strata::core::kCompiledGeometry.n_layers;   // [claude] q4port
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below stream_all_min())
// The staged walk's ring when its MMQ groups take the staged experts too: two groups, so a slot is refilled only after
// the group that read it was gathered (the walk stages at most STAGE_GRP - MMQ_GROUP - 1 entries ahead)
constexpr int STAGE_GRP = 32;
constexpr int kSplitHelpRing = 48;  // layer split help: the helper stage's ring slots it streams through (at most)
constexpr int kHelpEvents = 512;
// [claude] DP share (STRATA_DP_SHARE=1, opt-in): on the DP prompt path each expert both cards would stream is
// streamed by one of them, which computes it for both chunks (docs/STRATA_DP_SHARE_DESIGN_20261021.txt); the other
// chunk's tokens go through it in pieces of STRATA_DP_SHARE_TOK (default 2048) tokens
// [claude] TP prefill (Prefill::run_tp, docs/STRATA_TP_PREFILL_DESIGN_20261101.txt): STRATA_TP_PREFILL=1
inline bool tp_prefill_on() {
    // [claude] tpq4-20261206: run_tp needs every layer on the fused native expert kernels (moe_fused_iq native_supported), which
    // are written for Flash-Next's 2560 x 640 experts; on any other shape it would decline every prompt, so the TP prompt path
    // (and its TP layout: own rows, loans, the GDN interleave) is off there, as STRATA_TP_PREFILL=0 - TP decode is not affected
    // [claude] q4pf-20261206: the fused native expert kernels now take q4_lite's experts (moe_fused_iq.cu kq_shape_supported), so a
    // selected geometry header (cmake/strata_geometry.cmake; Flash-Next's default build selects none) runs the TP prompt path too
#if !__has_include("strata/core/geometry_selected.hpp")
    if constexpr (!strata::core::kFlashNextShape) return false;
#endif
    static const bool v = [] { const char* e = std::getenv("STRATA_TP_PREFILL"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
// [claude] TP prefill: prompts of STRATA_TP_PREFILL_MIN (default 4096) .. STRATA_TP_PREFILL_MAX (default 32768) tokens;
// a layout for chunks of at least the minimum carves the exchange buffers (tp_bytes) outside the shared region
inline int64_t tp_min_tokens() {
#if __has_include("strata/core/geometry_selected.hpp")
    static const int64_t v = [] { const char* e = std::getenv("STRATA_TP_PREFILL_MIN"); return e ? std::max<int64_t>(64, std::atoll(e)) : (int64_t) 4096; }();   // [claude 12-22] generate.cpp's floor
#else
    static const int64_t v = [] { const char* e = std::getenv("STRATA_TP_PREFILL_MIN"); return e ? std::max<int64_t>(1024, std::atoll(e)) : (int64_t) 4096; }();
#endif
    return v;
}
std::atomic<bool> g_tp_layout_next{false};   // Prefill::set_tp_layout: the layouts made from here are for TP reads
inline bool tp_layout(size_t T) { return tp_prefill_on() && g_tp_layout_next.load() && (int64_t) T >= tp_min_tokens(); }
// the exchange buffers of a layout for chunks of T tokens (rows of the larger half): incoming a/b gates (96 f32), GDN
// half outputs (3072 f16), K/V/indexer keys (1152 f32), expert inputs (2560 f16 + 10 ids + 10 weights), partial sums
// (2560 f16); one outgoing block (the larger of the GDN half and the sums); the routing with the dummy expert (T x 10)
inline double tp_split_frac();
inline size_t tp_half_rows(size_t T) { return (size_t) ((double) T * std::max(tp_split_frac(), 1.0 - tp_split_frac())) + 64; }   // (the larger share)
// [claude] TP prefill: a chunk of T tokens is split [0, a) on the first path, [a, T) on the second (a on the 32-token
// grid of the GDN chunk kernels, so the recurrence run in two token ranges keeps its chunks)
// (STRATA_TP_PREFILL_SPLIT: the first path's share, default 0.53 - the second path's queries attend to more cells)
inline double tp_split_frac() {
    static const double f = [] { const char* v = std::getenv("STRATA_TP_PREFILL_SPLIT"); return v ? std::clamp(std::atof(v), 0.3, 0.7) : 0.53; }();
    return f;
}
inline int64_t tp_split(int64_t T) {
    static const double f = tp_split_frac();
    return std::max<int64_t>(std::min<int64_t>(32, T), std::min<int64_t>((int64_t) ((double) T * f) / 32 * 32, T - 32));
}
// [claude] TP prefill: the exchanges of a layer (DpLink::tev / tseq slots)
enum TpX { kXGin = 0, kXGout, kXQkv, kXMin, kXMsum, kXPle, kXPle2, kXEnd, kXGp0, kXGp1, kXGp2, kXGi0 };   // [claude] q4tpidle P3: kXGp* the GDN out pieces; P4: kXGi0 the GDN input's first half
inline bool dp_share_env() {
    static const bool v = [] { const char* e = std::getenv("STRATA_DP_SHARE"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
inline int64_t dp_share_tok() {
    static const int64_t v = [] { const char* e = std::getenv("STRATA_DP_SHARE_TOK"); return std::clamp<int64_t>(e ? std::atoll(e) : 2048, 256, 32768); }();
    return v;
}    // [claude] the helper ring's events (the fused help may take more slots: STRATA_PREFILL_HELP_RING)
// STRATA_PREFILL_STREAM_AHEAD=0 keeps the previous routed-only upload schedule (A/B).
inline bool stream_ahead_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PREFILL_STREAM_AHEAD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
// #828: STRATA_TEST_PAGEABLE=1 makes every pinned host allocation with a pageable fallback in Prefill::init fail, so the
// fallbacks (what an LXC container's memlock limit forces) run on a PC that can pin - for ASan / MALLOC_CHECK_=3 runs.
inline bool force_pageable() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// stall-20261114 stage B: the layer split's hand-off buffers (2 x chunk x D floats: 1600 MiB each at a 40960-token chunk)
// were pinned for the largest chunk, but with TP prefill on, a pipeline (hand-off) read is only what TP and DP do not take:
// a segment under the TP minimum, or a DP pipe chunk.  Every pinned page is GPU-mapped memory the kernel's reclaim /
// compaction can invalidate, stopping every GPU queue of the process (results/stall-20261114).  So the buffers start at
// a floor derived from the routing - max(8192, the TP minimum rounded up to 256 rows), capped at the chunk; the full
// chunk when TP prefill is off - and grow, once, if a read ever needs more (a picture prompt TP declines, a DP decline,
// no DP link).  STRATA_TEST_PF_HOST_FLOOR=N (tests only, like STRATA_TEST_PAGEABLE above; not a user setting) overrides
// the floor in rows: 0 = the full chunk, 256 = regrow stress.  Rollback is the previous release binary.
inline int64_t handoff_floor_rows(int64_t chunk, const char** why) {
    if (const char* e = std::getenv("STRATA_TEST_PF_HOST_FLOOR")) {
        const int64_t v = std::atoll(e);
        *why = "STRATA_TEST_PF_HOST_FLOOR";
        return v <= 0 ? chunk : std::min(chunk, v);
    }
    if (!tp_prefill_on()) { *why = "TP prefill off: the full chunk"; return chunk; }
    *why = "max(8192, the TP minimum rounded up to 256)";
    return std::min(chunk, std::max<int64_t>(8192, (tp_min_tokens() + 255) / 256 * 256));
}
// todo 7 test hook, COMPILED OUT of release builds (owner: no new env vars): a test-only build made with
// -DSTRATA_TEST_HOOKS -DSTRATA_TEST_HANDOFF_GROW_FAIL_N=N makes the process's N-th hand-off grow (1-based) fail as a
// refused pin and a failed pageable allocation would, so a prompt read fails on the host side (no CUDA fault) - the
// request fails, the engine goes on and the slot keeps its old size.  Without STRATA_TEST_HOOKS this is always false.
inline bool handoff_grow_test_fail() {
#if defined(STRATA_TEST_HOOKS) && defined(STRATA_TEST_HANDOFF_GROW_FAIL_N)
    static std::atomic<long> seen{0};
    return seen.fetch_add(1) + 1 == (long) (STRATA_TEST_HANDOFF_GROW_FAIL_N);
#else
    return false;
#endif
}
inline int64_t handoff_grow_rows(int64_t want, int64_t max_rows) {   // a grown slot: 4096-row steps (256 below 4096)
    const int64_t step = want < 4096 ? 256 : 4096;
    return std::min(max_rows, std::max<int64_t>(want, (want + step - 1) / step * step));
}
// #1057: the Stager threads wait by sleeping (atomic wait, blocking-sync events) instead of a yield spin.  On Linux the
// spinners starved a pinned host thread (DGX Spark IQ3_S 8K prompt 91 -> 1,222 tok/s with sleeping waits); on Windows
// the 5070 read an 8K Q2_0 prompt 1.2% slower with them (1,469.5 -> 1,452 tok/s, 10 pairs), so they stay spinning
// there.  Same output either way.  STRATA_STAGER_SLEEP=1/0 forces either.
inline bool stager_sleep() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_STAGER_SLEEP");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(_WIN32)
        return false;
#else
        return true;
#endif
    }();
    return v;
}
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots(), at most ring_cap()
// The chunk size from which every expert streams: 1024 since 0.1.30 (was 2048).  Measured on the 5070, Q2_0 / IQ2_XS,
// fixed cache: 1,500-token prompts 621 -> 785 / 612 -> 735 tok/s, 2,000 727 -> 934 / 712 -> 892, 4,000 (its last
// chunk) 779 -> 912 / 766 -> 844, the same output.  Below ~1,000 tokens the output changed on Q2_0 (a smaller chunk
// takes other kernels), so 1024 is the floor.  STRATA_PREFILL_STREAM_MIN overrides (A/B).  With the CPU share armed
// (Prefill::arm_cpu_share) it is the share's own limit instead: the share applies to staged chunks only.
constexpr int64_t kStreamAllMinDefault = 1024;   // the default above (and the CPU share's default limit)
int64_t g_stream_min_share = 0;
int64_t g_stream_min_part = 0;   // [claude] planner step 1b: the part's plan (0: none, today's rule)
int64_t g_walk_max_part = 0;
std::FILE* g_count_dump = nullptr;   // [claude] planner rev 5: Prefill::set_count_dump     // [claude] planner step 1b: the routed walk's limit from the part's plan (0: none)
inline int64_t legacy_stream_min() {
    static const int64_t env = [] { const char* e = std::getenv("STRATA_PREFILL_STREAM_MIN"); return e ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    if (env >= 0) return env;
    return g_stream_min_share > 0 ? g_stream_min_share : kStreamAllMinDefault;
}
inline int64_t stream_all_min() { return g_stream_min_part > 0 ? g_stream_min_part : legacy_stream_min(); }
inline int64_t legacy_walk_max() {
    static const int64_t v = [] { const char* e = std::getenv("STRATA_FUSED_ROUTED_MAX"); return e ? (int64_t) std::atoll(e) : (int64_t) 2048; }();
    return v;
}
inline int64_t walk_max() { return g_walk_max_part > 0 ? g_walk_max_part : legacy_walk_max(); }
// STRATA_PREFILL_CPU_SHARE (opt-in; set_cpu_pool): a chunk below stream_all_min() hands the decode CPU pool - idle
// while a prompt is read - the non-resident experts few of its tokens route to, instead of streaming them over PCIe.
// `auto`: the share measured, each layer's CPU time per expert and the GPU's per streamed expert (CUDA events around
// its expert work, read after the next layer's routing sync - the host reaches the combine long before the GPU does)
// as running means, and the next layers hand the CPU g / (c + g) of them, where both sides end together - so a small
// CPU takes a small share - and only while the layers that share are measured cheaper than the ones that do not (the
// gate at cpu_maybe).  x: a fixed x.  Unset or 0: every expert on the GPU (the default).  RTX 5090 + 9950X3D,
// 600-token prompts: UD-Q4_K_XL 1,528-1,548 -> 1,296-1,369 ms (share 0.65), Q2_0 472-491 -> 445-448, IQ2_XS 507 -> 490
// (250 tokens 402 -> 368); IQ2_XS on 2 AVX2 workers 512 -> 487 (share 0.49).
// 0.1.41: ON BY DEFAULT where it was measured (CUDA builds, one GPU, no batch slots): STRATA_PREFILL_CPU_SHARE unset
// behaves as `auto` with STRATA_PREFILL_CPU_SHARE_MAX=1024 (chunks below 1024 tokens: -20..-35% at 512 and 1000 tokens
// on an RTX 3060, a Tesla P100 and an RTX 5070, 8/8 pairs each; mean KL against the share off about 0.004).
// STRATA_PREFILL_CPU_SHARE=0 turns it off: the output is then the 0.1.40.3 bytes.  g_share_default is set by
// Prefill::arm_cpu_share(.., true) from the paths that qualify; the layer split, batch slots and HIP stay off.
bool g_share_default = false;
inline double cpu_share_explicit() {   // -2: the variable is not set; -1: measured
    static const double v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE");
        if (e == nullptr) return -2.0;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::atof(e), 0.0, 1.0);
    }();
    return v;
}
inline double cpu_share_env() {   // -1: measured
    const double v = cpu_share_explicit();
    return v == -2.0 ? (g_share_default ? -1.0 : 0.0) : v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// STRATA_PREFILL_CPU_SHARE_MAX (default 3072, at least 1024): with the share on, chunks below it are staged after their
// routing - so they can hand the CPU its share - instead of streaming every expert the cards do not hold.  The share pays
// on chunks up to ~3K tokens, where few tokens route to many of the streamed experts; 1024 keeps the old limit.
inline int64_t cpu_share_max() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX");
        return e ? std::max<int64_t>(kStreamAllMinDefault, (int64_t) std::atoll(e)) : (int64_t) 3072;
    }();
    static const bool explicit_max = std::getenv("STRATA_PREFILL_CPU_SHARE_MAX") != nullptr;
    if (g_share_default && cpu_share_explicit() == -2.0 && !explicit_max) return kStreamAllMinDefault;   // its measured range
    return v;
}
// On a layer split every stage may have the pool (set_cpu_pool), and the stages read different chunks at the same time:
// one stage at a time takes it for a chunk, the other reads its chunk with the GPU alone.
std::atomic<bool> g_cpu_pool_busy{false};
double g_pinned_share = 1.0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
//
// Those are slots on the pack they were measured on, and a slot is one WHOLE expert blob - a Q2_0 blob is
// 1,382,400 B, so 384 slots is 506 MiB.  On a pack with bigger blobs the same slot count is a different amount of
// memory: 1,912 MiB on Q8_0 (5,222,400 B), which is more than half of an 8 GB card's expert cache and what held
// that card at a 1,024-token chunk when its own buffers would have fitted 6,144.  Measured on the 4-way rig, one
// env var and nothing else: chunk 1,024 -> 6,144, prefill 87 -> 402 tok/s.  So the budget is kept in BYTES and the
// slot count is derived from the pack (`ring_budget_slots`); Q2_0 still resolves to exactly 1024 (fused) and 384,
// so the pack all of this was tuned on does not move.
int g_ring_override = 0;   // #340: set by a layer split (Prefill::set_ring_override); 0 = the rule below
// #583 (0.1.39b): the auto chunk scan's byte-budget ring (Prefill::set_ring_budget), for requests whose chunk is above
// g_ring_small_max - the chunk 0.1.39's rule would have picked.  A prompt that fits that chunk keeps 0.1.39's ring:
// on one chunk the smaller ring only slowed it (RTX 5070, 4K prompts: Coder -15%, IQ3_S -5%, IQ3_XXS -2%).
int g_ring_budget = 0;
int64_t g_ring_small_max = 0;
// #136: the fused experts (STRATA_PF_FUSED=1) launch on a batch of a layer's streamed experts at once, so the ring
// should hold a whole layer's (~460 of 512 on Q2_0): with 384 slots a layer's last batch waits for slots its own
// first batch frees.  Measured on the 5070, Q2_0, the 4K / 32K code-agent prompts (one run each): fused at 384 slots
// +5% / +3% over MMQ, at 512 +19-22% / +11-12% (MMQ itself at 512: -2% / -1%).  P3: with the fused path's smaller
// buffers (moe_bufs) 1024 slots - two layers' experts - fit too; 2 pairs each, prompt tok/s at 512 / 1024 slots: 4K
// 1,512 / 1,605, 32K 2,485 / 2,660 (both chunk 8192), 128K with KV streaming 2,346 / 2,392 (the chunk falls from
// 8192 to 6144, but more experts stay resident).  A native pack likewise when the native kernels (moe_fused_iq.hpp)
// take any of its layers: IQ2_XS, 4K / 32K, their first version at 384 slots -3% / -6% against MMQ, at 512 +8% / 0%.
inline bool fused_ring() {
    if (core::peer_portable()) return false;   // multi-GPU: --peer-device keeps the MMQ path and its buffer sizes
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    // the Q2_0 pack: fused::enabled().  A native pack: native_supported() alone - it implies enabled() wherever the Q2_0
    // kernels exist, and on gfx12 (the native kernels only) enabled() is false while the native layers do run fused.
    if (!lay.native) return fused::enabled();
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover (Unsloth UD-IQ4_XS's Q8_0 down projections) would run MMQ in them at the full chunk and overflow them
    // (garbage, an illegal memory access or a hung prompt on gfx1151).  A pack with such a layer keeps MMQ's buffers;
    // its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_covers(f)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}
// the largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (P3's smaller buffers, measured there) - the
// native packs' fused layers were measured at 512
inline int ring_cap() { return fused_ring() && !strata::kernels::cpu::expert_layout().native ? RING_MAX : 512; }
// The ring's budget in bytes: the measured slot counts above, at the blob size they were measured with.  It is
// bytes and not slots because a slot is one whole blob and the blob is the pack's - see the note above.
inline constexpr uint64_t Q2_0_BLOB = 1382400ull;   // the blob of the pack the ring was tuned on
inline uint64_t ring_bytes() {
    const uint64_t slots = fused_ring() ? 1024ull : 384ull;   // #136: a fused ring holds two layers' experts
    return (g_pinned_share >= 0.9 ? slots : slots / 4) * Q2_0_BLOB;
}
// ...and what that buys on THIS pack, never past ring_cap(): the slot count `init` lays out, and what the auto
// chunk scan treats as a full ring.  A pack whose blobs are larger than Q2_0's gets fewer slots for the same
// bytes, which is the point - the ring competes with the expert cache for the same VRAM.
// 0.1.39b: on by default (#583); STRATA_RING_BYTES=0 restores 0.1.39's ring, loan and auto chunk list.  It moves the
// prompt path's loan on a native pack (fewer ring slots, the rest kept as cache slots, a larger auto chunk), so a long
// prompt's experts are read through a different mix of resident and streamed groups and its bits differ from 0.1.39's
// (RTX 5070, IQ3_XXS, 32K prompt: +14% to +26%; teacher-forced against the FP16 prompt path in the same band).
// #1454: `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The planner keeps counting them by
// default, so the auto chunk and the borrowed cache slots (and with them the prompt path's bits) are exactly 0.1.40.3's;
// STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed slots where VRAM is the limit
// (RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%), with other rounding in the prompt path.
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = std::getenv("STRATA_EMB_REUSE_ACCOUNT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool ring_bytes_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_RING_BYTES"); return v == nullptr || v[0] != '0'; }();
    return on;
}
inline int ring_budget_slots() {
    const int64_t per = MAXBLOB();
    const int64_t n = per > 0 ? (int64_t) (ring_bytes() / (uint64_t) per) : 0;
    const int cap = ring_cap();
    return (int) (n <= 0 ? 0 : (n > cap ? cap : n));
}
inline int ring_slots(size_t T) {
    const char* v = std::getenv("STRATA_PREFILL_RING");
#if defined(STRATA_USE_HIP)
    // S6: with the matrix-core attention (the gfx12 default since 148-amd; STRATA_HIP_WMMA=1 or auto elsewhere / forced, on a card that
    // has it) a 96-slot ring: measured with it, 9070 XT 4K prompts 718 -> 1,211 tok/s (16K 1,949 -> 2,032), R9700 4K 2,426 -> 2,483 (16K the same)
    static const bool wmma = strata::kernels::qsa_prompt_attn_matrix_cores_requested();
    if (!v && g_ring_override <= 0 && wmma) return (int64_t) T >= stream_all_min() ? 96 : STAGE;
#endif
    // the byte budget as this pack's slots: 1024 fused / 384 not on Q2_0, fewer on a pack with bigger blobs.  The
    // unpinned arm stays a slot count (96): it was measured where the host copies are the limit, and there the ring
    // is not what is competing for VRAM.
    // 0.1.39's ring (1024 fused / 384 pinned, 96 when a large share goes through host copies), and the #583 byte
    // budget the auto scan chose for chunks past the size 0.1.39's rule would have picked (set_ring_budget)
    const int pinned_ring = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    const bool budget = ring_bytes_on() && g_ring_budget > 0 && (int64_t) T > g_ring_small_max;
    const int r = v ? std::atoi(v) : g_ring_override > 0 ? g_ring_override : budget ? g_ring_budget : pinned_ring;
    if (v && r == STAGE) return STAGE; // Explicit opt-in to routed-only staging, including large chunks.
    int big = r < 16 ? 16 : r > ring_cap() ? ring_cap() : r;
    // Large rings amortize their cache loan at large chunks, but can cost more
    // than they save on small prompts. Size this request's loan with its usual
    // small ring; larger layouts retain the configured ring and copy overlap.
    const char* small_max = std::getenv("STRATA_PREFILL_SMALL_MAX");
    const int64_t small_tokens = small_max
        ? std::max<int64_t>(stream_all_min(), std::strtoll(small_max, nullptr, 10)) : stream_all_min();
    if ((int64_t) T <= small_tokens) {
        const char* small = std::getenv("STRATA_PREFILL_SMALL_RING");
        const long long limit = small ? std::strtoll(small, nullptr, 10) : 0;
        if (limit >= 16) big = (int) std::min<long long>(big, limit);
    }
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The staging buffers a layout holds: the ring, and at least STAGE_GRP for the staged walk's grouped gather.  Counted
// and taken through this one place, so the bytes the prompt path borrows cover every buffer it writes.
inline int stage_slots(size_t T) { return std::max(ring_slots(T), STAGE_GRP); }
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode. STRATA_PREFILL_BF16X2=1 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits): a router that picks its top 10 from the same x decode would.
// 2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240 wide and its up
// projection writes as much: slower); 0 (the default: opt-in, it changes the prompt path's numbers) = off.
// `f16_io`: the stage's FP16 prompt path (Prefill::init decides it once per stage, on the stage's own device): FP16
// activations carry 11 mantissa bits, so the BF16 low part does not apply there.
inline int bf16x2_mode(bool f16_io) {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_BF16X2");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return f16_io ? 0 : v;
}
inline bool bf16x2(bool f16_io) { return bf16x2_mode(f16_io) != 0; }
// STRATA_HANDOFF_PIPE=P (opt-in, 2..16; unset/0/1 = the one copy): a layer split hands a chunk's rows on in P row pieces.
// The stage records an event when its chunk's work is done and one after each piece's copy into the pinned hand-off
// buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the error check need), and
// starts the next stage at once: that stage's upload of piece i waits on piece i's event on the GPU, so its uploads
// overlap the remaining downloads (separate PCIe links; the 3090s here have no P2P) and the thread start is hidden
// behind them.  The same bytes land in the same rows before the next stage's first kernel: exact.  No device memory;
// the events and the existing two pinned buffers per stage only.
static constexpr int kHandPiecesMax = 16;
static int handoff_pipe_pieces() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HANDOFF_PIPE");
        const int p = e ? std::atoi(e) : 0;
        return p >= 2 ? std::min(p, kHandPiecesMax) : 0;
    }();
    return v;
}
// rows [r0, r0 + nr) of piece i of a T-row chunk in P pieces (the same split on both sides of a hand-off)
static void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    const int64_t per = (T + P - 1) / P;
    r0 = std::min<int64_t>(T, (int64_t) i * per);
    nr = std::min<int64_t>(T, r0 + per) - r0;
}
// STRATA_HANDOFF_PIPE: the next stage's chunks run on one thread of the stage's own, started once and pinned once
// (std::async started a thread per chunk: ~1 ms from the hand-off to the next stage's first call, measured with nsys).
// The futures are the same (run_impl's result, or what it threw), so the chain's waits do not change.
// (STRATA_HANDOFF_PIPE_WORKER=0: a thread per chunk again, for an A/B of the two halves.)
static bool handoff_pipe_worker() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HANDOFF_PIPE_WORKER"); return !e || std::atoi(e) != 0; }();
    return handoff_pipe_pieces() > 0 && v;
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-25] a thread inherits the single CPU its creator, the host, is pinned to.  The hand worker drives the second half of a prompt while the host
// drives the next prompt's first half: each layer's routing round trip then waited for the other thread's launches, about 1.4 ms a layer (review 6).  It
// goes to the CPUs neither the host nor the pool's workers use, and not to the other thread of the host's core.  STRATA_HAND_OFF_HOST=0: as before
static void leave_host_core() {
#if defined(__linux__)
    static const bool on = [] { const char* e = std::getenv("STRATA_HAND_OFF_HOST"); return !(e && e[0] == '0'); }();
    if (!on || strata::aux_cpus::enabled()) return;
    cpu_set_t was, now;
    if (sched_getaffinity(0, sizeof was, &was) != 0 || CPU_COUNT(&was) != 1 || !strata::aux_cpus::place_off_host()) return;
    int host = 0;
    while (!CPU_ISSET(host, &was)) ++host;
    if (sched_getaffinity(0, sizeof now, &now) != 0) return;
    const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(host) + "/topology/thread_siblings_list";
    if (std::FILE* f = std::fopen(p.c_str(), "r")) {
        char b[256] = {};
        const bool got = std::fgets(b, sizeof b, f) != nullptr;
        std::fclose(f);
        for (const char* c = b; got && *c != 0;) {   // "0,16" or "0-1"
            char* z = nullptr;
            const long lo = std::strtol(c, &z, 10);
            if (z == c) break;
            long hi = lo;
            if (*z == '-') { c = z + 1; hi = std::strtol(c, &z, 10); }
            for (long i = lo; i <= hi && i >= 0 && i < CPU_SETSIZE; ++i) CPU_CLR((int) i, &now);
            c = *z == ',' ? z + 1 : z;
            if (*z != ',') break;
        }
    }
    if (CPU_COUNT(&now) > 0) (void) sched_setaffinity(0, sizeof now, &now);
#endif
}
// The same for the other threads of a read: a two-card read's first path (the second runs on the host thread), both issuers, the copy threads and the
// embedding rows' gather were four busy threads on one CPU.  STRATA_READ_OFF_HOST=0: as before
static void read_thread_place() {
    static const bool on = [] { const char* e = std::getenv("STRATA_READ_OFF_HOST"); return !(e && e[0] == '0'); }();
    if (on) leave_host_core();
}
#else
static inline void read_thread_place() {}
#endif
// [claude 12-25] a read's copies between the cards.  The runtime runs cudaMemcpyPeerAsync as a copy kernel on the sending card, queued between its
// expert kernels; STRATA_READ_PEER_SDMA=1 asks for the copy engine instead (experiment, off).
static cudaError_t read_peer_copy(void* dst, int dd, const void* src, int sd, size_t n, cudaStream_t s) {
#if defined(STRATA_USE_HIP) && __has_include("strata/core/geometry_selected.hpp")
    static const bool eng = [] { const char* e = std::getenv("STRATA_READ_PEER_SDMA"); return e && std::atoi(e) != 0; }();
    if (eng && (!core::vmm_peer_ready(dst, n, sd, true) || !core::vmm_peer_ready(src, n, dd, true))) return hipErrorInvalidValue;
    if (eng) return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDeviceNoCU, s);
#endif
    return cudaMemcpyPeerAsync(dst, dd, src, sd, n, s);
}
// STRATA_TEST_READ_HELP_FAIL=N (tests): the N-th layer that asks the helping card fails as a lost copy does
static bool read_help_fault() {
    static const int at = [] { const char* e = std::getenv("STRATA_TEST_READ_HELP_FAIL"); return e ? std::atoi(e) : 0; }();
    static std::atomic<int> seen{0};
    return at > 0 && ++seen == at;
}
struct HandWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    HandWorker() {
        th = std::thread([this] {
            strata::platform::name_this_thread("strata-hand");
            strata::aux_cpus::pin_current_thread();
#if __has_include("strata/core/geometry_selected.hpp")
            leave_host_core();
#endif
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~HandWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// S23 (opt-in STRATA_HC_UPMIX=1): the hyper-connection read's up projection and gr_mix_r as one kernel (gr_upmix: gfx11,
// and CUDA sm_80+ on chunks of 33+ tokens - there, with CUDA 13.3 on an RTX 5090, cuBLAS's up GEMM sums K in the fused
// kernel's order and the read is the default pair's bits: gr_upmix_parity, STRATA_HC_UPMIX_CHECK);
// STRATA_HC_UPMIX_CHECK=N also runs the default pair on the first N reads and reports the difference of `mixed`
static int64_t pf_switch_min_t() {   // S23: STRATA_PF_SWITCH_MIN_T=N - the rounding-level prompt switches only on chunks of
    // N or more tokens (shorter prompts keep the default numerics, and their outputs; the switches pay on long ones)
    static const int64_t v = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return v;
}
inline bool hc_upmix() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HC_UPMIX"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// CUDA: the fused read only on chunks of 33+ tokens - below that cuBLAS's up GEMM takes another kernel, rounding-level
// apart, so short chunks keep the default pair
inline int64_t hc_upmix_min_t() {
#if defined(__HIPCC__)
    return 0;
#else
    return 33;
#endif
}
inline bool bf16x2_hc(bool f16_io) { return bf16x2_mode(f16_io) == 1; }
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write + control vector + the next half's norm in one pass
// over R (gr_write_cvec_norm_rs; bitwise the gr_write + cvec_apply + gr_norm_rs it replaces)
// S23 (opt-in STRATA_PF_HCDOWN=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the hyper-connection read's down and
// inject projections as one WMMA GEMM over xn16 (strata_pf_hcdown_bf16), xn16 written with token stride
// 10240 + 64.  Rounding-level (another k order than hipBLASLt): quality-gated.
inline bool pf_hcdown() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_HCDOWN"); return e && e[0] == '1'; }();
    return v;
}
constexpr int64_t XN_PAD = 64;
// S (opt-in STRATA_HCD_EXACT=1, on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the HC down projection by a WMMA kernel with
// hipBLASLt's own k order (bitwise: strata_pf_hcdown_exact_bf16), xn16 written with token stride 10240 + 64 (the inject
// projection stays on hipBLASLt, reading that stride)
inline bool hcd_exact() {
    static const bool v = [] { const char* e = std::getenv("STRATA_HCD_EXACT"); return e && e[0] == '1'; }();
    return v;
}
inline bool hc_pad() { return pf_hcdown() || hcd_exact(); }
inline bool cvec_fuse() {
    static const bool v = [] { const char* e = std::getenv("STRATA_CVEC_FUSE"); return e && e[0] == '1'; }();
    return v;
}
// S23 (opt-in STRATA_PF_PAD=1 with STRATA_PF_GEMM=1): the FP16 activations of the two K 6144 projections (ssm_out's
// y_h, attn_output's attn_h) with row stride 6144 + 64, so the GEMM's rows do not camp on the memory channels (the
// 4 KB-multiple stride; Gemm::native pads the weight the same way).  Same bits.
inline bool pf_pad() {
    static const bool v = [] {
        const char* p = std::getenv("STRATA_PF_PAD"); const char* g = std::getenv("STRATA_PF_GEMM");
        if (!(p && p[0] == '1' && g && g[0] == '1')) return false;
        // The padded stride pays only for strata_pf_gemm_f16_ld, which is built for the gfx11 matrix cores.  On another
        // card nothing takes a padded X (it used to end the engine: "a padded X ... needs STRATA_PF_PAD's path", #1237):
        // do not pad, and say so once.
        if (!strata_pf_padded_gemm_available()) {
            std::fprintf(stderr, "prefill gemm: STRATA_PF_PAD needs the padded gfx11 product, which this card does not run; "
                                 "not padding\n");
            return false;
        }
        return true;
    }();
    return v;
}
constexpr int64_t ZV_PAD = 64;

// F-1: STRATA_GR_UNFUSED=1 keeps the FP32 copy of the normalized rows (gr_norm + gr_mix), the A/B arm
inline bool gr_unfused() {
    static const bool v = [] { const char* e = std::getenv("STRATA_GR_UNFUSED"); return e && e[0] == '1'; }();
    return v;
}
// [claude] STRATA_PF_NO_GATED=1 (loan-20261110): the prompt path's `gated` buffer (T x 4 x 2560 FP32, 40 KB a token) holds
// the hyper-connection up projection only for the unfused pair (bf16_proj + gr_mix_r).  With STRATA_HC_UPMIX=1 on the
// fused read's conditions (no unfused read, no BF16x2 rows, no switch threshold, BF16 up weights: gr_upmix never refuses
// on gfx11) every read of a chunk of max(STRATA_PF_SWITCH_MIN_T, hc_upmix_min_t()) tokens or more is gr_upmix, which
// writes `mixed` directly, and `gated` is never touched - yet it was carved and lent from the expert cache for every row
// of every loan (~12% of a prompt token's bytes).  It is carved (and counted) for the rows below that threshold only (32
// here: this file is host-compiled, so hc_upmix_min_t() is 33); a read that would need more (a model whose up weights
// are not plain BF16) ends with an error naming this switch.
inline int64_t gated_rows(size_t T, bool f16_io) {
    static const bool env = [] {
        const char* e = std::getenv("STRATA_PF_NO_GATED");
        const char* q = std::getenv("STRATA_HC_REQ8");
        return e && e[0] == '1' && !(q && q[0] != '\0' && q[0] != '0');
    }();
    if (!(env && hc_upmix() && !gr_unfused() && !bf16x2(f16_io) && !bf16x2_hc(f16_io))) return (int64_t) T;
    return std::min<int64_t>((int64_t) T, std::max<int64_t>(0, std::max(pf_switch_min_t(), hc_upmix_min_t()) - 1));
}
// [claude] STRATA_TP_PREFILL_OWNROWS=1 (loan-20261110): a TP layout's per-token buffers (emb/bo, R, grs, xn16, lo, lo16,
// inj, mixed, mixed_bf, ple_emb) hold only this path's rows of a chunk - the larger share, tp_half_rows(T) - instead of
// all T: the per-token work (embedding, hyper-connection read/write, router, shared expert, combine, PLE) runs on the
// owner's rows only, so the other rows were carved, lent from the expert cache and never written (~50 KB a token).
// mixed_h (the GDN input all-gather), the shared region and the exchange buffers keep every row.  R also holds the rows
// the drafter's path reports (the prompt's last kTpReportRows positions, sent by the first path).  run_impl points each
// buffer at its first own row for a chunk (the code addresses them as buf + o0 * stride) and back at the end.
constexpr int64_t kTpReportRows = 4224 + 64;   // generate.cpp's kDpMinLast (run_tp's min_last), and a margin
inline bool tp_ownrows_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TP_PREFILL_OWNROWS"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
inline bool own_rows_layout(size_t T, bool f16_io) {
    return tp_ownrows_on() && tp_layout(T) && !gr_unfused() && !bf16x2(f16_io) && !bf16x2_hc(f16_io) && tp_half_rows(T) < T;
}
inline size_t own_rows(size_t T, bool f16_io) { return own_rows_layout(T, f16_io) ? tp_half_rows(T) : T; }
inline size_t r_rows(size_t T, bool f16_io) {
    return own_rows_layout(T, f16_io) ? std::min(T, std::max(tp_half_rows(T), (size_t) kTpReportRows)) : T;
}
// [claude] loan-20261128 (results/loan-20261128/design.md, review-fable-design.md): a TP read's shared region (the max of
// the GDN / QSA / MoE scratch sets, 2/3 of every TP loan) sized to what a TP read touches, on an own-rows TP layout only:
//  - GDN: y (the recurrence's FP32 output) and y_h (its FP16 norm) live inside qkv, which is dead once gdn_conv_tp has run
//    (its last reader; the recurrence reads hbuf): 24576 + 12416 <= 40960 bytes a token.
//  - QSA: Qf holds this path's rows only (the three TP sites address it at o0; run_impl uses a local pointer).
//  - MoE: Dm and H hold tp_half_rows(T) * K routed rows: with the two-pass split every pass groups the rows outside it on
//    the dummy expert (sorted last, never written or read), so a pass has at most max(To, Tp) * K valid rows.  Only where
//    two passes are proven at layout time (loan_moe2): MOE_SPLIT on, the default expert assignment (STRATA_TP_PREFILL_NR
//    0.5 or < 0: at most n_expert / 2 streamed experts a card and layer), and a ring of at least n_expert / 2 + 1 slots.
// Same kernels on the same inputs.  STRATA_TEST_LOAN=0: the earlier layout.  STRATA_TEST_LOAN_FULL=1 (bit check only):
// the loan keeps the earlier size, the buffers are laid out compact inside it (both arms lend the same slots).
inline bool loan_off() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_LOAN"); return e != nullptr && e[0] == '0'; }();
    return v;
}
inline bool loan_full_count() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_LOAN_FULL"); return e != nullptr && e[0] == '1'; }();
    return v;
}
inline bool tp_moe_split_on() {   // (run_impl's STRATA_TP_MOE_SPLIT)
    static const bool v = [] { const char* e = std::getenv("STRATA_TP_MOE_SPLIT"); return e == nullptr || e[0] != '0'; }();
    return v;
}
inline double tp_prefill_nr() {   // (run_tp's STRATA_TP_PREFILL_NR)
    static const double v = [] { const char* e = std::getenv("STRATA_TP_PREFILL_NR"); return e ? std::min(std::atof(e), 1.0) : 0.5; }();
    return v;
}
inline bool loan_layout(size_t T, bool f16_io) { return !loan_off() && own_rows_layout(T, f16_io); }
// STRATA_TEST_LOAN_PARTS=<mask> (bisect only; default 63): 1 = y / y_h inside qkv, 2 = Qf own rows, 4 = Dm / H routed rows,
// [claude] l2-20261129: 8 = hbuf / y in the other head half's columns of qkv / z (supersedes 1), 16 = QSA q / q_idx / attn /
// attn_h / sel_ids own rows, 32 = the MoE's router logits and shared-expert buffers (sgate / sup / sh_h / shared / sg) own rows
inline int loan_parts() {
    static const int v = [] { const char* e = std::getenv("STRATA_TEST_LOAN_PARTS"); return e ? std::atoi(e) : 63; }();
    return v;
}
// STRATA_TEST_LOAN_CANARY=1 (canary only): kLoanCanary bytes after a compact Dm and after a compact H, filled before each TP
// MoE layer and checked after its combine; STRATA_TEST_LOAN_WORST=1 (with it; answers are garbage): every pair of a pass on
// this card's experts (spread by index), so a pass has Tp * K / To * K valid rows (the bound)
constexpr size_t kLoanCanary = 2u << 20;
inline bool loan_canary() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_LOAN_CANARY"); return e != nullptr && e[0] == '1'; }();
    return v;
}
inline bool loan_worst() {
    static const bool v = [] { const char* e = std::getenv("STRATA_TEST_LOAN_WORST"); return e != nullptr && e[0] == '1'; }();
    return v;
}
inline bool loan_moe2(size_t T, bool f16_io, int64_t n_expert) {
    const double nr = tp_prefill_nr();
    return loan_layout(T, f16_io) && tp_moe_split_on() && (nr == 0.5 || nr < 0.0) && n_expert >= 2 &&
           (int64_t) ring_slots(T) >= n_expert / 2 + 1;
}
// the routed rows Dm / H hold, and the rows Qf holds
inline size_t loan_dm_rows(size_t T, bool f16_io, int64_t n_expert) { return loan_moe2(T, f16_io, n_expert) ? tp_half_rows(T) * (size_t) K : T * (size_t) K; }
inline size_t loan_qf_rows(size_t T, bool f16_io) { return loan_layout(T, f16_io) ? tp_half_rows(T) : T; }
// [claude] l2-20261129 (results/l2-20261129/design.md): on an own-rows TP layout card r's GDN kernels (the TPH instances: conv,
// hist, prep, scan, out norm; the in-projection's native_rows) touch only its head half's 1024-float column blocks
// 1024 r + 2048 k of qkv / hbuf (k < 5) and z / y (k < 3), at the full strides.  So hbuf lives in qkv's other-half columns and
// y in z's (one allocation each with 1024 floats of slack: card 0 at +0 / +1024, card 1 at +1024 / +0) - the same kernels and
// strides, disjoint elements; y_h keeps a buffer of its own.  QSA's q / q_idx / attn / attn_h / sel_ids are written and read at
// this path's rows only in the TP branch (as Qf): they hold tp_half_rows(T) rows from its first row; so do the MoE's router logits
// and shared-expert buffers (bit 32: the TP branch's sites are all at o0 for To rows; review-fable-design.md sec. 6).
// A non-TP chunk on such a layout (the K/V block head generate.cpp reads before run_tp) runs rows 0..T: run_impl refuses
// T > tp_half_rows(T_layout) at chunk start, and the one-card GDN branch finds hbuf / y in the second half of qkv / z's rows
// (carve: m.hbuf = qkv + (T_layout / 2) C, m.y = z + (T_layout / 2) ZV; full width, disjoint from rows 0..T_layout / 2).
// Depends on the TPH kernels touching only their half's columns (kernels.cu tp_cblk / tp_vh: gdn_conv_l2 / hist, chunk prep /
// scan, out norm); a later TP GDN kernel that touches full width must turn bit 8 off.
// One shape for carve and bytes_needed_impl: gdn mode 0 = every buffer, 1 = y / y_h inside qkv (L1), 2 = the interleave.
struct LoanShape { size_t dm_rows, qf_rows, qr_rows, sh_rows; int gmode; };
inline LoanShape loan_shape(bool loan, size_t T, bool f16_io, int64_t n_expert) {
    const int p = loan_parts();
    return {loan && (p & 4) ? loan_dm_rows(T, f16_io, n_expert) : T * (size_t) K, loan && (p & 2) ? loan_qf_rows(T, f16_io) : T,
            loan && (p & 16) ? loan_qf_rows(T, f16_io) : T, loan && (p & 32) ? loan_qf_rows(T, f16_io) : T,
            !loan ? 0 : (p & 8) ? 2 : (p & 1) ? 1 : 0};
}
// [claude] tpq4-20261206: the TP GDN head-half layout of the compiled shape (tp_gdn_layout.hpp)
using TpGdn = tp_gdn::Layout<strata::core::kCompiledGeometry.ssm_state_size, strata::core::kCompiledGeometry.ssm_k_heads, HV>;
static_assert(TpGdn::C == C && TpGdn::ZV == ZV, "the TP GDN layout is the compiled shape's");
// Flash-Next: the row starts are the literals this file had ({8r, 16+8r, 32+8r, 48+8r, 64+8r} x 128 and {8r, 16+8r, 32+8r} x 128)
static_assert(!strata::core::kFlashNextShape || [] {
    for (int64_t r = 0; r < 2; ++r) {
        const auto q = TpGdn::qkv_starts(r);
        const auto z = TpGdn::z_starts(r);
        if (q.size() != 5 || z.size() != 3) return false;
        for (int64_t i = 0; i < 5; ++i) if (q[(size_t) i] != (16 * i + 8 * r) * 128) return false;
        for (int64_t i = 0; i < 3; ++i) if (z[(size_t) i] != (16 * i + 8 * r) * 128) return false;
    }
    return true;
}(), "Flash-Next's TP GDN row starts");
constexpr int64_t kGdnIlCols = TpGdn::kBlk;   // a head half's column block (8 heads x 128 = 1024): the interleave's offset and slack
// (review-fable-design.md R4: the column sets of the two halves are the 1024-blocks 1024 r + 2048 k of a C = (2 + R) x 2048 qkv
// row and a ZV = R x 2048 z row, R = HV / HK (Flash-Next 3: 5 x 2048 / 3 x 2048; q4_lite 2: 4 x 2048 / 2 x 2048), so +-1024 maps
// one half's set onto the other's)
static_assert(C == TpGdn::kQkvRanges * 2 * kGdnIlCols && ZV == TpGdn::kZRanges * 2 * kGdnIlCols, "the interleave assumes C = (2 + R) x 2048 and ZV = R x 2048 columns");
static_assert(!strata::core::kFlashNextShape || (C == 5 * 2 * kGdnIlCols && ZV == 3 * 2 * kGdnIlCols && kGdnIlCols == 1024), "Flash-Next: C = 5 x 2048, ZV = 3 x 2048");
// (latent, not TP: the QSA prompt buffers q / attn / attn_h are carved ZV wide - n_head x head_dim on both shapes)
static_assert(ZV == kQW, "the QSA query width equals the GDN value width (carve sizes q / attn with ZV)");
int64_t g_mtp_rows = -1;   // Prefill::set_mtp_rows (-1: unknown = every row; 0: no drafter)

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    uint64_t granule = 0;               ///< count_only: each take rounds up to this (cudaMalloc's 2 MiB pages: owned buffers)
    bool count_only = false;
    bool spill = false, spilled = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) {
            if (granule > 0) bytes = (bytes + granule - 1) / granule * granule;
            used += bytes;
            return nullptr;
        }
        if (base != nullptr && !spilled && used + bytes <= cap) {
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        if (base != nullptr && !spill) { ok = false; failed_bytes = bytes; return nullptr; }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; failed_bytes = bytes; return nullptr; }
        spilled = true;
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

}  // namespace

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                      : cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        {
            int np = 0;
            for (int i = 0; i < kRing; ++i) np += pinned[(size_t) i] ? 1 : 0;
            std::fprintf(stderr, "strata prefill: stager ring %d (%d pinned, %d pageable), %d threads\n", kRing, np, kRing - np, nthreads);
        }
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                strata::platform::name_this_thread("strata-stage");
                static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else {
                    strata::aux_cpus::pin_current_thread();
                    read_thread_place();
                }
                work();
            });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                    // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                    // (Linux; see stager_sleep for Windows).
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
#if defined(STRATA_ATOMIC_WAIT)
                        if (stager_sleep())
                            for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                        else
#endif
                            while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                    }
                    // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                    // was a ring entry the routing skipped (an event never recorded returns at once)
                    cudaEventSynchronize(dma_done[i % kRing]);
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                for (int i = j; i < j + k; ++i) {
                    const Job& jb = jobs[(size_t) i];
                    if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                const bool good = !stager_fault() && (nr == 0 || from->copy_blobs(rl, re, rd, nr));
                if (!good && nr > 0) std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d: this read fails\n", re[0], rl[0]);
                else if (!good) std::fprintf(stderr, "prefill: expert copies %d..%d are taken as failed (STRATA_TEST_STAGER_FAIL): this read fails\n", j, j + k - 1);
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(good ? 1 : 2, std::memory_order_release);   // 2: no bytes (wait says so)
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).  Throws when the source could not give them (run_impl turns it into the read's error).
    const uint8_t* wait(int j) {
        int r;
        while (!(r = ready[(size_t) j].load(std::memory_order_acquire))) std::this_thread::yield();
        if (r == 2) throw std::runtime_error("prefill: an expert's bytes could not be read");
        return buf[j % kRing];
    }
    /// STRATA_TEST_STAGER_FAIL=N (tests): the N-th batch of copies fails as an unreadable file does (only experts out of the card's cache whose host bytes
    /// are not pinned come here: the file tier, --mmap-experts, or an arena pinned in part, STRATA_ARENA_PIN_GIB)
    static bool stager_fault() {
        static const int at = [] { const char* e = std::getenv("STRATA_TEST_STAGER_FAIL"); return e ? std::atoi(e) : 0; }();
        static std::atomic<int> seen{0};
        return at > 0 && ++seen == at;
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    double row_share = 1.0;
    int64_t row_share_min = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = NE / 16 + 2;
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    // [claude] TP by id, the fused help: [layer * NE + e] the helper card's own cache slot of an expert this card
    // does not hold (computed there from its cache, nothing streamed; flagged in ps_flag too), else null
    std::vector<const uint8_t*> hres;
    int64_t hres_experts = 0;
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (NE + NE / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, STRATA_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Strata's second-GPU prompt path, f8de703).
    bool sums = false;
    cudaStream_t x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    cudaEvent_t ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (STRATA_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (STRATA_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    // APR (prism.hadamard): per layer, this device's copy of the down projection's sign vector (nullptr: identity or
    // not folded).  The gate/up input arrives already rotated (the primary sends its rotated copy, m.Xr).
    std::vector<const float*> had_sh;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    // [claude] FUSED HELP (a layer split's one-chunk prompt on the fused int8 kernels, STRATA_PREFILL_HELP=1): the
    // helper card streams its share of the stage's experts into its ring and runs them on the same fused kernels from
    // the stage's activations and routing (copied over P2P), then sends one FP16 sum per token back into the stage's
    // GU (free once its own experts are done).  Both cards group the routing with a dummy expert NE that collects the
    // other card's pairs.  On the stage's device: ids_rp, flag_p; on the helper's: the rest (its own stage's buffers).
    bool fused = false;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] short prompts with buffers of their own (own_buf): the help runs on streams of its own too, so it does not queue behind
    // the stage that reads the next prompt on that card.  High priority: another set of hardware queues than the decode's streams
    cudaStream_t hs = nullptr, hcp = nullptr;
    bool hs_tried = false;
#endif
    bool borrow_streams = false;          // s / s_cp / s_out are the helper stage's own (cs, copy): not destroyed here
    std::vector<char> fh_layer;           // [layer]: runs the native fused kernels (the help takes its experts)
    int prim_dev = -1;
    int32_t *ids_rp = nullptr, *ids_rh = nullptr, *hids = nullptr, *hslot = nullptr, *hsrc = nullptr;
    uint8_t *flag_p = nullptr, *flag_h = nullptr;
    void *hXq = nullptr, *hGU = nullptr, *hH = nullptr;
    float *hw = nullptr, *hDm = nullptr;
    uint16_t* hsum = nullptr;
    size_t fh_cap = 0;                    // T * K the two ids_r buffers hold
    size_t fh_layers = 0;                 // layers the flag buffers hold
    cudaEvent_t ev_pdone = nullptr;       // on the stage: its own experts of the layer are done (GU is free)
    std::vector<uint8_t> flag_host;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] the help's own buffers on the helper card (a short prompt): the helper stage may read the next prompt
    // in its own meanwhile.  One block, grown to the longest prompt seen up to kOwnT; without the VRAM for it the helper
    // stage's buffers are used as before (the same sums)
    static constexpr int64_t kOwnT = 2048;
    void* own_buf = nullptr;
    int64_t own_T = 0, own_no = 0;        // tokens the block holds / tokens it could not be had for
#endif
    ~PeerPrefill() {
        if (dev < 0) {   // set_peer gave up before the card was named: what it had made on the primary
            if (ev_in) cudaEventDestroy(ev_in);
            if (x_stream) cudaStreamDestroy(x_stream);
            if (ev_x) cudaEventDestroy(ev_x);
            return;
        }
        int prev = 0;
        cudaGetDevice(&prev);
        if (prim_dev >= 0) {
            cudaSetDevice(prim_dev);
            if (ids_rp) cudaFree(ids_rp);
            if (flag_p) cudaFree(flag_p);
            if (ev_pdone) cudaEventDestroy(ev_pdone);
        }
        cudaSetDevice(dev);
        if (s) cudaStreamSynchronize(s);
        ctx.reset();
        up_ring.release();
        for (void* p : owned) cudaFree(p);
        if (ids_rh) cudaFree(ids_rh);
        if (flag_h) cudaFree(flag_h);
#if __has_include("strata/core/geometry_selected.hpp")
        if (own_buf) cudaFree(own_buf);
#endif
        if (ev_done) cudaEventDestroy(ev_done);
        if (s_out) cudaStreamSynchronize(s_out);
        for (cudaEvent_t e : ev_grp) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_dm) if (e) cudaEventDestroy(e);
        if (s_cp) cudaStreamSynchronize(s_cp);
        for (cudaEvent_t e : pcopied) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : pused) if (e) cudaEventDestroy(e);
#if __has_include("strata/core/geometry_selected.hpp")
        if (hs) { cudaStreamSynchronize(hs); cudaStreamDestroy(hs); }
        if (hcp) { cudaStreamSynchronize(hcp); cudaStreamDestroy(hcp); }
#endif
        if (!borrow_streams) {
            if (s_cp) cudaStreamDestroy(s_cp);
            if (s_out) cudaStreamDestroy(s_out);
            if (s) cudaStreamDestroy(s);
        }
        cudaSetDevice(prev);
        if (ev_in) cudaEventDestroy(ev_in);
        if (x_stream) { cudaStreamSynchronize(x_stream); cudaStreamDestroy(x_stream); }
        if (ev_x) cudaEventDestroy(ev_x);
        if (host_x) cudaFreeHost(host_x);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_src) cudaFreeHost(host_src);
        if (host_bounds) cudaFreeHost(host_bounds);
        if (host_w) cudaFreeHost(host_w);
        if (host_sum) cudaFreeHost(host_sum);
        if (host_pair) cudaFreeHost(host_pair);
        if (host_x16) cudaFreeHost(host_x16);
        if (host_sum16) cudaFreeHost(host_sum16);
        if (host_adds) cudaFreeHost(host_adds);
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    cudaEvent_t ev = nullptr;
    void init(size_t count) {
        if (p || force_pageable()) return;
        if (cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            return;
        }
        n = count;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (cudaEventSynchronize(ev) != cudaSuccess) return false;   // the previous upload is out of the buffer
        std::memcpy(p, src, bytes);
        return cudaMemcpyAsync(dst, p, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaEventRecord(ev, s) == cudaSuccess;
    }
    void release() {
        if (ev) cudaEventDestroy(ev);
        if (p) cudaFreeHost(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    int64_t gated_rows = 0;   // [claude] STRATA_PF_NO_GATED: the rows `gated` holds (the chunk without it)
    // [claude] STRATA_TP_PREFILL_OWNROWS: the own-row buffers' rows (own_cap; R: r_cap) and their allocations (run_impl
    // points emb/bo, R, grs, xn16, lo, lo16, inj, mixed, mixed_bf at a chunk's first own row and back)
    bool own_rows = false;
    int64_t own_cap = 0, r_cap = 0;
    // [claude] loan-20261128: a compact TP region (carve): y / y_h inside qkv, Qf's rows, Dm / H's routed rows, H's floats
    bool loan = false, qf_own = false;
    int64_t dm_rows = 0, qf_rows = 0;
    bool qr_own = false, gdn_il = false, sh_own = false;   // [claude] l2-20261129: QSA / MoE own-row buffers, the GDN column interleave
    int64_t qr_rows = 0, sh_rows = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx-20261208: the rows a read that is not TP may take per chunk in this layout - a compact TP region's
    // own-row buffers hold only a TP read's half (a DP or pipeline read on TP's layout: the streamed K/V's DP plan)
    int64_t solo_cap() const {
        int64_t c = T;
        if (qf_own) c = std::min(c, qf_rows);
        if (qr_own) c = std::min(c, qr_rows);
        if (sh_own) c = std::min(c, sh_rows);
        if (gdn_il) c = std::min(c, T / 2);
        return c < T ? std::max<int64_t>(256, c / 256 * 256) : c;
    }
#endif
    size_t h_floats = 0;
    uint8_t* canary[2] = {nullptr, nullptr};   // STRATA_TEST_LOAN_CANARY
    int64_t canary_bad = 0, canary_layers = 0;
    float *emb_a = nullptr, *R_a = nullptr, *grs_a = nullptr, *lo_a = nullptr, *inj_a = nullptr, *mixed_a = nullptr;
    uint16_t *xn16_a = nullptr, *lo16_a = nullptr, *mixed_bf_a = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    // [claude] the routed walk (STRATA_FUSED_ROUTED): the routing weights on the host, the CPU's weighted sums (host and
    // device, T x N) and the per-layer helper / primary flags as uploaded
    float *rw_h = nullptr, *rsum_h = nullptr, *rsum_dev = nullptr;
    size_t rw_n = 0, rsum_n = 0, rsum_dev_n = 0;
    std::vector<uint8_t> rflag_p, rflag_h;
    std::vector<float> rrows;   // the routed walk's CPU rows (unweighted, one per routed pair)
    // [claude] STRATA_FUSED_ASYNC (default on): the CPU's sums go to coherent mapped host memory (rsum_m) and a flag
    // (rflag_m) the device waits for in the add kernel, so the host does not wait for the CPU at the combine; the
    // layer's thread is joined at the next layer's plan (r_pending)
    float* rsum_m = nullptr;
    uint32_t* rflag_m = nullptr;
    size_t rsum_m_n = 0;
    uint32_t rseq = 0;
    std::future<bool> r_pending;
    // [claude] STRATA_FUSED_PREFETCH (the routed walk): the experts a layer's previous routed read sent many tokens to
    // (rprev_cnt) are streamed with the previous layer's plan (its A run, before the layer's routing); ra_end / ra_pend:
    // where layer l's A run ends in seq / pseq, ra_have: layer l has one, ra_mark: [l * NE + e] in it
    std::vector<int32_t> rprev_cnt;
    std::vector<size_t> ra_end, ra_pend;
    std::vector<char> ra_have, ra_mark;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    double cs_cpu_ms = 0, cs_wait_ms = 0;   // [claude] STRATA_PREFILL_TIMING: the CPU share's thread time and the host's wait for it
    int64_t cs_rows = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    int64_t layout_smin = -1;                // [claude] planner step 1b: the staged threshold this layout was laid out with
    bool layout_forced = false;              // ...and whether a part's plan set it (not today's rule)
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx C3 TP: a staging pool of this path's own (its buffers were carved before the K/V switched to streaming
    // and no loan carved one since): the pages it holds, its allocations
    int64_t own_stage_pages = 0;
    std::vector<void*> own_stage;
    bool ext_stage = false;   // the staging pool is memory the caller gave (kv_stage_attach): kept across carves
#endif
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    int64_t hand_cap[2] = {};                // stall-20261114 stage B: rows each hand-off buffer holds (grows on demand)
    std::vector<float> hand_pageable[2];     // a slot whose grow could not be pinned: pageable memory (copies stage through HIP)
    int64_t hand_max = 0;                    // the largest chunk (rows) the hand-off may ever carry (init's chunk)
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
    // [claude] DP share: the other chunk's piece (activations, routing, its grouping, H, Dm, the sums), this chunk's
    // regrouped routing, and per layer which experts this card computes for its own chunk / for the other one
    uint16_t *ds_xq = nullptr, *ds_h = nullptr, *ds_sum = nullptr;
    int32_t *ds_ids = nullptr, *ds_idr = nullptr, *ds_slot = nullptr, *ds_src = nullptr, *ds_own = nullptr;
    float *ds_w = nullptr, *ds_dm = nullptr;
    uint8_t *ds_gu = nullptr, *ds_keep = nullptr, *ds_help = nullptr;
    size_t ds_flags_n = 0;
    int32_t* hist_dev = nullptr;           // [claude] Prefill::route_hist: [n_layers * NE] counts, this chunk's
    int64_t ds_th = 0;
    cudaStream_t ds_hs = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    cudaEvent_t pause_ev[2] = {};   // tp_pause_here: the starts of the last two layers on `cs`
    int64_t pause_n = 0;
#endif
    bool ds_on = false;                    // this prompt runs the DP share (set by run_dp)
    // [claude] TP prefill (run_tp): the stream of this GPU's copies to the other one, "the compute stream reached the
    // copies' data" / "this GPU's copies are done" (its buffers may be written again), which experts it computes per
    // layer (device flags for help_remap) and the routing with the other GPU's experts on the dummy expert
    cudaStream_t tp_cs = nullptr;
#if __has_include("strata/core/geometry_selected.hpp")
    bool tp_cs_stays = false;   // [claude 12-23] tp_settle chose its queue: kept over the reads
#endif
    cudaEvent_t tp_rdy = nullptr, tp_done = nullptr;
    // [claude] STRATA_TP_WAIT_TIMING: per exchange kind, how long this card's compute stream sat at a tp_take wait (GPU: an
    // event before and after the cross-device wait, nothing between them) and how long the host waited for the other path
    // to post it.  Diagnostics only (P5, review 2).
    std::vector<cudaEvent_t> tpw_ev;   // pairs
    std::vector<int> tpw_x;
    size_t tpw_used = 0;
    double tpw_host_ms[8] = {};
    double tpw_wi_ms = 0, tpw_p1_ms = 0, tpw_p2_ms = 0, tpw_moe_ms = 0;   // [claude] q4tpidle: host ms in wait_issued / TP MoE pass 1 / pass 2 / whole TP MoE half
    uint8_t* tp_keep = nullptr;
    size_t tp_keep_n = 0;
    int32_t* tp_ids = nullptr;   // carved (tp_layout): the routing, the other GPU's experts on the dummy
    float *tp_in_ab = nullptr, *tp_in_qkv = nullptr;
    uint16_t *tp_in_y = nullptr, *tp_in_sum = nullptr, *tp_out = nullptr;
    uint8_t* tp_in_min = nullptr;
#if STRATA_PF_POOL
    // [claude] q4pf2 prompt pool: pool slots are numbered from pool_first (= the cache's full slot count) on; host_res
    // points at res_merged (the live decode table res_live plus pool_map) while a pool is set
    int32_t pool_first = -1;
    std::vector<const uint8_t*> pool_ptr;
    std::vector<int32_t> pool_map, res_merged;
    const int32_t* res_live = nullptr;
    const uint8_t* slot_ptr(int32_t s) const {
        return pool_first >= 0 && s >= pool_first ? pool_ptr[(size_t) (s - pool_first)] : cache->device_slot(s);
    }
    void pool_refresh() {
        if (pool_first < 0 || res_live == nullptr) return;
        for (size_t i = 0; i < res_merged.size(); ++i) {
            const int32_t r = res_live[i];
            res_merged[i] = r >= 0 ? r : pool_map[i] >= 0 ? pool_first + pool_map[i] : r;
        }
    }
#endif
};

// [claude] defined before run_impl, which reads the DP share mailbox
struct Prefill::DpLink {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int64_t> pub[2];        // per layer: the last chunk whose layer state path i has published (-1: none)
    std::vector<cudaEvent_t> ev[2];     // per layer, recorded on path i's stream (its device)
    int dev[2] = {0, 0};
    bool abort = false;
    // [claude] DP share: path i's request for the other path's share of its chunk's MoE at a layer (k: the chunk, -1
    // none), and the chunk whose sums path i's help recorded (ev_sum on path i's device, after the copy into the
    // requester's H); ev_in / ev_pdone on the requester's device: its activations and routing / its own experts done
    struct DsReq { int64_t k = -1, T = 0; const void* xq = nullptr; const int32_t* ids = nullptr; const float* w = nullptr; void* h = nullptr; };
    std::vector<DsReq> req[2];
    std::vector<int64_t> sum_k[2];
    std::vector<cudaEvent_t> ev_in[2], ev_pdone[2], ev_sum[2];
    // [claude] TP prefill: per (layer, exchange) the event path i recorded on its copy stream after that exchange's
    // copies, and the chunk (Prefill::tp_chunk_) it was for (-1: none yet)
    static constexpr int kTpX = 12;   // [claude] q4tpidle P3 / P4: + the GDN out pieces kXGp0..2, the GDN input half kXGi0
    std::vector<cudaEvent_t> tev[2];
    std::vector<int64_t> tseq[2];
#if __has_include("strata/core/geometry_selected.hpp")
    // Prefill::tp_stop, for this read: the last chunk it was asked about, and where it said stop (-1: nowhere).  The first path that gets
    // there asks, the other takes the answer: both read the same chunks
    std::function<bool(int64_t)> stop;
    int64_t stop_asked = 0, stop_at = -1;
    // Prefill::tp_pause, for this read: per layer the chunk it was last asked about and the answer (the first path there asks), then the
    // meeting: path 0 is there (pause_here), path 1 has run it (pause_done)
    std::function<bool()> pause_due;
    std::function<bool(std::string&)> pause;
    std::vector<int64_t> pause_at;
    std::vector<char> pause_go;
    int64_t pause_here = -1, pause_done = -1;
#endif
    ~DpLink() {
        for (int i = 0; i < 2; ++i) {
            const core::OnDevice on(dev[i]);
            for (cudaEvent_t e : ev[i]) if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : tev[i]) if (e) cudaEventDestroy(e);
            for (auto* v : {&ev_in[i], &ev_pdone[i], &ev_sum[i]})
                for (cudaEvent_t e : *v) if (e) cudaEventDestroy(e);
        }
    }
};
#if STRATA_QSA_DPF_LAYOUT
// [claude lctx-20261211] run_tp's chunk-done events (Prefill::on_tp_final): each path records one on its compute stream
// after a chunk's last layer (the host K/V copy is written on that stream, by the layer's owner), in a ring; the helper waits on
// each path's newest - a slot recorded again only waits longer, for a later chunk of the same stream
struct Prefill::TpFinal {
    static constexpr int kRing = 4;
    std::mutex mu;
    std::condition_variable cv;
    cudaEvent_t ev[2][kRing] = {};
    int dev[2] = {0, 0};
    int64_t k[2] = {-1, -1};          // path i's newest recorded chunk (its own count)
    int64_t end[2][kRing] = {};       // that chunk's end cell
    bool stop = false;
};
#endif

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = std::getenv("STRATA_KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4ctx C3 TP: `m.stage` holds `pages` pages of `st`'s format (and the identity table exists) - a path whose
// buffers were carved before the switch to streaming allocates its own, sized to the prompt (grown on demand)
bool kv_stage_has(const strata::kernels::KvHostPools& h) { return h.k_q || h.k_q4 || h.k_pool; }
template <class M>
bool ensure_stage(M& m, const core::QsaState& st, const strata::kernels::QsaShapes& s, int64_t pages, std::string& err) {
    if (st.kv_mode != 1) return true;
    if (m.ident_table == nullptr) {
        std::vector<int32_t> ident((size_t) st.n_pages);
        for (int64_t i = 0; i < st.n_pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            m.ident_table = nullptr;
            err = "prefill: the K/V staging pool's identity table";
            return false;
        }
        m.owned.push_back(m.ident_table);
    }
    if (kv_stage_has(m.stage) && m.own_stage_pages >= pages) return true;   // carved (all pages), or big enough
    // a new one: what used the old one is done first
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
        err = "prefill: a stream before the K/V staging pool grows";
        return false;
    }
    for (void* p : m.own_stage) cudaFree(p);
    m.own_stage.clear();
    m.stage = strata::kernels::KvHostPools{};
    m.own_stage_pages = 0;
    const int64_t want = std::min<int64_t>(st.n_pages, std::max<int64_t>(pages + pages / 4, 64));
    const size_t rows = (size_t) want * s.n_head_kv * s.page_size;
    bool ok = true;
    auto take = [&](auto*& dst, size_t bytes) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return; }
        m.own_stage.push_back(p);
        dst = (std::remove_reference_t<decltype(dst)>) p;
    };
    strata::kernels::KvHostPools& h = m.stage;
    if (st.kv_hybrid) {
        take(h.k_q, rows * s.head_dim);
        take(h.k_scale, rows * (s.head_dim / 64) * 2);
        take(h.v_q4, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_q4) {
        take(h.k_q4, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim));
        take(h.v_q4, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_int8) {
        take(h.k_q, rows * s.head_dim);
        take(h.v_q, rows * s.head_dim);
        take(h.k_scale, rows * (s.head_dim / 64) * 2);
        take(h.v_scale, rows * (s.head_dim / 64) * 2);
    } else {
        take(h.k_pool, rows * s.head_dim * 2);
        take(h.v_pool, rows * s.head_dim * 2);
    }
    if (!ok) {
        (void) cudaGetLastError();
        for (void* p : m.own_stage) cudaFree(p);
        m.own_stage.clear();
        m.stage = strata::kernels::KvHostPools{};
        err = "prefill: the K/V staging pool (" + std::to_string(want) + " pages) does not fit in free VRAM";
        return false;
    }
    m.own_stage_pages = want;
    return true;
}
#endif
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4ctx C6: opt-in (STRATA_Q4_SEL_REACH=1).  At 1M it answers differently from the batches past the start size's
// rows (both deterministic; the same up to 524K): the default keeps the replies every earlier build gave
bool Prefill::sel_reach_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_SEL_REACH"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool Prefill::kv_stage_attach(uint8_t* base, uint64_t bytes, std::string& err) {
    Impl& m = *impl_;
    if (m.ss == nullptr || m.ss->qsa_states == nullptr) { err = "prefill: no session"; return false; }
    if (!kv_stage_reserve(0, err)) return false;
    const core::QsaState& st = m.ss->qsa_states[m.ss->qsa_primary()];
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const size_t rows = (size_t) st.n_pages * s.n_head_kv * s.page_size;
    uint64_t off = 0;
    bool ok = true;
    auto take = [&](auto*& dst, uint64_t n) {
        off = (off + 255) & ~(uint64_t) 255;
        if (off + n > bytes) { ok = false; return; }
        dst = (std::remove_reference_t<decltype(dst)>) (base + off);
        off += n;
    };
    strata::kernels::KvHostPools h;
    const uint64_t q4 = (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (st.kv_hybrid) { take(h.k_q, rows * s.head_dim); take(h.k_scale, rows * (s.head_dim / 64) * 2); take(h.v_q4, rows * q4); }
    else if (st.kv_q4) { take(h.k_q4, rows * q4); take(h.v_q4, rows * q4); }
    else if (st.kv_int8) {
        take(h.k_q, rows * s.head_dim); take(h.v_q, rows * s.head_dim);
        take(h.k_scale, rows * (s.head_dim / 64) * 2); take(h.v_scale, rows * (s.head_dim / 64) * 2);
    } else { take(h.k_pool, rows * s.head_dim * 2); take(h.v_pool, rows * s.head_dim * 2); }
    if (!ok) { err = "prefill: the K/V staging pool needs more than " + std::to_string(bytes >> 20) + " MiB"; return false; }
    // its identity table (ensure_stage makes it; a pool this size never grows)
    if (m.ident_table == nullptr) {
        std::vector<int32_t> ident((size_t) st.n_pages);
        for (int64_t i = 0; i < st.n_pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            m.ident_table = nullptr;
            err = "prefill: the K/V staging pool's identity table";
            return false;
        }
        m.owned.push_back(m.ident_table);
    }
    m.stage = h;
    m.own_stage_pages = st.n_pages;
    m.ext_stage = true;
    return true;
}
void Prefill::set_sel_reach(int64_t cells) {
    g_sel_reach = sel_reach_on() ? (cells + 65535) / 65536 * 65536 : 0;   // 64K steps: a loan laid out once serves nearby lengths
}
bool Prefill::kv_stage_reserve(int64_t pages, std::string& err) {
    Impl& m = *impl_;
    if (pages <= 0) {   // at a switch: the own pool goes, and a carved one is forgotten (the next loan carves again)
        if (m.ext_stage && (cudaStreamSynchronize(m.cs) != cudaSuccess || (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess))) {
            err = "prefill: a stream before the K/V staging pool is given back";
            return false;
        }
        m.stage = strata::kernels::KvHostPools{};
        m.own_stage_pages = 0;
        m.ext_stage = false;
        if (!m.own_stage.empty()) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess || (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
                err = "prefill: a stream before the K/V staging pool is freed";
                return false;
            }
            for (void* p : m.own_stage) cudaFree(p);
            m.own_stage.clear();
            m.stage = strata::kernels::KvHostPools{};
            m.own_stage_pages = 0;
        }
        return true;
    }
    if (m.ss == nullptr || m.ss->qsa_states == nullptr) return true;
    return ensure_stage(m, m.ss->qsa_states[m.ss->qsa_primary()], strata::kernels::qsa_real_shapes(), pages, err);
}
#endif

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    clear_taps();
    release();
}

bool Prefill::reserve_taps(int64_t n_taps, int64_t cap_rows, int64_t n_embd, std::string& err) {
    if (tap_dev_ != nullptr) return true;
    if (cudaMalloc((void**) &tap_dev_, (size_t) cap_rows * (size_t) n_taps * (size_t) n_embd * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        tap_dev_ = nullptr;
        err = "prefill: the DFlash2 prompt tap staging does not fit in VRAM";
        return false;
    }
    return true;
}

void Prefill::clear_taps() {
    if (tap_dev_ != nullptr) {
        cudaFree(tap_dev_);
        tap_dev_ = nullptr;
    }
    tap_layers_.clear();
    on_taps = nullptr;
}

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    if (impl_->cs) cudaStreamSynchronize(impl_->cs);
    if (impl_->copy) cudaStreamSynchronize(impl_->copy);
    if (impl_->kv_copy) cudaStreamSynchronize(impl_->kv_copy);
    if (impl_->hist_dev) { cudaFree(impl_->hist_dev); impl_->hist_dev = nullptr; }   // [claude] route_hist
    if (impl_->tp_cs) { cudaStreamSynchronize(impl_->tp_cs); cudaStreamDestroy(impl_->tp_cs); impl_->tp_cs = nullptr; }   // [claude] TP prefill
    for (cudaEvent_t* e : {&impl_->tp_rdy, &impl_->tp_done}) if (*e) { cudaEventDestroy(*e); *e = nullptr; }
#if __has_include("strata/core/geometry_selected.hpp")
    for (cudaEvent_t& e : impl_->pause_ev) if (e) { cudaEventDestroy(e); e = nullptr; }
#endif
    if (impl_->tp_keep) { cudaFree(impl_->tp_keep); impl_->tp_keep = nullptr; impl_->tp_keep_n = 0; }

    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) cudaEventDestroy(impl_->copied[i]);
        if (impl_->used[i]) cudaEventDestroy(impl_->used[i]);
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b] && impl_->hand_pageable[b].empty()) core::host_free_guarded(impl_->hand[b]);
        if (impl_->hand_done[b]) cudaEventDestroy(impl_->hand_done[b]);
        for (cudaEvent_t& e : impl_->hand_ev[b])
            if (e) cudaEventDestroy(e);
        if (impl_->ple_copied[b]) cudaEventDestroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
    }
    if (impl_->copy) cudaStreamDestroy(impl_->copy);
    if (impl_->kv_copy) cudaStreamDestroy(impl_->kv_copy);
    if (impl_->kv_released) cudaEventDestroy(impl_->kv_released);
    if (impl_->kv_ready) cudaEventDestroy(impl_->kv_ready);
    if (impl_->grp_host) cudaFreeHost(impl_->grp_host);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    if (impl_->r_pending.valid()) (void) impl_->r_pending.get();
    for (float* p : {impl_->rw_h, impl_->rsum_h, impl_->rsum_m}) if (p) cudaFreeHost(p);
    if (impl_->rflag_m) cudaFreeHost(impl_->rflag_m);
    impl_->rsum_m = nullptr; impl_->rflag_m = nullptr; impl_->rsum_m_n = 0;
    if (impl_->rsum_dev) { const core::OnDevice on(impl_->device); cudaFree(impl_->rsum_dev); }
    for (float* p : {impl_->cpu_x, impl_->cpu_rows, impl_->cpu_ones})
        if (p) cudaFreeHost(p);
    for (cudaEvent_t e : impl_->cpu_ev)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : impl_->cpu_wall)
        if (e) cudaEventDestroy(e);
    for (void* p : impl_->owned) cudaFree(p);
#if __has_include("strata/core/geometry_selected.hpp")
    for (void* p : impl_->own_stage) cudaFree(p);
#endif
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T, int gmode = 0) {   // [claude] loan-20261128 / l2-20261129: LoanShape's gdn mode
    Alloc a; a.count_only = true; bool ok = true;
    if (gmode == 2) {   // qkv (+ hbuf in its other half), z (+ y), ab, gate, beta, y_h: carve's order
        a.take<float>(T * C + kGdnIlCols, ok); a.take<float>(T * ZV + kGdnIlCols, ok); a.take<float>(T * 2 * HV, ok);
        a.take<float>(T * HV, ok); a.take<float>(T * HV, ok); a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        return a.used;
    }
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok);
    if (gmode != 1) { a.take<float>(T * ZV, ok); a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok); }
    return a.used;
}
// [claude] loan-20261128: y at qkv, y_h right after it (256-aligned), both inside qkv's T x C floats
inline size_t loan_yh_offset(size_t T) { return ((T * ZV * 4) + 255) & ~(size_t) 255; }
inline bool loan_y_fits(size_t T) { return loan_yh_offset(T) + T * (ZV + (pf_pad() ? ZV_PAD : 0)) * 2 <= T * C * 4; }
// [claude] q4ctx-20261208: the selection scores' row budget.  The rows were the whole capacity's blocks (max_cells / idx_block + 2):
// at --max-context 1048576 a 256-query batch is 256 MiB, which grew the prompt path's loan by 128 cache slots and made a
// 1K prompt's refill 18 ms longer.  With the elastic K/V the buffer is sized for the cells it starts with, and a batch
// whose queries reach past that takes fewer queries with rows of its own reach (prefill_sel_batch): the same scores and
// ids per query, more launches only past the start size.
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4ctx C6: the request's reach (set_sel_reach, at request start): a long prompt's rows hold its whole reach again
// (a 1M prompt took 128 queries a batch instead of 256: +10 % qsa select at 1M); the loan of a short one is unchanged
int64_t sel_row_blocks(const core::SessionState& ss, const strata::kernels::QsaShapes& s) {
    const int64_t full = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    if (const int64_t init = core::qsa_kv_elastic_init_cells(); init > 0)
        return std::min(full, std::max(init, g_sel_reach) / s.idx_block + 2);
    return full;
}
#define STRATA_SEL_ROWS(ss, s) sel_row_blocks(ss, s)
#else
#define STRATA_SEL_ROWS(ss, s) ((ss).qsa_states[(ss).qsa_primary()].max_cells / (s).idx_block + 2)
#endif
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s, size_t qf_rows = SIZE_MAX, size_t qr_rows = SIZE_MAX) {   // [claude] loan-20261128: Qf rows; l2-20261129: own-row buffers' rows
    Alloc a; a.count_only = true; bool ok = true;
    const size_t Tq = std::min(T, qr_rows);
    a.take<float>(T * kKvW, ok); a.take<float>(T * kKvW, ok); a.take<float>(std::min(T, qf_rows) * kQFull, ok); a.take<float>(Tq * ZV, ok);
    a.take<float>(T * kIdxK, ok); a.take<float>(Tq * kIdxQW, ok); a.take<float>(Tq * ZV, ok);
    a.take<uint16_t>(Tq * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(Tq * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (both weight types covered; the Strata Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only (pf_wmma: IQ1_M)
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
                                               // (gfx11: UD-Q4_K_XL's Q4_K / Q5_K and Q5_1 / Q8_0 experts, STRATA_PF_FUSED=1)
    size_t gu_max = 0, d_max = 0;
    // STRATA_MMQ_DIRECT=1: per layer, whether resident experts are read in their cache slots (pointer-table MMQ),
    // and the bytes the down product reads past its matrix there (zeroed in the slot's guard before each group)
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    // STRATA_MMQ_GROUP_SORT=1 (without STRATA_MMQ_RESIDENT_SORT_NE): per MMQ layer, whether both products' 16-expert
    // launches run whole tiles on every visible GPU (mmq::whole_tiles), so its full groups may be taken in row-count order
    std::vector<char> group_sort;
};
// Volta (sm_70): MMQ runs on dp4a there (no int8 tensor cores).  pf_wmma(): the layers MMQ would take, and the IQ1_M
// ones the FP16 path would, run as one launch per expert group on FP16 tensor-core tiles instead
// (strata::kernels::gemm_iq_f16_grouped: each weight superblock dequantized once into shared memory by the FP16 path's
// own formulas, FP16 activations, FP32 sums).  OPT-IN: STRATA_PF_WMMA=1 (the activations are FP16 rather than MMQ's
// q8_1, so the answers differ from the default).  Only when EVERY visible CUDA card is compute capability 7.0 or
// newer: the tiles need tensor cores, and a Volta + Pascal rig (one process, one decision) keeps MMQ.
bool pf_wmma() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* e = std::getenv("STRATA_PF_WMMA");
        if (e == nullptr || e[0] != '1') return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
        for (int d = 0; d < n; ++d) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess || major < 7) return false;
        }
        return true;
    }();
    return on;
#endif
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = std::getenv("STRATA_PREFILL_MMQ");
        const bool on = mmq::built() && (env == nullptr || std::atoi(env) != 0);
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.wmma_only.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            // #420: a tile on every GPU for these shapes (gate+up: 1280 rows, down: N rows), else the FP16 path
            const bool mixed = lay.native && lay.fmt[(size_t) l].mixed_gu();   // [claude 12-28] MMQ's product takes gate and up as one matrix
            if (mixed || !mmq::fits(gt, kFF2) || !mmq::fits(dt, N)) {
                // pf_wmma: a format dq_dispatch takes (IQ1_M, an IQ4_NL down) rides the MMQ grouping, computed by the WMMA tiles only
                if (!mixed && pf_wmma() && lay.native && (dt == 42 || dt == 20) && strata::kernels::iq_row_bytes(gt, N) > 0) {
                    p.layer[(size_t) l] = 1;
                    p.wmma_only[(size_t) l] = 1;
                    p.any = true;
                    p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
                    p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
                    continue;
                }
                p.fallback = true;
                // the fused path's buffers (Xq, H) exist for it; a chunk it does not take (a small one) keeps the FP16 path
                if (on && lay.native && fused::native_covers(lay.fmt[(size_t) l])) { p.fo[(size_t) l] = 1; p.any = true; }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
        }
        // STRATA_MMQ_DIRECT=1: a native layer's resident experts are read in place when the pointer-table MMQ covers
        // both products, gate/up reads nothing past its matrix, the down over-read fits the slot guard, and the blob
        // is exactly [gate | up | down] in MMQ's matrix sizes (the bytes a gather would copy)
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, kFF2) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, kFF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, kFF2, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (mmq::matrix_bytes(dt, N, kFF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, kFF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
        }
        // the verdict depends only on the layer's formats and the visible GPUs: taken once here, not per chunk
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = mmq::whole_tiles(gt, kFF2, MMQ_GROUP) && mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
        }
        return p;
    }();
    return plan;
}
// the FP16 buffers (Xs, Hh): the FP16 path's, or pf_wmma's activations and down input
bool fp16_bufs(const MmqPlan& mp) { return mp.fallback || pf_wmma(); }
// #136 P3: a layout whose chunks run the fused experts (STRATA_PF_FUSED=1, the Q2_0 pack, a streamed chunk of
// stream_all_min() tokens or more).  Its GU, H and Xq hold only the fused path's grouping tables, int8 H and per-token
// int8 activations, and Hq nothing: ~100 KB a token less than MMQ's FP32 GU / H and per-slot q8_1 rows, which is what
// lets a bigger chunk or ring fit in the slots the prompt path borrows.  A last chunk below stream_all_min() still runs
// MMQ in the same buffers, so each keeps MMQ's size for stream_all_min() - 1 tokens.  `src`: the layout streams experts
// (Prefill::init got an ExpertSource; without one no chunk takes the streamed walk, so no chunk is fused).
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// The MoE buffers MMQ and the fused path share: GU and H in floats, Xq and Hq in bytes.  Without `fused` (the
// default): MMQ's, for T tokens.
struct MoeBufs { size_t gu, h, xq, hq; };
// [claude] loan-20261128: `rows` = the routed rows H holds (T * K, or loan_dm_rows on a compact TP layout, which is fused)
MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, size_t rows = SIZE_MAX) {
    rows = std::min(rows, T * (size_t) K);
    if (!fused) return {T * K * kFF2, T * K * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), kFF)};
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, stream_all_min() - 1);   // MMQ's last small chunk
    // [claude] STRATA_PF_F16: H as FP16 [T K][640] and the activations as FP16 [T][N]
    const bool f16 = fused::f16_on();
    // (n_expert + 1: the layer split's fused help groups the other card's pairs under a dummy expert)
    return {std::max(ts * K * kFF2, (fused::group_bytes((int64_t) (T * K), (int) n_expert + 1) + 3) / 4),
            std::max({ts * K * kFF, (fused::act_bytes((int64_t) rows, kFF) + 3) / 4, f16 ? rows * kFF / 2 : (size_t) 0}),
            std::max({mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N), f16 ? T * N * 2 : (size_t) 0}),
            mmq::q8_bytes((int64_t) (ts * K), kFF)};
}
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, size_t dm_rows = SIZE_MAX, size_t sh_rows = SIZE_MAX) {   // [claude] loan-20261128: Dm / H rows; l2-20261129: logits / shared-expert rows
    const MmqPlan& mp = mmq_plan();
    dm_rows = std::min(dm_rows, T * (size_t) K);
    const size_t Ts = std::min(T, sh_rows);
    const MoeBufs mb = moe_bufs(T, n_expert, fused, dm_rows);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(Ts * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(T * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (fp16_bufs(mp)) a.take<uint16_t>(T * K * kFF, ok);
    a.take<float>(dm_rows * N, ok);
    const bool cn = loan_canary() && dm_rows < T * (size_t) K;   // [claude] loan-20261128 canaries (test only)
    if (cn) a.take<uint8_t>(kLoanCanary, ok);
    a.take<float>(Ts * kFF, ok);
    a.take<float>(Ts * kFF, ok); a.take<uint16_t>(Ts * kFF, ok); a.take<float>(Ts * N, ok); a.take<float>(Ts, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        if (cn) a.take<uint8_t>(kLoanCanary, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
        // APR: the rotated copy of `mixed` for the MMQ path (carve's m.Xr) - it must be counted here too, or the MoE
        // set outgrows the region `carve` sizes from this, and `init` fails with "do not fit" at any chunk
        if (strata::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return a.used;
}
}

// The first BF16 and the first FP16 GEMM of a process each pay a one-time library / code-object load in hipBLAS (1.2 s and
// 1.0 s on an R9700, hipBLASLt 1.2.0: STRATA_COLD_TRACE), which the first prompt then carries (a 700-token prompt: 5.9 s,
// 3.5 s of it these).  One tiny product of each type, on a handle and stream of its own, moves that cost out of the first
// request; generate.cpp starts it on a thread before the expert arena loads, so it costs no start-up time, and
// Prefill::init waits for it.  The outputs go to scratch buffers of their own, so no later result changes.
// STRATA_PREFILL_WARM=0 turns it off.
void warm_gemm_libraries(int device) {
    static const bool off = [] { const char* e = std::getenv("STRATA_PREFILL_WARM"); return e != nullptr && e[0] == '0'; }();
    if (off) return;
#if defined(STRATA_USE_HIP)
    // #3204: not when the process sees cards of more than one architecture (gfx1151 + gfx1201: prompts -25%); see
    // warm_policy.hpp.  STRATA_PREFILL_WARM=1 asks for it anyway.
    static const bool arch_ok = [] {
        std::vector<std::string> archs;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) { (void) cudaGetLastError(); return true; }
        for (int i = 0; i < n && i < 32; ++i) {
            cudaDeviceProp p{};
            if (cudaGetDeviceProperties(&p, i) == cudaSuccess) archs.emplace_back(p.gcnArchName);
            else (void) cudaGetLastError();
        }
        const bool wanted = warm_gemm_wanted(archs, std::getenv("STRATA_PREFILL_WARM"));
        if (!wanted)
            std::fprintf(stderr, "strata prefill: no hipBLAS warm-up: the cards are of more than one architecture "
                                 "(it slows prompts there, #3204); the first prompt loads the libraries (STRATA_PREFILL_WARM=1 asks for it)\n");
        return wanted;
    }();
    if (!arch_ok) return;
    static std::mutex mu;
    static unsigned done_mask = 0;   // per device: each card loads its own code objects
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done_mask & (1u << device)) return;
    done_mask |= 1u << device;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (prev != device && cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t T = 64, Nn = 64, K = 320;
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    cudaStream_t st = nullptr;
    bool ok = cudaStreamCreate(&st) == cudaSuccess && cudaMalloc((void**) &x, (size_t) T * K * 2) == cudaSuccess &&
              cudaMalloc((void**) &w, (size_t) Nn * K * 2) == cudaSuccess && cudaMalloc((void**) &y, (size_t) T * Nn * 4) == cudaSuccess;
    if (ok) {
        Gemm gm;
        std::string err;
        ok = gm.init((void*) st, T * K, err);
        if (ok) {
            cudaMemsetAsync(x, 0, (size_t) T * K * 2, st);
            cudaMemsetAsync(w, 0, (size_t) Nn * K * 2, st);
            gm.bf16(x, w, y, T, Nn, K);
            gm.f16(x, w, y, T, Nn, K);
            cudaStreamSynchronize(st);
        }
    }
    (void) cudaGetLastError();
    if (x) cudaFree(x);
    if (w) cudaFree(w);
    if (y) cudaFree(y);
    if (st) cudaStreamDestroy(st);
    if (prev != device) cudaSetDevice(prev);
    if (ok)
        std::fprintf(stderr, "strata prefill: warmed the BF16 and FP16 GEMM libraries on GPU %d in %.0f ms (STRATA_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
#else
    (void) device;
#endif
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) src; (void) cache; (void) host_res; (void) stream; (void) borrow;
    (void) borrow_bytes;
    m.T = chunk > 0 ? chunk : 1;
    return strata::metal_engine::window_ensure(g, ss, ss.qsa_states[ss.qsa_primary()].max_cells, err);
#endif
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
#if STRATA_PF_POOL
    if (m.pool_first >= 0) { m.res_live = host_res; m.host_res = m.res_merged.data(); m.pool_refresh(); }
#endif
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    {   // a native pack's experts: this path's expert buffers and products (and so their Hadamard rotations) are
        // N wide in and 640 wide in the middle; the sign vectors are looked up at the layout's own widths
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].n_embd != N || lay.fmt[l].n_ff != kFF) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are " + std::to_string(lay.fmt[l].n_embd) +
                      " x " + std::to_string(lay.fmt[l].n_ff) + ", not the artifact's 2560 x 640";
                return false;
            }
        // APR: the sign vectors on this device, once (hadamard_device_signs takes a mutex and, the first time per
        // device, cudaMallocs its copy): run_impl reads m.had_sx / m.had_sh
        m.had_sx.assign(lay.native ? lay.fmt.size() : 0, nullptr);
        m.had_sh.assign(m.had_sx.size(), nullptr);
        for (size_t l = 0; l < m.had_sx.size(); ++l) {
            if (lay.fmt[l].had_gu)
                m.had_sx[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].gu_signs, (int) lay.fmt[l].n_embd);
            if (lay.fmt[l].had_d)
                m.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
        }
    }
    cudaGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the CPU share's staged-chunk limit, before the ring is sized below (a caller that sizes loans first armed it)
    arm_cpu_share(cpu_pool_ != nullptr);
    if (next_ != nullptr && m.hand[0] == nullptr) {
        const char* why = "";
        const int64_t rows = handoff_floor_rows(chunk, &why);
        m.hand_max = chunk;
        for (int b = 0; b < 2; ++b) {
            if (core::host_alloc_guarded((void**) &m.hand[b], (size_t) rows * D * 4, cudaHostAllocPortable) != cudaSuccess) {
                err = "prefill: the layer split's hand-off buffers";
                return false;
            }
            m.hand_cap[b] = rows;
        }
        std::fprintf(stderr, "strata prefill: hand-off buffers 2 x %lld rows (%.0f MiB each) of a %lld-row chunk: %s\n",
                     (long long) rows, rows * D * 4 / 1048576.0, (long long) chunk, why);
    }
    if (next_ != nullptr && handoff_pipe_pieces() > 0 && m.hand_pieces == 0) {   // events only: no device memory
        bool ok = true;
        auto make = [](cudaEvent_t& e) { return e != nullptr || cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        for (int b = 0; b < 2; ++b) {   // (a retry after a failed init keeps the events it made)
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < handoff_pipe_pieces(); ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) { err = "prefill: the layer split's hand-off events (STRATA_HANDOFF_PIPE)"; return false; }
        m.hand_pieces = handoff_pipe_pieces();
    }
    if (m.tok_dev == nullptr) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < ring_cap(); ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // A GGUF read in place (UD-Q4_K_XL beyond its RAM budget): most of a chunk's blobs are page faults on the
        // SSD, so the copies need many reads in flight - 32 threads and a 128-deep ring read a 4K chunk in 29 s
        // instead of 71 s on an RTX 5070 / NVMe PC (4 threads, 16 deep: the defaults, kept for every other source)
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353: ... but a source answers transient() for every blob it copies out of the GGUF, including the ones whose
        // pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).  Those copies are memcpy
        // from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So ask the OS: the SSD
        // profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it cannot tell, keep it).
        if (files && !stv) {
            const char* ev = std::getenv("STRATA_STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp(std::atoi(stv), 1, 32) : files ? 32 : std::max(2, std::min(4, hw / 4));
        if (files && std::getenv("STRATA_STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        // pp-opt: with files, each thread claims runs of neighbouring blobs and reads them as one request (copy_blobs);
        // STRATA_STAGER_BATCH=1 is the A/B arm (one blob per request, as before)
        {
            const char* bv = std::getenv("STRATA_STAGER_BATCH");
            const int want = bv ? std::atoi(bv) : files ? 8 : 1;
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || cudaHostAlloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess)) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        } else core::no_core_block(m.ple_emb_host[b], (size_t) T * N * 4);
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spill = m.borrow_spill;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
        // this stage's device decides, once, here (init runs on the stage's own device): its gr_* kernels write the
        // image its GEMMs read, and set_act_f16 writes that device's symbol
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
        set_act_f16(m.f16_io);
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;   // what reaches FP16's range
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        // the hyper-connection's xn16 straight as the FP16 the tensor-core GEMM reads (its two readers then skip the
        // conversion pass; the same values): STRATA_XN_F16=0 keeps the BF16 image
        static const bool xn_env = [] { const char* e = std::getenv("STRATA_XN_F16"); return e == nullptr || e[0] != '0'; }();
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    if (!carve(T, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    gdn_recurrence_warm();
    { int wd = 0; if (cudaGetDevice(&wd) == cudaSuccess) warm_gemm_libraries(wd); else (void) cudaGetLastError(); }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
// [claude] loan-20261128: the drafter's prompt K/V batch's bytes a row (Prefill::mtp_kv_batch) and the PLE block's a token (run_impl):
// both batches are sized from region_bytes, so a compact region keeps the room they had in the earlier layout (loan_region)
uint64_t mtp_batch_per_row(const core::ModelGeometry& g) {
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    constexpr int kQ8_0 = 8;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);
    return 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
           (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 4 * g.hc : 0);
}
uint64_t ple_batch_per_token(bool wide) {   // wide: the BF16x2 rows (bf16x2(f16_io)); the ple_batch condition counts the narrow one
    return (uint64_t) (3 * strata::kernels::NG_HC_DIM + N + 4) * 4 + (uint64_t) N * (wide ? 4 : 2) + 4096;
}
// a compact region: at least the room that gives each region-sized batch the rows the earlier region gave it.  A batch of
// B = min(rows, f(region)) is the same for every rows <= need when f(new) >= need and f(old) >= need, or when new == old;
// so: need rows fit the old region -> new >= need rows' bytes (+ a 64-row step for the MTP rounding); else the old region.
uint64_t loan_region(uint64_t old_r, uint64_t new_r, size_t T, bool f16_io, const core::ModelGeometry& g) {
    if (new_r >= old_r) return old_r;
    uint64_t r = new_r;
    const uint64_t pr = mtp_batch_per_row(g);
    if (g_mtp_rows < 0) return old_r;   // a window of every cell: the batch's rows are not bounded by the layout
    // [claude] mtpfloor-20261129 (results/mtpfloor-20261129): no drafter-rows floor.  Prefill::draft_kv sizes its batch from
    // region_bytes and loops over batches, so a smaller region only splits the drafter's prompt K/V batch (4160 rows at 8192:
    // 2 batches of <= 2304); the floor kept that batch (and so the drafter's bits) as before the loan at the cost of 290-508 MB
    // more lent a card at 5-10K.  The PLE batch floor below stays.  STRATA_TEST_MTPFLOOR=1 (A/B only): the floor as in L1 / L2.
    static const bool mtp_floor = [] { const char* e = std::getenv("STRATA_TEST_MTPFLOOR"); return e != nullptr && e[0] == '1'; }();
    if (g_mtp_rows > 0 && mtp_floor) {
        const uint64_t need = (uint64_t) g_mtp_rows;   // (Fable fix ruling C1: not min(T, .), the batch's rows are not bounded by the chunk)
        const uint64_t need64 = (need + 63) / 64 * 64;
        if (((old_r / pr) & ~(uint64_t) 63) >= need) r = std::max(r, need64 * pr);
        else r = old_r;
    }
    const uint64_t pt = ple_batch_per_token(bf16x2(f16_io)), th = tp_half_rows(T);   // (SB's own value; >= the condition's narrow one)
    if (old_r / pt >= th) r = std::max(r, th * pt);
    else r = old_r;
    return std::min(r, old_r);
}
void Prefill::set_mtp_rows(int64_t rows) { g_mtp_rows = rows; }

bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    // [claude] STRATA_TP_PREFILL_OWNROWS: Tw rows of the per-token buffers (T without it), TR of R
    const size_t Tw = own_rows(T, m.f16_io), TR = r_rows(T, m.f16_io);
    m.own_rows = Tw < T;
    m.own_cap = (int64_t) Tw;
    m.r_cap = (int64_t) TR;
    m.emb = o.take<float>(Tw * N, ok); m.R = o.take<float>(TR * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;   // F-1: not needed (gr_mix_r reads R)
    m.grs = o.take<float>(Tw * HC, ok);
    m.xn16 = o.take<uint16_t>(Tw * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(Tw * LR, ok); m.lo16 = o.take<uint16_t>(Tw * LR, ok);
    m.gated_rows = gated_rows(Tw, m.f16_io);   // [claude] STRATA_PF_NO_GATED: only the rows the unfused pair may need
    m.gated = m.gated_rows > 0 ? o.take<float>((size_t) m.gated_rows * D, ok) : nullptr;
    m.inj = o.take<float>(Tw * HC, ok);
    m.mixed = o.take<float>(Tw * N, ok); m.mixed_bf = o.take<uint16_t>(Tw * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    m.emb_a = m.emb; m.R_a = m.R; m.grs_a = m.grs; m.xn16_a = m.xn16; m.lo_a = m.lo; m.lo16_a = m.lo16; m.inj_a = m.inj;
    m.mixed_a = m.mixed; m.mixed_bf_a = m.mixed_bf;
    // Embedding rows are dead after gr_broadcast on m.cs; subsequent half outputs use the same stream.
    m.bo = m.emb;
    if (bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = STRATA_SEL_ROWS(ss, s);   // [claude] q4ctx: the scores' row budget (was the capacity's blocks)
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes)
        const bool fz = fused_layout(T, m.src != nullptr);
        m.fused_bufs = fz;
        // [claude] loan-20261128: the TP read's region (loan_layout; Dm / H only where two passes are proven)
        const bool loan = loan_layout(T, m.f16_io) && loan_y_fits(T);
        const LoanShape ls = loan_shape(loan, T, m.f16_io, m.g->n_expert);   // [claude] l2-20261129: one shape, bytes_needed_impl's too
        const size_t dm_rows = ls.dm_rows, qf_rows = ls.qf_rows, qr_rows = ls.qr_rows, sh_rows = ls.sh_rows;
        const int yin = ls.gmode;
        m.sh_rows = (int64_t) sh_rows; m.sh_own = sh_rows < T;
        m.loan = loan; m.dm_rows = (int64_t) dm_rows; m.qf_rows = (int64_t) qf_rows; m.qf_own = qf_rows < T;
        m.qr_rows = (int64_t) qr_rows; m.qr_own = qr_rows < T; m.gdn_il = yin == 2;
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, dm_rows);
        m.h_floats = mb.h;
#if STRATA_PF_POOL
        // [claude] q4work-20261207: the prompt selection's query batch (scores + tail + top-k launches per batch).  256
        // queries made 3 x 32 launches per QSA layer and 8K chunk; the largest of 2048 / 1024 / 512 (at most T) whose
        // score rows keep the QSA set inside the region the other two sets already bind (old and loan shapes), so the
        // region, the loan and every other buffer stay as they were.  Each query's scores and top-k are its own:
        // the same ids.  STRATA_Q4_SEL_BATCH=<n>: that batch (256 = before).
        {
            static const int64_t sb_env = [] { const char* v = std::getenv("STRATA_Q4_SEL_BATCH"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
            const uint64_t other_old = std::max(gdn_set_bytes(T), moe_set_bytes(T, m.g->n_expert, fz));
            const uint64_t other_new = std::max(gdn_set_bytes(T, yin), moe_set_bytes(T, m.g->n_expert, fz, dm_rows, sh_rows));
            m.sel_batch = 256;
            if (sb_env > 0) m.sel_batch = sb_env;
            else
                for (int64_t sb : {(int64_t) 2048, (int64_t) 1024, (int64_t) 512}) {
                    if (sb > (int64_t) T) continue;
                    if (qsa_set_bytes(T, m.cap, m.max_blocks, sb, m.attn_batch, s) > std::max(other_old, qsa_set_bytes(T, m.cap, m.max_blocks, 256, m.attn_batch, s))) continue;
                    if (loan && qsa_set_bytes(T, m.cap, m.max_blocks, sb, m.attn_batch, s, qf_rows, qr_rows) >
                                    std::max(other_new, qsa_set_bytes(T, m.cap, m.max_blocks, 256, m.attn_batch, s, qf_rows, qr_rows))) continue;
                    m.sel_batch = sb;
                    break;
                }
        }
#endif
        const uint64_t region_old = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s),
                                              moe_set_bytes(T, m.g->n_expert, fz)});
        const uint64_t region = !loan ? region_old : loan_region(region_old, std::max({gdn_set_bytes(T, yin), qsa_set_bytes(T, m.cap,
                                    m.max_blocks, m.sel_batch, m.attn_batch, s, qf_rows, qr_rows), moe_set_bytes(T, m.g->n_expert, fz, dm_rows, sh_rows)}), T, m.f16_io, *m.g);
        {   // [claude] loan-20261128 STRATA_TEST_LOAN_TRACE=1 (proof only): the three sets, old and as carved, per layout
            static const bool lt = [] { const char* e = std::getenv("STRATA_TEST_LOAN_TRACE"); return e != nullptr && e[0] == '1'; }();
            if (lt && loan) {   // Fable fix ruling 1: B(old) == B(new) for rows 1..4160 and SB(old) == SB(new) for To <= tp_half_rows, mtp rows 0 / 4160 / -1
                const uint64_t nw = std::max({gdn_set_bytes(T, yin), qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, qf_rows, qr_rows),
                                              moe_set_bytes(T, m.g->n_expert, fz, dm_rows, sh_rows)});
                const int64_t keep_rows = g_mtp_rows;
                long long db = 0, ds = 0;
                const uint64_t pr = mtp_batch_per_row(*m.g), pt = ple_batch_per_token(bf16x2(m.f16_io)), pn = ple_batch_per_token(false);
                for (int64_t mr : {(int64_t) 0, (int64_t) 4160, (int64_t) -1}) {
                    g_mtp_rows = mr;
                    const uint64_t rn = loan_region(region_old, nw, T, m.f16_io, *m.g);
                    for (int64_t x = 1; mr != 0 && x <= 4160; ++x)   // (mr 0: no drafter, no K/V batch to keep)
                        db += std::min<int64_t>(x, (int64_t) (region_old / pr) & ~(int64_t) 63) != std::min<int64_t>(x, (int64_t) (rn / pr) & ~(int64_t) 63);
                    for (int64_t to = 1; to <= (int64_t) tp_half_rows(T); ++to)
                        ds += std::min<int64_t>(to, (int64_t) (region_old / pt)) != std::min<int64_t>(to, (int64_t) (rn / pt));
                    ds += (region_old / pn >= 64) != (rn / pn >= 64);
                }
                g_mtp_rows = keep_rows;
                std::fprintf(stderr, "strata loan batch proof: T %zu: B differences %lld, SB / ple_batch differences %lld (mtp rows 0 / 4160 / -1)\n", T, db, ds);
            }
            if (lt) {
                const uint64_t g0 = gdn_set_bytes(T), q0 = qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s),
                               m0 = moe_set_bytes(T, m.g->n_expert, fz), g1 = gdn_set_bytes(T, yin),
                               q1 = qsa_set_bytes(T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, qf_rows, qr_rows),
                               m1 = moe_set_bytes(T, m.g->n_expert, fz, dm_rows, sh_rows);
                std::fprintf(stderr, "strata loan: T %zu tp %d own %d loan %d moe2 %d ring %d dm_rows %zu qf_rows %zu qr_rows %zu sh_rows %zu gmode %d | old gdn %llu qsa %llu "
                                     "moe %llu | new gdn %llu qsa %llu moe %llu | region %llu -> %llu (%s binds)\n",
                             T, (int) tp_layout(T), (int) own_rows_layout(T, m.f16_io), (int) loan,
                             (int) loan_moe2(T, m.f16_io, m.g->n_expert), ring_slots(T), dm_rows, qf_rows, qr_rows, sh_rows, yin,
                             (unsigned long long) g0, (unsigned long long) q0, (unsigned long long) m0, (unsigned long long) g1,
                             (unsigned long long) q1, (unsigned long long) m1, (unsigned long long) std::max({g0, q0, m0}),
                             (unsigned long long) region, region > std::max({g1, q1, m1}) ? "a batch floor" : g1 >= q1 && g1 >= m1 ? "gdn" : q1 >= m1 ? "qsa" : "moe");
            }
        }
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        m.region = base;
        m.region_bytes = region;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        if (yin == 2) {   // [claude] l2-20261129: hbuf / y in the other half's columns of qkv / z (the TP branch's locals)
            m.qkv = a.take<float>(T * C + kGdnIlCols, ok); m.z = a.take<float>(T * ZV + kGdnIlCols, ok); m.ab = a.take<float>(T * 2 * HV, ok);
            m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok);
            m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
            // the one-card branch's hbuf / y (a non-TP chunk of <= T / 2 rows: the K/V block head before a TP read): the second half of rows
            m.hbuf = m.qkv ? m.qkv + (T / 2) * C : nullptr; m.y = m.z ? m.z + (T / 2) * ZV : nullptr;
        } else {
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        if (yin == 1) {   // [claude] loan-20261128: inside qkv (dead after the conv)
            m.y = m.qkv; m.y_h = m.qkv ? (uint16_t*) ((uint8_t*) m.qkv + loan_yh_offset(T)) : nullptr;
        } else {
            m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        }
        }   // [claude] (l2-20261129: yin != 2)
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * kKvW, ok); m.Vc = b.take<float>(T * kKvW, ok); m.Qf = b.take<float>(qf_rows * kQFull, ok);
        m.q = b.take<float>(qr_rows * ZV, ok); m.idx_raw = b.take<float>(T * 128, ok); m.q_idx = b.take<float>(qr_rows * 512, ok);
        m.attn = b.take<float>(qr_rows * ZV, ok); m.attn_h = b.take<uint16_t>(qr_rows * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
        m.sel_ids = b.take<int32_t>(qr_rows * (size_t) m.cap, ok);   // [claude] l2-20261129: qr_rows (T, or this path's rows)
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(sh_rows * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        m.Xs = fp16_bufs(mp) ? c.take<uint16_t>(T * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = fp16_bufs(mp) ? c.take<uint16_t>(T * K * kFF, ok) : nullptr;
        m.Dm = c.take<float>(dm_rows * N, ok);
        const bool cn = loan_canary() && dm_rows < T * (size_t) K;   // [claude] loan-20261128 canaries (test only)
        m.canary[0] = cn ? c.take<uint8_t>(kLoanCanary, ok) : nullptr; m.canary[1] = nullptr;
        m.sgate = c.take<float>(sh_rows * kFF, ok); m.sup = c.take<float>(sh_rows * kFF, ok); m.sh_h = c.take<uint16_t>(sh_rows * kFF, ok);
        m.shared = c.take<float>(sh_rows * N, ok); m.sg = c.take<float>(sh_rows, ok);   // [claude] l2-20261129: sh_rows (T, or this path's rows)
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            if (cn) m.canary[1] = c.take<uint8_t>(kLoanCanary, ok);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
            m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
            m.row_sd = c.take<float>(T * K, ok);
            // APR: the rotated expert input (only for Hadamard-folded packs)
            m.Xr = strata::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
        }
        if (base == nullptr) ok = false;
    }
    for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(kFF2 * N, ok); m.dq_d[i] = o.take<uint16_t>(N * kFF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        m.ids_identity = o.take<int32_t>(T * K, ok);
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    if (dp_share_env() && mmq_plan().any) {   // [claude] DP share (bytes_needed_impl takes the same)
        const size_t th = (size_t) std::min<int64_t>((int64_t) T, dp_share_tok());
        m.ds_th = (int64_t) th;
        m.ds_xq = o.take<uint16_t>(th * N, ok); m.ds_ids = o.take<int32_t>(th * K, ok); m.ds_w = o.take<float>(th * K, ok);
        m.ds_idr = o.take<int32_t>(th * K, ok); m.ds_slot = o.take<int32_t>(th * K, ok); m.ds_src = o.take<int32_t>(th * K, ok);
        m.ds_gu = o.take<uint8_t>(fused::group_bytes((int64_t) (th * K), (int) m.g->n_expert + 1), ok);
        m.ds_h = o.take<uint16_t>(th * K * kFF, ok); m.ds_dm = o.take<float>(th * K * N, ok);
        m.ds_sum = o.take<uint16_t>(th * N, ok); m.ds_own = o.take<int32_t>(T * K, ok);
    }
    m.tp_ids = nullptr;   // [claude] TP prefill's exchange buffers (bytes_needed_impl takes the same)
    m.tp_in_ab = m.tp_in_qkv = nullptr;
    m.tp_in_y = m.tp_in_sum = m.tp_out = nullptr;
    m.tp_in_min = nullptr;
    if (tp_layout(T)) {
        const size_t th = tp_half_rows(T);
        m.tp_ids = o.take<int32_t>(T * K, ok);
        m.tp_in_ab = o.take<float>(th * 2 * HV, ok);
        m.tp_in_y = o.take<uint16_t>(th * (ZV / 2), ok);
        m.tp_in_qkv = o.take<float>(th * (512 + 512 + 128), ok);
        m.tp_in_min = o.take<uint8_t>(th * (N * 2 + K * 8), ok);
        m.tp_in_sum = o.take<uint16_t>(th * N, ok);
        m.tp_out = o.take<uint16_t>(th * std::max<size_t>(ZV / 2, N), ok);
    }
    m.ring = ring_slots(T);
    m.layout_smin = stream_all_min();   // [claude] planner step 1b: run() reads with this threshold only
    m.layout_forced = g_stream_min_part > 0;
    const int nstage = stage_slots(T);   // the staged walk may use STAGE_GRP of them
    if (o.base == nullptr && m.ring > 0) {
        // OWNED buffers: the ring in ONE allocation.  384 separate 2.7 MiB cudaMallocs each round up to a 2 MiB page
        // (~1.3 MiB a slot, ~0.5 GiB in all) that no count ever saw.  A borrowed region keeps its per-slot layout (and
        // so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) nstage * (size_t) MAXBLOB(), ok);
        for (int i = 0; ok && i < nstage; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * (size_t) MAXBLOB();
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < nstage; ++i) {
            m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    m.ple_emb = o.take<float>(Tw * N, ok);   // (the own rows from 0: a TP chunk's To rows)
    m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx C3 TP: an own staging pool (kv_stage_reserve) stays across carves; else the carve's (or none)
    if (m.own_stage.empty() && !m.ext_stage) {
        if (!o.count_only) { m.stage = strata::kernels::KvHostPools{}; m.own_stage_pages = 0; }
        take_stage(o, ss, s, m.stage, ok);
        if (!o.count_only && kv_stage_has(m.stage)) m.own_stage_pages = ss.qsa_states[ss.qsa_primary()].n_pages;
    }
#else
    take_stage(o, ss, s, m.stage, ok);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx C3: a session switched to streaming after init (qsa_stream_begin) - its staging pool's identity table
    if (ok && !o.count_only && m.ident_table == nullptr && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess ||
            cudaMemcpy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            m.ident_table = nullptr;
            ok = false;
        } else m.owned.push_back(m.ident_table);
    }
#endif
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::settle() {
    Impl& m = *impl_;
    const core::OnDevice on(m.device);
    bool ok = cudaStreamSynchronize(m.cs) == cudaSuccess;
    ok = cudaStreamSynchronize(m.copy) == cudaSuccess && ok;
    if (m.kv_copy) ok = cudaStreamSynchronize(m.kv_copy) == cudaSuccess && ok;
    if (m.tp_cs) ok = cudaStreamSynchronize(m.tp_cs) == cudaSuccess && ok;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.kv_copy && cudaStreamSynchronize(m.kv_copy) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o)) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        (void) cudaGetLastError();
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
              std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
              std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " +
              std::to_string(o.failed_bytes >> 20) + " MiB)";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) m; (void) mtp; (void) R_rows; (void) next_tokens; (void) n; (void) cell0; (void) err;
    if (why) *why = "the Metal window feeds the draft layer itself";
    return false;
#endif
    const core::OnDevice on_device(m.device);   // the stage's own GPU current (a layer split's drafter: the last stage)
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    static const bool off = [] { const char* v = std::getenv("STRATA_MTP_BATCH"); return v != nullptr && v[0] == '0'; }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] { const char* v = std::getenv("STRATA_MTP_BATCH_RING"); return v == nullptr || v[0] != '0'; }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off) return decline("STRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and STRATA_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, grs, mixed (N) +
    // mixed_h, K and V (KV each), the token id
    // E-9: the drafter's Q8_0 matrices through Q8_1 x Q8_0 MMQ - its own pass's integer dot products (mmvq), so
    // its K/V stay close to what the drafter computes itself; STRATA_MTP_BATCH_F16=1: FP16 GEMMs (the A/B)
    static const bool f16_only = [] { const char* v = std::getenv("STRATA_MTP_BATCH_F16"); return v && v[0] == '1'; }();
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);   // #420
    const uint64_t per_row = mtp_batch_per_row(g);   // [claude] loan-20261128: the one formula (carve's region floor uses it)
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) B * g.hc * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = std::getenv("STRATA_DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) cudaStreamSynchronize(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    std::vector<int32_t> tk((size_t) B);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, B * g.hc, m.cs);
    }
    // y[rows, n_out] = x[rows, k] . w^T for a Q8_0 matrix: MMQ from the FP32 rows (bounds slot 0: rows, 1: rows*hc)
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        // #1996: bh is on this stack and tk is refilled every pass: both go up through pinned slots
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != cudaSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, tk.data(), (size_t) nb * 4, m.cs) != cudaSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
        if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        cudaMemcpyAsync(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, cudaMemcpyDeviceToDevice, m.cs);
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
        if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        proj(mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {   // rotated as the drafter's own decode stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
namespace {
// Layer split: STRATA_PREFILL_HELP=1 lends the idle stage's GPU (opt-in: the helped rows are computed in another MMQ
// grouping and round differently from the default, like STRATA_SPLIT_OWN). Unset or 0: every stage's prompt experts on
// its own GPU, as before.
bool split_help_env() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PREFILL_HELP"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}
// The share of a stage's streamed experts the idle stage's GPU takes for a one-chunk prompt of T tokens (0: none).
// The streamed bytes are the same at any T; the hand-over (the activations there, the rows back) grows with T and is
// paid per layer whatever the share.  Measured on 2x RTX 3090 (UD-Q4_K_XL, PCIe 4.0 x16 each, no P2P), fixed shares
// 0.2 / 0.3 / 0.4 against none: 1.5K tokens 749 / 820 / 908 (none 675), 3K 1335 / 1437 / 1328 (1262), 4K 1622 / 1620 /
// 1440 (1609), 6K 1811 / 1660 / 1471 (2038), 8K 1895 / 1804 / 1663 (2230) - the best share falls with T and from ~4K
// none pays, which this rule follows (0.41 at 1.5K, 0.32 at 3K, off from ~3.3K).
// STRATA_PREFILL_HELP_FRAC sets the share for every T.
double split_help_frac(int64_t T) {
    static const double fixed = [] {
        const char* e = std::getenv("STRATA_PREFILL_HELP_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 1.0) : -1.0;
    }();
    if (fixed >= 0.0) return fixed;
    const double f = std::min(0.45, 0.5 - (double) T / 16384.0);
    return f >= 0.3 ? f : 0.0;
}
}  // namespace

namespace {
// [claude] a native pack with layers on the fused kernels (STRATA_PF_FUSED=1): its stage help is the fused one
bool fused_help_pack() {
    if (fused_ring()) return true;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || !mmq_plan().any) return false;
    for (const auto& f : lay.fmt)
        if (fused::native_covers(f)) return true;
    return false;
}

// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup (hadamard_device_signs: a mutex and, the first time on that device, a cudaMalloc) into
// P.had_sh, which a prompt chunk reads directly.  The gate/up signs are not needed there: the primary sends its
// already rotated input (m.Xr).
void peer_had_signs(PeerPrefill& P) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    P.had_sh.assign(lay.native ? lay.fmt.size() : 0, nullptr);
    for (size_t l = 0; l < P.had_sh.size(); ++l)
        if (lay.fmt[l].had_d)
            P.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
}
}  // namespace

bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    m.help_pp.reset();
    helper_ = nullptr;
    if (helper == nullptr || helper == this || !split_help_env()) return true;
    const Impl& h = *helper->impl_;
    if (m.device < 0 || h.device < 0 || h.device == m.device || !mmq_plan().any) return true;
    // [claude] the fused help sets itself up at the first prompt it helps (bind_stage_helper): a session that never
    // reads a one-chunk prompt on two cards keeps none of its events
    if (fused_help_pack()) { helper_ = helper; return true; }
    return make_stage_helper(helper, err);
}

bool Prefill::make_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    const Impl& h = *helper->impl_;
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = nullptr;   // stream-only: it holds no experts, it streams a share of this stage's
    pp->compact = true;
    pp->p2p = false;      // the mapped host route, whether or not the cards could reach each other (measured there)
    pp->out_pipe = true;
    bool ok;
    {
        const core::OnDevice on(m.device);
        ok = cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) == cudaSuccess;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = h.device;
    cudaSetDevice(pp->dev);
    // [claude] the fused help runs on the helper stage's own streams (bound per prompt): three more streams per card
    // took HW queues the decode's streams then shared (2 GPUs, 8 queues: decode -8..-16% with STRATA_PREFILL_HELP=1
    // even when no prompt was helped)
    pp->borrow_streams = fused_help_pack();
    if (!pp->borrow_streams)
        ok = ok && cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
        ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    for (int b = 0; ok && b < 2; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
    // the ring's events; its slots are the helper stage's own ring, bound per prompt (bind_stage_helper)
    pp->pcopied.assign((size_t) kHelpEvents, nullptr);
    pp->pused.assign((size_t) kHelpEvents, nullptr);
    for (int i = 0; ok && i < kHelpEvents; ++i)
        ok = cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
    if (ok) peer_had_signs(*pp);   // APR: on the helper's device
    cudaSetDevice(prev);
    if (!ok) { err = "prefill: the layer split's prompt help (streams and events)"; return false; }
    helper_ = helper;
    m.help_pp = std::move(pp);
    return true;
}

namespace {
// [claude] the fused help's share of a stage's streamed experts (STRATA_PREFILL_HELP_FRAC, default 0.5: both links
// stream about as much; 2x RX 7900 XTX, Q4 one chunk 4K / 8448: 0.4 1532 / 2773, 0.5 1727 / 2860, 0.6 1538 / 2746) and
// the helper ring's slots (STRATA_PREFILL_HELP_RING, default: the helper stage's whole ring; 96 slots - under one layer
// of the share - stalled its link while it waited for a layer's activations: Q4 8448 2526 vs 2860 at 384)
double fused_help_frac() {
    static const double v = [] {
        const char* e = std::getenv("STRATA_PREFILL_HELP_FRAC");
        return e ? std::clamp(std::atof(e), 0.0, 0.9) : 0.5;
    }();
    return v;
}
int fused_help_ring() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PREFILL_HELP_RING");
        return std::clamp(e ? std::atoi(e) : kHelpEvents, 6, kHelpEvents);
    }();
    return v;
}
}  // namespace

// [claude] the layer split's help on the fused int8 kernels (fused_ring()): a one-chunk prompt of T tokens whose every
// layer of this stage runs the native fused kernels; the helper stage's own prompt buffers (it idles until this stage
// hands over) take the activations, the routing, its grouping, H, Dm and its per-token sums
bool Prefill::bind_fused_helper(int64_t T) {
    Impl& m = *impl_;
    // STRATA_PREFILL_TIMING: why a prompt is not helped, once per reason
    auto no = [](const char* why) {
        static std::set<std::string> said;
        if (std::getenv("STRATA_PREFILL_TIMING") != nullptr && said.insert(why).second)
            std::fprintf(stderr, "strata prefill: no fused help: %s\n", why);
        return false;
    };
    const double frac = fused_help_frac();
    if (frac <= 0.0) return no("share 0");
    if (T < stream_all_min()) return no("below the fused path's chunk");
    if (m.src == nullptr || m.ring <= STAGE) return no("this stage's layout does not stream");
    if (core::peer_portable()) return no("--peer-device");   // --peer-device: the fused path is off (no_peer)
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native) return no("not a native pack");
    std::vector<char> fl((size_t) std::max<int64_t>(stage_le_, 0), 0);
    bool any = false;
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {   // the layers the loop runs fused (fused_nat there)
        const MmqPlan& mp = mmq_plan();
        fl[(size_t) l] = mp.any && (mp.layer[(size_t) l] || mp.fo[(size_t) l]) &&
                         fused::native_covers(lay.fmt[(size_t) l]);
        any |= fl[(size_t) l] != 0;
    }
    if (!any) return no("no layer of this stage runs the fused kernels");
    Impl& h = *helper_->impl_;
    if (h.loan) return no("the helper's layout is a compact TP loan");   // [claude] loan-20261128 (F3)
    if (h.T < T || h.ring <= STAGE || h.Xq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.ids == nullptr || h.w == nullptr || h.slot_dev == nullptr || h.src_dev == nullptr ||
        h.bo == nullptr)
        return no(h.T < T ? "the helper's layout is smaller" : "the helper's buffers");
    // the sums come back into this stage's H (free once its own experts of the layer are done): T x N FP16
    if (m.h_floats * 4 < (size_t) T * N * 2 || m.H == nullptr)   // [claude] loan-20261128: H's carved floats
        return no("H cannot hold the sums");
    if (h.cs == nullptr || h.copy == nullptr) return no("the helper's streams");
    PeerPrefill& P = *m.help_pp;
    P.fused = true;
    P.fh_layer = std::move(fl);
    if (P.borrow_streams) { P.s = h.cs; P.s_cp = h.copy; P.s_out = h.copy; }
    P.prim_dev = m.device;
    P.ps_frac = frac;
    P.T_max = T;
    P.RP = std::min(h.ring, fused_help_ring());
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.hXq = h.Xq; P.hids = h.ids; P.hw = h.w; P.hGU = h.GU; P.hslot = h.slot_dev; P.hsrc = h.src_dev;
    P.hH = h.H; P.hDm = h.Dm; P.hsum = reinterpret_cast<uint16_t*>(h.bo);
#if __has_include("strata/core/geometry_selected.hpp")
    {   // [claude 12-24] STRATA_HELP_OWN_BUF=0: the helper stage's buffers
        static const bool own = [] { const char* e = std::getenv("STRATA_HELP_OWN_BUF"); return e == nullptr || e[0] != '0'; }();
        if (own && T <= PeerPrefill::kOwnT) {
            const int64_t Tb = T <= P.own_T ? P.own_T : std::min<int64_t>((std::max<int64_t>(T, m.T <= PeerPrefill::kOwnT ? m.T : 0) + 255) / 256 * 256, PeerPrefill::kOwnT);
            const size_t tkb = (size_t) Tb * K;
            const MoeBufs mb = moe_bufs((size_t) Tb, m.g->n_expert, true);
            const auto up = [](size_t n) { return (n + 255) / 256 * 256; };
            const size_t b_ids = up(tkb * 4), b_xq = up(mb.xq), b_gu = up(mb.gu * 4), b_h = up(mb.h * 4), b_dm = up(tkb * N * 4),
                         b_sum = up((size_t) Tb * N * 2), all = b_ids * 4 + b_xq + b_gu + b_h + b_dm + b_sum;
            if (P.own_T < T && (P.own_no == 0 || T < P.own_no)) {
                const core::OnDevice on(P.dev);
                cudaStreamSynchronize(P.s);   // the last help's kernels are done with the smaller block
                if (P.own_buf) cudaFree(P.own_buf);
                P.own_buf = nullptr;
                P.own_T = 0;
                help_own_T_.store(0);
                if (cudaMalloc(&P.own_buf, all) == cudaSuccess) {
                    P.own_T = Tb;
                    std::fprintf(stderr, "strata prefill: the help on GPU %d has its own buffers: %.1f MiB for prompts up to %lld tokens\n",
                                 P.dev, (double) all / 1048576.0, (long long) Tb);
                } else {
                    cudaGetLastError();
                    P.own_buf = nullptr;
                    P.own_no = T;
                    std::fprintf(stderr, "strata prefill: no %.1f MiB on GPU %d for the help's own buffers: it uses the idle stage's\n",
                                 (double) all / 1048576.0, P.dev);
                }
            }
            static const bool own_s = [] { const char* e = std::getenv("STRATA_HELP_OWN_STREAM"); return e == nullptr || e[0] != '0'; }();
            if (own_s && P.own_T >= T && P.borrow_streams) {
                if (!P.hs_tried) {
                    P.hs_tried = true;
                    const core::OnDevice on(P.dev);
                    if (cudaStreamCreateWithPriority(&P.hs, cudaStreamNonBlocking, -1) != cudaSuccess ||
                        cudaStreamCreateWithPriority(&P.hcp, cudaStreamNonBlocking, -1) != cudaSuccess) {
                        cudaGetLastError();
                        if (P.hs) cudaStreamDestroy(P.hs);
                        P.hs = P.hcp = nullptr;
                    }
                }
                if (P.hs != nullptr) { P.s = P.hs; P.s_cp = P.s_out = P.hcp; }
                help_own_T_.store(P.hs != nullptr ? P.own_T : 0);
            }
            if (P.own_T >= T) {
                uint8_t* q = (uint8_t*) P.own_buf;
                const auto take = [&q](size_t n) { uint8_t* r = q; q += n; return r; };
                P.hids = (int32_t*) take(b_ids); P.hw = (float*) take(b_ids); P.hslot = (int32_t*) take(b_ids); P.hsrc = (int32_t*) take(b_ids);
                P.hXq = take(b_xq); P.hGU = take(b_gu); P.hH = take(b_h); P.hDm = (float*) take(b_dm); P.hsum = (uint16_t*) take(b_sum);
            }
        }
    }
#if defined(STRATA_USE_HIP)
    if (!core::vmm_peer_ready(P.hXq, moe_bufs((size_t) T, m.g->n_expert, true).xq, m.device) || !core::vmm_peer_ready(P.hids, (size_t) T * K * 4, m.device) ||
        !core::vmm_peer_ready(P.hw, (size_t) T * K * 4, m.device) || !core::vmm_peer_ready(m.H, (size_t) T * N * 2, P.dev))
        return no("the other card's access to the buffers");
#endif
#endif
    const size_t tk = (size_t) std::max<int64_t>(m.T, T) * K;
    const size_t nl = (size_t) m.g->n_layers;
    if (P.fh_cap < tk || P.fh_layers < nl || P.ev_pdone == nullptr) {
        {
            const core::OnDevice on(m.device);
            if (P.ids_rp) cudaFree(P.ids_rp);
            if (P.flag_p) cudaFree(P.flag_p);
            P.ids_rp = nullptr; P.flag_p = nullptr;
            bool ok = cudaMalloc((void**) &P.ids_rp, tk * 4) == cudaSuccess &&
                      cudaMalloc((void**) &P.flag_p, nl * NE) == cudaSuccess &&
                      (P.ev_pdone != nullptr || cudaEventCreateWithFlags(&P.ev_pdone, cudaEventDisableTiming) == cudaSuccess);
            if (!ok) { cudaGetLastError(); P.fh_cap = 0; return no("VRAM for the tables"); }
        }
        {
            const core::OnDevice on(P.dev);
            if (P.ids_rh) cudaFree(P.ids_rh);
            if (P.flag_h) cudaFree(P.flag_h);
            P.ids_rh = nullptr; P.flag_h = nullptr;
            if (cudaMalloc((void**) &P.ids_rh, tk * 4) != cudaSuccess || cudaMalloc((void**) &P.flag_h, nl * NE) != cudaSuccess) {
                cudaGetLastError();
                P.fh_cap = 0;
                return false;
            }
        }
        P.fh_cap = tk;
        P.fh_layers = nl;
    }
    if (static bool said = false; !said) {
        said = true;
        std::fprintf(stderr, "strata prefill: layer split help on the fused kernels: the idle stage's GPU streams %.0f%% "
                     "of a one-chunk prompt's streamed experts through %d ring slots (STRATA_PREFILL_HELP_FRAC / _RING)\n",
                     frac * 100.0, P.RP);
    }
    return true;
}

// A one-chunk prompt of T tokens on a layer split: binds the stream-only peer to the helper stage's prompt buffers
// (that stage idles until this one hands its rows over).  False when it cannot help this prompt.
bool Prefill::bind_stage_helper(int64_t T) {
    Impl& m = *impl_;
    if (!m.help_pp && helper_ != nullptr && !m.pp && fused_help_pack()) {
        std::string e;
        if (!make_stage_helper(helper_, e)) { helper_ = nullptr; return false; }
    }
    if (!m.help_pp || helper_ == nullptr || m.pp) return false;
    // [claude] a native pack whose layers run the fused kernels (STRATA_PF_FUSED=1): the fused help (the MMQ help below
    // refuses such layers); UD-Q4_K_XL is not fused_ring() - a few of its layers are not covered - but most are
    if (fused_help_pack())
        return bind_fused_helper(T);
    const double frac = split_help_frac(T);
    if (frac <= 0.0 || T < stream_all_min() || m.src == nullptr || m.ring <= STAGE || fused_ring()) return false;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!(mmq_plan().any && mmq_plan().layer[(size_t) l])) return false;   // the peer computes on MMQ only
        if (lay.native && fused::native_covers(lay.fmt[(size_t) l])) return false;
    }
    Impl& h = *helper_->impl_;
    if (h.loan) return false;   // [claude] loan-20261128 (F3): a compact TP loan helps no stage
    // the helper's buffers must be laid out for this chunk (the serve path lends every stage's at once)
    if (h.T < T || h.mixed == nullptr || h.Xq == nullptr || h.Hq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.src_dev == nullptr || h.ids_identity == nullptr || h.bounds_dev == nullptr ||
        h.grp_gu == nullptr || h.grp_d == nullptr || !h.mmq_ctx || h.ring <= STAGE)
        return false;
    PeerPrefill& P = *m.help_pp;
    P.T_max = T;
    P.cap_rows = T * K;
    P.G = T;                                  // one expert never has more rows than the chunk has tokens
    P.mixed = h.mixed;
    P.Xq_g = h.Xq;                            // the helper's per-layer buffers hold T * K rows: a group's T fit
    P.Hq_g = h.Hq;
    P.GU_g = h.GU;
    P.H_g = h.H;
    P.Dm_b[0] = h.Dm;
    P.Dm_b[1] = h.Dm + (size_t) T * N;
    P.src = h.src_dev;
    P.ident = h.ids_identity;
    P.bounds = h.bounds_dev;
    P.grp_gu = h.grp_gu;
    P.grp_d = h.grp_d;
    P.run_ctx = h.mmq_ctx.get();
    P.RP = std::min(h.ring, kSplitHelpRing);
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.dm_live[0] = P.dm_live[1] = false;
    P.out_pending = false;
    P.ps_frac = frac;
    if (!P.p2p) {   // grown once to the largest chunk it helped
        auto grow = [](auto*& p, size_t& cap, size_t n) {
            if (cap >= n) return true;
            if (p) cudaFreeHost(p);
            p = nullptr;
            cap = 0;
            if (cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                p = nullptr;
                return false;
            }
            cap = n;
            return true;
        };
        size_t bounds_cap = P.host_bounds ? PeerPrefill::kHostBounds : 0;
        if (!grow(P.host_x, P.host_x_cap, (size_t) T * N) || !grow(P.host_rows, P.host_rows_cap, (size_t) T * K * N) ||
            !grow(P.host_src, P.host_src_cap, (size_t) T * K) || !grow(P.host_bounds, bounds_cap, PeerPrefill::kHostBounds))
            return false;
    }
    const core::OnDevice on(P.dev);
    mmq::iota(P.ident, T * K, P.s);           // the helper's row table: a refill may have overwritten its slots
    return true;
}

bool Prefill::set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // Without P2P the activations and the result rows take the mapped host route of the layer split's helper
    // (STRATA_PF_PEER_HOST=0: refuse as before, the prompt path then stays on the primary)
    const bool host_route_ok = [] { const char* v = std::getenv("STRATA_PF_PEER_HOST"); return v == nullptr || std::atoi(v) != 0; }();
    if (!peer->p2p() && !host_route_ok) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    if (!mmq_plan().any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    {   // NVFP4: the peer's MMQ products have no per-expert scales (grp_tail, row_sd); its decode rows do
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (const auto& f : lay.fmt)
            if (lay.native && f.tail_off) { err = "prefill peer: not for NVFP4 experts yet"; return false; }
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {   // APR: the peer's MMQ share does not rotate; declined
        std::fprintf(stderr, "strata: prefill peer: not used for a Hadamard-folded (APR) pack\n");
        m.pp.reset();
        return true;
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->row_share_min = stream_all_min();
    if (const char* value = std::getenv("STRATA_PF_PEER_ROW_MIN")) {
        char* end = nullptr;
        const int64_t minimum = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || minimum < 1) {
            err = "STRATA_PF_PEER_ROW_MIN must be a positive token count";
            return false;
        }
        pp->row_share_min = std::max<int64_t>(stream_all_min(), minimum);
    }
    if (const char* value = std::getenv("STRATA_PF_PEER_ROW_SHARE")) {
        char* end = nullptr;
        const double share = std::strtod(value, &end);
        if (end == value || *end != '\0' || !std::isfinite(share) || share < 0.0 || share > 1.0) {
            err = "STRATA_PF_PEER_ROW_SHARE must be a finite fraction in [0,1]";
            return false;
        }
        // Keep the existing streamed-expert planner separate from this control:
        // it assigns work before routing and would otherwise bypass the limit.
        const char* stream = std::getenv("STRATA_PF_PEER_STREAM");
        if (share < 1.0 && (!stream || std::atof(stream) != 0.0)) {
            err = "STRATA_PF_PEER_ROW_SHARE < 1 requires STRATA_PF_PEER_STREAM=0";
            return false;
        }
        pp->row_share = share;
    }
    pp->p2p = peer->p2p();
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    const MmqPlan& mp = mmq_plan();
    if (cudaEventCreateWithFlags(&pp->ev_in, cudaEventDisableTiming) != cudaSuccess) { err = "prefill peer: event"; return false; }
    if (!pp->p2p) {   // the host route's copies on a stream of their own (STRATA_PF_PEER_XSTREAM=0: the compute stream)
        const char* xv = std::getenv("STRATA_PF_PEER_XSTREAM");
        if ((xv == nullptr || std::atoi(xv) != 0) &&
            (cudaStreamCreateWithFlags(&pp->x_stream, cudaStreamNonBlocking) != cudaSuccess ||
             cudaEventCreateWithFlags(&pp->ev_x, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill peer: copy stream";
            return false;
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    pp->dev = peer->device();
    cudaSetDevice(pp->dev);
    bool ok = cudaStreamCreateWithFlags(&pp->s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&pp->ev_done, cudaEventDisableTiming) == cudaSuccess;
    {
        const char* v = std::getenv("STRATA_PF_PEER_OUT_PIPE");   // =0: one copy after the last group (the A/B)
        pp->out_pipe = (v == nullptr || std::atoi(v) != 0) || pp->compact;   // compact always pipes
    }
    if (ok && pp->out_pipe) {
        ok = cudaStreamCreateWithFlags(&pp->s_out, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = cudaEventCreateWithFlags(&pp->ev_grp[i], cudaEventDisableTiming) == cudaSuccess;
    }
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        pp->owned.push_back(p);
        return p;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    {
        const char* v = std::getenv("STRATA_PF_PEER_COMPACT");
        pp->compact = (v == nullptr || std::atoi(v) != 0) || !pp->p2p;   // the layer-sized path copies over P2P only
    }
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;   // no row cap: only the row tables grow with it
        pp->G = m.T_max;              // one expert never has more rows than the chunk has tokens
        const int64_t Gr = pp->G;
        pp->Xq_g = take(mmq::q8_bytes(Gr, N));
        pp->Hq_g = take(mmq::q8_bytes(Gr, kFF));
        pp->GU_g = (float*) take((size_t) Gr * kFF2 * 4);
        pp->H_g = (float*) take((size_t) Gr * kFF * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = cudaEventCreateWithFlags(&pp->ev_dm[b], cudaEventDisableTiming) == cudaSuccess;
        const char* fs = std::getenv("STRATA_PF_PEER_STREAM");
        pp->ps_frac = fs ? std::atof(fs) : 0.35;   // measured: 0.25-0.5 all ~1950-1970 at 32K, 0.35 best
        if (pp->ps_frac > 0.0 && !mp.fallback && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("STRATA_PF_PEER_RING"); pr != nullptr) pp->RP = std::atoi(pr);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && cudaStreamCreateWithFlags(&pp->s_cp, cudaStreamNonBlocking) == cudaSuccess;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = (uint8_t*) take((size_t) MAXBLOB());
                ok = ok && cudaEventCreateWithFlags(&pp->pcopied[(size_t) i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&pp->pused[(size_t) i], cudaEventDisableTiming) == cudaSuccess;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, kFF));
        pp->GU = (float*) take((size_t) R * kFF2 * 4);
        pp->H = (float*) take((size_t) R * kFF * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    if (!pp->p2p && pp->compact) {
        const char* v = std::getenv("STRATA_PF_PEER_SUMS");
        pp->sums = v == nullptr || std::atoi(v) != 0;
    }
    if (pp->sums) {
        const char* v = std::getenv("STRATA_PF_PEER_F16");
        pp->f16 = (v == nullptr || std::atoi(v) != 0) && N % 8 == 0;
        if (pp->f16) pp->sum16 = (uint16_t*) take((size_t) m.T_max * N * 2);
        const char* gv = std::getenv("STRATA_PF_PEER_GATHER");
        pp->gather = gv == nullptr || std::atoi(gv) != 0;
        if (pp->gather) {   // tokens and starts (<= 2 rows + 1 per group) and rows: <= 3 x the rows + 2 per expert
            pp->adds_cap = 3 * (size_t) Rt + 2 * NE + 64;
            pp->adds = (int32_t*) take(pp->adds_cap * 4);
            pp->tcur.assign((size_t) m.T_max, 0);
        }
        pp->sum = (float*) take((size_t) m.T_max * N * 4);
        pp->wk = (float*) take((size_t) m.T_max * K * 4);
        pp->pair = (int32_t*) take((size_t) Rt * 4);
    }
    pp->src = (int32_t*) take((size_t) Rt * 4);
    pp->ident = (int32_t*) take((size_t) Rt * 4);
    pp->bounds = (int32_t*) take((size_t) (2 * (NE + NE / MMQ_GROUP + 2)) * 4);
    pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        pp->run_ctx = pp->ctx.get();
        mmq::iota(pp->ident, pp->cap_rows, pp->s);
        peer_had_signs(*pp);   // APR: on the peer's device
        ok = cudaStreamSynchronize(pp->s) == cudaSuccess;
    }
    if (ok && !pp->p2p) {   // the host route's mapped buffers, sized for the largest chunk
        auto host = [&](auto*& ptr, size_t& cap, size_t n) {
            if (cudaHostAlloc((void**) &ptr, n * sizeof(*ptr), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError();
                ptr = nullptr;
                ok = false;
                return;
            }
            cap = n;
        };
        size_t bounds_cap = 0, w_cap = 0, sum_cap = 0, pair_cap = 0;
        size_t x16_cap = 0, sum16_cap = 0;
        if (pp->f16) host(pp->host_x16, x16_cap, (size_t) m.T_max * N);
        else host(pp->host_x, pp->host_x_cap, (size_t) m.T_max * N);
        if (ok && pp->sums) {
            host(pp->host_w, w_cap, (size_t) m.T_max * K);
            if (ok && pp->f16) host(pp->host_sum16, sum16_cap, (size_t) m.T_max * N);
            else if (ok) host(pp->host_sum, sum_cap, (size_t) m.T_max * N);
            if (ok) host(pp->host_pair, pair_cap, (size_t) pp->cap_rows);
            size_t adds_cap = 0;
            if (ok && pp->gather) host(pp->host_adds, adds_cap, pp->adds_cap);
        } else if (ok) {
            host(pp->host_rows, pp->host_rows_cap, (size_t) pp->cap_rows * N);
        }
        if (ok) host(pp->host_src, pp->host_src_cap, (size_t) pp->cap_rows);
        if (ok) host(pp->host_bounds, bounds_cap, PeerPrefill::kHostBounds);
        if (!ok) {
            cudaSetDevice(prev);
            err = "prefill peer: the host route's pinned buffers (" +
                  std::to_string(((size_t) pp->cap_rows * N * 4 + (size_t) m.T_max * N * 4) >> 20) + " MiB) do not fit in RAM";
            return false;
        }
    }
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(prev);
    if (!ok) { err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib or lower --peer-prefill-rows)"; return false; }
    std::fprintf(stderr, "strata prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->p2p ? "" : (pp->sums ? (pp->f16 ? ", no P2P: through mapped host memory in FP16, one weighted sum per token back"
                                                     : ", no P2P: through mapped host memory, one weighted sum per token back")
                                          : ", no P2P: through mapped host memory"),
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    std::fprintf(stderr, "private prefill: peer row share %.3f from %lld tokens\n", pp->row_share, (long long)pp->row_share_min);
    // APR: this path rotates on the peer too (peer_had_signs), but no P2P pair has run it end to end with a
    // Hadamard-folded pack yet (the validated two-GPU runs had no P2P, so their prompts stayed on the first GPU)
    if (strata::kernels::cpu::hadamard_spec().any())
        std::fprintf(stderr, "strata prefill: warning: prompt processing on a P2P peer GPU is not validated end to end "
                             "with Hadamard-folded experts yet\n");
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }
void Prefill::set_part_stream_min(int64_t tokens) { g_stream_min_part = std::max<int64_t>(0, tokens); }
int64_t Prefill::legacy_stream_min_tokens() { return legacy_stream_min(); }
void Prefill::set_count_dump(std::FILE* f) { g_count_dump = f; }
// [claude] planner rev 5 apply (review 13): the derived staged limit replaces the CPU share's (STRATA_PREFILL_CPU_SHARE_MAX) for the
// rest of the load; a layout laid out for the old one is laid out again by the step-1b relayout (smin_mismatch).  It takes effect
// only with the CPU share on and STRATA_PREFILL_STREAM_MIN unset: the caller reads legacy_stream_min_tokens() back (review 14 F6).
// [claude] mainmerge-20261201: g_stream_min_derived marks that --planner moved the limit, so the relayout check below also runs for
// layouts made under today's rule (the 1-GPU line's review 14 F1); without --planner (every two-card launch) main's condition stands.
bool g_stream_min_derived = false;
void Prefill::set_derived_stream_min(int64_t tokens) { if (tokens > 0 && cpu_share_on()) { g_stream_min_share = tokens; g_stream_min_derived = true; } }
void Prefill::set_part_walk_max(int64_t tokens) { g_walk_max_part = std::max<int64_t>(0, tokens); }
int64_t Prefill::walk_max_tokens() { return walk_max(); }
int64_t Prefill::legacy_walk_max_tokens() { return legacy_walk_max(); }
int64_t Prefill::layout_stream_min() const { return impl_ ? impl_->layout_smin : -1; }
bool Prefill::layout_stream_min_forced() const { return impl_ && impl_->layout_forced; }

// --prefill-pipe (opt-in; STRATA_PREFILL_PIPE): a layer split reads a prompt as a pipeline - stage s reads chunk c while
// stage s+1 reads chunk c-1. A stage-chunk costs its layers x (b + a C): a fixed part per chunk (b: the pass over the
// layer's experts - dequantized, or streamed over PCIe where they are not in VRAM) and a part per token (a). The prompt
// then takes about sum_i (b + a C_i) + (S - 1) max_i (b + a C_i) for chunks C_i over S stages: few large or uneven
// chunks keep the later stages waiting (a 10.7K prompt in a 7680 and a 3011 chunk over four GP100 dies: the first
// stage carried 24 of 36 s), many small ones pay b again and again. In units of a that is k r + n + (S - 1)(r + C) for
// k chunks of C tokens (the last one the rest) and r = b/a, so the rule tries every chunk count from the fewest the
// buffers allow, each chunk evened out on the 256-token grid and at least 512, and keeps the cheapest - when it beats
// today's split (chunks of `cap`, the last the rest) by 3%. r differs by an order of magnitude between rigs: ~700 tokens
// on four GP100 dies (every expert in VRAM, slow arithmetic), ~5000 on two RTX 3090 Ti (fast arithmetic, part of the
// experts streamed per chunk), and a wrong r costs (1024 on two RTX 4090: 22-36% slower). The engine neither guesses r
// nor learns it from the prompts it serves - that made a prompt's chunks, and so its output bits, depend on how busy
// the PC happened to be: setup's --calibrate measures it once (tools/calibrate.py) and writes `--prefill-pipe <r>`.
// `--prefill-pipe 1` needs no r: STRATA_PREFILL_EQUAL's rule - today's chunk count evened out, only when today's last
// chunk has stream_all_min() tokens or more.  A chunk that size streams every expert its stage does not hold, a shorter
// one only the experts it routes to: a tail of a few tokens is nearly free, and evening it out would add a full pass
// (two RTX 4090, a prompt 25 tokens past 8192: 25% slower).  --calibrate tries it like the other values.
namespace {
double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (STRATA_PREFILL_PIPE, else 0)
double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static const double env = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}
}  // namespace
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
namespace {
// b/a in whole tokens: 0 for none (or NaN), at most 2^20 (llround of an infinity is undefined - `pipe=inf` parses)
int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }
}  // namespace
int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }
// In whole tokens (r rounded): integer sums and a 97/100 test, so a near-tie cannot fall one way in one build and the
// other way in another (the same chunks as the double version for every whole r: an exact 97% is not better).
int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        // `--prefill-pipe 1`: STRATA_PREFILL_EQUAL's rule (#693, generate.cpp equal_chunk) - today's chunk count, evened
        // out on the 256-token grid, only when today's last chunk streams every expert anyway (stream_all_min tokens or
        // more): evening a short tail out would add a full pass over the experts (two RTX 4090: 25% slower)
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "strata prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src) {
    return bytes_needed_impl(g, ss, chunk, false, src);
}

// What `init` really allocates when the prompt path owns its buffers (no loan): every cudaMalloc rounds up to a 2 MiB
// page, and the ring is one allocation (carve).  `bytes_needed` stays the borrowed region's sum.
uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    return bytes_needed_impl(g, ss, chunk, true, src);
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    bool owned_pages, bool src) {
    // the same allocation sequence as `init` (`carve`), counted - with the MoE layout `carve` picks for the same source
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (owned_pages) o.granule = 2ull << 20;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    // `carve`'s order, buffer for buffer: emb, R, xn, grs, xn16, lo, lo16, gated, inj, mixed, mixed_bf, mixed_h,
    // bo aliases emb. This counted `xn` unconditionally (carve takes it only under STRATA_GR_UNFUSED) and never counted
    // `grs`.  Net over-count T*(D-HC)*4 bytes: 42 MB at a 1024-token chunk, 252 MB (48 Q8_0 slots) at 6144 - the
    // prompt path was told it had less room than it did.  Safe - the direction is over-estimating, and `take`
    // still bounds-checks - but it under-sizes every loan, so every chunk the scan picks is one step smaller.
    const bool f16_io = prompt_f16();   // the current device's mode (the stage's), as Prefill::init will decide it
    // [claude] STRATA_TP_PREFILL_OWNROWS (T without it).  STRATA_TP_OWNROWS_LOAN_FULL=1 (check only): the loan of a full
    // layout, the own rows carved inside it - the same lent slots and so the same resident experts as without OWNROWS
    // (bits comparable with the full layout's)
    static const bool loan_full = [] { const char* e = std::getenv("STRATA_TP_OWNROWS_LOAN_FULL"); return e && e[0] == '1'; }();
    const size_t Tw = loan_full ? T : own_rows(T, f16_io), TR = loan_full ? T : r_rows(T, f16_io);
    if (ring_bytes_on()) {
        f(Tw * N); f(TR * D);
        if (gr_unfused()) f(T * D);
        f(Tw * HC);
    } else {   // STRATA_RING_BYTES=0: 0.1.39's count
        f(Tw * N); f(TR * D); f(T * D);
    }
    o.take<uint16_t>(Tw * (D + (hc_pad() ? XN_PAD : 0)), ok); f(Tw * LR); o.take<uint16_t>(Tw * LR, ok);
    f((size_t) gated_rows(Tw, f16_io) * D);   // gated ([claude] STRATA_PF_NO_GATED: the rows below the upmix threshold)
    f(Tw * HC); f(Tw * N); o.take<uint16_t>(Tw * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(Tw * N);   // bo: aliases emb in carve; still counted unless STRATA_EMB_REUSE_ACCOUNT=1
    if (bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = STRATA_SEL_ROWS(ss, s);   // [claude] q4ctx: as init's
    {   // [claude] loan-20261128: carve's region (STRATA_TEST_LOAN_FULL=1: the earlier count, laid out compact inside it)
        const bool loan = !loan_full_count() && loan_layout(T, f16_io) && loan_y_fits(T);
        const LoanShape ls = loan_shape(loan, T, f16_io, g.n_expert);   // [claude] l2-20261129: carve's shape
        const size_t dm_rows = ls.dm_rows, qf_rows = ls.qf_rows, qr_rows = ls.qr_rows;
        const int yin = ls.gmode;
        const uint64_t region_old = std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, max_blocks, 256, 32, s),
                                              moe_set_bytes(T, g.n_expert, fused_layout(T, src))});
        o.take<uint8_t>((size_t) (!loan ? region_old : loan_region(region_old, std::max({gdn_set_bytes(T, yin), qsa_set_bytes(T, cap, max_blocks,
                                  256, 32, s, qf_rows, qr_rows), moe_set_bytes(T, g.n_expert, fused_layout(T, src), dm_rows, ls.sh_rows)}), T, f16_io, g)), ok);
    }
    for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(kFF2 * N, ok); o.take<uint16_t>(N * kFF, ok); }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        o.take<int32_t>(T * K, ok);
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
    }
    if (dp_share_env() && mmq_plan().any) {   // [claude] DP share: carve's takes
        const size_t th = (size_t) std::min<int64_t>((int64_t) T, dp_share_tok());
        o.take<uint16_t>(th * N, ok); o.take<int32_t>(th * K, ok); o.take<float>(th * K, ok);
        o.take<int32_t>(th * K, ok); o.take<int32_t>(th * K, ok); o.take<int32_t>(th * K, ok);
        o.take<uint8_t>(fused::group_bytes((int64_t) (th * K), (int) g.n_expert + 1), ok);
        o.take<uint16_t>(th * K * kFF, ok); o.take<float>(th * K * N, ok);
        o.take<uint16_t>(th * N, ok); o.take<int32_t>(T * K, ok);
    }
    if (tp_layout(T)) {   // [claude] TP prefill: carve's takes
        const size_t th = tp_half_rows(T);
        o.take<int32_t>(T * K, ok); o.take<float>(th * 2 * HV, ok); o.take<uint16_t>(th * (ZV / 2), ok);
        o.take<float>(th * (512 + 512 + 128), ok); o.take<uint8_t>(th * (N * 2 + K * 8), ok); o.take<uint16_t>(th * N, ok);
        o.take<uint16_t>(th * std::max<size_t>(ZV / 2, N), ok);
    }
    if (owned_pages) {
        if (stage_slots(T) > 0) o.take<uint8_t>((size_t) stage_slots(T) * (size_t) MAXBLOB(), ok);   // one allocation
    } else {
        for (int i = 0; i < stage_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    }
    f(Tw * N);   // ple_emb
    f((size_t) strata::kernels::NG_HC_DIM);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    return bytes_needed(g, ss, chunk, src) - (uint64_t) stage_slots((size_t) chunk) * (uint64_t) MAXBLOB();
}

int64_t Prefill::ring_default_slots() {
    const int r = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    return (int64_t) std::min(r, ring_cap());
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    // 0.1.39b (#583, measured on the RTX 5070): giving up ring slots for a bigger chunk paid where 0.1.39's ring held
    // the chunk at 4096 or less (IQ3_XXS 32K prompts +14% to +26%: 4096/384 -> 6656/56) and lost where 0.1.39 already
    // read 6144-token chunks (the Coder: 6144/384 -> 7936/199, 32K -12%).  From kKeepRingChunk on the ring keeps its
    // 0.1.39 size and the scan only looks for a bigger chunk next to it (IQ3_XXS unpinned 6144/96 -> 6912/96: +9%).
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

// the unpinned arm keeps its measured 96 (the PR's rule; the byte budget would have been ~49 slots on IQ3_S)
int64_t Prefill::ring_max_slots() {
    return g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) std::min(96, ring_cap());
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::arm_cpu_share(bool applies, bool by_default) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0 && !g_share_default) {
        g_share_default = true;
        std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks below 1024 tokens (the idle CPU "
                             "takes some of the experts the GPU would stream; answers can differ slightly from 0.1.40.3, "
                             "mean KL ~0.004). STRATA_PREFILL_CPU_SHARE=0 turns it off.\n");
    }
#else
    (void) by_default;
#endif
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
}

bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return mmq::direct_slot_guard(); }

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each synchronized, to show
// which first calls pay a one-time cost (library / code object loads).
struct ColdTrace {
    bool on; int n = 0; std::chrono::steady_clock::time_point t0;
    ColdTrace() { const char* e = std::getenv("STRATA_COLD_TRACE"); on = e != nullptr && e[0] == '1'; }
    bool begin() {
        if (!on || n >= 80) return false;
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(), (long long) T,
                     (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx);
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}
// [claude] TP prefill: output rows [r0, r0 + nr) of a native matrix (columns [r0, r0 + nr) of Y, row stride ldy) - the same
// GGUF rows the whole product dequantizes, so the same products per element
bool native_rows(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, int64_t r0, int64_t nr,
                 int64_t ldy, const std::string& name, std::string& err) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) w->native_type, be, bb) || be <= 0 || w->ne0 % be || r0 + nr > w->ne1) {
        err = "prefill TP: " + name + ": no row slice";
        return false;
    }
    const size_t row_bytes = (size_t) (w->ne0 / be) * (size_t) bb;
    if (T <= 0) return true;
    gm.native(X, w->native_type, (const uint8_t*) w->native_data + (size_t) r0 * row_bytes, Y + r0, T, nr, w->ne0, ldy, 0.0f, 0);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    const uint16_t* wb = (const uint16_t*) w->data;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into one reused scratch on this stream
        struct Codes { uint16_t* scratch = nullptr; int64_t cap = 0; };
        static std::mutex codes_mu;
        static std::map<std::pair<int, void*>, Codes> codes;   // [claude 12-25] one a card and queue (one for all was read by another card's queue, and freed under it)
        int cdev = 0;
        (void) cudaGetDevice(&cdev);
        Codes* cd = nullptr;
        { const std::lock_guard<std::mutex> lk(codes_mu); cd = &codes[{cdev, stream != nullptr ? stream : gm.stream()}]; }
        uint16_t*& scratch = cd->scratch;
        int64_t& cap = cd->cap;
        if (w->elements > cap) {
            if (scratch) cudaFree(scratch);
            if (cudaMalloc((void**) &scratch, (size_t) w->elements * 2) != cudaSuccess) {
                scratch = nullptr; cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, scratch, (long long) w->elements, stream);
        wb = scratch;
    }
#if STRATA_PF_POOL
    // [claude] q4pf4-20261207: the router (N 256) and the indexer projections (N 128 / 512), K 2048, on the BF16 WMMA kernel
    // (strata_pf_hcdown_bf16 with no second weight) instead of hipBLASLt's MT64x32x8 solution (~13 TFLOPS).  FP32 sums in
    // another k order (rounding-level).  STRATA_PF_BF16W=0: hipBLASLt.
    {
        static const bool on = [] { const char* v = std::getenv("STRATA_PF_BF16W"); return v == nullptr || v[0] != '0'; }();
        const int64_t n = w->ne1 > 0 ? w->ne1 : 1, k = w->ne0;
        if (on && X_lo == nullptr && !x_f16 && (ldx == 0 || ldx == k) && (ldy == 0 || ldy == n) && T >= 64 && n >= 64 &&
            n <= 1024 && k % 64 == 0 && w->q8_scale == nullptr && ((uintptr_t) X % 16) == 0 &&
            strata_pf_hcdown_bf16(X, k, wb, wb, n, 0, Y, Y, T, k, stream ? stream : gm.stream()))   // (ni 0: the second weight / output are never touched)
            return true;
    }
#endif
    const bool ct = g_cold.begin();
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

#if STRATA_PF_POOL
// [claude] q4pf4-20261207: the skinny BF16 projections (GDN alpha + beta in one launch, the shared expert's scalar gate) on
// strata_pf_skinny_bf16 instead of hipBLASLt's split-K solution (0.65-0.70 ms a call at 8K rows: ~5% of a prompt).
// STRATA_PF_SKINNY=0: hipBLASLt as before.  STRATA_PF_SKINNY_CHECK=<n> (test): the first n calls also run hipBLASLt and
// print the difference.  A BF16x2 low part (X_lo) keeps hipBLASLt.
bool skinny_proj(Gemm& gm, const core::WeightRef* w0, const core::WeightRef* w1, const uint16_t* X, const uint16_t* X_lo,
                 float* Y, int64_t ldy, int64_t y1off, int64_t T, int64_t K, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_SKINNY"); return v == nullptr || v[0] != '0'; }();
    static std::atomic<int> checks{[] { const char* v = std::getenv("STRATA_PF_SKINNY_CHECK"); return v ? std::atoi(v) : 0; }()};
    if (!on || X_lo != nullptr || T < 64) return false;
    auto ok_w = [&](const core::WeightRef* w) {
        return w && w->kind == core::WeightKind::Bf16InF32 && w->data && w->q8_scale == nullptr && w->ne0 == K;
    };
    if (!ok_w(w0) || (w1 && !ok_w(w1))) return false;
    const int64_t n0 = w0->ne1 > 0 ? w0->ne1 : 1, n1 = w1 ? (w1->ne1 > 0 ? w1->ne1 : 1) : 0;
    if (n0 + n1 > 64) return false;
    std::vector<float> ref;
    const bool check = checks.load() > 0 && checks.fetch_sub(1) > 0;
    if (check) {   // hipBLASLt first (the reference), into Y
        gm.bf16(X, (const uint16_t*) w0->data, Y, T, n0, K, ldy);
        if (w1) gm.bf16(X, (const uint16_t*) w1->data, Y + y1off, T, n1, K, ldy);
        ref.resize((size_t) T * ldy);
        cudaMemcpyAsync(ref.data(), Y, ref.size() * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    }
    if (!strata_pf_skinny_bf16(X, K, (const uint16_t*) w0->data, n0, w1 ? (const uint16_t*) w1->data : nullptr, n1, y1off, Y,
                               ldy, T, K, stream))
        return false;
    if (check) {
        std::vector<float> got(ref.size());
        cudaMemcpyAsync(got.data(), Y, got.size() * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        cudaStreamSynchronize((cudaStream_t) stream);
        double e2 = 0, r2 = 0, emax = 0, rmax = 0; int64_t same = 0, cnt = 0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < n0 + n1; ++c) {
                const size_t i = (size_t) t * ldy + (c < n0 ? c : y1off + c - n0);
                const double d = (double) got[i] - ref[i];
                e2 += d * d; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(d)); rmax = std::max(rmax, (double) std::fabs(ref[i]));
                same += got[i] == ref[i]; ++cnt;
            }
        std::fprintf(stderr, "strata: STRATA_PF_SKINNY_CHECK T %lld n %lld+%lld K %lld: rel RMS %.3e, max |diff| %.3e (max |ref| %.3e), "
                             "%lld of %lld bitwise equal\n", (long long) T, (long long) n0, (long long) n1, (long long) K,
                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, rmax, (long long) same, (long long) cnt);
    }
    return true;
}
#endif
}  // namespace

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfAfterComb, kPfQsaIdxProj, kPfQsaNorm, kPfQsaQ, kPfQsaOut, kPfQsaAppend, kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "after combine", "qsa idx proj",
                                        "qsa k norm+rope", "qsa q proj", "qsa gate+out proj",
                                        "qsa kv append+q prep"};
// [claude] STRATA_PREFILL_TIMING=2: a pinned host buffer allocated inside a prompt read says how long it took
// [claude] the routed walk's asynchronous CPU join (STRATA_FUSED_ASYNC=0: the host waits at the combine as before)
static bool r_async_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_FUSED_ASYNC"); return e == nullptr || std::atoi(e) != 0; }();
    return v;
}
static bool r_coherent_alloc(void** p, size_t bytes) {
#if defined(STRATA_USE_HIP)
    return ::strata::hip_compat::host_alloc(p, bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable) == hipSuccess;
#else
    return cudaHostAlloc(p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
#endif
}
static cudaError_t pf_host_alloc(void** p, size_t bytes, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    const cudaError_t e = cudaHostAlloc(p, bytes, cudaHostAllocDefault);
    static const bool say = [] { const char* v = std::getenv("STRATA_PREFILL_TIMING"); return v && std::atoi(v) == 2; }();
    if (say)
        std::fprintf(stderr, "strata prefill: host alloc %s %.0f MiB in %.0f ms\n", what, bytes / 1048576.0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return e;
}

struct PfTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    // [claude] STRATA_PREFILL_TIMING=2: also name every single phase interval over 200 ms (device, chunk, layer)
    bool slow = [] { const char* e = std::getenv("STRATA_PREFILL_TIMING"); return e && std::atoi(e) == 2; }();
    int64_t layer = -1, p0 = 0;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    std::vector<int64_t> lay;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
            lay.push_back(-1);
        }
        ph[used] = phase;
        lay[used] = layer;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) {
                ms[ph[i]] += t;
                static const float slow_ms = [] { const char* e = std::getenv("STRATA_PREFILL_SLOW_MS"); return e ? (float) std::atof(e) : 200.0f; }();
                if (slow && t > slow_ms)
                    std::fprintf(stderr, "strata prefill slow phase: device %d, chunk from %lld, layer %lld, %s %.0f ms\n", dev,
                                 (long long) p0, (long long) lay[i], kPfNames[ph[i]], t);
            }
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        std::swap(lay[0], lay[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
    }
};
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};
struct PeTimer {
    bool on = std::getenv("STRATA_PREFILL_TIMING") != nullptr;
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPeCount] = {};
    void mark(int phase, cudaStream_t s) {   // the peer device is current
        if (!on) return;
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        cudaEventRecord(ev[used], s);
        ++used;
    }
    void fold() {   // every mark has completed
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PeTimer() {
        if (dev < 0) return;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        for (cudaEvent_t e : ev) cudaEventDestroy(e);
        cudaSetDevice(prev);
    }
};
}  // namespace

// [claude 12-25] whatever a read throws (a refused launch: kernels/launch_fail.hpp, no memory) is the read's error: of two paths the other one is
// told (`abort`), and the streams beside it go on
bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    try {
        return run_chunks(tokens, n, pos0, err);
    } catch (const std::exception& e) {
        err = std::string(e.what()).rfind("prefill", 0) == 0 ? e.what() : std::string("prefill: ") + e.what();
    }
    std::fprintf(stderr, "strata prefill: the read of %lld tokens failed: %s\n", (long long) n, err.c_str());
    fused::set_mid_hook(nullptr, nullptr);
    (void) cudaGetLastError();
    (void) cudaStreamSynchronize(impl_->cs);   // what it had queued
    if (impl_->copy) (void) cudaStreamSynchronize(impl_->copy);
    (void) cudaGetLastError();
    return false;
}

bool Prefill::run_chunks(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    // where the whole prompt ends: a streamed session's staging pool is sized by it, in every stage (a later stage gets a chunk at a time)
    if (hand_in_ == nullptr) kv_reach_ = pos0 + n;
    else kv_reach_ = std::max<int64_t>(kv_reach_, pos0 + n);
#if __has_include("strata/core/geometry_selected.hpp")
    if (next_ != nullptr && !hold_) next_->kv_reach_ = kv_reach_.load();   // (a prompt read ahead: the later stage still reads the one before; run_rest)
#else
    if (next_ != nullptr) next_->kv_reach_ = kv_reach_.load();
#endif
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    // [claude] planner step 1b (review 1 M1): a layout and the chunks read in it must see ONE staged threshold - a fused
    // layout keeps MMQ's buffers for stream_all_min() - 1 rows only, so a smaller threshold than the layout's would write
    // past them.  The serve lend lays a part out again when its plan's threshold differs; this is the backstop.
    // (checked when a part's plan set the threshold now or for this layout: today's rule alone is never checked here)
    if ((g_stream_min_part > 0 || m.layout_forced || g_stream_min_derived) && m.layout_smin >= 0 && m.layout_smin != stream_all_min()) {
        err = "prefill: this part's staged threshold (" + std::to_string(stream_all_min()) + ") is not the one its buffers were laid "
              "out for (" + std::to_string(m.layout_smin) + "): lay the part out again first";
        return false;
    }
    const core::OnDevice on_device(m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    if (route_hist_on_ && m.hist_dev == nullptr) {   // [claude] route_hist: the device counts, had once
        const size_t nh = (size_t) (g.n_layers * NE);
        if (cudaMalloc((void**) &m.hist_dev, nh * 4) != cudaSuccess || cudaMemset(m.hist_dev, 0, nh * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            m.hist_dev = nullptr;
            route_hist_on_ = false;
        }
    }
    // [claude] DP (run_dp): every layer here, every other chunk; the state of a layer this GPU does not own lives in
    // the foreign session, and the PLE run is the one of the session holding layer 1
    const bool dp = dp_active_;
    // [claude] TP prefill (run_tp): every layer and every chunk on both GPUs; the per-token work on this GPU's rows of
    // each chunk, the states of the layers it does not own in the foreign session (as DP)
    const bool tp = tp_active_;
    auto owns_gdn = [](const core::SessionState& S, int64_t gi) { return gi >= S.gdn_ord0 && gi < S.gdn_ord0 + S.gdn_alloc; };
    auto owns_qsa = [](const core::SessionState& S, int64_t qi) { return qi >= S.qsa_ord0 && qi < S.qsa_ord0 + S.qsa_alloc; };
    core::PleRun& PR = ((dp || tp) && dp_foreign_ != nullptr && !ss.ple.ready() && dp_foreign_->ple.ready()) ? dp_foreign_->ple : ss.ple;
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // read once (STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream)
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx C3: on by default (on its own high-priority stream it overlaps the compute: 262K streamed, the GPU
    // timeline 47.4 -> 45.0 s, the resident one's)
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : true;
    }();
#else
    static const bool kv_prefetch_on = [] {
        const char* e = std::getenv("STRATA_KV_PREFETCH");
        return e ? std::atoi(e) != 0 : false;
    }();
#endif
    const bool kv_prefetch = kv_prefetch_on;
    if (kv_prefetch) {
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q4ctx C3: its own hardware queue (the highest priority), so the copy runs beside the compute stream's
        // kernels instead of queued behind them (STRATA_KV_PREFETCH_PRIO=0: a default stream, as before)
        static const bool kv_prio = [] { const char* e = std::getenv("STRATA_KV_PREFETCH_PRIO"); return e == nullptr || e[0] != '0'; }();
        int kv_lo = 0, kv_hi = 0;
#if defined(STRATA_USE_HIP)
        if (kv_prio && !m.kv_copy) (void) hipDeviceGetStreamPriorityRange(&kv_lo, &kv_hi);
        if ((!m.kv_copy && (kv_prio ? hipStreamCreateWithPriority(&m.kv_copy, cudaStreamNonBlocking, kv_hi)
#else
        if (kv_prio && !m.kv_copy) (void) cudaDeviceGetStreamPriorityRange(&kv_lo, &kv_hi);
        if ((!m.kv_copy && (kv_prio ? cudaStreamCreateWithPriority(&m.kv_copy, cudaStreamNonBlocking, kv_hi)
#endif
                                    : cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking)) != cudaSuccess) ||
#else
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
#endif
            (!m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain DMA before the caller refills the borrowed expert slots.
    struct KvDrain {
        cudaStream_t stream;
        ~KvDrain() { if (stream) cudaStreamSynchronize(stream); }
    } kv_drain{kv_prefetch ? m.kv_copy : nullptr};
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    // layer split: a prompt of one chunk runs the stages one after the other, so the next stage's GPU idles while
    // this one reads; it streams and computes a share of this stage's experts then (set_stage_helper), in the
    // place of a --peer-device peer, and gives the stage back its own buffers when the run ends
    // the chunk this prompt is read in: the buffers' size, or with --prefill-pipe on a layer split the one that keeps
    // every stage busy (pipeline_chunk: 1 evens today's chunk count out, a number > 1 is the rig's b/a). Only the first
    // stage chooses: a later one is handed one chunk at a time. A run the engine forced (force_chunk: one part of a
    // segment it planned on its whole length) reads in that chunk and keeps the segment's single/planned flags.
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 ? 0 : plan_chunk(n);
#if __has_include("strata/core/geometry_selected.hpp")
    const int64_t C = std::min(forced > 0 ? forced : planned_C > 0 ? planned_C : m.T, tp ? m.T : m.solo_cap());
#else
    const int64_t C = forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
#endif
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    // a read the pipe chunked takes no CPU share: its chunks overlap on the stages by design, and which stage won the
    // pool would decide which experts the CPU computed (other bits) - timing, where the chunks are a function of n
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    const bool helped = !dp && !tp && single_chunk && bind_stage_helper(n);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-22] MULTISTREAM.md B5: which way a short prompt of a tensor-parallel pair is read still follows the free VRAM of this start
    if (tp_prefill_env() && !tp && !dp && hand_in_ == nullptr) {
        static int64_t shorts = 0;
        std::fprintf(stderr, "strata prefill: short prompt #%lld of a pair (%lld tokens) read %s the idle stage's help\n", (long long) ++shorts,
                     (long long) n, helped ? "with" : "without");
    }
#endif
    if (!helped && !dp && !tp && std::getenv("STRATA_PREFILL_TIMING") != nullptr && helper_ != nullptr)   // [claude]
        std::fprintf(stderr, "strata prefill: not helped: %lld tokens (one chunk %d, layout %lld)\n", (long long) n,
                     (int) single_chunk, (long long) m.T);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        ~HelpScope() {
            if (!on) return;
            const core::OnDevice d(m.pp->dev);   // its work is done before the stage hands over; settle its streams
            cudaStreamSynchronize(m.pp->s_cp);
            cudaStreamSynchronize(m.pp->s_out);
            cudaStreamSynchronize(m.pp->s);
            std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped};
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = PR.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = std::getenv("STRATA_PLE_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (PR.w.key_bf16 != nullptr || PR.w.key_native_data != nullptr) &&
                           m.region_bytes / ple_batch_per_token(false) >= 64;   // [claude] loan-20261128 C2: the one formula (narrow, as before)
    const int32_t prev0[2] = {prev[0], prev[1]};
    // STRATA_PREFILL_RAMP=1: a prompt of two or more full chunks reads a half-size first chunk (the remainder then makes
    // a short last one), so a layer split's later stage starts sooner and the first stage idles less at the end - the
    // pipeline's fill and drain shrink.  Every stage derives the same boundaries from (n, C).
    static const bool ramp = [] { const char* v = std::getenv("STRATA_PREFILL_RAMP"); return v != nullptr && v[0] == '1'; }();
    const int64_t first_step = (ramp && n >= 2 * C && C >= 2048) ? (C / 2 + 255) / 256 * 256 : C;
    auto step_at = [first_step, C, dp, tp, this, n](int64_t c0) -> int64_t {
        if (dp) {   // [claude] DP: the plan's boundaries (both paths walk the same plan)
            for (const DpChunk& c : dp_plan_)
                if (c.c0 == c0) return c.T;
            return n - c0;
        }
        const int64_t step = c0 == 0 ? first_step : C;
        return tp ? strata::program::segment_plan::tp_read_step(n - c0, step) : step;
    };
    // the next chunk this path reads after the one at c0 (DP: the next of its own; n: none)
    auto next_mine = [&](int64_t c0) -> int64_t {
        if (!dp) return c0 + step_at(c0);
        bool after = false;
        for (const DpChunk& c : dp_plan_) {
            if (after && c.who == dp_index_) return c.c0;
            if (c.c0 == c0) after = true;
        }
        return n;
    };
    auto ple_gather = [&m, &PR, tokens, n, prev0, step_at, tp, this](int64_t c0, int buf, std::string& e) -> bool {
        int64_t T = std::min(step_at(c0), n - c0);
        int64_t o = 0;   // [claude] TP prefill: this path's rows of the chunk only
        if (tp) { const int64_t a = tp_split(T); o = dp_index_ == 0 ? 0 : a; T = dp_index_ == 0 ? a : T - a; c0 += o; }
        const auto tl0 = Clock::now();   // [claude] q4tpidle step 0b: STRATA_PLE_TIMING's whole-gather time
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, PR.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        const auto tg0 = Clock::now();
        const bool gok = PR.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
        if (static const bool dbg = std::getenv("STRATA_PLE_TIMING") != nullptr; dbg)   // [claude] debug: the gather's own time
            std::fprintf(stderr, "strata ple gather: path %d, %lld rows from %lld in %.1f ms (rows %.1f ms before; thread started %.3f s)\n", tp ? dp_index_ : -1, (long long) T,
                         (long long) c0, ms_since(tg0), std::chrono::duration<double, std::milli>(tg0 - tl0).count(),
                         std::chrono::duration<double>(tl0.time_since_epoch()).count());
        return gok;
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;

    if (hand_in_ == nullptr) stopped_at_ = -1;
#if defined(STRATA_HAVE_DFLASH2)
    std::vector<int> tap_slot;
    tap_mask_ = 0;
    if (!tap_layers_.empty() && (tap_partial_ || (stage_lb_ == 0 && (stage_le_ < 0 || stage_le_ == g.n_layers)))) {
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_layers_.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        if (!tap_block_) {
            for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot[(size_t) tap_layers_[i]] = (int) i;
        } else {   // --draft-tap block-input: id r is layer r + 1's attention input (core/tap_plan.hpp; generate refuses a pack with an id past n_layers - 2)
            for (size_t i = 0; i < tap_layers_.size(); ++i) {
                const int r = tap_layers_[i];
                if (strata::core::tap_plan::requested_ok(r, (int) g.n_layers))
                    tap_slot[(size_t) strata::core::tap_plan::layer_of(r, strata::core::tap_plan::Style::BlockInput)] = (int) i;
            }
        }
        const int64_t run_le = stage_le_ < 0 ? g.n_layers : stage_le_;   // [claude] df2q4 TP: the slots of this read's layers
        for (int64_t l = std::max<int64_t>(0, stage_lb_); l < run_le && l < (int64_t) tap_slot.size(); ++l)
            if (tap_slot[(size_t) l] >= 0 && tap_slot[(size_t) l] < 32) tap_mask_ |= 1u << tap_slot[(size_t) l];
    }
#endif
    // [claude] STRATA_TP_PREFILL_OWNROWS: the own-row buffers point at their allocations again when the read ends
    struct OwnRowsScope {
        Impl& m;
        ~OwnRowsScope() {
            if (!m.own_rows) return;
            m.emb = m.emb_a; m.bo = m.emb_a; m.R = m.R_a; m.grs = m.grs_a; m.xn16 = m.xn16_a; m.lo = m.lo_a;
            m.lo16 = m.lo16_a; m.inj = m.inj_a; m.mixed = m.mixed_a; m.mixed_bf = m.mixed_bf_a;
        }
    } own_rows_scope{m};
    for (int64_t c0 = 0; c0 < n; c0 += step_at(c0)) {
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if (tp && c0 > 0 && tp_stop_here(c0)) {
            stopped_at_ = c0;
            break;
        }
#endif
        if (std::getenv("STRATA_TRACE")) { std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld\n", (long long) c0, (long long) n); std::fflush(stderr); }
        const int64_t T = std::min(step_at(c0), n - c0), p0 = pos0 + c0;
        // [claude] TP prefill: this path's rows of the chunk [o0, o0 + To) for the per-token work, the other's [po0, po0 + Tp)
        const int64_t tsplit = tp ? tp_split(T) : 0;
        const int64_t o0 = tp && dp_index_ == 1 ? tsplit : 0, To = tp ? (dp_index_ == 0 ? tsplit : T - tsplit) : T;
        const int64_t po0 = tp ? (dp_index_ == 0 ? tsplit : 0) : 0, Tp = T - To;
        (void) Tp; (void) po0;
        // [claude] loan-20261128 / l2-20261129 (review-fable-design.md R1 / F2): every own-row region buffer (Qf, the QSA and MoE
        // own-row sets) holds this chunk's rows of this path, and a non-TP chunk on the interleaved layout fits the rows below hbuf / y
        if ((m.qf_own && To > m.qf_rows) || (m.qr_own && To > m.qr_rows) || (m.sh_own && To > m.sh_rows) || (m.gdn_il && !tp && T > m.T / 2)) {
            err = std::string(tp ? "prefill TP (read)" : "prefill") + ": a chunk of " + std::to_string((long long) T) + " tokens needs " +
                  std::to_string((long long) To) + " rows of a compact TP region holding " + std::to_string((long long) std::min({m.qf_rows, m.qr_rows, m.sh_rows})) +
                  " (layout " + std::to_string((long long) m.T) + ")";
            return false;
        }
        if (m.own_rows) {   // [claude] STRATA_TP_PREFILL_OWNROWS: this chunk's own rows are the buffers' first rows
            // R from the first row this path reports (the drafter's path: the prompt's last rows the first path sends)
            const int64_t want_r = std::clamp<int64_t>(tp_report_from_ - p0, 0, T);
            const int64_t rb = tp && dp_index_ == 1 ? std::min(o0, want_r) : 0;
            const int64_t r_end = tp ? o0 + To : T;
            if (To > m.own_cap || r_end - rb > m.r_cap) {
                err = std::string(tp ? "prefill TP (read)" : "prefill") + ": a chunk of " + std::to_string((long long) T) +
                      " tokens needs " + std::to_string((long long) To) + " own rows (" + std::to_string((long long) (r_end - rb)) +
                      " of R) of a layout holding " + std::to_string((long long) m.own_cap) + " (" +
                      std::to_string((long long) m.r_cap) + "): STRATA_TP_PREFILL_OWNROWS lays out TP reads only";
                return false;
            }
            const int64_t ldx_c = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() && !m.xn16_lo ? D + XN_PAD : D;
            // (the addresses below the allocation are never read or written: every access is buf + o0 * stride and on)
            m.emb = m.emb_a - o0 * N; m.bo = m.emb; m.R = m.R_a - rb * D; m.grs = m.grs_a - o0 * HC;
            m.xn16 = m.xn16_a - o0 * ldx_c; m.lo = m.lo_a - o0 * LR; m.lo16 = m.lo16_a - o0 * LR; m.inj = m.inj_a - o0 * HC;
            m.mixed = m.mixed_a - o0 * N; m.mixed_bf = m.mixed_bf_a - o0 * N;
        }
        int64_t dp_k = 0;   // [claude] DP: this chunk's index in the plan; the other path's chunks are skipped
        if (dp) {
            while (dp_k + 1 < (int64_t) dp_plan_.size() && dp_plan_[(size_t) dp_k].c0 != c0) ++dp_k;
            if (dp_plan_[(size_t) dp_k].who != dp_index_) continue;
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2 prompt taps: the rows of this chunk at positions >= tap_first_ (the drafter looks back one window)
#if STRATA_PF_POOL
        // [claude] q4pf3: a TP read computes only this path's rows [o0, o0 + To) of every layer: it taps those (the other path
        // taps the rest; df2_col puts them together).  Every row of the chunk fed the drafter whichever path's taps came first -
        // the other half's rows stale (draft acceptance after a TP read: 61% -> 37% at 32K) - and on an own-rows layout
        // (STRATA_TP_PREFILL_OWNROWS) the block-input tap read `mixed` past its rows: the "compact rows" fault at chunks > 4096
        const int64_t tap_lo = tp ? o0 : 0, tap_hi = tp ? o0 + To : T;
        const int64_t tap_t0 = tap_dev_ != nullptr && !tap_slot.empty() ? std::min<int64_t>(tap_hi, std::max<int64_t>(tap_lo, tap_first_ - p0)) : T;
        const int64_t tap_rows = tap_t0 < tap_hi ? tap_hi - tap_t0 : 0;
#else
        const int64_t tap_t0 = tap_dev_ != nullptr && !tap_slot.empty() ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;
        const int64_t tap_rows = T - tap_t0;
#endif
        if (tap_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
#else
        const int64_t tap_t0 = 0, tap_rows = 0;
#endif
        ++stats_.chunks;
        if (tp) cudaStreamWaitEvent(m.cs, m.tp_done, 0);   // [claude] TP prefill: the last chunk's copies have read R
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
        if (hand_in_ != nullptr && hand_ev_ != nullptr) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = hand_in_ == nullptr && m.tok_dev != nullptr;
        const core::NativeEmbed* nemb = core::native_embed();
        const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
        if (batched && nemb == nullptr &&
            (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
             (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
            batched = false;
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || (wemb && tok >= wemb->ne1)) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            if (nemb) {
                nemb->gather_dev(m.tok_dev + o0, To, m.emb + o0 * N, m.cs);   // [claude] TP prefill: its own rows (all: T)
            } else {
                const auto* codes = (const uint8_t*) wemb->data;
                const auto* scales = (const float*) (codes + wemb->codes_bytes);
                const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                       : nullptr;
                strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev + o0, (int) To, wemb->ne0,
                                                      wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                      (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                      (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb + o0 * N, m.cs);
            }
        }
        for (int64_t t = o0; hand_in_ == nullptr && !batched && t < o0 + To;) {   // [claude] (TP: its own rows)
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = std::max<int64_t>(1, (4 << 20) / row_bytes);
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (hand_in_ == nullptr) gr_broadcast(m.emb + o0 * N, m.R + o0 * D, To, m.cs);   // [claude] TP prefill: its own rows
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                read_thread_place();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        // [claude] q4tpidle P2: on a TP read with the threaded issuer, the PLE rows go up on the COPY stream as soon as
        // the host has them, ahead of the expert stream past layer 0 (the issuer holds at ple_cap until then), and the
        // compute stream waits for them at layer 1.  Before, the upload sat on the compute stream behind layer 0's kernels
        // and then behind the ~1.2 GB ring burst on the link: an 82 ms GPU gap at layer 1 on both cards (32K).  Same bytes,
        // same buffers, same kernels.  STRATA_TEST_TPIDLE_P2=0: the upload on the compute stream as before.
        std::atomic<size_t> ple_cap{SIZE_MAX};
        bool ple_on_copy = false;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto t_ple = Clock::now();
            if (static const bool dbg = std::getenv("STRATA_PLE_TIMING") != nullptr; dbg)
                std::fprintf(stderr, "strata ple land: path %d waits at %.3f s\n", tp ? dp_index_ : -1, std::chrono::duration<double>(t_ple.time_since_epoch()).count());
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            if (ple_on_copy && m.ple_pageable[ple_buf].empty()) {
                if (cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) To * N * 4, cudaMemcpyHostToDevice, m.copy) != cudaSuccess ||
                    cudaEventRecord(m.ple_copied[ple_buf], m.copy) != cudaSuccess || cudaStreamWaitEvent(m.cs, m.ple_copied[ple_buf], 0) != cudaSuccess) {
                    ple_cap.store(SIZE_MAX, std::memory_order_release);
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_cap.store(SIZE_MAX, std::memory_order_release);
            } else
            // #1996: the pageable fallback (no RAM to pin) goes up through a pinned slot; the pinned buffers as before
            if ((m.ple_pageable[ple_buf].empty()
                     ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) To * N * 4, cudaMemcpyHostToDevice, m.cs)
                     : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) To * N * 4, m.cs)) !=
                    cudaSuccess ||
                cudaEventRecord(m.ple_copied[ple_buf], m.cs) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (next_mine(c0) < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = next_mine(c0), b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    read_thread_place();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(t_ple);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ((dp || tp) && dp_foreign_ != nullptr && !owns_qsa(ss, ordinal))
                                                      ? dp_foreign_->qsa_states[ordinal] : ss.qsa_states[ordinal];
                if (state.kv_mode != 1) { ++ordinal; continue; }
#if __has_include("strata/core/geometry_selected.hpp")
                if (!ensure_stage(m, state, s, (std::max<int64_t>(kv_reach_, p0 + T) + s.page_size - 1) / s.page_size, err)) return false;   // (the whole prompt at once: growing by chunk frees and maps VRAM while others decode)
#endif
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (cpu_pool_ != nullptr && cpu_share_on() && !stream_all && !pipe_chunked) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        {   // [claude] planner step 1: record what this chunk does (no decision is made here)
            RunFacts& rf = run_facts_;
            if (rf.chunks == 0) rf.first_chunk = (int64_t) T;
            ++rf.chunks;
            rf.stream_all += stream_all ? 1 : 0;
            rf.staged += stream_all ? 0 : 1;
            rf.helped += ps_on ? 1 : 0;
            rf.ring = m.ring;
        }
        // [claude] DP share: this chunk (a DP prompt of two chunks, the streamed walk, the threaded ring issuer)
        const bool ds_chunk = dp && m.ds_on && stream_all && dp_link_ && [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::vector<uint8_t> ds_flag, ds_layer, ds_helped;
        std::vector<std::vector<size_t>> ds_seq;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        auto p_issue_until = [&](size_t limit) {
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl]) cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0);
                cudaMemcpyAsync(P.pstage[sl], en.blob, (size_t) strata::kernels::cpu::expert_layout().blob_bytes(en.l),
                                cudaMemcpyHostToDevice, P.s_cp);
                cudaEventRecord(P.pcopied[sl], P.s_cp);
                P.plive[sl] = 1;
                ++P.p_issued;
            }
        };
        auto p_release_to = [&](int64_t l, int32_t e_stop, cudaStream_t ps) {
            PeerPrefill& P = *m.pp;
            while (P.pk < P.pseq_start[(size_t) l + 1] && P.pseq[P.pk].e < e_stop) {
                cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps);
                ++P.pk;
                p_issue_until(P.pk + (size_t) P.RP);
            }
        };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        // [claude] STRATA_FUSED_ROUTED=1 (a helped one-chunk prompt of at most STRATA_FUSED_ROUTED_MAX tokens, default
        // 2048, every layer of the stage on the fused kernels, every expert in the pinned arena): the layer's stream is
        // planned after its routing (a host sync per layer) instead of streaming every non-resident expert - experts no
        // token routed to are not streamed, and with the CPU pool free (STRATA_FUSED_CPU_FRAC, default 0.3, of the
        // layer's routed non-resident experts, those with the fewest tokens, at most STRATA_FUSED_CPU_MAXT each) the
        // CPU computes some while both cards' links stream the rest.  rcode[l * NE + e] = 2: neither card holds it.
        bool rmode = false;
        std::vector<uint8_t> rcode;
        double r_acc = 0.0;
        {
            static const bool r_env = [] { const char* v = std::getenv("STRATA_FUSED_ROUTED"); return v != nullptr && std::atoi(v) != 0; }();
            const int64_t r_max = walk_max();   // [claude] planner step 1b: the part's plan, else STRATA_FUSED_ROUTED_MAX (2048)
            rmode = r_env && stream_all && ps_on && m.pp->fused && !ds_chunk && !dp && !tp && T <= r_max && T == n && m.stager;
            int r_why = 0;
            for (int64_t l = LB; rmode && l < LE; ++l) {
                for (int32_t e = 0; rmode && e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.src->transient(l, e)) { rmode = false; r_why = 2; }
                    else if (!m.src->pinned(l, e)) { rmode = false; r_why = 3; }
                    else if (m.src->blob_stable(l, e) == nullptr) { rmode = false; r_why = 4; }
                }
            }
            run_facts_.walk += rmode ? 1 : 0;   // [claude] planner step 1: record only
            if (r_env && std::getenv("STRATA_PREFILL_TIMING") != nullptr)
                std::fprintf(stderr, "strata prefill: routed walk %s (why %d, stream_all %d help %d fused %d ds %d dp %d T %lld n %lld stager %d)\n",
                             rmode ? "on" : "off", r_why, (int) stream_all, (int) ps_on, (int) (ps_on && m.pp->fused), (int) ds_chunk,
                             (int) dp, (long long) T, (long long) n, (int) (m.stager != nullptr));
            if (rmode) {
                rcode.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.ra_end.assign((size_t) g.n_layers + 1, 0);
                m.ra_pend.assign((size_t) g.n_layers + 1, 0);
                m.ra_have.assign((size_t) g.n_layers + 1, 0);
                m.ra_mark.assign((size_t) g.n_layers * m.g->n_expert, 0);
                if (m.rprev_cnt.size() != (size_t) g.n_layers * m.g->n_expert) m.rprev_cnt.assign((size_t) g.n_layers * m.g->n_expert, 0);
            }
            if (rmode && cpu_pool_ != nullptr && cpu_share_on() && !pool_hold.held) {   // one stage at a time reads
                bool expect = false;
                pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
            }
        }
        // [claude] stall-20261112: the pool is tried again at every layer that could share, not only once at the chunk's
        // start.  On a layer split the later stage's host thread enters its chunk while the earlier stage still holds the
        // pool (released when that stage's chunk returns), so the single try lost the race in ~15% of short reads and the
        // stage then streamed every expert the card does not hold for the whole chunk: IQ3 2-GPU 254-token reads 300 ->
        // 730-780 ms on card 1 ('wait copy' 75 -> 465 ms), +0.45..0.5 s TTFT.  Still one stage at a time: whoever holds
        // the flag shares; a stage that gets it mid-chunk shares from that layer on (buffers are had lazily per layer).
        const bool pool_wanted = cpu_pool_ != nullptr && cpu_share_on() && ((!stream_all && !pipe_chunked) || rmode);
        auto pool_retry = [&] {
            if (pool_wanted && !pool_hold.held) {
                bool expect = false;
                pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
            }
        };
        if (stream_all) {
            seq_start.assign((size_t) g.n_layers + 1, 0);
            std::vector<Stager::Job> js;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign((size_t) g.n_layers + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
#if __has_include("strata/core/geometry_selected.hpp")
            const uint8_t* const owner = expert_owner_.size() == (size_t) (g.n_layers * m.g->n_expert) ? expert_owner_.data() : nullptr;
#endif
            // [claude] DP share: the experts neither path holds (the peer's residency view is its dp_res_), on layers
            // that run the fused kernels, alternate between the two paths: 2 = this one streams it and computes it for
            // both chunks, 1 = the other one does
            if (ds_chunk) {
                const int32_t* pres = dp_peer_->dp_res_.empty() ? nullptr : dp_peer_->dp_res_.data();
                const core::ExpertSource* psrc = dp_peer_->impl_->src;
                const int64_t E = m.g->n_expert;
                ds_flag.assign((size_t) (g.n_layers * E), 0);
                ds_layer.assign((size_t) g.n_layers, 0);
                ds_seq.assign((size_t) g.n_layers, {});
                const MmqPlan& mp = mmq_plan();
                for (int64_t l = LB; l < LE; ++l) {
                    const auto& f = lay0.fmt[(size_t) l];
                    if (!(mp.any && (mp.layer[(size_t) l] || mp.fo[(size_t) l]) && fused::native_covers(f)))
                        continue;
                    ds_layer[(size_t) l] = 1;
                    int64_t cnt = 0, n_me = 0, n_peer = 0;   // what each path streams of this layer
                    for (int32_t e = 0; e < E; ++e) {
                        const size_t i = (size_t) (l * E + e);
                        const bool mine_res = m.host_res && m.cache && m.host_res[i] >= 0;
                        const bool peer_res = pres != nullptr && pres[i] >= 0;
                        if (mine_res || peer_res || !m.src->pinned(l, e) || psrc == nullptr || !psrc->pinned(l, e)) {
                            n_me += !mine_res;
                            n_peer += !peer_res;
                            continue;
                        }
                        const bool to_me = (cnt++ % 2) == dp_index_;
                        ds_flag[i] = to_me ? 2 : 1;
                        (to_me ? n_me : n_peer) += 1;
                    }
                    // a layer's slots go back only after both chunks used them: a layer that would not fit either
                    // path's ring runs without the share on both (the same counts on both paths)
                    const int64_t room = std::min<int64_t>(m.ring, dp_peer_->impl_->ring) - 16;
                    if (std::max(n_me, n_peer) > room) {
                        ds_layer[(size_t) l] = 0;
                        std::fill(ds_flag.begin() + l * E, ds_flag.begin() + (l + 1) * E, (uint8_t) 0);
                    }
                }
                std::vector<uint8_t> keep(ds_flag.size()), help(ds_flag.size());
                for (size_t i = 0; i < ds_flag.size(); ++i) { keep[i] = ds_flag[i] != 1; help[i] = ds_flag[i] == 2; }
                cudaMemcpy(m.ds_keep, keep.data(), keep.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(m.ds_help, help.data(), help.size(), cudaMemcpyHostToDevice);
                ds_helped.assign((size_t) g.n_layers, 0);
            }
            // [claude] TP by id: the helper's own cache (its table covers every layer) - an expert this card does not
            // hold but the helper does is computed there from its slot (set_help_peer_residency)
            const bool hres_on = ps_on && m.pp->fused && help_peer_res_ && helper_ != nullptr &&
                                 helper_->impl_->host_res != nullptr && helper_->impl_->cache != nullptr;
            if (ps_on) {
                m.pp->hres_experts = 0;
                if (hres_on) m.pp->hres.assign((size_t) g.n_layers * m.g->n_expert, nullptr);
                else m.pp->hres.clear();
            }
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
                const bool hres_l = hres_on && (size_t) l < m.pp->fh_layer.size() && m.pp->fh_layer[(size_t) l];
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (tp && !tp_mine_[(size_t) l * m.g->n_expert + e]) continue;   // [claude] TP prefill: the other GPU's
                    if (hres_l) {
                        const size_t i = (size_t) l * m.g->n_expert + e;
                        const int32_t hs = helper_->impl_->host_res[i];
                        if (hs >= 0 && hs < helper_->impl_->cache->slots()) {
                            m.pp->hres[i] = helper_->impl_->cache->device_slot(hs);
                            m.pp->ps_flag[i] = 1;
                            ++m.pp->hres_experts;
                            continue;
                        }
                    }
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    if (ds_chunk && ds_flag[(size_t) l * m.g->n_expert + e] == 1) continue;   // [claude] the other path streams it
                    if (rmode) { rcode[(size_t) l * m.g->n_expert + e] = 2; continue; }   // [claude] planned at its routing
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e) &&   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            (!m.pp->fused || ((size_t) l < m.pp->fh_layer.size() && m.pp->fh_layer[(size_t) l]))) {
                            ps_acc += m.pp->ps_frac;
#if __has_include("strata/core/geometry_selected.hpp")
                            if (owner != nullptr) ps_acc = owner[(size_t) l * m.g->n_expert + e] != owner_me_ ? 1.0 : 0.0;
#endif
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                    if (ds_chunk && ds_flag[(size_t) l * m.g->n_expert + e] == 2) ds_seq[(size_t) l].push_back(seq.size() - 1);
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
            }
            m.stager->start(std::move(js));
            if (ps_on && m.pp->fused) {   // [claude] the fused help: which experts the helper takes, on both cards
                PeerPrefill& P = *m.pp;
                P.flag_host.assign(m.pp->ps_flag.begin(), m.pp->ps_flag.end());
                const size_t nb = std::min(P.flag_host.size(), P.fh_layers * (size_t) NE);
                cudaMemcpyAsync(P.flag_p, P.flag_host.data(), nb, cudaMemcpyHostToDevice, m.cs);
                const core::OnDevice on(P.dev);
                cudaMemcpyAsync(P.flag_h, P.flag_host.data(), nb, cudaMemcpyHostToDevice, P.s);
            }
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        // (a refused copy ends the read: the layer would compute with the bytes of the expert before)
        auto copy_must = [](cudaError_t e) { if (e != cudaSuccess) { (void) cudaGetLastError(); throw std::runtime_error(std::string("prefill: an expert's copy: ") + cudaGetErrorString(e)); } };
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                if (m.stage_live[sl]) copy_must(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0));
                if (en.job < 0) {
                    copy_must(cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy));
                    ++stats_.experts_dma;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    copy_must(cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy));
                    m.stager->issued_one(en.job, m.copy);
                }
                copy_must(cudaEventRecord(m.copied[sl], m.copy));
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = std::getenv("STRATA_PREFILL_ISSUER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::atomic<bool> a_stop{false};
        std::atomic<bool> a_failed{false};   // the issuer could not queue a copy: nobody may compute with the slot (iss_err says why)
        std::string iss_err;
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        const bool threaded_issue = stream_all && issuer_on && !rmode;   // [claude] the routed walk appends to seq
        {
            static const bool p2 = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P2"); return v == nullptr || v[0] != '0'; }();
            const int64_t land_l = std::max<int64_t>(LB, 1);
            if (p2 && tp && threaded_issue && ple_pending && land_l < (int64_t) seq_start.size() && (LE < 0 || land_l < LE)) {
                ple_on_copy = true;
                ple_cap.store(seq_start[(size_t) land_l], std::memory_order_release);
            }
        }
        if (threaded_issue) {
            issuer = std::thread([&] {
                strata::platform::name_this_thread("strata-issue");
                strata::aux_cpus::pin_current_thread();
                read_thread_place();
                const core::OnDevice od(m.device);
                // [claude] STRATA_TP_PREFILL_AHEAD (experiment, TP reads only): stream at most this share of the ring ahead
                // of the compute, leaving the receive link room for the exchanges (1 = the whole ring, as before)
                static const double ahead = [] { const char* v = std::getenv("STRATA_TP_PREFILL_AHEAD"); return v ? std::clamp(std::atof(v), 0.1, 1.0) : 1.0; }();
                const size_t ring_ahead = tp ? std::max<size_t>(8, (size_t) ((double) m.ring * ahead)) : (size_t) m.ring;
                // [claude] q4tpidle P1w (review-fable-p1 (c)): P1 points every slot of a TP expert batch at ONE use event;
                // the slots of a batch are refilled one after another here, so the copy stream already waits on that
                // record - a second wait on the same event index is skipped (HIP enqueues a marker per wait).  Safe: the
                // event is re-recorded only after the issue of its own index + ring, past every alias of this record.
                // STRATA_TEST_TPIDLE_P1W=0: a wait per slot.
                static const bool p1w = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P1W"); return v == nullptr || v[0] != '0'; }();
                int last_ev = -1;
                static const long fail_at = [] { const char* v = std::getenv("STRATA_TEST_ISSUE_FAIL"); return v ? std::atol(v) : 0L; }();   // tests: the N-th copy is refused
                static std::atomic<long> n_issue{0};
                const auto& must = copy_must;
                try {
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    while (idx >= a_consumed.load(std::memory_order_acquire) + ring_ahead || idx >= ple_cap.load(std::memory_order_acquire)) {
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    static const bool trc = std::getenv("STRATA_PF_TRACE") != nullptr;
                    double t_w = 0, t_s = 0, t_m = 0, t_r = 0;
                    auto lap = [&](double& acc, Clock::time_point& t) { const auto n = Clock::now(); acc = std::chrono::duration<double, std::milli>(n - t).count(); t = n; };
                    Clock::time_point tt = Clock::now();
                    if (m.stage_live[sl]) {
                        const int ev = m.used_of[sl];
                        if (!(p1w && tp && ev == last_ev)) must(cudaStreamWaitEvent(m.copy, m.used[ev], 0));
                        last_ev = ev;
                    } else last_ev = -1;
                    lap(t_w, tt);
                    if (fail_at > 0 && ++n_issue == fail_at) must(cudaErrorNotReady);
                    if (en.job < 0) {
                        must(cudaMemcpyAsync(m.stage_dev[sl], en.blob, bytes, cudaMemcpyHostToDevice, m.copy));
                        lap(t_m, tt);
                        ++iss_dma;
                    } else {
                        const uint8_t* hb = m.stager->wait(en.job);
                        lap(t_s, tt);
                        must(cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy));
                        lap(t_m, tt);
                        m.stager->issued_one(en.job, m.copy);
                    }
                    must(cudaEventRecord(m.copied[sl], m.copy));
                    lap(t_r, tt);
                    if (trc && t_w + t_s + t_m + t_r > 500)
                        std::fprintf(stderr, "PFTRACE issuer idx=%zu job=%d dma=%d: waitev %.0f stager %.0f memcpy %.0f record %.0f ms (consumed %zu)\n",
                                     idx, en.job, en.job < 0, t_w, t_s, t_m, t_r, a_consumed.load());
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
                } catch (const std::exception& e) {
                    iss_err = e.what();
                    a_failed.store(true, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        static const bool pf_trace = std::getenv("STRATA_PF_TRACE") != nullptr;   // debug: slow waits of the stream
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return;
            const auto tw = Clock::now();
            struct WiAcc { double& a; Clock::time_point t; ~WiAcc() { a += ms_since(t); } } wi_acc{m.tpw_wi_ms, tw};
            bool said = false;
            while (a_issued.load(std::memory_order_acquire) <= k) {
                if (a_failed.load(std::memory_order_acquire)) throw std::runtime_error(iss_err);
                std::this_thread::yield();
                if (pf_trace && !said && ms_since(tw) > 2000) {
                    said = true;
                    std::fprintf(stderr, "PFTRACE wait_issued k=%zu issued=%zu consumed=%zu ring=%d seq=%zu\n", k,
                                 a_issued.load(), a_consumed.load(), m.ring, seq.size());
                }
            }
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        // [claude] the routed walk (STRATA_FUSED_ROUTED): layer l's plan once its routing is on the host - the CPU's
        // experts (the fewest tokens first), then every other routed expert neither card holds into the helper's ring or
        // this card's (every ps_frac-th to the helper); the per-layer flags go up, both rings' copies go out, and the CPU
        // computes its experts' weighted sums on a thread (joined at the combine)
        auto r_plan_layer = [&](int64_t l, std::vector<char>& skip, std::vector<int32_t>& cpu, int64_t& cpu_rows,
                                std::future<bool>& fut) -> bool {
            PeerPrefill& P = *m.pp;
            const int64_t E = m.g->n_expert;
            if (m.r_pending.valid()) {   // the previous layer's CPU thread (its sums were waited for on the device)
                const auto tw0 = Clock::now();
                if (!m.r_pending.get()) { err = "prefill: a CPU expert of the routed walk failed"; return false; }
                m.cs_wait_ms += ms_since(tw0);
            }
            static const double cfrac = [] { const char* v = std::getenv("STRATA_FUSED_CPU_FRAC"); return v ? std::clamp(std::atof(v), 0.0, 1.0) : 0.3; }();
            static const int cmaxt = [] { const char* v = std::getenv("STRATA_FUSED_CPU_MAXT"); return v ? std::max(1, std::atoi(v)) : 8; }();
            pool_retry();
            bool cpu_on = pool_hold.held && cfrac > 0.0 && cpu_pool_ != nullptr && !m.cpu_dead && lay0.native;
#if __has_include("strata/core/geometry_selected.hpp")
            const uint8_t* const owner = expert_owner_.size() == (size_t) (m.g->n_layers * E) ? expert_owner_.data() : nullptr;
            if (owner != nullptr) cpu_on = false;   // (the CPU rounds its own way)
#endif
            const size_t tn = (size_t) T * N, tk = (size_t) T * K;
            auto host_buf = [&](float*& b, size_t& cap, size_t want, const char* what) -> bool {
                if (cap >= want) return true;
                if (b) cudaFreeHost(b);
                b = nullptr;
                cap = 0;
                if (pf_host_alloc((void**) &b, want * sizeof(float), what) != cudaSuccess) { (void) cudaGetLastError(); b = nullptr; return false; }
                cap = want;
                return true;
            };
            if (cpu_on) {
                cpu_on = host_buf(m.cpu_x, m.cpu_x_n, tn, "m.cpu_x") && host_buf(m.rw_h, m.rw_n, tk, "m.rw_h") &&
                         host_buf(m.rsum_h, m.rsum_n, tn, "m.rsum_h");
                if (cpu_on && r_async_on() && m.rsum_m_n < tn) {
                    if (m.rsum_m) cudaFreeHost(m.rsum_m);
                    m.rsum_m = nullptr;
                    m.rsum_m_n = 0;
                    if (m.rflag_m == nullptr && !r_coherent_alloc((void**) &m.rflag_m, 64)) { (void) cudaGetLastError(); m.rflag_m = nullptr; }
                    if (m.rflag_m != nullptr && r_coherent_alloc((void**) &m.rsum_m, tn * sizeof(float))) m.rsum_m_n = tn;
                    else { (void) cudaGetLastError(); m.rsum_m = nullptr; }
                    if (m.rflag_m) { __atomic_store_n(m.rflag_m, 0u, __ATOMIC_RELEASE); m.rseq = 0; }
                }
                if (cpu_on && m.rsum_dev_n < tn) {
                    if (m.rsum_dev) cudaFree(m.rsum_dev);
                    m.rsum_dev = nullptr;
                    m.rsum_dev_n = 0;
                    if (cudaMalloc((void**) &m.rsum_dev, tn * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); cpu_on = false; }
                    else m.rsum_dev_n = tn;
                }
            }
            cudaMemcpyAsync(m.ids_host.data(), m.ids, tk * 4, cudaMemcpyDeviceToHost, m.cs);
            if (cpu_on) {
                cudaMemcpyAsync(m.rw_h, m.w, tk * 4, cudaMemcpyDeviceToHost, m.cs);
                cudaMemcpyAsync(m.cpu_x, m.mixed, tn * 4, cudaMemcpyDeviceToHost, m.cs);
            }
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the routed walk's download: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const int32_t* ids = m.ids_host.data();
            std::vector<int32_t> cnt((size_t) E, 0);
            for (size_t i = 0; i < tk; ++i) {
                if (ids[i] < 0 || ids[i] >= E) { err = "prefill: routed id out of range"; return false; }
                ++cnt[(size_t) ids[i]];
            }
            skip.assign((size_t) E, 0);
            for (int32_t e = 0; e < E; ++e) m.rprev_cnt[(size_t) (l * E + e)] = cnt[(size_t) e];   // the next read's prefetch
            std::vector<std::pair<int32_t, int32_t>> cand;
            int64_t n_routed = 0;
            for (int32_t e = 0; e < E; ++e) {
                if (rcode[(size_t) (l * E + e)] != 2) continue;
                if (m.ra_mark[(size_t) (l * E + e)]) { skip[(size_t) e] = 1; continue; }   // streamed already (the A run)
                if (cnt[(size_t) e] == 0) { skip[(size_t) e] = 1; continue; }
                ++n_routed;
                if (cpu_on && cnt[(size_t) e] <= cmaxt) cand.emplace_back(cnt[(size_t) e], e);
            }
            std::sort(cand.begin(), cand.end());
            const size_t take = std::min(cand.size(), (size_t) std::llround(cfrac * (double) n_routed));
            std::vector<char> on_cpu((size_t) E, 0);
            std::vector<const uint8_t*> cblob;
            for (size_t i = 0; i < take; ++i) {
                const int32_t e = cand[i].second;
                on_cpu[(size_t) e] = 1;
                skip[(size_t) e] = 1;
                cpu.push_back(e);
                cblob.push_back(m.src->blob_stable(l, e));
                cpu_rows += cand[i].first;
            }
            if (!m.ra_have[(size_t) l]) {   // no A run: the layer's entries start here
                seq_start[(size_t) l] = seq.size();
                P.pseq_start[(size_t) l] = P.pseq.size();
                m.ra_end[(size_t) l] = seq.size();
                m.ra_pend[(size_t) l] = P.pseq.size();
            }
            for (int32_t e = 0; e < E; ++e) {
                if (rcode[(size_t) (l * E + e)] != 2 || cnt[(size_t) e] == 0 || on_cpu[(size_t) e] ||
                    m.ra_mark[(size_t) (l * E + e)]) continue;
                const uint8_t* b = m.src->blob_stable(l, e);
                if (b == nullptr) { err = "prefill: expert source has no blob"; return false; }
                r_acc += P.ps_frac;
#if __has_include("strata/core/geometry_selected.hpp")
                if (owner != nullptr) r_acc = owner[(size_t) (l * E + e)] != owner_me_ ? 1.0 : 0.0;
#endif
                if (r_acc >= 1.0) {
                    r_acc -= 1.0;
                    P.pseq.push_back({(int32_t) l, e, b});
                    P.ps_flag[(size_t) (l * E + e)] = 1;
                } else {
                    seq.push_back({(int32_t) l, e, b, -1});
                }
            }
            seq_start[(size_t) l + 1] = seq.size();
            P.pseq_start[(size_t) l + 1] = P.pseq.size();
            // the next layer's A run: its experts the previous routed read sent at least STRATA_FUSED_PREFETCH tokens to
            // (default 0: off), streamed now, in id order, before that layer's routing is known
            static const int pf_min = [] { const char* v = std::getenv("STRATA_FUSED_PREFETCH"); return v ? std::max(0, std::atoi(v)) : 0; }();
            if (pf_min > 0 && l + 1 < LE && (size_t) (l + 1) < P.fh_layer.size() && P.fh_layer[(size_t) l + 1]) {
                const int64_t l1 = l + 1;
                for (int32_t e = 0; e < E; ++e) {
                    const size_t i = (size_t) (l1 * E + e);
                    if (rcode[i] != 2 || m.rprev_cnt[i] < pf_min) continue;
                    const uint8_t* b = m.src->blob_stable(l1, e);
                    if (b == nullptr) continue;
                    m.ra_mark[i] = 1;
                    r_acc += P.ps_frac;
#if __has_include("strata/core/geometry_selected.hpp")
                    if (owner != nullptr) r_acc = owner[i] != owner_me_ ? 1.0 : 0.0;
#endif
                    if (r_acc >= 1.0) {
                        r_acc -= 1.0;
                        P.pseq.push_back({(int32_t) l1, e, b});
                        P.ps_flag[i] = 1;
                    } else {
                        seq.push_back({(int32_t) l1, e, b, -1});
                    }
                }
                m.ra_have[(size_t) l1] = 1;
                m.ra_end[(size_t) l1] = seq.size();
                m.ra_pend[(size_t) l1] = P.pseq.size();
            }
            const size_t nl = (size_t) g.n_layers * (size_t) E;
            if (m.rflag_p.size() < nl) { m.rflag_p.assign(nl, 0); m.rflag_h.assign(nl, 0); }
            for (int32_t e = 0; e < E; ++e) {
                const size_t i = (size_t) (l * E + e);
                m.rflag_h[i] = P.ps_flag[i] ? 1 : 0;
                m.rflag_p[i] = (P.ps_flag[i] || on_cpu[(size_t) e]) ? 1 : 0;
            }
            cudaMemcpyAsync(P.flag_p + (size_t) l * NE, m.rflag_p.data() + (size_t) l * E, (size_t) E, cudaMemcpyHostToDevice, m.cs);
            {
                int pd = 0;
                cudaGetDevice(&pd);
                cudaSetDevice(P.dev);
                cudaMemcpyAsync(P.flag_h + (size_t) l * NE, m.rflag_h.data() + (size_t) l * E, (size_t) E, cudaMemcpyHostToDevice, P.s);
                p_issue_until(P.pk + (size_t) P.RP);
                cudaSetDevice(pd);
            }
            issue_until(consumed + (size_t) m.ring);
            if (cpu.empty()) return true;
            const bool as = r_async_on() && m.rsum_m != nullptr && m.rflag_m != nullptr && m.rsum_m_n >= tn;
            const uint32_t seq_v = as ? ++m.rseq : 0u;
            float* const out_sum = as ? m.rsum_m : m.rsum_h;
            uint32_t* const flag = as ? m.rflag_m : nullptr;
            fut = std::async(std::launch::async, [this, &m, cpu, cblob, l, T, tk, tn, out_sum, flag, seq_v, lay_ = &lay0]() -> bool {
                // the device waits for the flag: it is raised on every path, the result (false: an error) goes by the future
                struct Raise { uint32_t* f; uint32_t v; ~Raise() { if (f) { std::atomic_thread_fence(std::memory_order_seq_cst); __atomic_store_n(f, v, __ATOMIC_RELEASE); } } } raise{flag, seq_v};
                try {
                const auto t0 = std::chrono::steady_clock::now();
                const strata::kernels::cpu::NativeFmt& cf = lay_->fmt[(size_t) l];
                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                constexpr int MT = strata::kernels::cpu::MAXT;
                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                const int64_t E2 = m.g->n_expert;
                const int32_t* ids2 = m.ids_host.data();
                std::vector<int32_t> sel((size_t) E2, -1);
                for (size_t j = 0; j < cpu.size(); ++j) sel[(size_t) cpu[j]] = (int32_t) j;
                std::vector<std::vector<int32_t>> pairs(cpu.size());
                std::vector<char> need((size_t) T, 0);
                size_t rows = 0;
                for (size_t i = 0; i < tk; ++i)
                    if (sel[(size_t) ids2[i]] >= 0) {
                        pairs[(size_t) sel[(size_t) ids2[i]]].push_back((int32_t) i);
                        need[i / (size_t) K] = 1;
                        ++rows;
                    }
                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                for (int64_t t = 0; t < T; ++t) {
                    if (!need[(size_t) t]) continue;
                    if (q2) strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                    else strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * AB);
                }
                if (m.rrows.size() < rows * (size_t) N) m.rrows.resize(rows * (size_t) N);
                std::vector<int32_t> row_pair(rows);
                m.cpu_jobs.clear();
                size_t r = 0;
                for (size_t j = 0; j < cpu.size(); ++j) {
                    if (cblob[j] == nullptr) return false;
                    const std::vector<int32_t>& pl = pairs[j];
                    for (size_t a = 0; a < pl.size(); a += (size_t) MT) {
                        strata::kernels::cpu::ExpertJobMulti job;
                        job.blob = cblob[j];
                        job.nt = (int) std::min<size_t>((size_t) MT, pl.size() - a);
                        for (int q = 0; q < job.nt; ++q) {
                            const int32_t pi = pl[a + (size_t) q];
                            const size_t t = (size_t) pi / (size_t) K;
                            if (q2) job.act[q] = &m.cpu_actq[t];
                            else job.nact[q] = m.cpu_nact.data() + t * AB;
                            job.out[q] = m.rrows.data() + r * (size_t) N;
                            row_pair[r++] = pi;
                        }
                        m.cpu_jobs.push_back(job);
                    }
                }
                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                std::fill(out_sum, out_sum + tn, 0.0f);
                for (size_t q = 0; q < r; ++q) {
                    const int32_t pi = row_pair[q];
                    const float wv = m.rw_h[(size_t) pi];
                    float* dst = out_sum + ((size_t) pi / (size_t) K) * (size_t) N;
                    const float* src = m.rrows.data() + q * (size_t) N;
                    for (int64_t c = 0; c < N; ++c) dst[c] += wv * src[c];
                }
                m.cs_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
                } catch (...) { return false; }
            });
            return true;
        };
        // [claude] DP share: this path's share of layer l for the OTHER path's chunk (its request in the mailbox): the
        // activations, routing and weights in pieces of ds_th tokens over P2P, the share's experts from this path's
        // ring (held until both chunks used them), per-token FP16 sums into the requester's H once its own experts are
        // done.  block: wait for the request (else return when it is not there yet).  False: an abort or an error.
        auto ds_help_peer = [&](int64_t l, bool block) -> bool {
            if (ds_helped[(size_t) l]) return true;
            DpLink& L = *dp_link_;
            const int me = dp_index_, peer = 1 - dp_index_;
            DpLink::DsReq r;
            {
                std::unique_lock<std::mutex> lk(L.mu);
                if (block) L.cv.wait(lk, [&] { return L.abort || L.req[peer][(size_t) l].k >= 0; });
                if (L.abort) { err = "prefill DP: the other GPU's path stopped"; return false; }
                if (L.req[peer][(size_t) l].k < 0) return true;
                r = L.req[peer][(size_t) l];
            }
            const int pdev = dp_peer_->impl_->device;
            const cudaStream_t hs = m.ds_hs;
            cudaStreamWaitEvent(hs, L.ev_in[peer][(size_t) l], 0);
            const std::vector<size_t>& mine = ds_seq[(size_t) l];
            if (!mine.empty()) {   // one copy stream, in order: the share's last blob covers the others
                wait_issued(mine.back());
                cudaStreamWaitEvent(hs, m.copied[mine.back() % (size_t) m.ring], 0);
            }
            const auto& f = lay0.fmt[(size_t) l];
            const fused::NativeGeom ng = fused::native_geom(f);
            const int ne1 = (int) m.g->n_expert + 1;
            const size_t rb = fused::f16_on() ? (size_t) N * 2 : fused::act_bytes(1, N);   // one token's activations
            for (int64_t t0 = 0; t0 < r.T; t0 += m.ds_th) {
                const int64_t nt = std::min<int64_t>(m.ds_th, r.T - t0);
                if (cudaMemcpyPeerAsync(m.ds_xq, m.device, (const uint8_t*) r.xq + (size_t) t0 * rb, pdev, (size_t) nt * rb, hs) != cudaSuccess ||
                    cudaMemcpyPeerAsync(m.ds_ids, m.device, r.ids + t0 * K, pdev, (size_t) (nt * K) * 4, hs) != cudaSuccess ||
                    cudaMemcpyPeerAsync(m.ds_w, m.device, r.w + t0 * K, pdev, (size_t) (nt * K) * 4, hs) != cudaSuccess) {
                    err = std::string("prefill DP share: a copy between the cards: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                help_remap(m.ds_ids, m.ds_help + (size_t) l * m.g->n_expert, 1, m.ds_idr, nt * K, (int) m.g->n_expert, hs);
                fused::group(m.ds_idr, nt * K, (int) K, ne1, m.ds_gu, m.ds_slot, m.ds_src, hs);
                for (size_t j = 0; j < mine.size();) {   // batches of the share's experts in id order
                    fused::Batch b;
                    b.e0 = seq[mine[j]].e;
                    while (j < mine.size() && seq[mine[j]].e - b.e0 < fused::kMaxBatch) {
                        b.blob[seq[mine[j]].e - b.e0] = m.stage_dev[mine[j] % (size_t) m.ring];
                        ++j;
                    }
                    b.e1 = seq[mine[j - 1]].e + 1;
                    if (fused::f16_on())
                        fused::experts_native_f16(b, ng, ne1, nt * K, m.ds_gu, m.ds_xq, m.ds_src, m.ds_h, m.ds_dm, hs);
                    else
                        fused::experts_native(b, ng, ne1, nt * K, m.ds_gu, m.ds_xq, m.ds_src, m.ds_h, m.ds_dm, hs);
                }
                help_sum16(m.ds_dm, m.ds_slot, m.ds_w, m.ds_idr, (int) m.g->n_expert, m.ds_sum, nt, hs);
                if (t0 == 0) cudaStreamWaitEvent(hs, L.ev_pdone[peer][(size_t) l], 0);   // its H is free
                if (cudaMemcpyPeerAsync((uint8_t*) r.h + (size_t) t0 * N * 2, pdev, m.ds_sum, m.device, (size_t) nt * N * 2, hs) != cudaSuccess) {
                    err = std::string("prefill DP share: the sums' copy back: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (cudaEventRecord(L.ev_sum[me][(size_t) l], hs) != cudaSuccess) {
                err = std::string("prefill DP share: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(L.mu);
                L.sum_k[me][(size_t) l] = r.k;
            }
            L.cv.notify_all();
            ds_helped[(size_t) l] = 1;
            return true;
        };
        if (ps_on) {
            int pd = 0;
            cudaGetDevice(&pd);
            cudaSetDevice(m.pp->dev);
            p_issue_until((size_t) m.pp->RP);
            cudaSetDevice(pd);
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
        static const bool step_sync = [] { const char* e = std::getenv("STRATA_PF_STEP_SYNC"); return e && e[0] == '1'; }();
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = cudaStreamSynchronize(m.cs), b = cudaStreamSynchronize(m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        auto host_l0 = Clock::now();   // [claude] STRATA_PREFILL_TIMING=2: a layer whose host side took long
        for (int64_t l = LB; l < LE; ++l) {
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            if (pt.slow && l > LB) {
                static const double slow_h = [] { const char* e = std::getenv("STRATA_PREFILL_SLOW_MS"); return e ? std::atof(e) : 200.0; }();
                const double hm = ms_since(host_l0);
                if (hm > slow_h)
                    std::fprintf(stderr, "strata prefill slow host layer: device %d, chunk from %lld, layer %lld: %.0f ms\n",
                                 m.device, (long long) p0, (long long) (l - 1), hm);
            }
            host_l0 = Clock::now();
            if (l > LB) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", l - 1);
#if __has_include("strata/core/geometry_selected.hpp")
            if (tp && !tp_pause_here(l, err)) return false;
#endif
            core::progress_at("reading the prompt (batched): layer", l, p0);   // #251: a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            pt.layer = l; pt.p0 = p0; pt.dev = m.device;
            if (dp && dp_k > 0 && !dp_wait(l, dp_k, err)) return false;   // [claude] DP: chunk k-1's state of layer l
            if (l == std::max<int64_t>(LB, 1)) {   // the PLE rows, read from layer 1 on (a wait for the SSD read of the first chunk lands on "ple")
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
            }
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto t_ple = Clock::now();
                const strata::kernels::PleWeights& pw = PR.w;
                constexpr int64_t HD = strata::kernels::NG_HC_DIM;
                const uint64_t per_token = ple_batch_per_token(bf16x2(m.f16_io));   // [claude] loan-20261128 C2: the one formula
                const int64_t SB = std::min<int64_t>(To, (int64_t) (m.region_bytes / per_token));
                // [claude] TP prefill: this path's rows; the history conv runs in token order, so the second path's waits
                // for the first's history after its rows, and the first's next chunk for the second's
                for (int64_t s0 = 0; s0 < To; s0 += SB) {
                    const int64_t nb = std::min(SB, To - s0);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb * N / 2);
                    uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f((size_t) nb * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
#if STRATA_PF_POOL
                    // [claude] q4pf4-20261207: the value (N x N) and key (HD x N) projections as one BF16 WMMA GEMM over e16
                    // (strata_pf_hcdown_bf16: X read once; hipBLASLt ran them at ~3 TFLOPS, 25-30 ms a chunk); FP32 sums in
                    // another k order (rounding-level).  STRATA_PF_SKINNY=0: hipBLASLt.
                    static const bool ple_wmma = [] { const char* v = std::getenv("STRATA_PF_SKINNY"); return v == nullptr || v[0] != '0'; }();
                    if (ple_wmma && pw.key_bf16 != nullptr && e16_lo == nullptr && nb >= 64) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        if (!strata_pf_hcdown_bf16(e16, N, pw.value_bf16, pw.key_bf16, N, HD, val, key, nb, N, m.cs)) {
                            m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                        }
                    } else
#endif
                    {
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
                    } else {
                        to_f16(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
                    }
                    if (tp && s0 == 0) {
                        if (dp_index_ == 1 && !tp_take(1, kXPle, m.cs, err)) return false;
                        if (dp_index_ == 0 && tp_chunk_ > 0 && !tp_take(1, kXPle2, m.cs, err, tp_chunk_ - 1)) return false;
                    }
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + (o0 + s0) * D, val, PR.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                if (tp) {   // [claude] TP prefill: the history after this path's rows to the other path's PLE run
                    Prefill& Q = *dp_peer_;
                    core::PleRun& PRq = (!Q.impl_->ss->ple.ready() && Q.dp_foreign_ != nullptr && Q.dp_foreign_->ple.ready())
                                            ? Q.dp_foreign_->ple : Q.impl_->ss->ple;
                    const int x = dp_index_ == 0 ? kXPle : kXPle2;
                    if (!tp_send(1, x, PRq.hist, PR.hist, (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * 4, err) ||
                        !tp_post(1, x, err))
                        return false;
                }
                stats_.ms_ple += ms_since(t_ple);
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto t_ple = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, PR.hist, PR.w, po,
                                                   PR.scratch, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(PR.hist, m.ple_norm, m.cs);
                }
                stats_.ms_ple += ms_since(t_ple);
            }
            for (int half = 0; half < 2; ++half) {
                // ---- the hyper-connection read of this half
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
#if __has_include("strata/core/geometry_selected.hpp")
                core::WeightRef wd_l, wu_l, wi_l;   // [claude 12-28] the file's own codes are on the card: BF16 images for this half's matrix products
                wd = core::NativeDense::bf16_image(wd, wd_l, 0, m.cs); wu = core::NativeDense::bf16_image(wu, wu_l, 1, m.cs);
                wi = core::NativeDense::bf16_image(wi, wi_l, 2, m.cs);
#else
                core::WeightRef wd_l, wu_l;   // STRATA_GR_RDNA_Q8: BF16 images dequantized from the int8 copies
                if (wd->data == nullptr && wd->hc_r8 != nullptr) {
                    wd_l = *wd; wd_l.data = strata::kernels::rdna_r8_to_bf16((const int8_t*) wd->hc_r8, wd->ne1, wd->ne0, 0, m.cs); wd = &wd_l;
                }
                if (wu->data == nullptr && wu->hc_r8 != nullptr) {
                    wu_l = *wu;
                    wu_l.data = strata::kernels::rdna_r8_to_bf16((const int8_t*) wu->hc_r8, wu->ne1, wu->ne0, 1, m.cs);
                    wu = &wu_l;
                }
#endif
                // STRATA_HC_Q8 without a bf16 copy: this path's GEMMs read bf16, so the matrices are dequantized per half
                core::WeightRef wd_q8, wu_q8;
                if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
                    wd_q8 = *wd; wu_q8 = *wu;
                    wd_q8.data = core::NativeDense::hc_bf16_view(*wd, m.cs, 0, 0);
                    wu_q8.data = core::NativeDense::hc_bf16_view(*wu, m.cs, 1, 0);
                    if (!wd_q8.data || !wu_q8.data) { err = "prefill: the Q8_0 hyper-connection projections could not be dequantized"; return false; }
                    wd = &wd_q8; wu = &wu_q8;
                }
                if (tp) cudaStreamWaitEvent(cs, m.tp_done, 0);   // [claude] TP prefill: this GPU's last copies have read their buffers
                pt.mark(kPfHc, cs);
                // the xn16 token stride of this chunk (the writers of both halves and of the fused write-backs use it)
                const int64_t ldx = hc_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) && !gr_unfused() &&
                                            !m.xn16_lo ? D + XN_PAD : D;
                const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;   // xn16 holds FP16 (its writers and readers below)
                // [claude] TP prefill: the hyper-connection read on this path's rows only (o0, To; the whole chunk otherwise)
                float* const R_o = m.R + o0 * D;
                float* const grs_o = m.grs + o0 * HC;
                uint16_t* const xn16_o = m.xn16 + o0 * ldx;
                uint16_t* const xn16lo_o = m.xn16_lo ? m.xn16_lo + o0 * ldx : nullptr;
                float* const lo_o = m.lo + o0 * LR;
                uint16_t* const lo16_o = m.lo16 + o0 * LR;
                uint16_t* const lo16lo_o = m.lo16_lo ? m.lo16_lo + o0 * LR : nullptr;
                float* const inj_o = m.inj + o0 * HC;
                float* const gated_o = m.gated ? m.gated + o0 * N : nullptr;   // ([claude] STRATA_PF_NO_GATED: none)
                float* const mixed_o = m.mixed + o0 * N;
                uint16_t* const mixedbf_o = m.mixed_bf + o0 * N;
                uint16_t* const mixedh_o = m.mixed_h ? m.mixed_h + o0 * N : nullptr;
                uint16_t* const mixedbflo_o = m.mixed_bf_lo ? m.mixed_bf_lo + o0 * N : nullptr;
                if (gr_unfused()) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                else if (!normed) gr_norm_rs(R_o, (const float*) wn->data, EPS, grs_o, xn16_o, To, m.cs, xn16lo_o, ldx, xf16);
                normed = false;
                bool hcd = false;
                bool hdown = false;
                if (wd->q8_scale == nullptr && ldx != D && !pf_hcdown()) {   // not with STRATA_HC_REQ8's int8 rows   // STRATA_HCD_EXACT: the exact-order down kernel when hipBLASLt would take 1176 / 1177
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(xn16_o, ldx, (const uint16_t*) wd->data, lo_o, To, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(xn16_o, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, lo_o, inj_o, To, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, xn16_o, lo_o, To, sd, err, 0, xn16lo_o, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                gr_silu(lo_o, lo16_o, To, m.cs, lo16lo_o);
                bool upmixed = false;
                if (wu->q8_scale == nullptr && hc_upmix() && T >= std::max(pf_switch_min_t(), hc_upmix_min_t()) && !gr_unfused() && !m.lo16_lo && !m.mixed_bf_lo &&
                    wu->kind == core::WeightKind::Bf16InF32 && wu->data && wu->ne0 == LR && wu->ne1 == D) {
                    static int checks = [] { const char* e = std::getenv("STRATA_HC_UPMIX_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0 && !tp && m.gated_rows >= T) {   // the default pair first, kept for the comparison
                        --checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
                        cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(lo16_o, (const uint16_t*) wu->data, R_o, grs_o, (const float*) wn->data,
                                           mixed_o, mixedbf_o, mixedh_o, To, m.cs);
                    }
                }
                if (!upmixed && (o0 + To) * D > m.gated_rows * D) {   // [claude] STRATA_PF_NO_GATED: the fused read was expected
                    err = "prefill: the hyper-connection up projection of layer " + std::to_string((long long) l) +
                          " cannot take the fused read (STRATA_HC_UPMIX), and STRATA_PF_NO_GATED=1 left out its buffer";
                    return false;
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, lo16_o, gated_o, To, su, err, 0, lo16lo_o, 0, m.cs)) return false;
                if (!hcd && !bf16_proj(m.gemm, wi, xn16_o, inj_o, To, si, err, 0, xn16lo_o, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                if (upmixed) {
                } else if (gr_unfused()) {
                    gr_mix(m.xn, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                } else {
                    gr_mix_r(R_o, grs_o, (const float*) wn->data, gated_o, mixed_o, mixedbf_o, To, m.cs, mixedh_o,
                             mixedbflo_o);
                }

                if (wd_q8.data) {   // the HC GEMMs that read the scratch are enqueued: the next user waits for them
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
#if defined(STRATA_HAVE_DFLASH2)
                // --draft-tap block-input: this layer's attention input (`mixed`, one stream, written just above) is the tap of target id l - 1
                if (tap_block_ && half == 0 && tap_rows > 0 && tap_slot[(size_t) l] >= 0)
                    strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_layers_.size() * N, N,
                                                  1, (int) tap_rows, m.cs);
#endif
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
#if __has_include("strata/core/geometry_selected.hpp")
                    core::WeightRef wa_l, wb_l;
                    wa = core::NativeDense::bf16_image(wa, wa_l, 3, m.cs); wb = core::NativeDense::bf16_image(wb, wb_l, 4, m.cs);
#endif
                    pt.mark(kPfGdn, cs);
                    core::SessionState& gs = ((dp || tp) && dp_foreign_ != nullptr && !owns_gdn(ss, gdn_index)) ? *dp_foreign_ : ss;
                    float* state = STRATA_GDN_FLAT(gs) + (size_t) (gdn_index - gs.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    if (tp) {
                        // [claude] TP prefill: this GPU's GDN head half over every token of the chunk.  Its rows' a/b gates
                        // (every head) and FP16 input go to the other GPU while its rows' in-projection runs, then the
                        // other's rows; the conv, the recurrence and the out norm of the half; the half's outputs for the
                        // other GPU's rows go there (the recurrence in two token ranges: the first is the first GPU's rows,
                        // which the second GPU sends while it runs the rest), the other half's for this GPU's rows come
                        // here, and the out-projection runs on this GPU's rows with every head's input (one card's GEMM)
                        const int r = dp_index_;
                        Impl& pm = *dp_peer_->impl_;
                        constexpr int64_t SH = TpGdn::kBlk / TpGdn::HKH, HKH = TpGdn::HKH, CQ = TpGdn::C;   // head size, k-heads a half, the qkv channels (run_impl's C is the chunk); [claude] tpq4: 128 / 8 / 10240 Flash-Next, 128 / 8 / 8192 q4_lite
                        static_assert(!strata::core::kFlashNextShape || (SH == 128 && HKH == 8 && CQ == 10240), "Flash-Next's TP GDN numbers");
                        // [claude] l2-20261129: the interleaved layout's locals (LoanShape): qkv / hbuf and z / y share an allocation,
                        // card 0 at +0 / +kGdnIlCols, card 1 at +kGdnIlCols / +0 - each card's columns land in the other's gaps
                        static_assert(HKH * SH == kGdnIlCols, "the interleave offset is a head half's column block");
                        float* const qkv_o = m.gdn_il ? m.qkv + (r == 0 ? 0 : kGdnIlCols) : m.qkv;
                        float* const hb_o = m.gdn_il ? m.qkv + (r == 0 ? kGdnIlCols : 0) : m.hbuf;
                        float* const z_o = m.gdn_il ? m.z + (r == 0 ? 0 : kGdnIlCols) : m.z;
                        float* const y_o = m.gdn_il ? m.z + (r == 0 ? kGdnIlCols : 0) : m.y;
                        // [claude] q4tpidle P4 (review-fable-tpidle 2): this GPU's FP16 input rows go out FIRST, in two halves
                        // with a post after the first, then the a/b projections and their rows; the receiver in-projects the
                        // other GPU's first half as soon as it lands, then (after the full post) the a/b rows and the second
                        // half.  Row pieces of the same GEMMs (hip_pf_gemm_rows: bit-identical).  STRATA_TEST_TPIDLE_P4=0:
                        // the a/b projections first and one take before all the other GPU's rows (the earlier order).
                        static const bool p4 = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P4");
#if STRATA_PF_POOL   // [claude] q4pf3: off by default on q4_lite (the row pieces' smaller GEMMs cost more than the hidden
                     // transfer: 16K / 32K +1.5 / +3% with P3 and P4 off; =1 turns it on)
                            return v != nullptr && v[0] != '0';
#else
                            return v == nullptr || v[0] != '0';
#endif
                        }();
                        auto half_of = [&](int64_t rows) -> int64_t { return (p4 && rows >= 256) ? rows / 2 / 32 * 32 : 0; };
                        const int64_t hs = half_of(To), hp = half_of(Tp);   // this GPU's split of its rows / the other's of its own
                        if (p4) {
                            if (hs > 0 && (!tp_send(l, kXGin, pm.mixed_h + o0 * N, mixedh_o, (size_t) (hs * N) * 2, err) || !tp_post(l, kXGi0, err))) return false;
                            if (!tp_send(l, kXGin, pm.mixed_h + (o0 + hs) * N, mixedh_o + hs * N, (size_t) ((To - hs) * N) * 2, err)) return false;
                        }
#if STRATA_PF_POOL
                        if (!skinny_proj(m.gemm, wa, wb, mixedbf_o, mixedbflo_o, m.ab + o0 * 2 * HV, 2 * HV, HV, To, N, m.cs))
#endif
                        {
                        if (!bf16_proj(m.gemm, wa, mixedbf_o, m.ab + o0 * 2 * HV, To, v.name("ssm_alpha.weight"), err, 2 * HV, mixedbflo_o)) return false;
                        if (!bf16_proj(m.gemm, wb, mixedbf_o, m.ab + o0 * 2 * HV + HV, To, v.name("ssm_beta.weight"), err, 2 * HV, mixedbflo_o)) return false;
                        }
                        if ((!p4 && !tp_send(l, kXGin, pm.mixed_h + o0 * N, mixedh_o, (size_t) (To * N) * 2, err)) ||
                            !tp_send(l, kXGin, pm.tp_in_ab, m.ab + o0 * 2 * HV, (size_t) (To * 2 * HV) * 4, err) ||
                            !tp_post(l, kXGin, err))
                            return false;
                        auto inproj = [&](int64_t t0, int64_t nt) -> bool {
                            const uint16_t* X = m.mixed_h + t0 * N;
                            // qkv channels: q heads [8r, 8r + 8), k heads 16 + the same, v heads 32 + [16 j + 8 r, + 8) (j < R:
                            // [claude] tpq4: R = HV / HK, 3 Flash-Next = {8r, 16+8r, 32+8r, 48+8r, 64+8r} x 128, 2 q4_lite)
                            const auto qr = TpGdn::qkv_starts(r);
                            for (const int64_t r0 : qr)
                                if (!native_rows(m.gemm, wqkv, X, qkv_o + t0 * CQ, nt, r0, HKH * SH, CQ, v.name("attn_qkv.weight"), err)) return false;
                            const auto zr = TpGdn::z_starts(r);   // {8r, 16+8r, 32+8r} x 128 Flash-Next, {8r, 16+8r} x 128 q4_lite
                            for (const int64_t r0 : zr)
                                if (!native_rows(m.gemm, wg, X, z_o + t0 * ZV, nt, r0, HKH * SH, ZV, v.name("attn_gate.weight"), err)) return false;
                            return true;
                        };
                        if (!inproj(o0, To)) return false;
                        if (hp > 0) {
                            if (!tp_take(l, kXGi0, m.cs, err)) return false;
                            if (!inproj(po0, hp)) return false;
                        }
                        if (!tp_take(l, kXGin, m.cs, err)) return false;
                        if (cudaMemcpyAsync(m.ab + po0 * 2 * HV, m.tp_in_ab, (size_t) (Tp * 2 * HV) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                            err = "prefill TP: the a/b rows"; return false;
                        }
                        if (!inproj(po0 + hp, Tp - hp)) return false;
                        pt.mark(kPfGdnConv, cs);
                        gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                        if (!gdn_conv_tp(conv, qkv_o, (const float*) wc->data, hb_o, T, EPS, r, m.cs)) {
                            err = "prefill TP: the GDN conv's head half did not run"; return false;
                        }
                        pt.mark(kPfGdnRec, cs);
                        const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                        const int64_t ly = ld_y > 0 ? ld_y : ZV;
                        auto rec = [&](int64_t t0, int64_t nt) -> bool {
                            if (gdn_recurrence_tp(state, hb_o + t0 * CQ, m.gate + t0 * HV, m.beta + t0 * HV, z_o + t0 * ZV,
                                                  (const float*) wnm->data, EPS, y_o + t0 * ZV, m.y_h + t0 * ly, nt, m.cs, ld_y, r))
                                return true;
                            err = "prefill TP: the GDN recurrence's head half did not run";
                            return false;
                        };
                        // the half's outputs of one token range for the other GPU, in sub-ranges of STRATA_TP_PREFILL_PIPE
                        // tokens (default 1024, on the 32-token grid): each is packed and sent as soon as the recurrence
                        // has it, so only the last one's copy is exposed (the recurrence in more calls: the same chunks, bits)
                        static const int64_t pipe_t = [] { const char* v = std::getenv("STRATA_TP_PREFILL_PIPE"); return std::max<int64_t>(256, v ? std::atoll(v) : 1024) / 32 * 32; }();
                        // [claude] q4tpidle P3 (review-fable-tpidle 2): the half's outputs for the other GPU's rows are posted
                        // in up to 4 pieces (on the pipe sub-range grid, the same sends), and the receiver takes, unpacks and
                        // out-projects each piece as it lands - the out-projection of the first pieces hides the last one's
                        // transfer.  Row pieces of the same GEMM (pfg kernels: a row's K order does not depend on M; every
                        // piece >= 64 rows): the same bits (tests/hip/pf_gemm_rows.cpp).  STRATA_TEST_TPIDLE_P3=0: one post.
                        static const bool p3 = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P3");
#if STRATA_PF_POOL   // [claude] q4pf3: off by default on q4_lite (the row pieces' smaller GEMMs cost more than the hidden
                     // transfer: 16K / 32K +1.5 / +3% with P3 and P4 off; =1 turns it on)
                            return v != nullptr && v[0] != '0';
#else
                            return v == nullptr || v[0] != '0';
#endif
                        }();
                        // the piece ends of a range of nt rows: the first sub-range end at or past nt (j + 1) / 4 (deduplicated)
                        auto piece_ends = [&](int64_t nt) {
                            std::vector<int64_t> ends;
                            const int np = (p3 && nt >= 4 * pipe_t) ? 4 : 1;
                            int64_t j = 1;
                            for (int64_t s0 = 0; s0 < nt;) {
                                const int64_t sn = (nt - s0 <= pipe_t + pipe_t / 2) ? nt - s0 : pipe_t;
                                s0 += sn;
                                if (s0 == nt) { ends.push_back(nt); break; }
                                if (j < np && s0 * np >= nt * j) { ends.push_back(s0); while (j < np && s0 * np >= nt * j) ++j; }
                            }
                            return ends;
                        };
                        auto rec_send = [&](int64_t t0, int64_t nt, bool send) -> bool {
                            const std::vector<int64_t> ends = send ? piece_ends(nt) : std::vector<int64_t>{};
                            size_t pc = 0;
                            for (int64_t s0 = 0; s0 < nt;) {
                                const int64_t sn = (nt - s0 <= pipe_t + pipe_t / 2) ? nt - s0 : pipe_t;
                                if (!rec(t0 + s0, sn)) return false;
                                if (send) {
                                    tp_y16_pack(m.y_h + (t0 + s0) * ly, ly, sn, r, m.tp_out + s0 * (ZV / 2), m.cs);
                                    if (!tp_send(l, kXGout, pm.tp_in_y + s0 * (ZV / 2), m.tp_out + s0 * (ZV / 2), (size_t) (sn * (ZV / 2)) * 2, err)) return false;
                                    if (pc + 1 < ends.size() && s0 + sn == ends[pc]) {
                                        if (!tp_post(l, kXGp0 + (int) pc, err)) return false;
                                        ++pc;
                                    }
                                }
                                s0 += sn;
                            }
                            return !send || tp_post(l, kXGout, err);
                        };
                        if (!rec_send(0, tsplit, r == 1)) return false;
                        if (!rec_send(tsplit, T - tsplit, r == 0)) return false;
                        {
                            const std::vector<int64_t> ends = piece_ends(To);   // the other GPU's pieces of this GPU's rows
                            int64_t b0 = 0;
                            for (size_t pc = 0; pc < ends.size(); ++pc) {
                                if (!tp_take(l, pc + 1 < ends.size() ? kXGp0 + (int) pc : kXGout, m.cs, err)) return false;
                                const int64_t nr = ends[pc] - b0;
                                tp_y16_unpack(m.tp_in_y + b0 * (ZV / 2), nr, 1 - r, m.y_h + (o0 + b0) * ly, ly, m.cs);
                                if (pc == 0) pt.mark(kPfGdnOut, cs);
                                if (!native_proj(m.gemm, wo, m.y_h + (o0 + b0) * ly, m.bo + (o0 + b0) * N, nr, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                                b0 = ends[pc];
                            }
                        }
                        ++gdn_index;
                    } else {
                    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
                    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
#if STRATA_PF_POOL
                    if (!skinny_proj(m.gemm, wa, wb, m.mixed_bf, m.mixed_bf_lo, m.ab, 2 * HV, HV, T, N, m.cs))
#endif
                    {
                    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                    }
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
                    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs);
                    pt.mark(kPfGdnRec, cs);
                    const int64_t ld_y = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, m.cs,
                                   ld_y);
                    pt.mark(kPfGdnOut, cs);
                    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err, 0, ld_y)) return false;
                    ++gdn_index;
                    }   // [claude] (TP prefill: else)
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const core::QsaState& st = ((dp || tp) && dp_foreign_ != nullptr && !owns_qsa(ss, qsa_index))
                                                   ? dp_foreign_->qsa_states[qsa_index] : ss.qsa_states[qsa_index];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    if (tp) {
                    // [claude] TP prefill: this GPU's rows' K, V and indexer keys first - they go to the other GPU while
                    // its queries are projected and prepared - then the other GPU's rows of them land here
                    const bool own_l = owns_qsa(ss, qsa_index);
                    Impl& pm = *dp_peer_->impl_;
                    const size_t thp = tp_half_rows((size_t) pm.T), thm = tp_half_rows((size_t) m.T);
                    if (!native_proj(m.gemm, wk, mixedh_o, m.Kc + o0 * 512, To, v.name("attn_k.weight"), err)) return false;
                    if (!native_proj(m.gemm, wv, mixedh_o, m.Vc + o0 * 512, To, v.name("attn_v.weight"), err)) return false;
                    pt.mark(kPfQsaIdxProj, cs);
                    if (!bf16_proj(m.gemm, wik, mixedbf_o, m.idx_raw + o0 * 128, To, v.name("indexer.k_proj.weight"), err, 0, mixedbflo_o)) return false;
                    pt.mark(kPfQsaNorm, cs);
                    rms_rows(m.Kc + o0 * 512, (const float*) wkn->data, To * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc + o0 * 512, To, 2, 256, 512, p0 + o0, strata::kernels::rope_scaling(), m.cs);
                    if (!tp_send(l, kXQkv, pm.tp_in_qkv, m.Kc + o0 * 512, (size_t) (To * 512) * 4, err) ||
                        !tp_send(l, kXQkv, pm.tp_in_qkv + thp * 512, m.Vc + o0 * 512, (size_t) (To * 512) * 4, err) ||
                        !tp_send(l, kXQkv, pm.tp_in_qkv + thp * 1024, m.idx_raw + o0 * 128, (size_t) (To * 128) * 4, err) ||
                        !tp_post(l, kXQkv, err))
                        return false;
                    pt.mark(kPfQsaQ, cs);
                    // [claude] loan-20261128: a compact layout's Qf holds this path's rows from its first row (F4: a local pointer)
                    if (m.qf_own && To > m.qf_rows) { err = "prefill TP: Qf holds fewer rows than this path's"; return false; }
                    float* const Qf_o = m.qf_own ? m.Qf : m.Qf + o0 * kQFull;
                    // [claude] l2-20261129: q / q_idx / attn / attn_h / sel_ids hold this path's rows from its first row (qr_own);
                    // every TP site addresses them at rows [o0, o0 + To): x_o is row o0, row t0 is x_o + (t0 - o0) x stride
                    const int64_t qb = m.qr_own ? 0 : o0;
                    float* const q_o = m.q + qb * ZV;
                    float* const qi_o = m.q_idx + qb * 512;
                    float* const at_o = m.attn + qb * ZV;
                    int32_t* const si_o = m.sel_ids + qb * m.cap;
                    if (!native_proj(m.gemm, wq, mixedh_o, Qf_o, To, v.name("attn_q.weight"), err)) return false;
                    if (!bf16_proj(m.gemm, wiq, mixedbf_o, qi_o, To, v.name("indexer.q_proj.weight"), err, 0, mixedbflo_o)) return false;
                    split_q(Qf_o, q_o, To, m.cs);
                    rms_rows(q_o, (const float*) wqn->data, To * kNHead, 256, 256, EPS, m.cs);
                    rope(q_o, To, kNHead, kHeadDim, kQW, p0 + o0, strata::kernels::rope_scaling(), m.cs);
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(q_o, To * kNHead, m.cs);
                    rms_rows(qi_o, (const float*) wiqn->data, To * 4, 128, 128, EPS, m.cs);
                    rope(qi_o, To, 4, 128, 512, p0 + o0, strata::kernels::rope_scaling(), m.cs);
                    if (!tp_take(l, kXQkv, m.cs, err)) return false;
                    if (cudaMemcpyAsync(m.Kc + po0 * 512, m.tp_in_qkv, (size_t) (Tp * 512) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess ||
                        cudaMemcpyAsync(m.Vc + po0 * 512, m.tp_in_qkv + thm * 512, (size_t) (Tp * 512) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess ||
                        cudaMemcpyAsync(m.idx_raw + po0 * 128, m.tp_in_qkv + thm * 1024, (size_t) (Tp * 128) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                        err = "prefill TP: the K/V rows"; return false;
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
#if __has_include("strata/core/geometry_selected.hpp")
                    if (staged && !ensure_stage(m, st, s, (std::max<int64_t>(kv_reach_, p0 + T) + s.page_size - 1) / s.page_size, err)) return false;
#endif
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qsa_index) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    pt.mark(kPfQsaAppend, cs);   // [claude] the append (+ host copy) and the queries' split / norm / rope
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: never.
#if defined(STRATA_USE_HIP)
                    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
                    constexpr bool kv_host_dma = false;
#endif
                    const bool host_by_dma = staged && kv_host_dma && own_l;   // [claude] TP: the layer's owner writes the host copy
                    const strata::kernels::KvHostPools* host_w = host_by_dma || !own_l ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present() && own_l;
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr STRATA_PF_HEAD_STRIDE(st));
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);

                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
#if __has_include("strata/core/geometry_selected.hpp")
                    ib.key_page = core::qsa_key_table(st);   // [claude 12-27] a view of the shared pool
#endif
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);
#if __has_include("strata/core/geometry_selected.hpp")
                    for (int64_t t0 = o0, nb = 0; t0 < o0 + To; t0 += nb) {   // [claude] q4ctx: past the row budget, fewer queries per batch
                        nb = std::min(m.sel_batch, o0 + To - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                          strata::kernels::kStepNBid)] + 1;
                        int64_t rows = m.max_blocks;   // the scores' row stride: the budget, or this batch's reach past it
                        if (active + 1 > rows) {
                            rows = active + 1;
                            nb = std::min(nb, std::max<int64_t>(1, m.sel_batch * m.max_blocks / rows));
                            active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                      strata::kernels::kStepNBid)] + 1;
                        }
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        // [claude] qsa-wmma: long calls on gfx1100 - the exact pre-filter (the same ids, qsa_select.hpp)
                        if (old_sel || !strata::kernels::qsa_block_select_prefilter(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512,
                                                                                    steps0, nb, rows, m.cap, s, m.sel_scores,
                                                                                    si_o + (t0 - o0) * m.cap, m.cs, active, ib.key_page)) {
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512,
                                                                             steps0, nb, rows, s, m.sel_scores,
                                                                             m.cs, active, ib.key_page)) {
                            if (ib.key_page != nullptr) { err = "prefill: only the WMMA scorer reads the shared K/V pool's block keys (STRATA_SELECT_WMMA=1)"; return false; }
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512, steps0, nb,
                                                              rows, s, m.sel_scores, m.cs, active);
                        }
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, rows, m.cap, s,
                                                        si_o + (t0 - o0) * m.cap, m.cs, active);
                        }
                        if (ib.key_page == nullptr) strata::kernels::qsa_selrec(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512, steps0, nb, rows, m.cap,
                                                    si_o + (t0 - o0) * m.cap, active, m.cs);   // [claude] qsa-wmma: env-gated
                    }
#else
                    for (int64_t t0 = o0; t0 < o0 + To; t0 += m.sel_batch) {   // [claude] TP: this GPU's queries
                        const int64_t nb = std::min(m.sel_batch, o0 + To - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, qi_o + (t0 - o0) * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        si_o + (t0 - o0) * m.cap, m.cs, active);
                    }
#endif
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    if (old_attn || !strata::kernels::qsa_prompt_attn_batch(q_o, pools, si_o,
                                                                            m.steps_dev + o0 * strata::kernels::kStepCount, m.cap, s,
                                                                            at_o, To, m.cs))
                        for (int64_t t0 = o0; t0 < o0 + To; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, o0 + To - t0);
                            strata::kernels::qsa_decode_attn_batch(q_o + (t0 - o0) * ZV, pools, si_o + (t0 - o0) * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, at_o + (t0 - o0) * ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(at_o, To * kNHead, m.cs);
                    pt.mark(kPfQsaOut, cs);
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    const int64_t la = ld_a > 0 ? ld_a : ZV;
                    uint16_t* const ah_o = m.attn_h + qb * la;
                    gate_attn(at_o, Qf_o, ah_o, To, m.cs, ld_a);
                    if (!native_proj(m.gemm, wo, ah_o, m.bo + o0 * N, To, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                    } else {   // [claude] (TP prefill: the one-card read below)
                    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
                    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
                    pt.mark(kPfQsaQ, cs);
                    if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err)) return false;
                    pt.mark(kPfQsaIdxProj, cs);
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    pt.mark(kPfQsaNorm, cs);
                    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
                    rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), m.cs);
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = st.kv_mode == 1;
#if __has_include("strata/core/geometry_selected.hpp")
                    if (staged && !ensure_stage(m, st, s, (std::max<int64_t>(kv_reach_, p0 + T) + s.page_size - 1) / s.page_size, err)) return false;
#endif
                    if (staged) {
                        pt.mark(kPfKvStage, cs);
                        if (kv_pending == qsa_index) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    pt.mark(kPfQsaAppend, cs);   // [claude] the append (+ host copy) and the queries' split / norm / rope
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: never.
#if defined(STRATA_USE_HIP)
                    static const bool kv_host_dma = [] { const char* e = std::getenv("STRATA_KV_HOST_DMA"); return e && e[0] == '1'; }();
#else
                    constexpr bool kv_host_dma = false;
#endif
                    const bool host_by_dma = staged && kv_host_dma;
                    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
                    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
                        const bool mirror = st.host.present();
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
                    } else {
                        if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_w, staged ? &m.stage : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_w, staged ? &m.stage : nullptr STRATA_PF_HEAD_STRIDE(st));
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                                (p0 + T + s.page_size - 1) / s.page_size, s, m.cs);
                    }
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    split_q(m.Qf, m.q, T, m.cs);
                    rms_rows(m.q, (const float*) wqn->data, T * kNHead, 256, 256, EPS, m.cs);
                    rope(m.q, T, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), m.cs);
                    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, m.cs);
                    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
                    rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), m.cs);
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
#if __has_include("strata/core/geometry_selected.hpp")
                    ib.key_page = core::qsa_key_table(st);   // [claude 12-27] a view of the shared pool
#endif
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended). STRATA_INDEXER_PER_TOKEN=1: the old
                    try {
                        static const bool per_token = std::getenv("STRATA_INDEXER_PER_TOKEN") != nullptr;
                        if (!per_token) {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), m.cs);
                        }
                        for (int64_t t = 0; per_token && t < T; ++t) {
                            const int32_t* step_t = m.steps_dev + t * strata::kernels::kStepCount;
                            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * 128, step_t + strata::kernels::kStepPos, 0,
                                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                                       strata::kernels::rope_scaling(), m.cs);
                        }
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    pt.mark(kPfQsaSel, cs);
#if __has_include("strata/core/geometry_selected.hpp")
                    for (int64_t t0 = 0, nb = 0; t0 < T; t0 += nb) {   // [claude] q4ctx: past the row budget, fewer queries per batch
                        nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                          strata::kernels::kStepNBid)] + 1;
                        int64_t rows = m.max_blocks;   // the scores' row stride: the budget, or this batch's reach past it
                        if (active + 1 > rows) {
                            rows = active + 1;
                            nb = std::min(nb, std::max<int64_t>(1, m.sel_batch * m.max_blocks / rows));
                            active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                      strata::kernels::kStepNBid)] + 1;
                        }
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        // [claude] qsa-wmma: long calls on gfx1100 - the exact pre-filter (the same ids, qsa_select.hpp)
                        if (old_sel || !strata::kernels::qsa_block_select_prefilter(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                                    steps0, nb, rows, m.cap, s, m.sel_scores,
                                                                                    m.sel_ids + t0 * m.cap, m.cs, active, ib.key_page)) {
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, rows, s, m.sel_scores,
                                                                             m.cs, active, ib.key_page)) {
                            if (ib.key_page != nullptr) { err = "prefill: only the WMMA scorer reads the shared K/V pool's block keys (STRATA_SELECT_WMMA=1)"; return false; }
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              rows, s, m.sel_scores, m.cs, active);
                        }
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, rows, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                        }
                        if (ib.key_page == nullptr) strata::kernels::qsa_selrec(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb, rows, m.cap,
                                                    m.sel_ids + t0 * m.cap, active, m.cs);   // [claude] qsa-wmma: env-gated
                    }
#else
                    for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                        const int64_t nb = std::min(m.sel_batch, T - t0);
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                        // STRATA_SELECT_OLD=1: the warp kernel
                        static const bool old_sel = std::getenv("STRATA_SELECT_OLD") != nullptr;
                        if (old_sel || !strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512,
                                                                             steps0, nb, m.max_blocks, s, m.sel_scores,
                                                                             m.cs, active))
                            strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs, active);
                        strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                        m.sel_ids + t0 * m.cap, m.cs, active);
                    }
#endif
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = std::getenv("STRATA_SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (cudaMalloc((void**) &pooled16, (size_t) rows * s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &dead16, (size_t) s.idx_dim * 4) != cudaSuccess ||
                             cudaMalloc((void**) &ids16, (size_t) (m.T * m.cap) * 4) != cudaSuccess)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (static const char* dump = std::getenv("STRATA_QSA_DUMP"); dump != nullptr) {
                        static const long long last = std::getenv("STRATA_QSA_DUMP_LAST")
                                                          ? std::atoll(std::getenv("STRATA_QSA_DUMP_LAST")) : 4096;
                        static const int only = std::getenv("STRATA_QSA_DUMP_LAYER") ? std::atoi(std::getenv("STRATA_QSA_DUMP_LAYER")) : -1;
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                if (std::getenv("STRATA_QSA_DUMP_STEPS")) {
                                    std::vector<int32_t> sv((size_t) (T * strata::kernels::kStepCount));
                                    cudaMemcpy(sv.data(), m.steps_dev, sv.size() * 4, cudaMemcpyDeviceToHost);
                                    std::fwrite(sv.data(), 4, sv.size(), f);
                                }
                                std::fclose(f);
                            }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    static const bool old_attn = std::getenv("STRATA_PROMPT_ATTN_OLD") != nullptr;
                    if (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                            m.attn, T, m.cs))
                        for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                            const int64_t nb = std::min(m.attn_batch, T - t0);
                            strata::kernels::qsa_decode_attn_batch(m.q + t0 * ZV, pools, m.sel_ids + t0 * m.cap,
                                                                   m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                   s, m.attn_scratch, m.attn + t0 * ZV, nb, m.cs);
                        }
                    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, m.cs);
                    pt.mark(kPfQsaOut, cs);
                    const int64_t ld_a = pf_pad() && T >= std::max<int64_t>(pf_switch_min_t(), 64) ? ZV + ZV_PAD : 0;
                    gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                    }
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    if (tp) {
                        // [claude] TP prefill: this GPU's rows are routed here; their expert input, ids and weights go to the
                        // other GPU while this GPU's rows' shared expert runs.  Then every token's pairs are grouped with the
                        // other GPU's experts on the dummy expert, this GPU computes its experts (its cache's, and its share
                        // of the rest streamed into its ring) for every token, sends its FP16 sums of the other GPU's tokens
                        // there, and combines its own tokens with the other GPU's sums (the stage help's pair of kernels)
                        Impl& pm = *dp_peer_->impl_;
                        const int64_t NEx = m.g->n_expert;
                        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                        const auto& f = lay.fmt[(size_t) l];
                        // [claude] q4tpidle P5 (review-fable-tpidle 2): the expert input rows (the largest part of the MoE
                        // input exchange, 84 MB at 32K) are converted and sent BEFORE the router, so their copy crosses the
                        // link while the router GEMM and the routing run; ids / weights follow on the same copy stream and
                        // the one post after them is unchanged.  Same kernels on the same inputs.  STRATA_TEST_TPIDLE_P5=0:
                        // the conversion and the send after the routing (the earlier order).
                        static const bool p5 = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P5"); return v == nullptr || v[0] != '0'; }();
                        const size_t rb = fused::f16_on() ? (size_t) N * 2 : fused::act_bytes(1, N);   // one token's input
                        uint8_t* const Xq8 = static_cast<uint8_t*>(m.Xq);
                        const size_t thp = tp_half_rows((size_t) pm.T), thm = tp_half_rows((size_t) m.T);
                        auto send_x = [&]() -> bool {
                            if (fused::f16_on()) fused::act_f16(mixed_o, To, N, Xq8 + o0 * rb, m.cs);
                            else fused::quantize_act_native(mixed_o, To, N, Xq8 + o0 * rb, m.cs);
                            return tp_send(l, kXMin, pm.tp_in_min, Xq8 + o0 * rb, (size_t) To * rb, err);
                        };
                        if (p5 && !send_x()) return false;
                        // [claude] l2-20261129: router logits and the shared expert's buffers at this path's rows from their first row (sh_own)
                        const int64_t sb = m.sh_own ? 0 : o0;
                        float* const lg_o = m.logits + sb * NEx;
                        float* const sgt_o = m.sgate + sb * kFF;
                        float* const sup_o = m.sup + sb * kFF;
                        uint16_t* const shh_o = m.sh_h + sb * kFF;
                        float* const shr_o = m.shared + sb * N;
                        float* const sg_o = m.sg + sb;
                        if (!bf16_proj(m.gemm, wr, mixedbf_o, lg_o, To, v.name("ffn_gate_inp.weight"), err, 0, mixedbflo_o)) return false;
                        route(lg_o, m.ids + o0 * K, m.w + o0 * K, To, NEx, m.cs);
                        if (m.hist_dev != nullptr) strata::prefill::route_hist(m.ids + o0 * K, To * K, m.hist_dev + l * NE, NE, m.cs);
                        pt.mark(kPfGather, cs);
                        if (!p5 && !send_x()) return false;
                        if (!tp_send(l, kXMin, pm.tp_in_min + thp * rb, m.ids + o0 * K, (size_t) (To * K) * 4, err) ||
                            !tp_send(l, kXMin, pm.tp_in_min + thp * rb + thp * K * 4, m.w + o0 * K, (size_t) (To * K) * 4, err) ||
                            !tp_post(l, kXMin, err))
                            return false;
                        pt.mark(kPfRouter, cs);
                        if (!native_proj(m.gemm, wsg, mixedh_o, sgt_o, To, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (!native_proj(m.gemm, wsu, mixedh_o, sup_o, To, v.name("ffn_up_shexp.weight"), err)) return false;
                        swiglu_pair(sgt_o, sup_o, shh_o, To, m.cs);
                        if (!native_proj(m.gemm, wsd, shh_o, shr_o, To, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
#if STRATA_PF_POOL
                        if (!skinny_proj(m.gemm, wgi, nullptr, mixedbf_o, mixedbflo_o, sg_o, 1, 0, To, N, m.cs))
#endif
                        {
                        m.gemm.bf16(mixedbf_o, (const uint16_t*) wgi->data, sg_o, To, 1, N);
                        if (mixedbflo_o) m.gemm.bf16(mixedbflo_o, (const uint16_t*) wgi->data, sg_o, To, 1, N, 0, 1.0f);
                        }
                        if (!tp_take(l, kXMin, m.cs, err)) return false;
                        pt.mark(kPfGather, cs);
                        if (cudaMemcpyAsync(Xq8 + po0 * rb, m.tp_in_min, (size_t) Tp * rb, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess ||
                            cudaMemcpyAsync(m.ids + po0 * K, m.tp_in_min + thm * rb, (size_t) (Tp * K) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess ||
                            cudaMemcpyAsync(m.w + po0 * K, m.tp_in_min + thm * rb + thm * K * 4, (size_t) (Tp * K) * 4, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                            err = "prefill TP: the expert input rows"; return false;
                        }
                        help_remap(m.ids, m.tp_keep + (size_t) l * NE, 1, m.tp_ids, T * K, (int) NE, m.cs);
                        // [claude] loan-20261128 STRATA_TEST_LOAN_CANARY / _WORST (test only): the guard bytes after Dm / H, and
                        // every pair spread over this card's experts of the layer (a pass then has its full Tp * K / To * K rows)
                        int32_t loan_e0 = -1;
                        if (m.canary[0] != nullptr) {
                            for (int64_t e = 0; e < NE && loan_e0 < 0; ++e) if (tp_mine_[(size_t) l * NE + e]) loan_e0 = (int32_t) e;
                            for (uint8_t* cp : m.canary) if (cp) cudaMemsetAsync(cp, 0x5A, kLoanCanary, m.cs);
                            if (loan_worst() && loan_e0 >= 0) strata::prefill::ids_spread(m.tp_ids, T * K, (int) NE, m.tp_keep + (size_t) l * NE, 1, m.cs);
                        }
                        // this GPU's experts in id order, in batches of at most kMaxBatch experts of which at most a third of the
                        // ring is streamed (as the one-card walk); the other GPU's are not here (no rows: the dummy expert)
                        const fused::NativeGeom ng = fused::native_geom(f);
                        size_t per = (size_t) std::max(1, m.ring / 3);
                        if (m.stager) per = std::min(per, (size_t) std::max(1, m.stager->kRing));
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        // [claude] 2026-11-11 (review 2, P5) STRATA_TP_MOE_SPLIT (=0 off): two passes over this GPU's experts -
                        // first the other GPU's tokens, whose FP16 sums then cross the link while the second pass computes this
                        // GPU's own tokens (one pass sent them only after every expert, then waited: 195-280 ms of a 16K read
                        // the compute stream sat at that wait).  Every (token, k) row is the same kernel on the same inputs: IQ3
                        // reads are bit-identical; on Q4 an expert's tiles hold other rows, which moves the first token's residual
                        // by 2.3e-3 (the one-pass read's own run-to-run spread there: 4.0e-3).  The cost is each expert's
                        // weights read twice.  The layer's streamed experts stay in the ring until the second pass (falls back to
                        // one pass when they exceed it).  16K reads: IQ3 / IQ4 / Q4 +1.8 / +2.5 / +3.4% (p5i).
                        static const bool moe_split_env = [] { const char* v = std::getenv("STRATA_TP_MOE_SPLIT"); return v == nullptr || v[0] != '0'; }();
                        const bool moe_split = moe_split_env && Tp > 0 && To > 0 && kend - k <= (size_t) m.ring;
                        // [claude] loan-20261128: a compact Dm / H holds max(To, Tp) * K rows: two passes (proven at layout
                        // time by loan_moe2), or one side empty
                        if (m.dm_rows < T * K && ((!moe_split && Tp > 0 && To > 0) || std::max(To, Tp) * K > m.dm_rows)) {
                            err = "prefill TP: a compact MoE layout met a one-pass layer"; return false;
                        }
                        // (pass 1 puts this GPU's own rows on the dummy expert in place; pass 2 remaps every row again, then the
                        // other GPU's rows: no extra buffer)
                        if (moe_split) strata::prefill::ids_dummy_range(m.tp_ids, m.tp_ids, T * K, o0 * K, (o0 + To) * K, (int) NE, m.cs);
                        fused::group(m.tp_ids, T * K, (int) K, (int) NE + 1, m.GU, m.slot_dev, m.src_dev, m.cs);
                        const uint8_t* const mine = tp_mine_.data() + (size_t) l * NE;
                        std::vector<fused::Batch> done_b;
                        std::vector<std::pair<size_t, size_t>> done_k;
                        const auto tq_p1 = Clock::now();   // [claude] q4tpidle: host time of the passes (STRATA_TP_WAIT_TIMING line)
                        auto run_batch = [&](const fused::Batch& bt) {
                            if (fused::f16_on())
                                fused::experts_native_f16(bt, ng, (int) NE + 1, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            else
                                fused::experts_native(bt, ng, (int) NE + 1, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                        };
                        // [claude] q4tpidle P1 (review-fable-tpidle 2, measured 11-27: the cost is the host, not the issuer):
                        // ONE use event a batch - its last slot's, every slot of the batch pointing at it through used_of, as
                        // the one-card group release does - instead of one cudaEventRecord a slot (~200 a layer at ~70 us of
                        // host each: pass 2 took the launch thread 16 ms a layer at 32K and the GPU idled between the expert
                        // groups).  The release point (give_back per batch) and every kernel are unchanged.  Safe: the
                        // issuer enqueues its wait for an earlier slot of the batch before that last slot's next use can
                        // re-record the event: a wait is captured at enqueue (hip_event.cpp streamWait), the issuer runs in
                        // index order and the batch is launched only after wait_issued(k1 - 1), so every wait for an index
                        // up to k1 - 1 is enqueued before this record, and the event's next record follows the issue of
                        // index rel + ring, after every alias's new copy.  This holds for slots <= rel only: a batch that
                        // straddles the ring end aliases its slots before the wrap to slot ring - 1 (its own last index
                        // before the wrap), the rest to rel (review-fable-p1 (a)).
                        // STRATA_TEST_TPIDLE_P1=0: an event a slot (the earlier code).
                        static const bool p1 = [] { const char* v = std::getenv("STRATA_TEST_TPIDLE_P1"); return v == nullptr || v[0] != '0'; }();
                        auto release_k = [&](size_t k0, size_t k1) {
                            if (p1 && k1 > k0) {
                                const size_t R = (size_t) m.ring;
                                const size_t wrap = (k0 / R + 1) * R;   // the first index of the next ring trip
                                if (wrap < k1) {
                                    cudaEventRecord(m.used[R - 1], m.cs);
                                    for (size_t kk = k0; kk < wrap; ++kk) m.used_of[kk % R] = (int) (R - 1);
                                }
                                const int rel = (int) ((k1 - 1) % R);
                                cudaEventRecord(m.used[rel], m.cs);
                                for (size_t kk = std::max(k0, wrap < k1 ? wrap : k0); kk < k1; ++kk) m.used_of[kk % R] = rel;
                            } else
                            for (size_t kk = k0; kk < k1; ++kk) {
                                cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k1 > k0) {
                                consumed = k1;
                                give_back(consumed);
                            }
                        };
                        for (int32_t e = 0; e < (int32_t) NE;) {
                            while (e < (int32_t) NE && !mine[e]) ++e;
                            if (e >= (int32_t) NE) break;
                            fused::Batch bt;
                            bt.e0 = e;
                            const size_t k0 = k;
                            for (; e < (int32_t) NE && e - bt.e0 < fused::kMaxBatch; ++e) {
                                if (!mine[e]) { bt.blob[e - bt.e0] = nullptr; continue; }
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    bt.blob[e - bt.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {
                                    const int32_t sl = m.host_res != nullptr ? m.host_res[(size_t) l * NE + e] : -1;
                                    if (sl < 0 || m.cache == nullptr) { err = "prefill TP: an expert of this GPU is neither resident nor streamed"; return false; }
                                    bt.blob[e - bt.e0] = PF_SLOT(m, sl);
                                    ++stats_.experts_resident;
                                }
                            }
                            bt.e1 = e;
                            if (k > k0) {
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            pt.mark(kPfGemmGU, cs);
                            // (no mid-point hook here: fused::set_mid_hook is process-wide, and both GPUs' threads launch
                            // experts at once - one card's timing event recorded on the other's stream: invalid handle)
                            run_batch(bt);
                            if (moe_split) { done_b.push_back(bt); done_k.emplace_back(k0, k); }
                            else release_k(k0, k);
                        }
                        if (k != kend) { err = "prefill TP: the layer's streamed experts were not all used"; return false; }
                        m.tpw_p1_ms += ms_since(tq_p1);
                        pt.mark(kPfCombine, cs);
                        help_sum16(m.Dm, m.slot_dev + po0 * K, m.w + po0 * K, m.tp_ids + po0 * K, (int) NE, m.tp_out, Tp, m.cs);
                        if (!tp_send(l, kXMsum, pm.tp_in_sum, m.tp_out, (size_t) (Tp * N) * 2, err) || !tp_post(l, kXMsum, err)) return false;
                        const auto tq_p2 = Clock::now();
                        if (moe_split) {   // the second pass: this GPU's own tokens while the sums cross the link
                            help_remap(m.ids, m.tp_keep + (size_t) l * NE, 1, m.tp_ids, T * K, (int) NE, m.cs);
                            if (loan_worst() && loan_e0 >= 0) strata::prefill::ids_spread(m.tp_ids, T * K, (int) NE, m.tp_keep + (size_t) l * NE, 1, m.cs);
                            strata::prefill::ids_dummy_range(m.tp_ids, m.tp_ids, T * K, po0 * K, (po0 + Tp) * K, (int) NE, m.cs);
                            fused::group(m.tp_ids, T * K, (int) K, (int) NE + 1, m.GU, m.slot_dev, m.src_dev, m.cs);
                            pt.mark(kPfGemmGU, cs);
                            for (size_t b = 0; b < done_b.size(); ++b) {
                                run_batch(done_b[b]);
                                release_k(done_k[b].first, done_k[b].second);
                            }
                            pt.mark(kPfCombine, cs);
                        }
                        m.tpw_p2_ms += ms_since(tq_p2);
                        if (!tp_take(l, kXMsum, m.cs, err)) return false;
                        moe_combine_help16(m.Dm, m.slot_dev + o0 * K, m.w + o0 * K, m.tp_ids + o0 * K, (int) NE, shr_o,
                                           sg_o, m.tp_in_sum, m.bo + o0 * N, To, m.cs);
                        if (m.canary[0] != nullptr) {   // [claude] loan-20261128 STRATA_TEST_LOAN_CANARY: the guard bytes untouched?
                            thread_local std::vector<uint8_t> hb(kLoanCanary);   // (both cards' threads)
                            for (uint8_t* cp : m.canary) {
                                if (!cp) continue;
                                if (cudaMemcpyAsync(hb.data(), cp, kLoanCanary, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                                    cudaStreamSynchronize(m.cs) != cudaSuccess) { err = "prefill TP: the loan canary copy"; return false; }
                                for (uint8_t v : hb) m.canary_bad += v != 0x5A;
                            }
                            if (++m.canary_layers % kNLayer == 0 || m.canary_bad)
                                std::fprintf(stderr, "strata loan canary: device %d layer %lld T %lld To %lld Tp %lld dm_rows %lld: %lld bad bytes over %lld layers%s\n",
                                             m.device, (long long) l, (long long) T, (long long) To, (long long) Tp, (long long) m.dm_rows,
                                             (long long) m.canary_bad, (long long) m.canary_layers, loan_worst() ? " (worst routing)" : "");
                        }
                    } else {   // [claude] (TP prefill: the one-card read below)
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
                    if (m.hist_dev != nullptr) strata::prefill::route_hist(m.ids, T * K, m.hist_dev + l * NE, NE, m.cs);   // [claude] route_hist
                    // RESEARCH HOOK (141-research, opt-in, never on by default): STRATA_DBG_FEAT=<file> dumps, per MoE layer and chunk,
                    // the routed ids + weights (and for the layers in STRATA_DBG_FEAT_LAYERS the router-input hidden state, bf16);
                    // STRATA_DBG_ROUTE_OVERRIDE=<file> replaces the routing of the layers listed in that file with the file's ids + weights.
                    {
                        static const char* feat_path = std::getenv("STRATA_DBG_FEAT");
                        static const char* ovr_path = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                        if (feat_path != nullptr || ovr_path != nullptr) {
                            static std::FILE* ff = feat_path ? std::fopen(feat_path, "wb") : nullptr;
                            static std::vector<bool> featl = [] {
                                std::vector<bool> r(64, false);
                                const char* e = std::getenv("STRATA_DBG_FEAT_LAYERS");
                                std::string s = e ? e : "3,4,15,16,27,28,39,40";
                                size_t i = 0;
                                while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); int v = std::atoi(s.substr(i, j - i).c_str()); if (v >= 0 && v < 64) r[(size_t) v] = true; i = j + 1; }
                                return r;
                            }();
                            static int64_t posl[64] = {};
                            struct Ovr { std::vector<int32_t> ids; std::vector<float> w; };
                            static std::map<std::pair<int32_t, int32_t>, Ovr> ovr = [] {
                                std::map<std::pair<int32_t, int32_t>, Ovr> mp;
                                const char* p = std::getenv("STRATA_DBG_ROUTE_OVERRIDE");
                                std::FILE* f = p ? std::fopen(p, "rb") : nullptr;
                                if (f == nullptr) return mp;
                                int32_t h[3];
                                while (std::fread(h, 4, 3, f) == 3) {
                                    Ovr o; o.ids.resize((size_t) h[2] * K); o.w.resize((size_t) h[2] * K);
                                    if (std::fread(o.ids.data(), 4, o.ids.size(), f) != o.ids.size()) break;
                                    if (std::fread(o.w.data(), 4, o.w.size(), f) != o.w.size()) break;
                                    mp[{h[0], h[1]}] = std::move(o);
                                }
                                std::fclose(f);
                                std::fprintf(stderr, "route override: %zu records\n", mp.size());
                                return mp;
                            }();
                            const int32_t pos = (int32_t) posl[l & 63];
                            posl[l & 63] += T;
                            cudaStreamSynchronize((cudaStream_t) m.cs);
                            if (ff != nullptr) {
                                std::vector<int32_t> hid((size_t) T * K); std::vector<float> hw((size_t) T * K);
                                cudaMemcpy(hid.data(), m.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                                cudaMemcpy(hw.data(), m.w, hw.size() * 4, cudaMemcpyDeviceToHost);
                                std::vector<uint16_t> ids16(hid.size()), w16(hw.size());
                                for (size_t i = 0; i < hid.size(); ++i) { ids16[i] = (uint16_t) hid[i]; w16[i] = (uint16_t) (((*(const uint32_t*) &hw[i]) + 0x8000u) >> 16); }
                                const int32_t hd[4] = {(int32_t) l, pos, (int32_t) T, featl[(size_t) (l & 63)] ? 1 : 0};
                                std::fwrite(hd, 4, 4, ff);
                                std::fwrite(ids16.data(), 2, ids16.size(), ff);
                                std::fwrite(w16.data(), 2, w16.size(), ff);   // bf16 weights
                                if (hd[3]) {
                                    std::vector<uint16_t> hx((size_t) T * N);
                                    cudaMemcpy(hx.data(), m.mixed_bf, hx.size() * 2, cudaMemcpyDeviceToHost);
                                    std::fwrite(hx.data(), 2, hx.size(), ff);
                                }
                            }
                            auto it = ovr.find({(int32_t) l, pos});
                            if (it != ovr.end() && (int64_t) it->second.ids.size() == T * K) {
                                cudaMemcpy(m.ids, it->second.ids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                                cudaMemcpy(m.w, it->second.w.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice);
                            }
                        }
                    }
                    // the shared expert and its scalar gate
                    auto shared_expert = [&]() -> bool {
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
#if STRATA_PF_POOL
                        if (!skinny_proj(m.gemm, wgi, nullptr, m.mixed_bf, m.mixed_bf_lo, m.sg, 1, 0, T, N, m.cs))
#endif
                        {
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
                        }
                        return true;
                    };
                    // Only the router needs to finish before readback. Queue the shared expert afterwards
                    // so it can overlap CPU grouping and the routed-only path's initial expert uploads.
                    const bool defer_shared = !stream_all && stream_ahead_enabled();
                    if (!defer_shared && !shared_expert()) return false;
                    // #136: STRATA_PF_FUSED=1 - the Q2_0 pack's experts on the fused int8 kernels (moe_fused.hpp),
                    // grouped on the GPU: no host sync.  Only where every expert's place is known before the routing -
                    // the streamed walk, in which every non-resident expert of the layer comes through the ring in id
                    // order - and where the MMQ buffers exist: they hold the fused path's own (the per-token int8
                    // activations in Xq, the int8 H in H, the grouping tables in GU).  Chunks below stream_all_min()
                    // keep MMQ; without the variable nothing here runs.  A native pack's layer takes the native kernels
                    // (moe_fused_iq.hpp) where they cover its two formats, else MMQ (or the FP16 path: IQ1_M).
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 and MMQ
                    // paths and on the multi-GPU prompt paths (the peer, the layer split's helper: MMQ); the fused
                    // kernels do not rotate (and have no trellis types), so a folded layer takes MMQ instead
                    const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                    const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                    const bool use_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                    const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                    const float* had_sx = had_gu ? m.had_sx[(size_t) l] : nullptr;   // resolved in init
                    const float* had_sh = had_d ? m.had_sh[(size_t) l] : nullptr;
                    const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                    const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                    // --peer-device: MMQ only, whether or not the peer took the prompt path (set_peer can decline), as
                    // fused_ring() sized the ring and the buffers for it
                    const bool no_peer = !core::peer_portable();
                    const bool fused_only = mmq_plan().any && mmq_plan().fo[(size_t) l];
                    const bool fused_nat = (use_mmq || fused_only) && stream_all && no_peer && lay.native && !had_gu && !had_d &&
                                           fused::native_covers(lay.fmt[(size_t) l]);
                    const bool fused_l = (use_mmq && stream_all && no_peer && !lay.native && fused::enabled()) || fused_nat;
                    // #583 / #954: the fused layout's GU/H/Xq hold the grouping tables and the int8 rows, sized for
                    // stream_all_min() - 1 tokens of MMQ's rows, so a layer that takes MMQ or the FP16 path at the FULL
                    // chunk would write T*K rows into a (stream_all_min() - 1)*K-row buffer: an illegal access, or a kernel
                    // that never returns (the first ck() to see it is `prefill mmq: iota`, one prompt later).  fused_layout()
                    // and fused_ring() keep the shrink and this decision in step; this is the backstop for anything that
                    // drifts: a clear error, never a hang.
                    // STRATA_DBG_FORCE_SLOW_LAYER=1 (a test of the backstop): layer 0 counts as one the fused path does not take
                    static const bool force_slow = [] { const char* e = std::getenv("STRATA_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
                    if ((!fused_l || (force_slow && l == 0)) && m.fused_bufs && T >= stream_all_min()) {
                        err = "prefill: the fused layout's MoE buffers are too small for layer " + std::to_string(l) +
                              "'s expert path at a chunk of " + std::to_string(T) + " tokens";
                        return false;
                    }
                    size_t n_order = 0;                   // the routed experts (the debug report; unknown when fused)
                    bool peer_now = false;                // multi-GPU: the peer computed rows of this layer (MMQ path only)
                    // [claude] layer split, fused help: the helper card computes this layer's flagged experts
                    const bool fh_now = fused_l && ps_on && m.pp->fused && (size_t) l < m.pp->fh_layer.size() &&
                                        m.pp->fh_layer[(size_t) l];
                    // [claude] DP share: this layer's experts neither path holds are split between the two paths
                    const bool ds_now = fused_l && ds_chunk && ds_layer[(size_t) l];
                    const int ne_grp = (fh_now || ds_now) ? (int) NE + 1 : (int) m.g->n_expert;
                    // set_cpu_pool: this layer's CPU experts (rows [T * K - rows_cpu, T * K) of Dm), computed on a thread
                    // that reads on_cpu: declared first, so the future (which waits for the thread) goes first
                    std::vector<char> on_cpu;
                    std::vector<const uint8_t*> cpu_blob;   // the CPU experts' blobs, taken on this thread (the source is not thread-safe)
                    double cpu_ms = 0;                    // the thread's time (the measured share)
                    std::future<bool> cpu_fut;
                    // [claude] the routed walk: this layer's experts with no blob here (unrouted non-resident ones and
                    // the CPU's), the CPU's experts, and its thread (weighted sums into rsum_h)
                    std::vector<char> r_skip;
                    std::vector<int32_t> r_cpu;
                    std::future<bool> r_fut;
                    int64_t r_cpu_rows = 0;
                    if (rmode) {   // [claude] the routed walk: this layer's stream (a layer without the help: every expert)
                        if (fh_now) {
                            if (!r_plan_layer(l, r_skip, r_cpu, r_cpu_rows, r_fut)) return false;
                        } else {
                            seq_start[(size_t) l] = seq.size();
                            if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (rcode[(size_t) l * m.g->n_expert + e] == 2)
                                    seq.push_back({(int32_t) l, e, m.src->blob_stable(l, e), -1});
                            seq_start[(size_t) l + 1] = seq.size();
                            if (ps_on) m.pp->pseq_start[(size_t) l + 1] = m.pp->pseq.size();
                            issue_until(consumed + (size_t) m.ring);
                        }
                    }
                    int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0;
                    bool cpu_arm = true;                  // auto: this layer may share (false: the arm without)
                    int cpu_set = -1;                     // auto: the wall events' set, -1 when not measured
                    bool cpu_cold = false;                // auto: one-time costs in the window (no reading)
                    if (fused_l) {
                        if (static bool said = false; !said) {
                            said = true;
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // the layer's input to int8 once per token; the rows of each expert from the router's ids
                        if (fused_nat && fused::f16_on()) fused::act_f16(m.mixed, T, N, m.Xq, m.cs);
                        else if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        if (ds_now) {
                            // [claude] DP share: the other path's request for this layer may be in already (this path
                            // runs behind it): its share of the other chunk first, then this chunk with the other
                            // path's share under the dummy expert, the request posted for it
                            if (!ds_help_peer(l, false)) return false;
                            help_remap(m.ids, m.ds_keep + (size_t) l * NE, 1, m.ds_own, T * K, (int) NE, m.cs);
                            fused::group(m.ds_own, T * K, (int) K, ne_grp, m.GU, m.slot_dev, m.src_dev, m.cs);
                            cudaEventRecord(dp_link_->ev_in[dp_index_][(size_t) l], m.cs);
                        } else if (!fh_now) {
                            fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        } else {
                            // [claude] the helper's pairs under the dummy expert NE here, this card's under it there; the
                            // helper reads the activations and the routing over P2P and streams its experts into its
                            // ring meanwhile, so both cards' links and kernels work on this layer at once
                            PeerPrefill& P = *m.pp;
                            help_remap(m.ids, P.flag_p + (size_t) l * NE, 0, P.ids_rp, T * K, (int) NE, m.cs);
                            fused::group(P.ids_rp, T * K, (int) K, ne_grp, m.GU, m.slot_dev, m.src_dev, m.cs);
                            cudaEventRecord(P.ev_in, m.cs);
                            const core::OnDevice on(P.dev);
                            const cudaStream_t ps = P.s;
                            const size_t xb = fused::f16_on() ? (size_t) T * N * 2 : fused::act_bytes(T, N);
                            if (read_help_fault() || cudaStreamWaitEvent(ps, P.ev_in, 0) != cudaSuccess ||
                                read_peer_copy(P.hXq, P.dev, m.Xq, m.device, xb, ps) != cudaSuccess ||
                                read_peer_copy(P.hids, P.dev, m.ids, m.device, (size_t) T * K * 4, ps) != cudaSuccess ||
                                read_peer_copy(P.hw, P.dev, m.w, m.device, (size_t) T * K * 4, ps) != cudaSuccess) {
                                (void) cudaGetLastError();
                                err = "prefill: a copy to the helping card failed (layer " + std::to_string(l) + ")";
                                return false;
                            }
                            help_remap(P.hids, P.flag_h + (size_t) l * NE, 1, P.ids_rh, T * K, (int) NE, ps);
                            fused::group(P.ids_rh, T * K, (int) K, ne_grp, P.hGU, P.hslot, P.hsrc, ps);
                            const auto& f = lay.fmt[(size_t) l];
                            const fused::NativeGeom ng = fused::native_geom(f);
                            const size_t RP = (size_t) P.RP, pper = std::max<size_t>(1, RP / 3);
                            size_t pk = P.pseq_start[(size_t) l];
                            const size_t pend = P.pseq_start[(size_t) l + 1];
                            // [claude] TP by id: the helper's resident experts of this layer (P.hres) join the
                            // batches from its own cache slots, nothing streamed for them
                            const uint8_t* const* hr_all = P.hres.empty() ? nullptr : P.hres.data() + (size_t) l * NE;
                            // [claude] the routed walk's A run first (its own id-ordered entries), then the rest with the
                            // helper's resident experts
                            const bool a_run = rmode && (size_t) l < m.ra_have.size() && m.ra_have[(size_t) l];
                            for (int run = a_run ? 0 : 1; run < 2; ++run) {
                            const size_t pend_r = run == 0 ? std::min(pend, m.ra_pend[(size_t) l]) : pend;
                            const uint8_t* const* hr = run == 0 ? nullptr : hr_all;
                            int32_t e_last = -1;
                            if (hr != nullptr)
                                for (int32_t e = (int32_t) NE - 1; e >= 0; --e)
                                    if (hr[e] != nullptr) { e_last = e; break; }
                            // run 0: a batch never spans an expert with rows here that is not in the A run (the kernel
                            // computes every expert of [e0, e1) that has rows)
                            // run 1: never spans the A run's experts (computed in run 0; they have rows here)
                            auto rows_h = [&](int32_t e) { return P.ps_flag[(size_t) l * NE + e] != 0; };
                            auto a_h = [&](int32_t e) { return a_run && m.ra_mark[(size_t) l * NE + e] && rows_h(e); };
                            auto stop_h = [&](int32_t e) {
                                return run == 0 ? (!(pk < pend_r && P.pseq[pk].e == e) && rows_h(e)) : a_h(e);
                            };
                            for (int32_t e = 0; e < m.g->n_expert && (pk < pend_r || e <= e_last);) {
                                while (e < m.g->n_expert && stop_h(e)) ++e;
                                if (e >= m.g->n_expert) break;
                                fused::Batch b;
                                b.e0 = e;
                                const size_t k0 = pk;
                                int n_res = 0;
                                for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
                                    if (stop_h(e)) break;
                                    if (pk < pend_r && P.pseq[pk].e == e) {
                                        if (pk - k0 == pper) break;
                                        b.blob[e - b.e0] = P.pstage[pk % RP];
                                        ++pk;
                                    } else if (hr != nullptr && hr[e] != nullptr) {
                                        b.blob[e - b.e0] = hr[e];
                                        ++n_res;
                                    }   // else: none of its rows are here (this card's experts are the flagged ones)
                                }
                                b.e1 = e;
                                if (pk == k0 && n_res == 0) continue;
                                if (pk > k0) {
                                    p_issue_until(pk);
                                    cudaStreamWaitEvent(ps, P.pcopied[(pk - 1) % RP], 0);
                                }
                                if (fused::f16_on())
                                    fused::experts_native_f16(b, ng, ne_grp, T * K, P.hGU, P.hXq, P.hsrc, P.hH, P.hDm, ps);
                                else
                                    fused::experts_native(b, ng, ne_grp, T * K, P.hGU, P.hXq, P.hsrc, P.hH, P.hDm, ps);
                                for (size_t kk = k0; kk < pk; ++kk) cudaEventRecord(P.pused[kk % RP], ps);
                                P.pk = pk;
                                P.ps_experts += (int64_t) (pk - k0);
                                p_issue_until(P.pk + RP);
                            }
                            }   // run
                            help_sum16(P.hDm, P.hslot, P.hw, P.ids_rh, (int) NE, P.hsum, T, ps);
                        }
                        // launches over the experts in id order, each at most kMaxBatch experts of which at most a
                        // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
                        // the routing did not pick has no tiles; its ring slot is given back with its batch.
                        // and at most the stager's pinned ring of them: a batch spanning more unpinned jobs than that
                        // deadlocks - its last copy waits for a host buffer whose previous DMA waits for this batch
                        size_t per = (size_t) std::max(1, m.ring / 3);
                        if (m.stager) per = std::min(per, (size_t) std::max(1, m.stager->kRing));
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        // [claude] the routed walk's A run (STRATA_FUSED_PREFETCH): its entries first, nothing else
                        const bool a_run_p = rmode && (size_t) l < m.ra_have.size() && m.ra_have[(size_t) l];
                        for (int run = a_run_p ? 0 : 1; run < 2; ++run) {
                        const size_t kend_r = run == 0 ? std::min(kend, m.ra_end[(size_t) l]) : kend;
                        // run 0: a batch never spans an expert with rows here outside the A run
                        auto rows_p = [&](int32_t e) {
                            return (r_skip.empty() || !r_skip[(size_t) e]) && !(fh_now && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]);
                        };
                        auto a_p = [&](int32_t e) {
                            return a_run_p && m.ra_mark[(size_t) l * m.g->n_expert + e] &&
                                   !(fh_now && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]);
                        };
                        auto stop_p = [&](int32_t e) {
                            return run == 0 ? (!(k < kend_r && seq[k].e == e) && rows_p(e)) : a_p(e);
                        };
                        for (int32_t e = 0; e < m.g->n_expert && (run == 1 || k < kend_r);) {
                            while (e < m.g->n_expert && stop_p(e)) ++e;
                            if (e >= m.g->n_expert) break;
                            fused::Batch b;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
                                if (stop_p(e)) break;
                                if (k < kend_r && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    b.blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else if (run == 0 || (fh_now && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) ||
                                           (ds_now && ds_flag[(size_t) l * m.g->n_expert + e] == 1) ||
                                           (!r_skip.empty() && r_skip[(size_t) e])) {
                                    b.blob[e - b.e0] = nullptr;   // [claude] the helper's / the other path's: no rows here
                                } else {                  // not streamed: resident (the walk streams all others)
                                    b.blob[e - b.e0] = PF_SLOT(m, m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (run == 0 && k == k0) continue;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_issued(k - 1);
                                cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fused_nat) {
                                struct MidCtx { PfTimer* pt; cudaStream_t cs; } mid{&pt, cs};
                                if (pt.on) fused::set_mid_hook([](void* c) { auto* x = (MidCtx*) c; x->pt->mark(kPfGemmD, x->cs); }, &mid);
                                const auto& f = lay.fmt[(size_t) l];
                                const fused::NativeGeom ng = fused::native_geom(f);
                                if (fused::f16_on())
                                    fused::experts_native_f16(b, ng, ne_grp, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                else
                                    fused::experts_native(b, ng, ne_grp, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                if (pt.on) fused::set_mid_hook(nullptr, nullptr);
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            for (size_t kk = k0; kk < k && !ds_now; ++kk) {
                                cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (k > k0 && !ds_now) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                        }   // run
                        if (ds_now) {
                            // [claude] DP share: this chunk's own experts are done (H is free for the sums); the
                            // request; the other chunk's share of this layer (waits for its request); then the layer's
                            // ring slots go back once both chunks used them
                            DpLink& L = *dp_link_;
                            cudaEventRecord(L.ev_pdone[dp_index_][(size_t) l], m.cs);
                            {
                                std::lock_guard<std::mutex> lk(L.mu);
                                L.req[dp_index_][(size_t) l] = DpLink::DsReq{dp_k, T, m.Xq, m.ids, m.w, m.H};
                            }
                            L.cv.notify_all();
                            if (!ds_help_peer(l, true)) return false;
                            // the slots go back on the help stream, behind both uses (its own help of this layer,
                            // then this chunk's experts): the compute stream never waits for the help
                            cudaStreamWaitEvent(m.ds_hs, L.ev_pdone[dp_index_][(size_t) l], 0);
                            for (size_t kk = seq_start[(size_t) l]; kk < kend; ++kk) {
                                cudaEventRecord(m.used[kk % (size_t) m.ring], m.ds_hs);
                                m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                            }
                            if (kend > seq_start[(size_t) l]) {
                                consumed = kend;
                                give_back(consumed);
                            }
                        }
                        if (fh_now) {   // [claude] the helper's sums into H, which this card's experts no longer read
                            PeerPrefill& P = *m.pp;
                            const bool rec = cudaEventRecord(P.ev_pdone, m.cs) == cudaSuccess;
                            const core::OnDevice on(P.dev);
                            if (!rec || cudaStreamWaitEvent(P.s, P.ev_pdone, 0) != cudaSuccess ||
                                read_peer_copy(m.H, m.device, P.hsum, P.dev, (size_t) T * N * 2, P.s) != cudaSuccess ||
                                cudaEventRecord(P.ev_done, P.s) != cudaSuccess) {   // (else the combine reads sums that never came)
                                (void) cudaGetLastError();
                                err = "prefill: the helping card's sums did not come (layer " + std::to_string(l) + ")";
                                return false;
                            }
                        }
                    } else {
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        pool_retry();
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && !m.pp && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && cpu_share_env() < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr)
                                for (cudaEvent_t& e : m.cpu_wall) cudaEventCreate(&e);
                            cpu_set = (int) (i & 1);
                            cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (m.cpu_x) cudaFreeHost(m.cpu_x);
                                m.cpu_x = nullptr;
                                m.cpu_x_n = 0;
                                if (pf_host_alloc((void**) &m.cpu_x, want * sizeof(float), "m.cpu_x") != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_x = nullptr;
                                    cpu_share_off("the activation buffer");
                                } else {
                                    m.cpu_x_n = want;
                                }
                            }
                            if (cpu_maybe) cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        cudaStreamSynchronize(m.cs);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes) on_routes(l, ids_h, T * K);   // 149-prefetch: the RAM policy's prompt seed
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const size_t cap = (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert) * N;
                            if (m.cpu_rows_n < cap) {
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                if (pf_host_alloc((void**) &m.cpu_rows, cap * sizeof(float), "m.cpu_rows") != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.cpu_rows = nullptr;
                                    cpu_share_off("the rows buffer");
                                } else {
                                    m.cpu_rows_n = cap;
                                }
                            }
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                m.cpu_share_now = std::clamp(m.cpu_g_ms / (m.cpu_c_ms + m.cpu_g_ms), 0.05, 0.9);
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (static const bool dbg = std::getenv("STRATA_DBG_CPU_GATE") != nullptr; dbg)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // [claude] planner rev 5 (review 8): the pack routing-table builder's input - a staged chunk's per-expert
                        // routed-token counts, from the host grouping it does anyway (no kernel, no sync).  Developer engines only
                        // (--dump-prompt-counts PATH); record = int32 layer, int32 chunk tokens, int32 n_expert, n_expert int32 counts
                        if (std::FILE* cf = g_count_dump) {
                            const int32_t hdr[3] = {(int32_t) l, (int32_t) T, (int32_t) m.g->n_expert};
                            std::fwrite(hdr, sizeof hdr, 1, cf);
                            std::fwrite(m.cnt.data(), sizeof(int32_t), (size_t) m.g->n_expert, cf);
                            std::fflush(cf);   // (a served engine is stopped with SIGTERM)
                        }
                        if (cpu_maybe) {
                            std::vector<std::pair<int32_t, int32_t>> cand;   // (tokens, expert)
                            int64_t nstream = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= strata::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            std::sort(cand.begin(), cand.end());
                            const double share = cpu_share_env() >= 0.0 ? cpu_share_env() : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
                        const bool pre_mmq = mmq_plan().any && mmq_plan().layer[(size_t) l];
                        std::vector<char> on_peer;
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (m.pp && pre_mmq) {
                            const int64_t peer_limit = T >= m.pp->row_share_min
                                ? std::min<int64_t>(m.pp->cap_rows,
                                    (int64_t) std::floor((double) (T * K) * m.pp->row_share))
                                : m.pp->cap_rows;
                            std::vector<int32_t> candidates;
                            if (m.pp->row_share < 1.0 && T >= m.pp->row_share_min) {
                                // Keep lower-row experts on the helper first. To move a
                                // given amount of compute, this sends fewer large-row
                                // experts through the primary's remote-weight fallback.
                                // Only placement changes: row packing/combining below
                                // retain their existing expert/token ordering.
                                candidates.reserve((size_t) m.g->n_expert);
                                for (int32_t e = 0; e < m.g->n_expert; ++e) candidates.push_back(e);
                                std::stable_sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
                                    return m.cnt[(size_t) a] < m.cnt[(size_t) b];
                                });
                            }
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t index = 0; index < m.g->n_expert; ++index) {
                                const int32_t e = candidates.empty() ? index : candidates[(size_t) index];
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > peer_limit) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            const int32_t p = fill[(size_t) e]++;
                            slot_h[(size_t) i] = p;
                            src_h[(size_t) p] = (int32_t) (i / K);
                        }
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        std::vector<int32_t> order, order_peer;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e]))
                                (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in): a layer whose experts are ALL resident and
                        // run through MMQ groups takes them in row-count order, so each 16-expert group's max_rows
                        // (its padded tile rows) is close to its experts' own; slot/src/off are rebuilt coherently
                        // before the upload, the routed ids, weights and the within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 takes precedence (it sorts the partial group too).
                        const bool sort_all = detail::mmq_resident_sort_requested();
                        const bool sort_full = !sort_all && use_mmq && mmq_plan().group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        if (detail::mmq_resident_sort_eligible((sort_all || sort_full) && on_peer.empty(), use_mmq, lay.native,
                                m.cache != nullptr, m.host_res ? m.host_res + (size_t) l * m.g->n_expert : nullptr,
                                m.g->n_expert, stream_all, !stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]))
                            detail::mmq_resident_sort_rows(ids_h, T * K, (int32_t) K, m.cnt, m.off, order, slot_h, src_h,
                                                           detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full));
                        if (grp_mapped) {
                            copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                            copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                        } else {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        static const char* dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
                        static bool dumped_moe = false;
                        if (dump_moe && !dumped_moe && l == std::atoi(std::getenv("STRATA_DUMP_MOE_LAYER") ? std::getenv("STRATA_DUMP_MOE_LAYER") : "0")) {
                            dumped_moe = true;
                            std::vector<float> x((size_t) (T * N));
                            cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs);
                            cudaStreamSynchronize(m.cs);
                            if (std::FILE* f = std::fopen(dump_moe, "wb")) {
                                const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                std::fwrite(hdr, sizeof hdr, 1, f);
                                std::fwrite(x.data(), sizeof(float), x.size(), f);
                                std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f);
                                std::fclose(f);
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
                                m.cpu_rows = nullptr;
                                m.cpu_rows_n = 0;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (pf_host_alloc((void**) &m.cpu_rows, cap_rows * N * sizeof(float), "m.cpu_rows") != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                                m.cpu_rows_n = cap_rows * N;
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                if (m.cpu_ones) cudaFreeHost(m.cpu_ones);
                                m.cpu_ones = nullptr;
                                m.cpu_ones_n = 0;
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (cudaHostAlloc((void**) &m.cpu_ones, n1 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                                m.cpu_ones_n = n1;
                            }
                            const int64_t r0c = T * K - rows_cpu;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr) { cudaEventCreate(&m.cpu_ev[0]); cudaEventCreate(&m.cpu_ev[1]); }
                                cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r)
                                            need[(size_t) src_h[(size_t) m.off[(size_t) e] + (size_t) r]] = 1;
                                for (int64_t t = 0; t < T; ++t)
                                    if (need[(size_t) t] && q2)
                                        strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                    else if (need[(size_t) t])
                                        strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                               m.cpu_nact.data() + (size_t) t * AB);
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    strata::kernels::cpu::ExpertJobMulti j;
                                    j.blob = cpu_blob[(size_t) e];
                                    j.nt = m.cnt[(size_t) e];
                                    for (int r = 0; r < j.nt; ++r) {
                                        const int64_t p = (int64_t) m.off[(size_t) e] + r;
                                        if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                        else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                        j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                    }
                                    m.cpu_jobs.push_back(j);
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU, native pack, Q2_0 / IQ4_NL down)
                        const bool wmma_l = use_mmq && pf_wmma() && !fused_l && on_peer.empty() && lay.native &&
                                            (mmq_dt == 42 || mmq_dt == 20) && !lay.fmt[(size_t) l].tail_off &&
                                            strata::kernels::iq_row_bytes(mmq_gt, N) > 0;
                        if (use_mmq && mmq_plan().wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: an IQ1_M layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, kFF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, kFF) : 0;
                        pt.mark(kPfGather, cs);
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        if (use_mmq) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        peer_now = use_mmq && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            cudaStream_t xs = m.cs;
                            if (P.x_stream != nullptr) {
                                cudaEventRecord(P.ev_x, m.cs);
                                cudaStreamWaitEvent(P.x_stream, P.ev_x, 0);
                                xs = P.x_stream;
                            }
                            if (!P.p2p && P.f16) cudaMemcpyAsync(P.host_x16, m.mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost, xs);
                            else if (!P.p2p) cudaMemcpyAsync(P.host_x, m.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, xs);
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                cudaMemcpyAsync(P.host_w, m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, xs);
                                for (int64_t i = 0; i < T * K; ++i)
                                    if (const int32_t r = slot_h[(size_t) i]; r >= rows_local) P.host_pair[r - rows_local] = (int32_t) i;
                            }
                            cudaEventRecord(P.ev_in, xs);
                            int prevd = 0;
                            cudaGetDevice(&prevd);
                            cudaSetDevice(P.dev);
                            const cudaStream_t ps = P.s;
                            cudaStreamWaitEvent(ps, P.ev_in, 0);
                            if (P.out_pending) { cudaStreamWaitEvent(ps, P.ev_done, 0); P.out_pending = false; }
                            pe.mark(kPeMoeIn, ps);
                            if (P.p2p) cudaMemcpyPeerAsync(P.mixed, P.dev, m.mixed, prevd, (size_t) T * N * 4, ps);
                            else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = rows_local;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? cudaMemcpyAsync(P.src, src_h + rows_local, (size_t) rows_peer * 4,
                                                                  cudaMemcpyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + rows_local, (size_t) rows_peer * 4, ps)) !=
                                    cudaSuccess) {
                                    cudaSetDevice(prevd);
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + rows_local, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                cudaMemsetAsync(P.sum, 0, (size_t) T * N * 4, ps);
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                P.groups.clear();
                                {
                                    size_t g0 = 0;
                                    int64_t gr = 0;
                                    for (size_t j = 0; j < n; ++j) {
                                        const int64_t c = m.cnt[(size_t) order_peer[j]];
                                        if (j > g0 && (j - g0 == (size_t) MMQ_GROUP || gr + c > P.G)) { P.groups.push_back({g0, j}); g0 = j; gr = 0; }
                                        gr += c;
                                    }
                                    if (n > g0) P.groups.push_back({g0, n});
                                }
                                const size_t ng = P.groups.size();
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                            P.bounds_host[P.groups[g2].first];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += 2 * nt + 1 + (size_t) (r1 - r0);
                                    }
                                    if (at > P.adds_cap) {
                                        err = "prefill: the peer's group tables overflow";
                                        cudaSetDevice(prevd);
                                        return false;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            p_release_to(l, e, ps);
                                            if (P.pk >= P.pseq_start[(size_t) l + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                cudaSetDevice(prevd);
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0);
                                            bd = P.pstage[(size_t) psl];
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (lay.native)
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        else
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        if (psl >= 0) {   // the slot is free once gathered
                                            cudaEventRecord(P.pused[(size_t) psl], ps);
                                            ++P.pk;
                                            p_issue_until(P.pk + (size_t) P.RP);
                                        }
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) continue;
                                    const int32_t* rel = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                    gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = kFF2;
                                    P.run_ctx->run(gu, ps);
                                    if (!had_d) {
                                        mmq::swiglu_quantize(P.GU_g, P.H_g, P.Hq_g, mmq_dt, nr, kFF, !lay.native, ps);
                                    } else {
                                        mmq::swiglu(P.GU_g, P.H_g, nr, kFF, !lay.native, ps);
                                        if (had_d)   // APR: folded down weights take H (s * h), on this card as on the primary
                                            strata::kernels::hadamard_rows(P.H_g, P.H_g, nr, kFF, had_block, P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, kFF, kFF, nr, ps);
                                    }
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b]) cudaStreamWaitEvent(ps, P.ev_dm[b], 0);   // its last rows have left
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps);
                                        continue;
                                    }
                                    cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps);
                                    cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0);
                                    if (P.p2p)
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out);
                                    else   // the primary reads them when it combines (below)
                                        cudaMemcpyAsync(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        cudaMemcpyDeviceToHost, P.s_out);
                                    cudaEventRecord(P.ev_dm[b], P.s_out);
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) rows_local;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        cudaSetDevice(prevd);
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps);
                                    cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps);
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = kFF2;
                                    P.run_ctx->run(gu, ps);
                                    if (!had_d) {
                                        mmq::swiglu_quantize(P.GU + r0 * kFF2, P.H + r0 * kFF, P.Hq, mmq_dt, nr, kFF, !lay.native, ps);
                                    } else {
                                        mmq::swiglu(P.GU + r0 * kFF2, P.H + r0 * kFF, nr, kFF, !lay.native, ps);
                                        if (had_d)   // APR: as above
                                            strata::kernels::hadamard_rows(P.H + r0 * kFF, P.H + r0 * kFF, nr, kFF, had_block,
                                                                           P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H + r0 * kFF, nullptr, P.Hq, mmq_dt, kFF, kFF, nr, ps);
                                    }
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        cudaEventRecord(P.ev_grp[g2], ps);
                                        cudaStreamWaitEvent(P.s_out, P.ev_grp[g2], 0);
                                        cudaMemcpyPeerAsync(m.Dm + (size_t) (rows_local + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out);
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    cudaMemcpyAsync(P.host_sum16, P.sum16, (size_t) T * N * 2, cudaMemcpyDeviceToHost, ps);
                                } else {
                                    cudaMemcpyAsync(P.host_sum, P.sum, (size_t) T * N * 4, cudaMemcpyDeviceToHost, ps);
                                }
                                cudaEventRecord(P.ev_done, ps);
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                cudaEventRecord(P.ev_done, P.s_out);
                                P.out_pending = true;
                            } else {
                                cudaMemcpyPeerAsync(m.Dm + (size_t) rows_local * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps);
                                cudaEventRecord(P.ev_done, ps);
                            }
                            pe.mark(kPeIdle, ps);
                            cudaSetDevice(prevd);
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            int pd = 0;
                            cudaGetDevice(&pd);
                            cudaSetDevice(m.pp->dev);
                            p_release_to(l, (int32_t) m.g->n_expert, m.pp->s);
                            cudaSetDevice(pd);
                        }
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        static const bool group_env = [] {
                            const char* v = std::getenv("STRATA_PREFILL_GROUP_GATHER");
                            return v == nullptr || std::atoi(v) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && use_mmq && lay.native &&
                                                  MMQ_GROUP <= mmq::kGatherGroupMax;
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && use_mmq && lay.native &&
                                                    MMQ_GROUP <= mmq::kGatherGroupMax;
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) copy_must(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0));
                                copy_must(cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy));
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stage_live[sl]) copy_must(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0));
                                copy_must(cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy));
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            copy_must(cudaEventRecord(m.copied[sl], m.copy));
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.  (The staged walk's
                        // resident runs: group_resident above - upstream's form of [claude] STRATA_PF_GROUP_RES, now a no-op.)
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan().direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
                                pt.mark(kPfDequant, cs);
                            }
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
                            pt.mark(kPfDequant, cs);
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan().d_over[(size_t) l])
                                                      : nullptr;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        flush(0);
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) gg_slots[gg_nslots++] = slot;
                                    if (!last_of_group) return true;
                                    flush(MMQ_TAIL);
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (last_of_group) {
                                        cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs);
                                        cudaMemsetAsync(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs);
                                    }
                                }
                                if (slot >= 0 && !gg_now) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, kFF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, kFF2, m.cs);
                                    swiglu_split_f16(m.GU + r0 * kFF2, m.Hh + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, kFF, m.Hh + r0 * kFF, kFF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan().d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                if (!had_d && !(lay.native && lay.fmt[(size_t) l].tail_off) && !mmq::fp4_activations(mmq_dt)) {
                                    mmq::swiglu_quantize(m.GU + r0 * kFF2, m.H + r0 * kFF, m.Hq, mmq_dt, nr, kFF, !lay.native, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                } else {
                                    if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                        mmq::swiglu_scaled(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, m.bounds_dev + j0, ngx,
                                                           m.grp_tail, r0, m.cs);
                                    else
                                        mmq::swiglu(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)
                                        strata::kernels::hadamard_rows(m.H + r0 * kFF, m.H + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    mmq::quantize(m.H + r0 * kFF, nullptr, m.Hq, mmq_dt, kFF, kFF, nr, m.cs, m.Hscale);
                                }
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            const int q = (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                strata::kernels::iq_dequant_gu_f16(f.mixed_gu() ? f.gu_type | (f.u_type + 1) << 16 : f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   f.tail_off ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                f.tail_off ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * kFF2, ne, kFF2, N);
                            swiglu_interleaved(m.GU + o0 * kFF2, m.Hh + o0 * kFF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*640 float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * kFF, ne, kFF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * kFF, m.dq_d[q], m.Dm + o0 * N, ne, N, kFF);
                            return true;
                        };
                        if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            const bool stream_ahead = stream_ahead_enabled();
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep STAGE actual transfers ahead,
                                // rather than STAGE positions in the mixed resident/streamed order.
                                while (staged < order.size() && (stream_ahead ? pending < STAGE : staged <= j + lookahead)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, PF_SLOT(m, m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0);
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            auto release_to = [&](int32_t e_stop) {
                                while (k < kend && seq[k].e < e_stop) {
                                    if (gg_nslots > 0) flush(0);   // the open group's slots get their event first
                                    const int sl = (int) (k % (size_t) m.ring);
                                    cudaEventRecord(m.used[sl], m.cs);
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    give_back(consumed);
                                }
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                release_to(e);
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    wait_issued(k);
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
                                    }
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? PF_SLOT(m, m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            release_to(m.g->n_expert);
                        }
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail, row_sd 1 (s_down is in them)
                        if (cpu_share_env() < 0.0) cudaEventRecord(m.cpu_ev[1], m.cs);   // after the GPU's expert work
                        const auto tw0 = Clock::now();
                        if (!cpu_fut.get()) { err = "prefill: a CPU expert has no blob"; return false; }
                        m.cs_wait_ms += ms_since(tw0);
                        m.cs_cpu_ms += cpu_ms;
                        m.cs_rows += rows_cpu;
                        if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_share_now;
                        const int64_t r0c = T * K - rows_cpu;
                        cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                        cudaMemcpyHostToDevice, m.cs);
                        if (use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off)
                            cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                            cudaMemcpyHostToDevice, m.cs);
                        stats_.experts_cpu += n_cpu;
                    }
                    // no reading from a layer the share could not change (nothing taken) or with one-time costs
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (peer_now) {   // multi-GPU: the peer's rows are in Dm (or, without P2P, in host memory)
                        cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N, m.pp->host_rows, m.pp->back_rows * N, m.cs);
                    }
                    if (ds_now) {   // [claude] DP share: the other path's sums for this chunk
                        DpLink& L = *dp_link_;
                        const int peer = 1 - dp_index_;
                        {
                            std::unique_lock<std::mutex> lk(L.mu);
                            L.cv.wait(lk, [&] { return L.abort || L.sum_k[peer][(size_t) l] == dp_k; });
                            if (L.abort) { err = "prefill DP: the other GPU's path stopped"; return false; }
                        }
                        cudaStreamWaitEvent(m.cs, L.ev_sum[peer][(size_t) l], 0);
                        moe_combine_help16(m.Dm, m.slot_dev, m.w, m.ds_own, (int) NE, m.shared, m.sg,
                                           reinterpret_cast<const uint16_t*>(m.H), m.bo, T, m.cs);
                    } else if (fh_now) {
                        cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0);
                        moe_combine_help16(m.Dm, m.slot_dev, m.w, m.pp->ids_rp, (int) NE, m.shared, m.sg,
                                           reinterpret_cast<const uint16_t*>(m.H), m.bo, T, m.cs);
                        if (r_fut.valid() && r_async_on() && m.rsum_m != nullptr && m.rflag_m != nullptr && m.rsum_m_n >= (size_t) T * N) {
                            // [claude] the device waits for the CPU's flag and adds its sums from mapped memory; the
                            // thread is joined at the next layer's plan (or the chunk's end)
                            m.cs_rows += r_cpu_rows;
                            stats_.experts_cpu += (int64_t) r_cpu.size();
                            add_f32_mapped_wait(m.bo, m.rsum_m, T * N, m.rflag_m, m.rseq, m.cs);
                            m.r_pending = std::move(r_fut);
                        } else if (r_fut.valid()) {   // [claude] the routed walk: the CPU's weighted sums of its experts
                            const auto tw0 = Clock::now();
                            if (!r_fut.get()) { err = "prefill: a CPU expert of the routed walk failed"; return false; }
                            m.cs_wait_ms += ms_since(tw0);
                            m.cs_rows += r_cpu_rows;
                            stats_.experts_cpu += (int64_t) r_cpu.size();
                            cudaMemcpyAsync(m.rsum_dev, m.rsum_h, (size_t) T * N * sizeof(float), cudaMemcpyHostToDevice, m.cs);
                            add_f32(m.bo, m.rsum_dev, T * N, m.cs);
                        }
                    } else if (peer_now && m.pp->sums && m.pp->f16)
                        moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum16, m.pp->back_at, m.bo, T, m.cs);
                    else if (peer_now && m.pp->sums)
                        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum, m.pp->back_at, m.bo, T, m.cs);
                    else
                        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs,
                                    use_mmq && !fused_l && lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr);
                    pt.mark(kPfAfterComb, cs);
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {
                        cudaStreamSynchronize(m.cs);
                        auto bad = [&](const float* d, int64_t n) {
                            std::vector<float> h((size_t) n);
                            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
                            int64_t c = 0;
                            for (float v : h) c += !std::isfinite(v);
                            return c;
                        };
                        // (fused: GU and H hold the grouping tables and int8 rows, not floats)
                        // (the CPU's rows, the last rows_cpu of GU and H, are never written by the GPU: not checked)
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l ? 0 : bad(m.GU, gpu_rows * kFF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N);   // (Dm: a non-TP read never runs on a compact layout)
                        const int64_t bh = m.H && !fused_l ? bad(m.H, gpu_rows * kFF) : -1;
                        static int64_t reported = -1;
                        if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                        }
                    }
                    }   // [claude] (TP prefill: else)
                }
                // [claude] STRATA_TP_DEBUG=1 (debug): the first non-finite value of this path's rows, per chunk
                if (static const bool tpdbg = std::getenv("STRATA_TP_DEBUG") != nullptr; tpdbg) {
                    cudaStreamSynchronize(m.cs);
                    auto bad = [&](const float* d, int64_t cnt) {
                        std::vector<float> h((size_t) cnt);
                        cudaMemcpy(h.data(), d, (size_t) cnt * 4, cudaMemcpyDeviceToHost);
                        int64_t c = 0; double mx = 0;
                        for (float x : h) { if (!std::isfinite(x)) ++c; else mx = std::max(mx, (double) std::fabs(x)); }
                        return std::make_pair(c, mx);
                    };
                    static int64_t said_chunk = -1;
                    const auto b1 = bad(m.bo + o0 * N, To * N), b2 = bad(m.R + o0 * D, To * D), b3 = bad(m.mixed + o0 * N, To * N);
                    if ((b1.first || b2.first || b3.first || l < 3) && said_chunk != stats_.chunks * 2 + dp_index_)
                        std::fprintf(stderr, "strata TP dbg: card %d chunk %lld layer %lld half %d: bo %lld (max %.3g) R %lld (max %.3g) mixed %lld (max %.3g)\n",
                                     dp_index_, (long long) stats_.chunks, (long long) l, half, (long long) b1.first, b1.second,
                                     (long long) b2.first, b2.second, (long long) b3.first, b3.second);
                    if (b1.first || b2.first || b3.first) said_chunk = stats_.chunks * 2 + dp_index_;
                }
                pt.mark(kPfHcWrite, cs);   // the write-back (and the next half's norm) on its own line; it used to be charged to the phase before
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // control vector)
                const int64_t nl = half == 0 ? l : l + 1;
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && cvec_fuse() && !gr_unfused() && nl < LE && !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !gr_unfused() && nl < LE && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    // STRATA_CVEC_FUSE_CHECK=N: on the first N fused writes, also run the three-kernel path on a copy
                    // of R and report whether R, the row scales and the BF16 image are bit-identical
                    static int checks = [] { const char* e = std::getenv("STRATA_CVEC_FUSE_CHECK"); return e ? std::atoi(e) : 0; }();
                    if (checks > 0) {
                        --checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        cudaMalloc(&Rc, (size_t) T * D * 4); cudaMalloc(&rc, (size_t) T * HC * 4);
                        cudaMalloc(&xc, (size_t) T * D * 2);
                        cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs);
                        gr_write(Rc, m.bo, m.inj, HC, T, m.cs);
                        strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                        gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                        gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                              strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                              m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                        std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                        cudaMemcpyAsync(a.data(), m.R, a.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(b.data(), Rc, b.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(ra.data(), m.grs, ra.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(rb.data(), rc, rb.size() * 4, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xa.data(), m.xn16, xa.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaMemcpyAsync(xb.data(), xc, xb.size() * 2, cudaMemcpyDeviceToHost, m.cs);
                        cudaStreamSynchronize(m.cs);
                        cudaFree(Rc); cudaFree(rc); cudaFree(xc);
                        std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                     (long long) l, (long long) T,
                                     std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                     std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {   // [claude] TP prefill: this GPU's rows (o0, To; the whole chunk otherwise)
                    gr_write_norm_rs(R_o, m.bo + o0 * N, inj_o, HC, (const float*) wnn->data, EPS, grs_o, xn16_o, To, m.cs,
                                     xn16lo_o, ldx, xf16);
                    normed = true;
                } else {
                    gr_write(R_o, m.bo + o0 * N, inj_o, HC, To, m.cs);
                }
                if (steered && !cv_fused)   // --control-vector-scaled
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                // [claude] DP: the layer's state (written by its attention half) to the other GPU for chunk k+1
                if (dp && half == 0 && !dp_publish(l, dp_k, p0, T, err)) return false;
#if defined(STRATA_HAVE_DFLASH2)
                if (!tap_block_ && half == 1 && tap_rows > 0 && tap_slot[(size_t) l] >= 0)   // DFlash2: this layer's completed output, mean of the streams
                    strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_layers_.size() * N, N,
                                                  (int) HC, (int) tap_rows, m.cs);
#endif
            }
        }
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (m.r_pending.valid()) {   // [claude] the routed walk's last CPU thread
            const auto tw0 = Clock::now();
            if (!m.r_pending.get()) { err = "prefill: a CPU expert of the routed walk failed"; return false; }
            m.cs_wait_ms += ms_since(tw0);
        }
        if (issuer.joinable()) {
            issuer.join();
            if (a_failed.load(std::memory_order_acquire)) { err = iss_err; return false; }
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        stats_.tokens += T;
        if (m.hist_dev != nullptr) {   // [claude] route_hist: this chunk's counts join the prompt's (one small download)
            const size_t nh = (size_t) (m.g->n_layers * NE);
            std::vector<int32_t> hh(nh);
            if (cudaMemcpyAsync(hh.data(), m.hist_dev, nh * 4, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess &&
                cudaMemsetAsync(m.hist_dev, 0, nh * 4, m.cs) == cudaSuccess && cudaStreamSynchronize(m.cs) == cudaSuccess) {
                if (route_hist_.size() != nh) route_hist_.assign(nh, 0);
                for (size_t i = 0; i < nh; ++i) route_hist_[i] += hh[i];
            } else (void) cudaGetLastError();
        }
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            if (T > m.hand_cap[hand_buf_]) {   // stage B: grow this slot (the successor finished with it two chunks ago)
                const auto tgrow = Clock::now();
                const int64_t rows = handoff_grow_rows(T, std::max<int64_t>(T, m.hand_max));
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: the hand-off grow's stream sync: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                float* fresh = nullptr;
                const bool test_fail = handoff_grow_test_fail();
                const bool pinned = !test_fail && m.hand_pageable[hand_buf_].empty() &&
                                    core::host_alloc_guarded((void**) &fresh, (size_t) rows * D * 4, cudaHostAllocPortable) == cudaSuccess;
                if (pinned) {
                    core::host_free_guarded(m.hand[hand_buf_]);
                    m.hand[hand_buf_] = fresh;
                } else {
                    // the pin was refused (RAM or the pin budget): the slot goes pageable instead of failing the request -
                    // the D2H / H2D copies of a pageable buffer stage through HIP (slower, the same bytes)
                    (void) cudaGetLastError();
                    // todo 7 (Fable stall5): the new vector first, then free and swap - a failed allocation leaves the slot
                    // as it was (hand and hand_cap still agree), so a later request can use it
                    std::vector<float> grown;
                    try {
                        if (test_fail) throw std::bad_alloc();
                        grown.resize((size_t) rows * D);
                    } catch (const std::bad_alloc&) {
                        err = "prefill: the hand-off buffer could not grow to " + std::to_string(rows) + " rows (no RAM)";
                        return false;
                    }
                    if (m.hand_pageable[hand_buf_].empty()) core::host_free_guarded(m.hand[hand_buf_]);
                    m.hand_pageable[hand_buf_].swap(grown);
                    m.hand[hand_buf_] = m.hand_pageable[hand_buf_].data();
                }
                m.hand_cap[hand_buf_] = rows;
                std::fprintf(stderr, "strata prefill: hand-off buffer %d grown to %lld rows%s for a %lld-row chunk on CUDA%d, grown in %.0f ms\n",
                             hand_buf_, (long long) rows, pinned ? "" : " (pageable: the pin was refused)", (long long) T, m.device,
                             ms_since(tgrow));
            }
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
#if __has_include("strata/core/geometry_selected.hpp")
            if (hold_) {   // [claude 12-24] run_ahead: the rows are in RAM; run_rest goes on from here
                held_.on = true; held_.single = single_chunk; held_.chunked = pipe_chunked; held_.T = T; held_.p0 = p0; held_.buf = hand_buf_;
                held_.tap_rows = held_.tap_t0 = 0;
#if defined(STRATA_HAVE_DFLASH2)
                if (tap_rows > 0) {
                    held_.tap_rows = tap_rows; held_.tap_t0 = tap_t0;
                    if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
                }
#endif
                continue;
            }
#endif
#if defined(STRATA_HAVE_DFLASH2)
            if (tap_rows > 0 && on_taps) {   // [claude] df2q4 TP: an earlier stage's own taps (set_tap_partial), before the buffer is reused
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
                if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
            }
#endif
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            next_->hand_in_ = h;
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
            next_->hand_pieces_ = hp;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                read_thread_place();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = std::getenv("STRATA_PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th (appended)
            cudaStreamSynchronize(m.cs);                                  // position (A/B quality of this path)
            // [claude] TP prefill: each path its own rows, into <file>.tp0 / .tp1
            const std::string dpath = tp ? std::string(dump) + ".tp" + std::to_string(dp_index_) : std::string(dump);
            if (std::FILE* f = std::fopen(dpath.c_str(), "ab")) {   // every request appended (each starts at position 0)
                std::vector<float> row((size_t) D);
                for (int64_t t = o0 + (64 - (p0 + o0) % 64) % 64; t < o0 + To; t += 64) {
                    cudaMemcpy(row.data(), m.R + t * D, (size_t) D * 4, cudaMemcpyDeviceToHost);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = m.own_rows ? nullptr : std::getenv("STRATA_PREFILL_DUMP_R_ALL")) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            cudaStreamSynchronize(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    cudaMemcpy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4, cudaMemcpyDeviceToHost);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_rows > 0 && on_taps) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
        }
#endif
#if STRATA_QSA_DPF_LAYOUT
        if (tp && tp_final_ != nullptr) {   // [claude lctx-20261211] on_tp_final: this chunk's K/V (host copy included) is enqueued
            TpFinal& F = *tp_final_;
            const int i = dp_index_;
            const int64_t kk = F.k[i] + 1;   // (this thread is k[i]'s only writer)
            if (cudaEventRecord(F.ev[i][kk % TpFinal::kRing], m.cs) == cudaSuccess) {
                {
                    std::lock_guard<std::mutex> lk(F.mu);
                    F.end[i][kk % TpFinal::kRing] = p0 + T;
                    F.k[i] = kk;
                }
                F.cv.notify_all();
            }
        }
#endif
        // [claude] TP prefill: the drafter's GPU (the second path) reports its rows of the chunk, and the first path's rows
        // too where they are among the prompt's last `min_last` positions (sent here first)
        int64_t rep0 = 0;
        if (tp) {
            const int64_t want = std::clamp<int64_t>(tp_report_from_ - p0, 0, T);
            rep0 = std::min(want, tsplit);
            if (want < tsplit) {
                if (dp_index_ == 0) {
                    Impl& pm = *dp_peer_->impl_;
                    // (STRATA_TP_PREFILL_OWNROWS: the drafter's path's R starts at row `want` for this chunk)
                    if (!tp_send(0, kXEnd, pm.own_rows ? pm.R_a : pm.R + want * D, m.R + want * D, (size_t) ((tsplit - want) * D) * 4, err) ||
                        !tp_post(0, kXEnd, err))
                        return false;
                } else if (!tp_take(0, kXEnd, m.cs, err)) return false;
            }
            if (dp_index_ == 1 && rep0 >= T) rep0 = tsplit;   // (nothing of the tail here: its own rows, as DP reports)
        }
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R + rep0 * D, T - rep0, p0 + rep0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
        if (tp) ++tp_chunk_;   // [claude] TP prefill: the exchanges of the next chunk
    }
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (!m.own_rows && std::getenv("STRATA_DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        cudaStreamSynchronize(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            cudaMemcpy(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = (n - 1) < first_step ? (n - 1) : (n - 1 - first_step) % C;   // the row in the last chunk (ramp-aware)
        std::fprintf(stderr, "strata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (PR.ready()) { std::fprintf(stderr, "; PLE history"); bad(PR.hist, (int64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM); }
        std::fprintf(stderr, "; GDN state 0");
        bad(STRATA_GDN_FLAT(ss), 64 * 1024);
        std::fprintf(stderr, "\n");
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    stats_.ms_total += ms_since(t_start);
    {
        static const bool f16_range = std::getenv("STRATA_F16_RANGE") != nullptr;
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (m.tpw_used > 0) {   // [claude] STRATA_TP_WAIT_TIMING (see Impl::tpw_ev)
            static const char* xn[8] = {"gdn in", "gdn out", "qkv", "moe in", "moe sum", "ple", "ple2", "end"};
            double gpu[8] = {}; int cnt[8] = {};
            for (size_t k = 0; k + 1 < m.tpw_used; k += 2) {
                float ms = 0.0f;
                if (cudaEventSynchronize(m.tpw_ev[k + 1]) == cudaSuccess && cudaEventElapsedTime(&ms, m.tpw_ev[k], m.tpw_ev[k + 1]) == cudaSuccess) {
                    gpu[m.tpw_x[k]] += ms; ++cnt[m.tpw_x[k]];
                }
            }
            std::string wl; double gt = 0, ht = 0;
            for (int k = 0; k < 8; ++k) {
                if (cnt[k] == 0 && m.tpw_host_ms[k] <= 0) continue;
                char wb[128];
                std::snprintf(wb, sizeof wb, " %s %.1f / %.1f (%d)", xn[k], gpu[k], m.tpw_host_ms[k], cnt[k]);
                wl += wb; gt += gpu[k]; ht += m.tpw_host_ms[k]; m.tpw_host_ms[k] = 0;
            }
            std::fprintf(stderr, "strata prefill timing: device %d TP waits (GPU stalled ms / host waited ms (n)): total %.1f / %.1f:%s"
                                 " | host: wait_issued %.1f, MoE pass 1 %.1f, pass 2 %.1f ms\n",
                         m.device, gt, ht, wl.c_str(), m.tpw_wi_ms, m.tpw_p1_ms, m.tpw_p2_ms);
            m.tpw_wi_ms = m.tpw_p1_ms = m.tpw_p2_ms = 0;
            m.tpw_used = 0;
        }
        // [claude] what this run's experts came from (a TP card holds half of every layer's hot experts)
        std::fprintf(stderr, "strata prefill timing: device %d experts: %lld streamed (%lld straight from the pinned arena), "
                             "%lld resident, %lld on the CPU\n", m.device, (long long) stats_.experts_streamed,
                     (long long) stats_.experts_dma, (long long) stats_.experts_resident, (long long) stats_.experts_cpu);
        if (m.cs_rows > 0) {
            std::fprintf(stderr, "strata prefill timing: device %d CPU share: %lld rows, CPU thread %.0f ms, the host waited %.0f ms for it\n",
                         m.device, (long long) m.cs_rows, m.cs_cpu_ms, m.cs_wait_ms);
            m.cs_rows = 0; m.cs_cpu_ms = m.cs_wait_ms = 0;
        }
        if (m.pp && m.pp->hres_experts > 0)
            std::fprintf(stderr, "strata prefill timing: device %d: %lld experts computed by the helper from its own cache\n",
                         m.device, (long long) m.pp->hres_experts);
        if (pe.on) {
            int pd = 0; cudaGetDevice(&pd); cudaSetDevice(pe.dev); cudaStreamSynchronize(m.pp->s); pe.fold(); cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (std::getenv("STRATA_STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        cudaStreamSynchronize(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            cudaMemcpy(b.data(), STRATA_GDN_FLAT(ss) + (size_t) i * gdn_floats, b.size(), cudaMemcpyDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);   // (the ring is the device's that is current at its first use)
        // a text chunk's largest pageable uploads through the ring: the routing tables (and their ids down, T x K
        // each); the PLE rows when they could not be pinned (T x N).  A picture's rows are not covered.
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

#if __has_include("strata/core/geometry_selected.hpp")
bool Prefill::ahead_ready(int64_t n) const {
    const char* why = nullptr;
    if (next_ == nullptr || next_->next_ != nullptr || impl_ == nullptr || next_->impl_ == nullptr) why = "not two stages";
    else if (dp_active_ || tp_active_) why = "another read path is on";
    else if (n > impl_->hand_cap[0] || n > impl_->hand_cap[1]) why = "the hand-off buffers";
    for (const Prefill* p = this; p != nullptr && why == nullptr; p = p->next_) {
        if (n > p->impl_->T) why = "a stage's buffers";
        else if (n > p->help_own_T_.load()) why = "the help's buffers";
    }
    static const bool say = [] { const char* v = std::getenv("STRATA_TRACE"); return v != nullptr && v[0] != '0'; }();
    if (why != nullptr && say)
        std::fprintf(stderr, "strata prefill: %lld tokens cannot be read ahead: %s (layout %lld / %lld, hand-off %lld / %lld)\n", (long long) n, why,
                     impl_ ? (long long) impl_->T : 0, next_ && next_->impl_ ? (long long) next_->impl_->T : 0,
                     impl_ ? (long long) impl_->hand_cap[0] : 0, impl_ ? (long long) impl_->hand_cap[1] : 0);
    return why == nullptr;
}

bool Prefill::run_ahead(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    held_.on = false;   // [claude 12-24] a prompt read ahead before and left behind gives way (its rows are written over; it refused, and no read-ahead ran again)
    held_tokens_.assign(tokens, tokens + n);
    hold_ = true;
    const bool ok = run_impl(held_tokens_.data(), n, pos0, err);
    hold_ = false;
    if (!ok) { held_.on = false; (void) cudaGetLastError(); }   // (optional work: an error left set ends the engine at the next check; a sticky one stays)
    else if (!held_.on || held_.T != n) { held_.on = false; err = "prefill: a read-ahead must be one chunk"; return false; }
    return ok;
}

#if __has_include("strata/core/geometry_selected.hpp")
bool Prefill::run_rest(std::string& err) {
    const int64_t a = held_.p0, b = held_.p0 + held_.T;
    if (on_view && !on_view(ViewStep::split_begin, a, b, err)) return false;
    const bool ok = run_rest_stages(err);
    std::string e;
    if (on_view && !on_view(ViewStep::split_end, a, ok ? b : a, e)) { if (ok) err = e; return false; }
    return ok;
}
bool Prefill::run_rest_stages(std::string& err) {
#else
bool Prefill::run_rest(std::string& err) {
#endif
    if (!held_.on) { err = "prefill: nothing is read ahead"; return false; }
    held_.on = false;
    Impl& m = *impl_;
    std::string de;
    if (!drain_pipeline(de)) { err = de; return false; }   // (the prompt before: its reader has waited for it already)
    if (held_.buf != hand_buf_) { err = "prefill: the rows read ahead are gone"; return false; }
#if defined(STRATA_HAVE_DFLASH2)
    if (held_.tap_rows > 0 && on_taps) {
        const core::OnDevice on(m.device);
        if (!on_taps(tap_dev_, held_.tap_rows, held_.p0 + held_.tap_t0, err)) return false;
    }
#endif
    if (on_stage_chunk && !on_stage_chunk(held_.p0 + held_.T, err)) return false;
    next_err_.clear();
    next_->kv_reach_ = held_.p0 + held_.T;
    next_->hand_in_ = m.hand[hand_buf_];
    next_->hand_ev_ = m.hand_pieces > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_]) : nullptr;
    next_->hand_pieces_ = m.hand_pieces;
    next_->single_chunk_ = held_.single;
    next_->pipe_chunked_ = held_.chunked;
    hand_buf_ ^= 1;
    if (!on_first_stage) {
        if (!next_->run_impl(held_tokens_.data(), held_.T, held_.p0, next_err_)) { err = next_err_; return false; }
        return next_->drain_pipeline(err);
    }
    // the later stage on its worker, and this one reads the next prompt meanwhile (its tokens go to held_tokens_: ours move out)
    if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
    next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tk = std::move(held_tokens_), T = held_.T, p0 = held_.p0] {
        const bool r = next_->run_impl(tk.data(), T, p0, next_err_);
        (void) cudaGetLastError();
        return r;
    }));
    on_first_stage();
    return drain_pipeline(err);
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
std::function<bool(Prefill::ViewStep, int64_t, int64_t, std::string&)> Prefill::on_view;
bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    const bool view = on_view && stage_lb_ == 0 && next_ != nullptr && !tp_active_ && !dp_active_;
    if (view && !on_view(ViewStep::split_begin, pos0, pos0 + n, err)) return false;
    const bool ok = run_stages(tokens, n, pos0, err);
    std::string e;
    if (view && !on_view(ViewStep::split_end, pos0, ok ? pos0 + n : pos0, e)) { if (ok) err = e; return false; }
    return ok;
}
bool Prefill::run_stages(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#else
bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#endif
#if defined(STRATA_GPU_METAL)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = strata::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
#if STRATA_PF_POOL
    for (Prefill* p = this; p != nullptr; p = p->next_) p->impl_->pool_refresh();   // [claude] q4pf2: the decode table may have moved
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    held_.on = false;   // [claude 12-24] this read takes the stage's session and hand-off rows: what was held is gone
    // STRATA_TEST_READ_HOLD=1 (test only): every prompt that could be read ahead goes through the two halves
    static const bool hold_test = [] { const char* v = std::getenv("STRATA_TEST_READ_HOLD"); return v != nullptr && v[0] == '1'; }();
    if (hold_test && ahead_ready(n)) {
        static int said = 0;
        if (said++ < 3) std::fprintf(stderr, "strata prefill: test: %lld tokens read in two halves\n", (long long) n);
        return run_ahead(tokens, n, pos0, err) && run_rest(err);
    }
#endif
    const bool body_ok = run_impl(tokens, n, pos0, err);
#if __has_include("strata/core/geometry_selected.hpp")
    if (body_ok && on_first_stage) on_first_stage();
#endif

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    // STRATA_MMQ_DIRECT=1 with STRATA_MMQ_DIRECT_LOG=1 (a check, not a default): each stage's totals so far - how many
    // resident experts its prompt MMQ read in their slots, of all its resident and streamed ones
    if (mmq::direct_mode() == 1) {
        static const bool log = [] { const char* v = std::getenv("STRATA_MMQ_DIRECT_LOG"); return v && std::atoi(v) != 0; }();
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}

// ======================= [claude] dual data-parallel prompt path (docs/DP_PREFILL_DESIGN.md) =======================

std::shared_ptr<Prefill::DpLink> Prefill::make_dp_link(int n_layers, int dev_a, int dev_b, std::string& err) {
    auto L = std::make_shared<DpLink>();
    L->dev[0] = dev_a;
    L->dev[1] = dev_b;
    for (int i = 0; i < 2; ++i) {
        const core::OnDevice on(L->dev[i]);
        L->pub[i].assign((size_t) n_layers, -1);
        L->ev[i].assign((size_t) n_layers, nullptr);
        for (int l = 0; l < n_layers; ++l)
            if (cudaEventCreateWithFlags(&L->ev[i][(size_t) l], cudaEventDisableTiming) != cudaSuccess) {
                err = "prefill DP: events";
                return nullptr;
            }
        if (tp_prefill_env()) {   // [claude] TP prefill: the exchanges' events
            L->tseq[i].assign((size_t) n_layers * DpLink::kTpX, -1);
            L->tev[i].assign((size_t) n_layers * DpLink::kTpX, nullptr);
            for (cudaEvent_t& e : L->tev[i])
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "prefill TP: events"; return nullptr; }
        }
        if (dp_share_env()) {   // [claude] DP share: the mailbox and its events
            L->req[i].assign((size_t) n_layers, DpLink::DsReq{});
            L->sum_k[i].assign((size_t) n_layers, -1);
            for (auto* v : {&L->ev_in[i], &L->ev_pdone[i], &L->ev_sum[i]}) {
                v->assign((size_t) n_layers, nullptr);
                for (cudaEvent_t& e : *v)
                    if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "prefill DP: share events"; return nullptr; }
            }
        }
        // direct copies between the two cards where the platform allows it (else cudaMemcpyPeer stages through RAM)
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, L->dev[i], L->dev[1 - i]) == cudaSuccess && can) {
            const cudaError_t e = cudaDeviceEnablePeerAccess(L->dev[1 - i], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
                std::fprintf(stderr, "prefill DP: peer access CUDA%d -> CUDA%d failed: %s\n", L->dev[i], L->dev[1 - i],
                             cudaGetErrorString(e));
            }
            cudaGetLastError();
        }
        std::fprintf(stderr, "prefill DP: CUDA%d -> CUDA%d peer access %s\n", L->dev[i], L->dev[1 - i], can ? "on" : "off");
    }
    return L;
}

void Prefill::set_dp(Prefill* peer, core::SessionState* foreign, int64_t own_lb, int64_t own_le,
                     std::shared_ptr<DpLink> link, int index) {
    dp_peer_ = peer;
    dp_foreign_ = foreign;
    dp_own_lb_ = own_lb;
    dp_own_le_ = own_le;
    dp_link_ = std::move(link);
    dp_index_ = index;
}

namespace {
// the state of a GDN / QSA ordinal in whichever of a DP path's two sessions holds it
float* dp_gdn_of(core::SessionState& own, core::SessionState* foreign, int64_t gi, uint64_t floats) {
    core::SessionState& S = (gi >= own.gdn_ord0 && gi < own.gdn_ord0 + own.gdn_alloc) || foreign == nullptr ? own : *foreign;
    return STRATA_GDN_FLAT(S) + (size_t) (gi - S.gdn_ord0) * floats;
}
core::QsaState& dp_qsa_of(core::SessionState& own, core::SessionState* foreign, int64_t qi) {
    return (qi >= own.qsa_ord0 && qi < own.qsa_ord0 + own.qsa_alloc) || foreign == nullptr ? own.qsa_states[qi]
                                                                                            : foreign->qsa_states[qi];
}
core::PleRun& dp_ple_of(core::SessionState& own, core::SessionState* foreign) {
    return (!own.ple.ready() && foreign != nullptr && foreign->ple.ready()) ? foreign->ple : own.ple;
}
}  // namespace

bool Prefill::dp_wait(int64_t l, int64_t k, std::string& err) {
    DpLink& L = *dp_link_;
    const int peer = 1 - dp_index_;
    {
        std::unique_lock<std::mutex> lk(L.mu);
        L.cv.wait(lk, [&] { return L.abort || L.pub[peer][(size_t) l] >= k - 1; });
        if (L.abort) { err = "prefill DP: the other GPU's path stopped"; return false; }
    }
    // the event was recorded for chunk k-1 (the peer records it again only after this path published chunk k)
    if (cudaStreamWaitEvent(impl_->cs, L.ev[peer][(size_t) l], 0) != cudaSuccess) {
        err = std::string("prefill DP: cross-device wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Prefill::dp_publish(int64_t l, int64_t k, int64_t p0, int64_t T, std::string& err) {
    Impl& m = *impl_;
    Impl& pm = *dp_peer_->impl_;
    DpLink& L = *dp_link_;
    const core::ModelGeometry& g = *m.g;
    const int me = dp_index_;
    const int my_dev = m.device, peer_dev = pm.device;
    int64_t qi = 0, gi = 0;
    for (int64_t i = 0; i < l; ++i) (core::is_qsa_layer(g, i) ? qi : gi) += 1;
    bool ok = true;
    auto cp = [&](void* dst, const void* src, size_t bytes) {
        if (ok && bytes > 0 && cudaMemcpyPeerAsync(dst, peer_dev, src, my_dev, bytes, m.cs) != cudaSuccess) ok = false;
    };
    if (core::is_qsa_layer(g, l)) {
        // the K/V went to the shared host copy (the append); the indexer's rows of this chunk, its tail, dead slot and
        // block position go to the other path's state
        const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
        const core::QsaState& a = dp_qsa_of(*m.ss, dp_foreign_, qi);
        core::QsaState& b = dp_qsa_of(*pm.ss, dp_peer_->dp_foreign_, qi);
        const int64_t D = g.idx_key_dim, blk = s.idx_block;
        strata::core::flat_keys_only(a, "prefill (chunk copy)"); strata::core::flat_keys_only(b, "prefill (chunk copy)");
        const int64_t r0 = std::min<int64_t>(p0 / blk, a.idx_pooled_rows);
        const int64_t r1 = std::min<int64_t>((p0 + T) / blk + 2, a.idx_pooled_rows);
        if (r1 > r0) cp(b.idx_pooled + r0 * D, a.idx_pooled + r0 * D, (size_t) ((r1 - r0) * D) * 4);
        cp(b.idx_tail, a.idx_tail, (size_t) ((blk - 1) * D) * 4);
        cp(b.idx_dead, a.idx_dead, (size_t) D * 4);
        cp(b.idx_block_pos, a.idx_block_pos, 4);
    } else {
        const uint64_t floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        cp(dp_gdn_of(*pm.ss, dp_peer_->dp_foreign_, gi, floats), dp_gdn_of(*m.ss, dp_foreign_, gi, floats), (size_t) floats * 4);
    }
    if (l == 1) {
        core::PleRun& a = dp_ple_of(*m.ss, dp_foreign_);
        core::PleRun& b = dp_ple_of(*pm.ss, dp_peer_->dp_foreign_);
        if (a.hist != nullptr && b.hist != nullptr)
            cp(b.hist, a.hist, (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * 4);
    }
    if (!ok || cudaEventRecord(L.ev[me][(size_t) l], m.cs) != cudaSuccess) {
        err = std::string("prefill DP: the state hand-off of layer ") + std::to_string(l) + ": " +
              cudaGetErrorString(cudaGetLastError());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(L.mu);
        L.pub[me][(size_t) l] = k;
    }
    L.cv.notify_all();
    return true;
}

bool Prefill::run_dp(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                     int64_t min_last, std::string& err) {
#if STRATA_PF_POOL
    a.impl_->pool_refresh(); b.impl_->pool_refresh();   // [claude] q4pf2
#endif
    if (!a.dp_link_ || a.dp_link_ != b.dp_link_ || a.dp_peer_ != &b || b.dp_peer_ != &a) {
        err = "prefill DP: the two paths are not linked";
        return false;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    const int64_t C = std::min({chunk, a.impl_->solo_cap(), b.impl_->solo_cap()});   // [claude] q4ctx: a compact TP layout's rows
#else
    const int64_t C = std::min({chunk, a.impl_->T, b.impl_->T});   // the current layouts (relayout may be < T_max)
#endif
    if (pos0 % strata::kernels::qsa_real_shapes().idx_block != 0) {
        // a continuation from the middle of a K/V block: the owner may hold that block resident (decode's map) and
        // the other path's append would not reach its slot - the pipeline reads such a prompt
        err = "prefill DP: the prompt starts inside a K/V block";
        return false;
    }
    // an even number of balanced chunks (multiples of 256), the last one on b (the drafter's GPU)
    int64_t k = std::max<int64_t>(2, (n + C - 1) / C);
    if (k & 1) ++k;
    int64_t step = ((n + k - 1) / k + 255) / 256 * 256;
    if (step > C) { err = "prefill DP: the plan does not fit the chunk"; return false; }
    std::vector<DpChunk> plan;
    for (int64_t c0 = 0; c0 < n; c0 += step) plan.push_back({c0, std::min(step, n - c0), (int64_t) plan.size(), 0});
    for (size_t i = 0; i < plan.size(); ++i) plan[i].who = ((plan.size() - 1 - i) % 2 == 0) ? 1 : 0;
    if (plan.size() < 2 || plan.back().T < min_last) { err = "prefill DP: the prompt is too short for the plan"; return false; }
    // per prompt: the plan, each path's residency view (the experts of the layers it does not own are streamed), the
    // layer range, no stage chaining or per-stage checkpoint parts
    struct Saved { int64_t lb, le; Prefill* next; const int32_t* res; std::function<bool(int64_t, std::string&)> osc; };
    Saved sv[2];
    Prefill* P[2] = {&a, &b};
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        Impl& xm = *X.impl_;
        const int64_t E = xm.g->n_expert, NL = xm.g->n_layers;
        sv[i] = {X.stage_lb_, X.stage_le_, X.next_, xm.host_res, X.on_stage_chunk};
        X.dp_res_.assign((size_t) (NL * E), -1);
        if (xm.host_res != nullptr)
            for (int64_t l = X.dp_full_res_ ? 0 : X.dp_own_lb_; l < (X.dp_full_res_ ? NL : X.dp_own_le_); ++l)
                std::copy(xm.host_res + l * E, xm.host_res + (l + 1) * E, X.dp_res_.begin() + l * E);
        xm.host_res = X.dp_res_.data();
        X.stage_lb_ = 0;
        X.stage_le_ = NL;
        X.next_ = nullptr;
        X.hand_in_ = nullptr;   // a pipeline run leaves the previous stage's hand-off buffer here: DP embeds its tokens
        X.on_stage_chunk = nullptr;
        X.dp_plan_ = plan;
        X.dp_last_p0_ = pos0 + plan.back().c0;
        X.dp_active_ = true;
    }
    {
        std::lock_guard<std::mutex> lk(a.dp_link_->mu);
        for (int i = 0; i < 2; ++i) std::fill(a.dp_link_->pub[i].begin(), a.dp_link_->pub[i].end(), (int64_t) -1);
        a.dp_link_->abort = false;
        for (int i = 0; i < 2; ++i) {   // [claude] DP share: an empty mailbox
            for (auto& r : a.dp_link_->req[i]) r = DpLink::DsReq{};
            std::fill(a.dp_link_->sum_k[i].begin(), a.dp_link_->sum_k[i].end(), (int64_t) -1);
        }
    }
    // [claude] DP share: two chunks (one each), both layouts with its buffers; its help streams live for this prompt
    const bool ds = dp_share_env() && plan.size() == 2 && !a.dp_link_->req[0].empty() && a.impl_->ds_own != nullptr &&
                    b.impl_->ds_own != nullptr && a.impl_->ds_th > 0 && b.impl_->ds_th > 0;
    for (int i = 0; i < 2 && ds; ++i) {
        Impl& xm = *P[i]->impl_;
        const core::OnDevice on(xm.device);
        const size_t nf = (size_t) (xm.g->n_layers * xm.g->n_expert);
        if (xm.ds_flags_n < nf) {
            if (xm.ds_keep) cudaFree(xm.ds_keep);
            if (xm.ds_help) cudaFree(xm.ds_help);
            xm.ds_keep = xm.ds_help = nullptr;
            if (cudaMalloc((void**) &xm.ds_keep, nf) != cudaSuccess || cudaMalloc((void**) &xm.ds_help, nf) != cudaSuccess) {
                cudaGetLastError();
                xm.ds_flags_n = 0;
                continue;
            }
            xm.ds_flags_n = nf;
        }
        if (xm.ds_hs == nullptr && cudaStreamCreateWithFlags(&xm.ds_hs, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            xm.ds_hs = nullptr;
        }
    }
    const bool ds_ok = ds && a.impl_->ds_hs && b.impl_->ds_hs && a.impl_->ds_flags_n && b.impl_->ds_flags_n;
    a.impl_->ds_on = b.impl_->ds_on = ds_ok;
    if (ds_ok) if (static bool said = false; !said) {
        said = true;
        std::fprintf(stderr, "strata prefill: DP share on: each expert both GPUs would stream is streamed by one of them "
                             "and computed for both chunks (STRATA_DP_SHARE=1, pieces of %lld tokens)\n", (long long) a.impl_->ds_th);
    }
    // the foreign sessions start from the owners' state at pos0: a fresh prompt's zeroed state, a resumed checkpoint,
    // or the live state of an earlier turn - never what the last DP prompt left in them
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        Prefill& Y = *P[1 - i];
        core::SessionState* F = X.dp_foreign_;
        core::SessionState& O = *Y.impl_->ss;   // the owner of F's layers
        if (F == nullptr) continue;
        const core::ModelGeometry& g = *X.impl_->g;
        const int dx = X.impl_->device, dy = Y.impl_->device;
        const core::OnDevice on(dx);
        bool ok = true;
        auto cp = [&](void* dst, const void* src, size_t bytes) {
            if (ok && bytes > 0 && cudaMemcpyPeerAsync(dst, dx, src, dy, bytes, X.impl_->cs) != cudaSuccess) ok = false;
        };
        const uint64_t floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        // [claude] STRATA_TP_SHARE_DP: the TP session used this VRAM since the last DP read - every table (the page
        // table, the K/V slot map) and pool back to a new sequence's, then the owners' state over it
        if (X.dp_foreign_shared_) {
            const int32_t pv0 = F->ple_prev[0], pv1 = F->ple_prev[1], pt = F->ple_token;
            core::session_zero(*F, g, nullptr, X.impl_->cs);
            F->ple_prev[0] = pv0; F->ple_prev[1] = pv1; F->ple_token = pt;
        }
        if (F->gdn_alloc > 0)
            cp(STRATA_GDN_FLAT(*F), STRATA_GDN_FLAT(O) + (size_t) (F->gdn_ord0 - O.gdn_ord0) * floats, (size_t) (F->gdn_alloc * floats) * 4);
        const strata::kernels::QsaShapes qs = strata::kernels::qsa_real_shapes();
        const int64_t Di = g.idx_key_dim, blk = qs.idx_block;
        for (int64_t q = F->qsa_ord0; q < F->qsa_ord0 + F->qsa_alloc; ++q) {
            core::QsaState& f = F->qsa_states[q];
            const core::QsaState& o = O.qsa_states[q];
            strata::core::flat_keys_only(f, "prefill (state copy)"); strata::core::flat_keys_only(o, "prefill (state copy)");
            const int64_t rows = std::min<int64_t>(f.idx_pooled_rows, pos0 / blk + 2);
            cp(f.idx_pooled, o.idx_pooled, (size_t) (rows * Di) * 4);
            cp(f.idx_tail, o.idx_tail, (size_t) ((blk - 1) * Di) * 4);
            cp(f.idx_dead, o.idx_dead, (size_t) Di * 4);
            cp(f.idx_block_pos, o.idx_block_pos, 4);
        }
        if (F->ple.ready() && O.ple.ready() && F->ple.hist != nullptr && O.ple.hist != nullptr)
            cp(F->ple.hist, O.ple.hist, (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * 4);
        if (!ok || cudaStreamSynchronize(X.impl_->cs) != cudaSuccess) {
            err = std::string("prefill DP: syncing the foreign state: ") + cudaGetErrorString(cudaGetLastError());
            for (int j = 0; j < 2; ++j) {   // undo the per-prompt settings
                P[j]->impl_->host_res = sv[j].res; P[j]->stage_lb_ = sv[j].lb; P[j]->stage_le_ = sv[j].le;
                P[j]->next_ = sv[j].next; P[j]->on_stage_chunk = std::move(sv[j].osc); P[j]->dp_active_ = false;
                P[j]->impl_->ds_on = false;
            }
            return false;
        }
    }
    const int32_t prev0[2] = {a.impl_->ss->ple_prev[0], a.impl_->ss->ple_prev[1]};
    for (int i = 0; i < 2; ++i) {   // both paths' sessions start from the same two tokens before pos0
        P[i]->impl_->ss->ple_prev[0] = prev0[0]; P[i]->impl_->ss->ple_prev[1] = prev0[1];
        if (P[i]->dp_foreign_) { P[i]->dp_foreign_->ple_prev[0] = prev0[0]; P[i]->dp_foreign_->ple_prev[1] = prev0[1]; }
    }
    std::string err_a;
    std::future<bool> fa = std::async(std::launch::async, [&] {
        strata::aux_cpus::pin_current_thread();
        read_thread_place();
        bool r = a.run_impl(tokens, n, pos0, err_a);
        if (r && a.on_dp_done) {   // its device idle first: nothing of this prompt reads its buffers after this
            const core::OnDevice on(a.impl_->device);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err_a = std::string("prefill DP: syncing the first path: ") + cudaGetErrorString(cudaGetLastError());
                r = false;
            } else r = a.on_dp_done(err_a);
        }
        if (!r) { std::lock_guard<std::mutex> lk(a.dp_link_->mu); a.dp_link_->abort = true; }
        a.dp_link_->cv.notify_all();
        return r;
    });
    std::string err_b;
    bool ok_b = b.run_impl(tokens, n, pos0, err_b);
    if (!ok_b) {
        { std::lock_guard<std::mutex> lk(a.dp_link_->mu); a.dp_link_->abort = true; }
        a.dp_link_->cv.notify_all();
    }
    const bool ok_a = fa.get();
    for (int i = 0; i < 2; ++i) {   // both paths' streams: every hand-off has landed before decode reads the owners'
        Prefill& X = *P[i];
        const core::OnDevice on(X.impl_->device);
        cudaStreamSynchronize(X.impl_->cs);
        if (X.impl_->ds_hs) {   // [claude] DP share: the help stream is the prompt's only (decode shares no HW queue with it)
            cudaStreamSynchronize(X.impl_->ds_hs);
            cudaStreamDestroy(X.impl_->ds_hs);
            X.impl_->ds_hs = nullptr;
        }
        X.impl_->ds_on = false;
        X.impl_->host_res = sv[i].res;
        X.stage_lb_ = sv[i].lb;
        X.stage_le_ = sv[i].le;
        X.next_ = sv[i].next;
        X.on_stage_chunk = std::move(sv[i].osc);
        X.dp_active_ = false;
    }
    int32_t last[2] = {prev0[0], prev0[1]};
    for (int64_t t = 0; t < n; ++t) { last[0] = last[1]; last[1] = (int32_t) tokens[t]; }
    for (int i = 0; i < 2; ++i) {
        P[i]->impl_->ss->ple_prev[0] = last[0]; P[i]->impl_->ss->ple_prev[1] = last[1];
        if (P[i]->dp_foreign_) { P[i]->dp_foreign_->ple_prev[0] = last[0]; P[i]->dp_foreign_->ple_prev[1] = last[1]; }
    }
    if (!ok_a || !ok_b) {
        err = !ok_b && !err_b.empty() && err_b.find("other GPU") == std::string::npos ? err_b : (!err_a.empty() ? err_a : err_b);
        return false;
    }
    return true;
}


// ---- [claude] TP prefill (docs/STRATA_TP_PREFILL_DESIGN_20261101.txt)
#if __has_include("strata/core/geometry_selected.hpp")
int64_t Prefill::tp_rows(int64_t chunk) { return (int64_t) tp_half_rows((size_t) chunk); }
#endif
bool Prefill::tp_prefill_env() { return tp_prefill_on(); }
bool Prefill::tp_ownrows_env() { return tp_prefill_on() && tp_ownrows_on(); }
#if STRATA_PF_POOL
void Prefill::set_prompt_pool(std::vector<int32_t> map, std::vector<const uint8_t*> ptrs) {
    Impl& m = *impl_;
    if (m.cache == nullptr || m.g == nullptr || map.size() != (size_t) (m.g->n_layers * m.g->n_expert)) return;
    const int32_t* live = m.pool_first >= 0 ? m.res_live : m.host_res;
    m.pool_map = std::move(map);
    m.pool_ptr = std::move(ptrs);
    m.pool_first = (int32_t) m.cache->full_slots();
    m.res_live = live;
    m.res_merged.assign(m.pool_map.size(), core::kNotResident);
    m.host_res = live != nullptr ? m.res_merged.data() : nullptr;
    m.pool_refresh();
}
int64_t Prefill::prompt_pool_size() const { return (int64_t) impl_->pool_ptr.size(); }
#endif
void Prefill::set_tp_layout(bool on) { g_tp_layout_next.store(on); }
bool Prefill::tp_layout_now() const { return impl_->tp_ids != nullptr; }

bool Prefill::tp_send(int64_t l, int x, void* dst, const void* src, size_t bytes, std::string& err) {
    (void) l; (void) x;
    Impl& m = *impl_;
    if (bytes == 0) return true;
    if (cudaEventRecord(m.tp_rdy, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.tp_cs, m.tp_rdy, 0) != cudaSuccess ||
        read_peer_copy(dst, dp_peer_->impl_->device, src, m.device, bytes, m.tp_cs) != cudaSuccess) {
        err = std::string("prefill TP: a copy to the other GPU: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Prefill::tp_post(int64_t l, int x, std::string& err) {
    Impl& m = *impl_;
    DpLink& L = *dp_link_;
    const size_t i = (size_t) l * DpLink::kTpX + (size_t) x;
    if (cudaEventRecord(m.tp_rdy, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.tp_cs, m.tp_rdy, 0) != cudaSuccess ||
        cudaEventRecord(L.tev[dp_index_][i], m.tp_cs) != cudaSuccess || cudaEventRecord(m.tp_done, m.tp_cs) != cudaSuccess) {
        err = std::string("prefill TP: an exchange event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(L.mu);
        L.tseq[dp_index_][i] = tp_chunk_;
    }
    L.cv.notify_all();
    return true;
}

bool Prefill::tp_take(int64_t l, int x, void* stream, std::string& err, int64_t want) {
    DpLink& L = *dp_link_;
    const int peer = 1 - dp_index_;
    const size_t i = (size_t) l * DpLink::kTpX + (size_t) x;
    if (want < 0) want = tp_chunk_;
    static const bool tpw = std::getenv("STRATA_TP_WAIT_TIMING") != nullptr;
    Impl& m = *impl_;
    const auto h0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(L.mu);
        L.cv.wait(lk, [&] { return L.abort || L.tseq[peer][i] >= want; });
        if (L.abort) { err = "prefill TP: the other GPU's path stopped"; return false; }
    }
    cudaEvent_t w0 = nullptr, w1 = nullptr;
    if (x == kXGi0) x = kXGin;   // [claude] q4tpidle P4: the GDN input half counts as "gdn in" in STRATA_TP_WAIT_TIMING
    else if (x >= kXGp0) x = kXGout;   // [claude] q4tpidle P3: the GDN out pieces count as "gdn out" (the event index i is taken above)
    if (tpw && x >= 0 && x < 8) {
        m.tpw_host_ms[x] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
        if (m.tpw_used + 2 > m.tpw_ev.size()) {
            for (int k = 0; k < 2; ++k) { cudaEvent_t e = nullptr; cudaEventCreate(&e); m.tpw_ev.push_back(e); m.tpw_x.push_back(0); }
        }
        w0 = m.tpw_ev[m.tpw_used]; w1 = m.tpw_ev[m.tpw_used + 1]; m.tpw_x[m.tpw_used] = x; m.tpw_used += 2;
        cudaEventRecord(w0, (cudaStream_t) stream);
    }
    if (cudaStreamWaitEvent((cudaStream_t) stream, L.tev[peer][i], 0) != cudaSuccess) {
        err = std::string("prefill TP: a cross-device wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (w1 != nullptr) cudaEventRecord(w1, (cudaStream_t) stream);
    return true;
}

// the GDN layers of this path's foreign session: its head half goes back to the owner (the other path's own session),
// through the owner's prompt buffers (idle now) and a merge that writes only that half
bool Prefill::tp_gdn_back(std::string& err) {
    Impl& m = *impl_;
    Prefill& Y = *dp_peer_;
    Impl& ym = *Y.impl_;
    core::SessionState* F = dp_foreign_;
    if (F == nullptr || F->gdn_alloc <= 0) return true;
    core::SessionState& O = *ym.ss;
    const core::ModelGeometry& g = *m.g;
    const uint64_t floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                            (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const size_t bytes = (size_t) (F->gdn_alloc * floats) * 4;
    if (bytes > (size_t) ym.dm_rows * N * 4) { err = "prefill TP: no room for the GDN hand-back"; return false; }   // [claude] loan-20261128: Dm's carved rows
    {
        const core::OnDevice on(m.device);
        if (cudaMemcpyPeerAsync(ym.Dm, ym.device, STRATA_GDN_FLAT(*F), m.device, bytes, m.cs) != cudaSuccess ||
            cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill TP: the GDN hand-back copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    const core::OnDevice on(ym.device);
    if (F->gdn_ord0 < O.gdn_ord0 || F->gdn_ord0 + F->gdn_alloc > O.gdn_ord0 + O.gdn_alloc) {
        err = "prefill TP: the foreign GDN layers are not the owner's";
        return false;
    }
    tp_gdn_merge(STRATA_GDN_FLAT(O) + (size_t) (F->gdn_ord0 - O.gdn_ord0) * floats, ym.Dm, F->gdn_alloc, (int64_t) floats, dp_index_, ym.cs);
    if (cudaStreamSynchronize(ym.cs) != cudaSuccess) {
        err = std::string("prefill TP: the GDN hand-back: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
void Prefill::tp_settle(cudaStream_t beside) {   // [claude 12-23] see prefill.hpp
    Impl& xm = *impl_;
    static const bool on = [] { const char* v = std::getenv("STRATA_TP_PREFILL_SETTLE"); return !(v && v[0] == '0'); }();
    if (!on || xm.tp_cs == nullptr) return;
    const core::OnDevice od(xm.device);
    if (beside != nullptr && strata_streams::queue_of(beside) != strata_streams::queue_of(xm.cs) && strata_streams::settle_onto(&xm.tp_cs, beside, "prefill.cpp", __LINE__)) {
        xm.tp_cs_stays = true;
        std::fprintf(stderr, "strata prefill TP: CUDA%d's exchange stream is on the expert-adapt stream's hardware queue\n", xm.device);
        return;
    }
    const hipStream_t apart[1] = {xm.cs};
    const int r = strata_streams::settle(&xm.tp_cs, apart, 1, "prefill.cpp", __LINE__);
    xm.tp_cs_stays = true;
    std::fprintf(stderr, "strata prefill TP: CUDA%d's exchange stream has a hardware queue apart from the prompt's own%s (made again %d time(s))\n",
                 xm.device, r < 0 ? ": NOT possible, still shared" : "", r < 0 ? -r - 1 : r);
}
bool Prefill::tp_warm(std::string& err) {   // [claude 12-21] see prefill.hpp
    Impl& xm = *impl_;
    if (std::getenv("STRATA_TP_PREFILL_XPRIO") || std::getenv("STRATA_TP_PREFILL_XQ")) return true;   // (experiments: their own streams)
    bool ok = true;
    if (xm.tp_cs == nullptr) ok = cudaStreamCreateWithFlags(&xm.tp_cs, cudaStreamNonBlocking) == cudaSuccess;
    if (ok && xm.tp_rdy == nullptr) ok = cudaEventCreateWithFlags(&xm.tp_rdy, cudaEventDisableTiming) == cudaSuccess;
    if (ok && xm.tp_done == nullptr) ok = cudaEventCreateWithFlags(&xm.tp_done, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) { (void) cudaGetLastError(); err = "prefill TP: the exchange stream or its events"; }
    return ok;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
bool Prefill::tp_stop_here(int64_t c0) {
    DpLink& L = *dp_link_;
    std::lock_guard<std::mutex> lk(L.mu);
    if (L.stop && L.stop_at < 0 && c0 > L.stop_asked) {
        L.stop_asked = c0;
        if (L.stop(c0)) L.stop_at = c0;
    }
    return L.stop_at == c0;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
bool Prefill::tp_pause_here(int64_t l, std::string& err) {
    DpLink& L = *dp_link_;
    if (!L.pause || !L.pause_due) return true;
    Impl& m = *impl_;
    auto gpu = [&](bool ok, const char* what) {
        if (!ok) err = std::string("prefill TP: a pause: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return ok;
    };
    // the host at most two layers ahead of the card: a pause that is due waits for two layers, not for the rest of the chunk
    cudaEvent_t& ev = m.pause_ev[m.pause_n & 1];
    if (ev == nullptr && !gpu(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess, "its event")) return false;
    if (m.pause_n >= 2 && !gpu(cudaEventSynchronize(ev) == cudaSuccess, "the layers before")) return false;
    if (!gpu(cudaEventRecord(ev, m.cs) == cudaSuccess, "its event")) return false;
    ++m.pause_n;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        if (L.pause_at[(size_t) l] != tp_chunk_) {
            L.pause_at[(size_t) l] = tp_chunk_;
            L.pause_go[(size_t) l] = L.pause_due() ? 1 : 0;
        }
        if (!L.pause_go[(size_t) l]) return true;
    }
    bool ok = cudaStreamSynchronize(m.cs) == cudaSuccess && cudaStreamSynchronize(m.copy) == cudaSuccess;
    if (m.kv_copy != nullptr) ok = cudaStreamSynchronize(m.kv_copy) == cudaSuccess && ok;
    if (m.tp_cs != nullptr) ok = cudaStreamSynchronize(m.tp_cs) == cudaSuccess && ok;
    if (!gpu(ok, "finishing the layers before")) return false;
    const int64_t id = tp_chunk_ * 4096 + l;
    std::unique_lock<std::mutex> lk(L.mu);
    if (dp_index_ == 0) {
        L.pause_here = id;
        L.cv.notify_all();
        L.cv.wait(lk, [&] { return L.abort || L.pause_done == id; });
    } else {
        L.cv.wait(lk, [&] { return L.abort || L.pause_here == id; });
        if (!L.abort) {
            lk.unlock();
            const bool ran = L.pause(err);
            if (!gpu(cudaSetDevice(m.device) == cudaSuccess, "its card") || !ran) return false;   // (run_tp tells the other path)
            lk.lock();
            L.pause_done = id;
            L.cv.notify_all();
        }
    }
    if (L.abort) { err = "prefill TP: the other GPU's path stopped"; return false; }
    return true;
}
#endif

#if __has_include("strata/core/geometry_selected.hpp")
bool Prefill::run_tp(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                     int64_t min_last, std::string& err, bool exact) {
    if (!on_view) return run_tp_pair(a, b, tokens, n, pos0, chunk, min_last, err, exact);
    if (!on_view(ViewStep::pair_begin, pos0, pos0 + n, err)) return false;
    const bool ok = run_tp_pair(a, b, tokens, n, pos0, chunk, min_last, err, exact);
    std::string e;
    if (!on_view(ViewStep::pair_end, pos0, ok ? pos0 + n : pos0, e)) { if (ok) err = e; return false; }
    return ok;
}
bool Prefill::run_tp_pair(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                     int64_t min_last, std::string& err, bool exact) {
#else
bool Prefill::run_tp(Prefill& a, Prefill& b, const int64_t* tokens, int64_t n, int64_t pos0, int64_t chunk,
                     int64_t min_last, std::string& err, bool exact) {
#endif
#if STRATA_PF_POOL
    a.impl_->pool_refresh(); b.impl_->pool_refresh();   // [claude] q4pf2
#endif
    // ---- applicability (nothing has run when one of these fails: the caller reads the prompt another way)
    if (!tp_prefill_on()) { err = "prefill TP: off"; return false; }
    if (!a.dp_link_ || a.dp_link_ != b.dp_link_ || a.dp_peer_ != &b || b.dp_peer_ != &a || a.dp_link_->tev[0].empty() ||
        a.dp_index_ != 0 || b.dp_index_ != 1) {
        err = "prefill TP: the two paths are not linked";
        return false;
    }
    if (pos0 % strata::kernels::qsa_real_shapes().idx_block != 0) { err = "prefill TP: the prompt starts inside a K/V block"; return false; }
    Prefill* P[2] = {&a, &b};
    int64_t C = std::min({chunk, a.impl_->T, b.impl_->T});
    for (Prefill* X : P) {
        Impl& xm = *X->impl_;
        if (xm.src == nullptr || xm.cache == nullptr || xm.host_res == nullptr || xm.tp_ids == nullptr || X->embd_rows != nullptr ||
            X->dp_foreign_ == nullptr || xm.stager == nullptr) {
            err = "prefill TP: a path lacks its expert source, cache, exchange buffers or foreign session";
            return false;
        }
    }
    if (!exact) C = strata::program::segment_plan::tp_even_chunk(n, C);
    // [claude 12-19] tp1k: geometry builds take parts from 512 tokens (the chunk still >= 1024): a 1,024-token prompt is a 1,023-token
    // part (its last token goes to the windows), which the old n < 1024 floor declined after the plan chose TP - Q6 / Q8 2-GPU
    // 1K prompts fell back to the layer pipe streaming every expert (Q6 1.4K tok/s vs 7.8K at 2K)
#if __has_include("strata/core/geometry_selected.hpp")
    constexpr int64_t kTpMinN = 256;   // [claude 12-20] q6pipe: parts from 256 (the TP_PREFILL_MIN floor); the planned chunk is >= 1024
#else
    constexpr int64_t kTpMinN = 1024;
#endif
    if (n < kTpMinN || C < 1024 || C < stream_all_min() || a.impl_->ring <= STAGE || b.impl_->ring <= STAGE) {
        err = "prefill TP: the prompt or the chunk is too short";
        return false;
    }
    static const bool conv_l2 = [] { const char* v = std::getenv("STRATA_GDN_CONVL2"); return v && std::atoi(v) != 0; }();
    if (!conv_l2 || !gdn_recurrence_tp_ok(256) || gr_unfused() || !strata::kernels::ple_native_postops_enabled()) {
        err = "prefill TP: the GDN / hyper-connection / PLE prompt kernels are not the variants it splits";
        return false;
    }
    {
        const core::ModelGeometry& g = *a.impl_->g;
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        const MmqPlan& mp = mmq_plan();
        if (g.ssm_k_heads != strata::core::kCompiledGeometry.ssm_k_heads || g.ssm_v_heads != HV || g.n_embd != N || g.n_expert != NE || core::peer_portable() || !lay.native || !mp.any) {
            err = "prefill TP: not this model's geometry / the native fused expert kernels";
            return false;
        }
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            if (!(mp.layer[(size_t) l] || mp.fo[(size_t) l]) || f.had_gu || f.had_d || !fused::native_covers(f) ||
                strata::kernels::cvec().covers(l)) {
                err = "prefill TP: layer " + std::to_string((long long) l) + " is not on the fused native expert kernels (or is steered)";
                return false;
            }
        }
    }
    // ---- per prompt: both paths every layer, the same chunks, their residency views, the expert assignment
    struct Saved { int64_t lb, le; Prefill* next; const int32_t* res; std::function<bool(int64_t, std::string&)> osc; };
    Saved sv[2];
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        Impl& xm = *X.impl_;
        const int64_t E = xm.g->n_expert, NL = xm.g->n_layers;
        sv[i] = {X.stage_lb_, X.stage_le_, X.next_, xm.host_res, X.on_stage_chunk};
        X.dp_res_.assign((size_t) (NL * E), -1);
        for (int64_t l = X.dp_full_res_ ? 0 : X.dp_own_lb_; l < (X.dp_full_res_ ? NL : X.dp_own_le_); ++l)
            std::copy(xm.host_res + l * E, xm.host_res + (l + 1) * E, X.dp_res_.begin() + l * E);
    }
    auto restore = [&] {
        for (int j = 0; j < 2; ++j) {
            P[j]->impl_->host_res = sv[j].res; P[j]->stage_lb_ = sv[j].lb; P[j]->stage_le_ = sv[j].le;
            P[j]->next_ = sv[j].next; P[j]->on_stage_chunk = std::move(sv[j].osc); P[j]->tp_active_ = false;
            P[j]->force_chunk(0, false, false);   // a read that declined did not take it: the next one plans its own chunks
        }
    };
    {
        // an expert in card 0's cache is card 0's, else in card 1's card 1's; the others (in neither) are split per
        // layer: STRATA_TP_PREFILL_NR of them (default 0.5: every other one) to the card that holds fewer of the layer
        static const double nr = [] { const char* v = std::getenv("STRATA_TP_PREFILL_NR"); return v ? std::min(std::atof(v), 1.0) : 0.5; }();
        const int64_t E = a.impl_->g->n_expert, NL = a.impl_->g->n_layers;
        a.tp_mine_.assign((size_t) (NL * E), 0);
        b.tp_mine_.assign((size_t) (NL * E), 0);
        int64_t share[2] = {0, 0};
        for (int64_t l = 0; l < NL; ++l) {
            int64_t ca = 0, cb = 0;
            for (int64_t e = 0; e < E; ++e) { ca += a.dp_res_[(size_t) (l * E + e)] >= 0; cb += b.dp_res_[(size_t) (l * E + e)] >= 0; }
            const int light = ca <= cb ? 0 : 1;
            // STRATA_TP_PREFILL_NR < 0 (default -1): the split that evens the two cards' expert counts of the layer
            // (the card holding fewer takes the difference first, then every other one); >= 0: that fraction to it
            const int64_t neither = E - ca - cb, diff = std::abs(ca - cb);
            const double frac = nr >= 0.0 ? nr : neither > 0 ? std::clamp(0.5 + 0.5 * (double) diff / (double) neither, 0.5, 1.0) : 0.5;
            double acc = 0.0;
            for (int64_t e = 0; e < E; ++e) {
                const size_t i = (size_t) (l * E + e);
                int who;
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4ctx: both decks of the deal set (elastic K/V on a TP pair): its owner computes it, held or not
                const bool deal_on = a.tp_deal_.size() == a.tp_mine_.size() && b.tp_deal_.size() == b.tp_mine_.size();
                if (deal_on && a.tp_deal_[i] != b.tp_deal_[i]) {
                    who = a.tp_deal_[i] ? 0 : 1;
                    (who == 0 ? a : b).tp_mine_[i] = 1;
                    continue;
                }
#endif
#if STRATA_PF_POOL
                // [claude] q4pf2: an expert both cards hold (one of them in its prompt pool) is computed where it is
                // NOT a pool slot - the TP decode deal's half, so the cards share each layer's rows as decode does
                // (card 0 took every one it held: 3:1 rows, 115200 vs 38400 at 32K); both outside a pool: alternate
                const bool ia = a.dp_res_[i] >= 0, ib = b.dp_res_[i] >= 0;
                if (ia && ib) {
                    const int pa = a.impl_->pool_first, pb = b.impl_->pool_first;
                    const bool qa = pa >= 0 && a.dp_res_[i] >= pa, qb = pb >= 0 && b.dp_res_[i] >= pb;
                    who = qa != qb ? (qa ? 1 : 0) : (int) (e & 1);
                } else if (ia) who = 0;
                else if (ib) who = 1;
#else
                if (a.dp_res_[i] >= 0) who = 0;
                else if (b.dp_res_[i] >= 0) who = 1;
#endif
                else {
                    acc += frac;
                    if (acc >= 1.0) { acc -= 1.0; who = light; } else who = 1 - light;
                    ++share[who];
                }
                (who == 0 ? a : b).tp_mine_[i] = 1;
            }
        }
        if (std::getenv("STRATA_PREFILL_TIMING") != nullptr)
            std::fprintf(stderr, "strata prefill TP: %lld tokens in chunks of %lld; the experts neither card holds: %lld to CUDA%d, %lld to CUDA%d\n",
                         (long long) n, (long long) C, (long long) share[0], a.impl_->device, (long long) share[1], b.impl_->device);
    }
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        Impl& xm = *X.impl_;
        const core::OnDevice on(xm.device);
        const size_t nf = X.tp_mine_.size();
        bool ok = true;
        if (xm.tp_keep_n < nf) {
            if (xm.tp_keep) cudaFree(xm.tp_keep);
            xm.tp_keep = nullptr;
            ok = cudaMalloc((void**) &xm.tp_keep, nf) == cudaSuccess;
            xm.tp_keep_n = ok ? nf : 0;
        }
        // STRATA_TP_PREFILL_XPRIO=1 (experiment): the exchange stream at the device's highest priority
        static const bool xprio = [] { const char* v = std::getenv("STRATA_TP_PREFILL_XPRIO"); return v && std::atoi(v) != 0; }();
        if (ok && xm.tp_cs == nullptr) {
            int lo = 0, hi = 0;
#if STRATA_PF_POOL
            // [claude] q4pf4 test (measured 5-8 % slower; kept for the record): STRATA_TP_PREFILL_XQ=1 puts the exchange on a
            // CU-masked stream (every CU) - the runtime gives it its own HW queue
            static const bool xq = [] { const char* v = std::getenv("STRATA_TP_PREFILL_XQ"); return v && std::atoi(v) != 0; }();
            if (xq && !xprio) {
                const uint32_t all[8] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u};
                ok = hipExtStreamCreateWithCUMask(&xm.tp_cs, 8, all) == hipSuccess;
            } else
#endif
            if (xprio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
                ok = hipStreamCreateWithPriority(&xm.tp_cs, hipStreamNonBlocking, hi) == hipSuccess;
            else
                ok = cudaStreamCreateWithFlags(&xm.tp_cs, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (ok && xm.tp_rdy == nullptr) ok = cudaEventCreateWithFlags(&xm.tp_rdy, cudaEventDisableTiming) == cudaSuccess;
        if (ok && xm.tp_done == nullptr) ok = cudaEventCreateWithFlags(&xm.tp_done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) ok = cudaMemcpy(xm.tp_keep, X.tp_mine_.data(), nf, cudaMemcpyHostToDevice) == cudaSuccess &&
                     cudaEventRecord(xm.tp_done, xm.tp_cs) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            err = "prefill TP: the exchange stream, events or expert flags";
            return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        X.impl_->host_res = X.dp_res_.data();
        X.stage_lb_ = 0;
        X.stage_le_ = X.impl_->g->n_layers;
        X.next_ = nullptr;
        X.hand_in_ = nullptr;
        X.on_stage_chunk = nullptr;
        X.tp_active_ = true;
        X.tp_chunk_ = 0;
        X.tp_report_from_ = pos0 + std::max<int64_t>(0, n - min_last);
        X.force_chunk(C, false, false);
    }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
    for (int i = 0; i < 2; ++i) {   // what the other path writes here, open to its card while both are quiet (vmm.hpp)
        Impl& xm = *P[i]->impl_;
        const int other = P[1 - i]->impl_->device;
        // each buffer by itself: lent by the expert cache they lie in one row, but a layout that owns them has an allocation for each, in any order
        const size_t th = tp_half_rows((size_t) xm.T);
        const std::pair<const void*, size_t> in[] = {{xm.tp_in_ab, th * 2 * HV * 4}, {xm.tp_in_y, th * (ZV / 2) * 2}, {xm.tp_in_qkv, th * (512 + 512 + 128) * 4},
                                                     {xm.tp_in_min, th * (N * 2 + K * 8)}, {xm.tp_in_sum, th * N * 2}};
        bool open = true;
        for (const auto& [at, bytes] : in) open = open && core::vmm_peer_ready(at, (uint64_t) bytes, other);
        const int64_t rrows = xm.own_rows ? std::min<int64_t>(min_last, xm.r_cap) : xm.T;
        if (!open || !core::vmm_peer_ready(xm.mixed_h, (uint64_t) xm.T * N * 2, other) ||
            !core::vmm_peer_ready(xm.own_rows ? xm.R_a : xm.R, (uint64_t) rrows * D * 4, other)) {
            err = "prefill TP: the exchange buffers could not be opened to the other card";
            restore();
            return false;
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lk(a.dp_link_->mu);
        for (int i = 0; i < 2; ++i) std::fill(a.dp_link_->tseq[i].begin(), a.dp_link_->tseq[i].end(), (int64_t) -1);
        a.dp_link_->abort = false;
#if __has_include("strata/core/geometry_selected.hpp")
        a.dp_link_->stop = a.tp_stop;
        a.dp_link_->stop_asked = 0;
        a.dp_link_->stop_at = -1;
        a.dp_link_->pause_due = a.tp_pause_due;
        a.dp_link_->pause = a.tp_pause;
        a.dp_link_->pause_at.assign((size_t) a.impl_->g->n_layers, -1);
        a.dp_link_->pause_go.assign((size_t) a.impl_->g->n_layers, 0);
        a.dp_link_->pause_here = a.dp_link_->pause_done = -1;
        a.impl_->pause_n = b.impl_->pause_n = 0;
#endif
    }
    // the foreign sessions start from the owners' state at pos0 (as run_dp)
    for (int i = 0; i < 2; ++i) {
        Prefill& X = *P[i];
        Prefill& Y = *P[1 - i];
        core::SessionState* F = X.dp_foreign_;
        core::SessionState& O = *Y.impl_->ss;
        const core::ModelGeometry& g = *X.impl_->g;
        const int dx = X.impl_->device, dy = Y.impl_->device;
        const core::OnDevice on(dx);
        bool ok = true;
        auto cp = [&](void* dst, const void* src, size_t bytes) {
            if (ok && bytes > 0 && cudaMemcpyPeerAsync(dst, dx, src, dy, bytes, X.impl_->cs) != cudaSuccess) ok = false;
        };
        const uint64_t floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
        if (X.dp_foreign_shared_) {
            const int32_t pv0 = F->ple_prev[0], pv1 = F->ple_prev[1], pt = F->ple_token;
            core::session_zero(*F, g, nullptr, X.impl_->cs);
            F->ple_prev[0] = pv0; F->ple_prev[1] = pv1; F->ple_token = pt;
        }
        if (F->gdn_alloc > 0)
            cp(STRATA_GDN_FLAT(*F), STRATA_GDN_FLAT(O) + (size_t) (F->gdn_ord0 - O.gdn_ord0) * floats, (size_t) (F->gdn_alloc * floats) * 4);
        const strata::kernels::QsaShapes qs = strata::kernels::qsa_real_shapes();
        const int64_t Di = g.idx_key_dim, blk = qs.idx_block;
        for (int64_t q = F->qsa_ord0; q < F->qsa_ord0 + F->qsa_alloc; ++q) {
            core::QsaState& f = F->qsa_states[q];
            const core::QsaState& o = O.qsa_states[q];
#if STRATA_PF_POOL
            // [claude 12-27] views of the shared pool: the cells before pos0, both heads, and their keys are on this card already (whoever bound the
            // tables fetched them); the running parts below are a session's own
            const bool view = f.kv_pages != nullptr && o.kv_pages != nullptr;
#else
            constexpr bool view = false;
#endif
            if (!view) {
                strata::core::flat_keys_only(f, "prefill (state copy)"); strata::core::flat_keys_only(o, "prefill (state copy)");
                const int64_t rows = std::min<int64_t>(f.idx_pooled_rows, pos0 / blk + 2);
                cp(f.idx_pooled, o.idx_pooled, (size_t) (rows * Di) * 4);
            }
            cp(f.idx_tail, o.idx_tail, (size_t) ((blk - 1) * Di) * 4);
            cp(f.idx_dead, o.idx_dead, (size_t) Di * 4);
            cp(f.idx_block_pos, o.idx_block_pos, 4);
#if STRATA_PF_POOL
            // [claude] q4pf3: resident K/V (no --kv-resident): the foreign layer keeps its own VRAM K/V, which every TP
            // chunk writes in full (both halves' rows: this card's and the exchanged ones).  The cells before pos0 are the
            // owner's: copied in [page][kv_head][PS][...] order (both page tables are the identity; a shared arena's
            // table was overwritten by the TP session, so it is written again first)
            // ([claude] q4ctx: an elastic pool is mapped past pos0 on both sides - kvt_ensure grows every pool before a prompt)
            if (view) {
            } else if (f.kv_mode == 0 && o.kv_mode == 0 && f.n_pages == o.n_pages) {
                if (X.dp_foreign_shared_) strata::kernels::kv_ring_table(f.page_table, f.n_pages, f.n_slots, X.impl_->cs);
                const uint64_t PS = (uint64_t) qs.page_size, HD = (uint64_t) g.head_dim;
                const uint64_t np = std::min<uint64_t>((uint64_t) f.n_pages, ((uint64_t) pos0 + PS - 1) / PS);
                const uint64_t rows = np * (uint64_t) g.n_head_kv * PS;
                const uint64_t srow = HD / (uint64_t) strata::kernels::KV_Q8_GROUP * 2;
                const uint64_t q4row = strata::kernels::kv_q4_bytes_per_head((int) HD);
                if (rows > 0) {
                    if (f.k_pool && o.k_pool) cp(f.k_pool, o.k_pool, rows * HD * 2);
                    if (f.v_pool && o.v_pool) cp(f.v_pool, o.v_pool, rows * HD * 2);
                    if (f.k_q && o.k_q) cp(f.k_q, o.k_q, rows * HD);
                    if (f.v_q && o.v_q) cp(f.v_q, o.v_q, rows * HD);
                    if (f.k_scale && o.k_scale) cp(f.k_scale, o.k_scale, rows * srow);
                    if (f.v_scale && o.v_scale) cp(f.v_scale, o.v_scale, rows * srow);
                    if (f.k_q4 && o.k_q4) cp(f.k_q4, o.k_q4, rows * q4row);
                    if (f.v_q4 && o.v_q4) cp(f.v_q4, o.v_q4, rows * q4row);
                }
            } else if (f.kv_mode != 1 || o.kv_mode != 1) {
                ok = false;
            }
#endif
        }
        if (F->ple.ready() && O.ple.ready() && F->ple.hist != nullptr && O.ple.hist != nullptr)
            cp(F->ple.hist, O.ple.hist, (size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * 4);
        if (!ok || cudaStreamSynchronize(X.impl_->cs) != cudaSuccess) {
            err = std::string("prefill TP: syncing the foreign state: ") + cudaGetErrorString(cudaGetLastError());
            restore();
            return false;
        }
    }
    const int32_t prev0[2] = {a.impl_->ss->ple_prev[0], a.impl_->ss->ple_prev[1]};
    for (int i = 0; i < 2; ++i) {
        P[i]->impl_->ss->ple_prev[0] = prev0[0]; P[i]->impl_->ss->ple_prev[1] = prev0[1];
        P[i]->dp_foreign_->ple_prev[0] = prev0[0]; P[i]->dp_foreign_->ple_prev[1] = prev0[1];
    }
#if STRATA_QSA_DPF_LAYOUT
    // [claude lctx-20261211] on_tp_final: a helper waits for both paths' chunk-done events and reports the cells below
    // which every chunk is done on both GPUs (the host copy's writers - the append, or STRATA_KV_HOST_DMA's
    // kv_unstage_to_host - run on the compute stream, before the event); blocking-sync events: the helper sleeps (a spinning wait
    // starves the read's pinned host threads, as the Stager's #1057)
    std::unique_ptr<TpFinal> tpf;
    std::thread tpf_th;
    if (a.on_tp_final) {
        tpf = std::make_unique<TpFinal>();
        bool evs = true;
        for (int i = 0; i < 2 && evs; ++i) {
            tpf->dev[i] = P[i]->impl_->device;
            const core::OnDevice on(tpf->dev[i]);
            for (cudaEvent_t& e : tpf->ev[i])
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) { e = nullptr; evs = false; break; }
        }
        if (evs) {
            a.tp_final_ = b.tp_final_ = tpf.get();
            tpf_th = std::thread([&a, F = tpf.get()] {
                int64_t seen = -1, done = 0;
                for (;;) {
                    cudaEvent_t e[2];
                    int64_t cells;
                    {
                        std::unique_lock<std::mutex> lk(F->mu);
                        F->cv.wait(lk, [&] { return F->stop || std::min(F->k[0], F->k[1]) > seen; });
                        if (F->stop) break;
                        seen = std::min(F->k[0], F->k[1]);
                        cells = std::min(F->end[0][F->k[0] % TpFinal::kRing], F->end[1][F->k[1] % TpFinal::kRing]);
                        for (int i = 0; i < 2; ++i) e[i] = F->ev[i][F->k[i] % TpFinal::kRing];
                    }
                    bool ok = true;
                    for (int i = 0; i < 2; ++i) {
                        const core::OnDevice on(F->dev[i]);
                        if (cudaEventSynchronize(e[i]) != cudaSuccess) ok = false;
                    }
                    if (!ok) break;
                    if (cells > done) { a.on_tp_final(cells); done = cells; }
                }
            });
        } else {
            for (int i = 0; i < 2; ++i) {
                const core::OnDevice on(tpf->dev[i]);
                for (cudaEvent_t& e : tpf->ev[i]) if (e) cudaEventDestroy(e);
            }
            tpf.reset();
        }
    }
    auto tpf_end = [&] {   // after both paths: no report from here (the hand-over copies the rest)
        if (!tpf) return;
        { std::lock_guard<std::mutex> lk(tpf->mu); tpf->stop = true; }
        tpf->cv.notify_all();
        if (tpf_th.joinable()) tpf_th.join();
        a.tp_final_ = b.tp_final_ = nullptr;
        for (int i = 0; i < 2; ++i) {
            const core::OnDevice on(tpf->dev[i]);
            for (cudaEvent_t& e : tpf->ev[i]) if (e) cudaEventDestroy(e);
        }
        tpf.reset();
    };
#endif
    std::string err_a;
    std::future<bool> fa = std::async(std::launch::async, [&] {
        strata::aux_cpus::pin_current_thread();
        read_thread_place();
        const bool r = a.run_impl(tokens, n, pos0, err_a);
        if (!r) { std::lock_guard<std::mutex> lk(a.dp_link_->mu); a.dp_link_->abort = true; }
        a.dp_link_->cv.notify_all();
        return r;
    });
    std::string err_b;
    const bool ok_b = b.run_impl(tokens, n, pos0, err_b);
    if (!ok_b) {
        { std::lock_guard<std::mutex> lk(a.dp_link_->mu); a.dp_link_->abort = true; }
        a.dp_link_->cv.notify_all();
    }
    const bool ok_a = fa.get();
    for (int i = 0; i < 2; ++i) {   // every copy has landed before the hand-back and before decode reads the owners'
        const core::OnDevice on(P[i]->impl_->device);
        cudaStreamSynchronize(P[i]->impl_->cs);
        cudaStreamSynchronize(P[i]->impl_->tp_cs);
    }
#if STRATA_QSA_DPF_LAYOUT
    tpf_end();
#endif
    bool ok_back = ok_a && ok_b;
    std::string err_back;
    if (ok_back) ok_back = a.tp_gdn_back(err_back) && b.tp_gdn_back(err_back);
    for (int i = 0; i < 2; ++i) {   // the copy stream is this prompt's only: decode shares no HW queue with it (as DP share)
        Impl& xm = *P[i]->impl_;
        const core::OnDevice on(xm.device);
#if __has_include("strata/core/geometry_selected.hpp")
        if (xm.tp_cs_stays) continue;
#endif
        if (xm.tp_cs) { cudaStreamSynchronize(xm.tp_cs); cudaStreamDestroy(xm.tp_cs); xm.tp_cs = nullptr; }
    }
    restore();
    int32_t last[2] = {prev0[0], prev0[1]};
#if __has_include("strata/core/geometry_selected.hpp")
    a.dp_link_->stop = nullptr;
    const int64_t n_read = a.stopped_at_ >= 0 ? a.stopped_at_ : n;
#else
    const int64_t n_read = n;
#endif
    for (int64_t t = 0; t < n_read; ++t) { last[0] = last[1]; last[1] = (int32_t) tokens[t]; }
    for (int i = 0; i < 2; ++i) {
        P[i]->impl_->ss->ple_prev[0] = last[0]; P[i]->impl_->ss->ple_prev[1] = last[1];
        P[i]->dp_foreign_->ple_prev[0] = last[0]; P[i]->dp_foreign_->ple_prev[1] = last[1];
    }
    if (!ok_a || !ok_b) {
        err = !ok_b && !err_b.empty() && err_b.find("other GPU") == std::string::npos ? err_b : (!err_a.empty() ? err_a : err_b);
        if (err.rfind("prefill TP: ", 0) == 0) err = "prefill TP (read): " + err.substr(12);   // ran: not a fallback case
        return false;
    }
    if (!ok_back) {   // [claude] review M2: the read ran - never "declined" (the caller would read the prompt again)
        err = err_back;
        if (err.rfind("prefill TP: ", 0) == 0) err = "prefill TP (read): " + err.substr(12);
        return false;
    }
    return true;
}

}  // namespace strata::prefill
