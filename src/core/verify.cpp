// src/core/verify.cpp - see include/strata/core/verify.hpp.
#include "strata/core/batch_rows.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/core/tp.hpp"
#endif
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/verify.hpp"
#include "strata/core/bounded_wait.hpp"
#include "strata/core/mixer_guard.hpp"
#include "strata/core/window_facts.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/mrope.hpp"
#endif
#include "strata/core/geometry.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/host_graph_launch.hpp"
#include "strata/core/remote_expert_opt.hpp"
#include "strata/core/dma_batch.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/tp.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/native_dense.hpp"   // [claude] q8xl: NativeDense::bf16_served
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_Q8XL(...) __VA_ARGS__   // [claude] q8xl: the BF16-projection bookkeeping, q4_lite builds only
#else
#define STRATA_Q8XL(...)
#endif
#include "strata/kernels/native_router.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/router_top10.hpp"   // [claude] q4topk: router_top10_attach_plan
#include "strata/kernels/own_dispatch_mark.hpp"
#include "strata/core/own_dispatch.hpp"      // [claude] q4aql: own-packet window dispatch
#if defined(STRATA_USE_HIP)
namespace strata::kernels {
void gdn_ab_solo(const float* x, GdnAbW w_alpha, GdnAbW w_beta, const float* dt, const float* ssm_a,
                 float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream);
bool gdn_conv_step_split(const float* state, const float* history, const float* qkv, const float* conv_w, float conv_eps,
                         float* h, int conv_channels, const float* gate, const float* beta, const float* z,
                         const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok, void* stream,
                         void* xq_out);
}  // namespace strata::kernels
#endif
#endif
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/megakernel.hpp"
#if defined(STRATA_HAVE_DFLASH2)
#include "strata/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <immintrin.h>
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-16] STRATA_XFUSE_COMB8=1 (A/B): the combine's fused all-reduce up to 8 rows only (as before)
static bool xfuse_comb8_env() { static const bool v = std::getenv("STRATA_XFUSE_COMB8") != nullptr; return v; }
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace strata::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
}  // namespace strata::metal_engine
#endif

#if __has_include("strata/core/geometry_selected.hpp")
static constexpr int kRsRows = strata::kernels::kVerifyMaxT;   // [claude 12-15] W32: route stats for batch windows of up to 32 rows
#else
static constexpr int kRsRows = 8;
#endif
namespace strata::core {
namespace {
strata::kernels::QsaIndexerBuffers indexer_of(const strata::core::QsaState& st) {
    strata::kernels::QsaIndexerBuffers b;
    b.tail = st.idx_tail; b.dead = st.idx_dead; b.pooled = st.idx_pooled; b.block_pos = st.idx_block_pos;
#if __has_include("strata/core/geometry_selected.hpp")
    b.key_page = strata::core::qsa_key_table(st);
#endif
    return b;
}
}  // namespace

#if __has_include("strata/core/geometry_selected.hpp")
namespace {
/// [claude 12-22] the position table of the current device (mrope.hpp) while this lives: `tab` + `cells`; a null `tab` changes nothing
struct RopeTabAs {
    const int32_t* was = strata::kernels::mrope_table();
    explicit RopeTabAs(const int32_t* tab, int64_t cells = 0) { if (tab != nullptr && was != nullptr) strata::kernels::mrope_table_set(tab + cells * 3); }
    ~RopeTabAs() { strata::kernels::mrope_table_set(was); }
    RopeTabAs(const RopeTabAs&) = delete;
    RopeTabAs& operator=(const RopeTabAs&) = delete;
};
}  // namespace
#endif

namespace {
// [claude] WeightRef's TP alias map as the kernels' MkMat (pitch 0: plain)
strata::kernels::MkMat mkmat_of(const strata::core::WeightRef* w) {
    strata::kernels::MkMat m;
    if (w == nullptr || w->map_pitch <= 0) return m;
    m.pitch = w->map_pitch; m.nr = w->map_nr; m.cw = w->map_cw; m.cgap = w->map_cgap; m.cadd = w->map_cadd;
    for (int k = 0; k < 8; ++k) { m.rlo[k] = w->map_rlo[k]; m.radd[k] = w->map_radd[k]; }
    return m;
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] STRATA_TP_OUTX=1 (opt-in): an unmapped Q8_0 out projection (this card's contiguous slice) takes the fused-exchange
// GEMV through the identity map (pitch = its own blocks a row, one row range, no column map: the plain kernel's addresses)
bool outx_ok(const strata::core::WeightRef* w, int n_in) {
    static const bool on = [] { const char* v = std::getenv("STRATA_TP_OUTX"); return v != nullptr && v[0] == '1'; }();
    return on && w != nullptr && w->map_pitch <= 0 && w->native_type == 8 && w->native_data != nullptr && n_in % 32 == 0;
}
strata::kernels::MkMat outx_mat(const strata::core::WeightRef* w, int n_in) {
    if (w->map_pitch > 0) return mkmat_of(w);
    strata::kernels::MkMat m;
    m.pitch = n_in / 32; m.nr = 1;
    return m;
}
#endif
// [claude] q4tpx (STRATA_TP_UNION, default on; not compiled into the Flash-Next shape): TP by id, rank 0 (tp_dev_plan_).
// While every (layer, expert) of the window is resident on one of the two cards (the union of both residency tables),
// the host has no rows to compute for card 0: card 0's window then runs as card 1's does (its resident experts planned
// on the device, no doorbell publish, no flag-B / CPU-row waits, no empty PCIe-group launches; the all-reduce as card 1).
// refresh_ar() keeps ar_off_ for rank 0 = "the union is not complete": the doorbell graph (exec_nr_) runs those windows.
// Compiled only where a geometry header is selected (cmake/strata_geometry.cmake adds none for Flash-Next): the Flash-Next
// build keeps its source text, so its host code is byte-identical.
#if __has_include("strata/core/geometry_selected.hpp")
#define STRATA_Q4TPX_UNION 1
bool tp_union_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TP_UNION"); return v == nullptr || v[0] != '0'; }();
    return on;
}
inline bool tp_r0_union(bool tp_dev_plan, bool ar_off) { return !kFlashNextShape && tp_dev_plan && !ar_off && tp_union_env(); }
// [claude] q4tp2: STRATA_TP_ROUTE_SHARE (default on): the shared expert's card takes the other card's routing (verify pre())
// [claude] q4tp2 diagnostics STRATA_TP_XTRACE=dir: the fused exchanges' tail times ([k][4] ns per window) appended to
// dir/xtrace-dev<device>.bin (int32 T, then 256 x 4 uint64) after every TP window
unsigned long long* tp_xtrace_buf(int dev) {
    static const char* dir = std::getenv("STRATA_TP_XTRACE");
    static unsigned long long* buf[16] = {};
    if (dir == nullptr || dev < 0 || dev >= 16) return nullptr;
    if (buf[dev] == nullptr) {
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(dev);
        if (cudaMalloc((void**) &buf[dev], 256 * 4 * 8) != cudaSuccess) buf[dev] = nullptr;
        else cudaMemset(buf[dev], 0, 256 * 4 * 8);
        cudaSetDevice(cur);
    }
    return buf[dev];
}
void tp_xtrace_dump(int dev, int T) {
    static const char* dir = std::getenv("STRATA_TP_XTRACE");
    unsigned long long* b = tp_xtrace_buf(dev);
    if (dir == nullptr || b == nullptr) return;
    std::vector<unsigned long long> h(256 * 4);
    if (cudaMemcpy(h.data(), b, h.size() * 8, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    cudaMemset(b, 0, h.size() * 8);
    const std::string fn = std::string(dir) + "/xtrace-dev" + std::to_string(dev) + ".bin";
    if (FILE* f = std::fopen(fn.c_str(), "ab")) {
        const int32_t t = T;
        std::fwrite(&t, 4, 1, f);
        std::fwrite(h.data(), 8, h.size(), f);
        std::fclose(f);
    }
}
bool tp_route_share_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TP_ROUTE_SHARE"); return v == nullptr || v[0] != '0'; }();
    return on;
}
#endif
}  // namespace

namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("STRATA_VERIFY_DEBUG") != nullptr;
// [claude] STRATA_TP_NOMEMSET=2's check: the words where the memset path's combine and the rows combine differ, counted into
// mapped memory by a node of the window graph and reported from a thread every second while they change
unsigned* g_tp_nomemset_h = nullptr;
unsigned* g_tp_nomemset_d = nullptr;
// (the mapped counter is allocated before any capture: set_tp calls this when STRATA_TP_NOMEMSET=2)
void tp_nomemset_init() {
    unsigned*& h = g_tp_nomemset_h;
    unsigned*& d = g_tp_nomemset_d;
    if (h == nullptr) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, 64, cudaHostAllocMapped) != cudaSuccess) { (void) cudaGetLastError(); return; }
        std::memset(p, 0, 64);
        h = (unsigned*) p;
        if (cudaHostGetDevicePointer((void**) &d, p, 0) != cudaSuccess) { d = nullptr; return; }
        std::thread([h] {
            unsigned last_calls = 0;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const unsigned calls = ((volatile unsigned*) h)[1], bad = ((volatile unsigned*) h)[0];
                if (calls == last_calls) continue;
                last_calls = calls;
                std::fprintf(stderr, "strata verify: STRATA_TP_NOMEMSET=2 check: %u mismatching words over %u compares\n", bad, calls);
            }
        }).detach();
    }
}
void tp_nomemset_check(const float* a, const float* b, int64_t n, cudaStream_t cs) {
    if (g_tp_nomemset_d != nullptr) strata::kernels::count_mismatch_f32(a, b, (long long) n, g_tp_nomemset_d, cs);
}
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("STRATA_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("STRATA_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// 143-amdk: STRATA_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QFUSE_HC");
        if (v != nullptr) return std::atoi(v) != 0;
        int dev = 0;
        cudaDeviceProp p;
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
               strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    }();
    return on;
#else
    return false;
#endif
}
// STRATA_MEGAKERNEL=1 (opt-in): a GDN layer's dense chain (q8_1 quantize, qkv/z GEMVs, conv + a/b, recurrence + norm,
// out GEMV) as one persistent kernel instead of six nodes (megakernel_gdn.cu; bitwise the six - mk_gdn_parity)
// [claude] issue #18: g_mk_off - a window's persistent kernel stalled once (Verifier::megakernel_off): off for the process
std::atomic<bool> g_mk_off{false};
#if __has_include("strata/core/geometry_selected.hpp")
inline bool q4_mk_on() { static const bool on = [] { const char* v = std::getenv("STRATA_Q4_MK"); return v != nullptr && v[0] == '1'; }(); return on; }
#endif
inline bool g_megakernel() { static const bool on = [] { const char* v = std::getenv("STRATA_MEGAKERNEL"); return v != nullptr && std::atoi(v) != 0 && strata::kernels::mk_gdn_cards_ok(); }(); return on && !g_mk_off.load(std::memory_order_relaxed); }
// fork 34a35db + b063c13 (Eddoursul), STRATA_SIDE_MIXER=1 / =2: the mixer's work that reads only the layer's input on
// branches of the window's graph (bitwise the same outputs); 0 = in line, and no branch stream is created.  Unset: 2 on a
// compute capability 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 turns it off), 0 elsewhere.
inline int g_side_mixer() {
    static const int env = [] { const char* v = std::getenv("STRATA_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : -1; }();
    if (env >= 0) return env;
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok && strata::sm120_default(maj, mnr) ? 2 : 0);
    }
    return per_dev[dev] - 1;
#endif
}
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("STRATA_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(STRATA_USE_HIP)
// [claude] issue #12: on Windows (WDDM) the default mapped words are not coherent - the host and the GPU read the ring word
// differently and about 1 run in 4 stalled in the last verify window of a 32K prompt; the coherent words removed it (0 of 10)
// and decoded 8-18% faster.  So Windows takes them by default (STRATA_VERIFY_COHERENT=0 turns it off); Linux is unchanged.
const bool g_coherent = [] {
#if defined(_WIN32)
    const char* e = std::getenv("STRATA_VERIFY_COHERENT");
    return e == nullptr || e[0] != '0';
#else
    return env_on("STRATA_VERIFY_COHERENT");
#endif
}();
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
#if __has_include("strata/core/geometry_selected.hpp")
// [claude ms-20261214] G5: q4_lite batch windows take the existing exact batch switches by default (STRATA_<name>=0 turns
// one off): one row per slot keeps its rows (no commit graph), the slots' QSA steps / GDN recurrence in one launch each
bool env_default_on(const char* name) {
    const char* e = std::getenv(name);
    return e == nullptr || e[0] == 0 || e[0] != '0';
}
const bool g_batch_self_commit = env_default_on("STRATA_BATCH_SELF_COMMIT");
#else
const bool g_batch_self_commit = env_on("STRATA_BATCH_SELF_COMMIT");
#endif
// STRATA_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
#if __has_include("strata/core/geometry_selected.hpp")
const bool g_qsa_slots = env_default_on("STRATA_QSA_SLOTS");   // [claude ms-20261214] G5 default (above)
#else
const bool g_qsa_slots = env_on("STRATA_QSA_SLOTS");
#endif

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
#if __has_include("strata/core/geometry_selected.hpp")
// the most plan entries the top-k's launch builds: 16 rows (STRATA_Q4_PLAN_WIDE=1: 32; no gain, 26.86 against 26.76 ms a window)
int q4_plan_most() { static const int v = [] { const char* e = std::getenv("STRATA_Q4_PLAN_WIDE"); return e && e[0] == '1' ? 256 : 128; }(); return v; }
#endif
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1.  Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("STRATA_SH_STREAM")) return v[0] != '0';
#if defined(STRATA_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  STRATA_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VERIFY_EARLY_PLE_FLAG")) return std::atoi(v) < 0 ? 0 : std::min(2, std::atoi(v));
#if defined(STRATA_USE_HIP)
        return 2;
#else
        return 0;
#endif
    }();
    return mode;
}

// #12: where a window graph is launched.  A graph that waits on host doorbells (the PLE flag, the per-layer rings,
// the batch rows) is served by the thread that launched it, so the launch must return before its first host wait
// can be met.  hipGraphLaunch does not promise that: once the packets queued behind a host wait outnumber the hardware
// queue the call blocks until the GPU drains, and the GPU drains only once the host serves.  Linux: the AQL ring,
// ROC_AQL_QUEUE_SIZE packets (16384 by default; measured on gfx1100 / ROCm 7: launches block from 16384 nodes up, at
// ROC_AQL_QUEUE_SIZE=1024 from ~1,100), where verify windows of 1,000-2,800 nodes fit.  Windows 11 / RX 7900 XTX: the
// queue is far smaller - windows of ~2,000 nodes stalled 1 run in 4 at the end of 32K-128K prompts, the dumps showing
// the serving thread inside hipGraphLaunch with the pool never called.  So a launch that may not fit runs on the
// verifier's launcher thread (GraphLauncher) and the caller serves while it is pending; one that fits stays inline,
// exactly as before (a thread hand-off per window costs decode: -6% on 2 x 7900 XTX with a new thread per window).
// STRATA_VERIFY_ASYNC_LAUNCH=1: always on the launcher thread; 0: always inline.  Default: inline off HIP (CUDA
// unchanged, where =1 is the instrumented-launch diagnostic it always was); on HIP the launcher thread on Windows and,
// on Linux, when the graph (plus a chained commit graph) times 2, plus 256, exceeds the ring.
int async_launch_mode() {   // 0 inline, 1 threaded, -1 by the graph's size
    static const int mode = [] {
        if (const char* v = std::getenv("STRATA_VERIFY_ASYNC_LAUNCH")) return v[0] == '1' || v[0] == '2' ? 1 : 0;
#if defined(STRATA_USE_HIP)
        return -1;
#else
        return 0;
#endif
    }();
    return mode;
}

size_t hw_queue_packets() {   // the AQL ring's packets (HIP on Linux)
    static const size_t n = [] {
        if (const char* v = std::getenv("ROC_AQL_QUEUE_SIZE")) {
            const long long q = std::atoll(v);
            if (q > 0) return (size_t) q;
        }
        return (size_t) 16384;
    }();
    return n;
}

// #25: Windows, a tensor-parallel pair: both cards' windows on their launcher threads deadlocked 4 of 4 times on the
// tail window of a 22.5K prompt (2 x RX 7900 XTX, card B never rang), while the inline launch (the pre-#12 path,
// STRATA_VERIFY_ASYNC_LAUNCH=0) completed every time.  Until that is understood, a TP pair launches inline on Windows by
// default; one card keeps the launcher thread (#12).  STRATA_VERIFY_ASYNC_LAUNCH=1 still forces the thread.
bool launch_threaded(size_t nodes, bool tp) {   // nodes 0: unknown
    const int mode = async_launch_mode();
    if (mode >= 0) return mode == 1;
#if defined(_WIN32)
    (void) nodes;
    return !tp;
#else
    (void) tp;
    return nodes == 0 || nodes * 2 + 256 > hw_queue_packets();
#endif
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (STRATA_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP keeps gr_read per token;
// STRATA_HEAD_MIX_MULTI=0 does too): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  STRATA_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (STRATA_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with STRATA_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("STRATA_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: STRATA_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA STRATA_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk: STRATA_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();   // gfx1100: set by arch_defaults.cpp
    return on;
#else
    return false;
#endif
}

// 143-amdk: STRATA_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    static const int env = [] { const char* v = std::getenv("STRATA_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(STRATA_USE_HIP)
    if (g_coherent) {
        if (::strata::hip_compat::host_alloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("STRATA_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
#if __has_include("strata/core/geometry_selected.hpp")
// test hook: STRATA_TEST_WINDOW_HANG=N - in the N-th window (1-based) of a layout that rings no doorbells the PLE rows are never announced: the
// window does not end, and Verifier::window_end (or batch_poll) must end it cleanly
const int64_t g_test_hang = [] {
    const char* e = std::getenv("STRATA_TEST_WINDOW_HANG");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
inline bool test_hang(int64_t windows) { return g_test_hang > 0 && windows + 1 == g_test_hang; }
#else
inline bool test_hang(int64_t) { return false; }
#endif
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("STRATA_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, tpl_.flag_h, h_ple_flag_, hflag_in_h_})   // the TP exchange and PLE flags, an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    if (tpl_.flag_h == nullptr && tpl_.flag_dev >= 0)   // [claude] STRATA_TP_INBOX=vram: the word is in VRAM - written through its own stream, not waited for
        tp_flag_store(nullptr, tpl_.flag, tpl_.flag_dev, UINT32_MAX, tp_flag_cs_);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", ""};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    // #25: is the window's graph launch still inside the runtime (the launcher thread), or submitted and waiting?
    std::fprintf(f, "  verify window launch (card %d): %s\n", device_,
                 launcher_ == nullptr ? "inline (no launcher)" : launcher_->pending() ? "STILL PENDING on the launcher thread" : "submitted");
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


// [claude lctx-20261211] DPF: the epoch word rides after the window's positions (the same mapped copy, no node of its own)
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
static constexpr int64_t kPosTail = 4;
static bool dpf_env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_DPF"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
#else
static constexpr int64_t kPosTail = 0;
[[maybe_unused]] static bool dpf_env_on() { return false; }
#endif

cudaError_t Verifier::launch_window(cudaGraphExec_t graph, cudaGraphExec_t then, bool force_worker) {
    const cudaError_t prev = window_launched();   // (an earlier window's launch is always finished by now)
    if (prev != cudaSuccess) return prev;
#if __has_include("strata/core/geometry_selected.hpp")
    STRATA_MIXER_LAUNCH(device_, cs_, "a decode window", [this] { return launcher_ == nullptr || !launcher_->pending(); });   // (debug builds)
    if (!last_batch_ && ss_ != nullptr && ss_->gdn_lazy && ss_->gdn_lazy->dirty) gdn_settle(*ss_, ss_->gdn_lazy->stream != (void*) cs_);   // [claude 12-24] a solo window reads and writes the state itself
#endif
#if STRATA_QSA_DPF_LAYOUT
    if (kPosTail > 0 && dpf_list_ != nullptr) {
        // [claude lctx-20261211] DPF: the epoch this window's long-graph selections see - a new one unless it follows a long window
        // of this verifier at an earlier position (anything else - a short or batch window, a step back, dpf_invalidate - may
        // have written indexer keys the shadow does not hold).  Written at the launch: the staged position is final here.
        bool lw = false;
        for (int t = 0; t <= strata::kernels::kVerifyMaxT && !lw; ++t) lw = graph == exec_l_[t] || graph == exec_nr_l_[t];
        if (!lw || !dpf_prev_long_ || last_pos0_ <= dpf_prev_pos0_) ++dpf_epoch_;
        dpf_prev_long_ = lw;
        dpf_prev_pos0_ = last_pos0_;
        const ModelGeometry& g = *g_;
        *(volatile int32_t*) (h_pos_ + (size_t) max_t_ * (g.n_head + g.n_head_kv + g.idx_q_heads)) = dpf_epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
    }
#endif
    if (launcher_ == nullptr) launcher_ = std::make_unique<GraphLauncher>([this] { (void) release_gpu_waits(5000); });
    auto nodes = [this](cudaGraphExec_t x) -> size_t {
        const auto it = graph_nodes_.find(x);
        return it == graph_nodes_.end() ? 0 : it->second;
    };
    size_t n = nodes(graph);
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    // [claude] q4aql: the window's packets written into the stream's own HSA queue, without the packets' acquire fences
    // (the kernels acquire themselves) - own_dispatch.hpp.  Inline launches only; STRATA_OWN_DISPATCH=0: hipGraphLaunch.
    if (is_launch_token(graph) && force_worker && od_ != nullptr)   // (a tape makes HIP calls too: hipStreamWaitValue64, hipStreamQuery)
        return launcher_->launch_fn([this, graph, then] {
            const cudaError_t te = od_->launch_tape(graph);
            return te == cudaSuccess && then != nullptr ? commit_exec(then) : te;
        }, device_);
    if (is_launch_token(graph)) {   // [claude 12-24] a tape: from this thread
        cudaError_t te = od_ != nullptr ? od_->launch_tape(graph) : hipErrorInvalidResourceHandle;
        if (te == cudaSuccess && then != nullptr) te = commit_exec(then);
        return te;
    }
    if (!force_worker && own_dispatch_enabled() && n != 0 && !launch_threaded(then != nullptr && nodes(then) != 0 ? n + nodes(then) : n, tp_)) {
        if (od_ == nullptr) od_ = new OwnDispatch(device_, cs_);
        cudaError_t oe = cudaSuccess;
        if (od_->launch(graph, n, oe, [this](cudaGraphExec_t x) { return graph_nodes_.count(x) != 0; })) {
            if (oe == cudaSuccess && then != nullptr) oe = commit_exec(then);
            return oe;
        }
    }
#endif
    if (n != 0 && then != nullptr) n = nodes(then) != 0 ? n + nodes(then) : 0;
    return launcher_->launch(graph, then, cs_, device_, force_worker || launch_threaded(n, tp_));
}

cudaError_t Verifier::window_query() {
    if (launcher_ != nullptr) {
        const cudaError_t q = launcher_->query();   // cudaErrorNotReady while the launch is pending: cs_ untouched
        if (q != cudaSuccess) return q;
    }
    return cudaStreamQuery(cs_);
}

cudaError_t Verifier::window_sync() {
    const cudaError_t e = window_launched();
    return e != cudaSuccess ? e : cudaStreamSynchronize(cs_);
}

bool Verifier::window_end(const char* who, std::string& err, Verifier* other) {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-25, review 4] a window that raises no doorbell had nothing but the engine's watchdog to end it
    uint32_t looks = 0;
    cudaError_t q = cudaErrorNotReady;
    if (!wait_bounded([&] { if ((looks++ & 15u) == 0) q = window_query(); return q != cudaErrorNotReady; }, [] { _mm_pause(); }, gpu_stall_s())) {
        bool drained = release_gpu_waits(2000);
        if (other != nullptr) drained = other->release_gpu_waits(2000) && drained;
        err = std::string(who) + "the window did not end within " + std::to_string((int) gpu_stall_s()) + " s" + released_note(drained);
        return false;
    }
#else
    (void) other;
#endif
    const cudaError_t se = window_sync();
    if (se != cudaSuccess) { err = std::string(who) + cudaGetErrorString(se); return false; }
    return true;
}

cudaError_t Verifier::stream_op(std::function<cudaError_t()> fn) {   // behind a pending launch, on its thread
    return launcher_ != nullptr ? launcher_->then(std::move(fn)) : fn();
}

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
// [claude 12-24] a commit graph as own packets too, like its window (STRATA_OWN_COMMIT=0: through HIP).  Its kernels are what a tape of a new layout's
// commit is made of
cudaError_t Verifier::commit_exec(cudaGraphExec_t graph) {
    if (is_launch_token(graph)) return od_ != nullptr ? od_->launch_tape(graph) : hipErrorInvalidResourceHandle;
    static const bool on = [] { const char* e = std::getenv("STRATA_OWN_COMMIT"); return !(e && e[0] == '0'); }();
    const auto it = graph_nodes_.find(graph);
    if (on && own_dispatch_enabled() && od_ != nullptr && it != graph_nodes_.end() && it->second != 0) {
        cudaError_t oe = cudaSuccess;
        if (od_->launch(graph, it->second, oe, [this](cudaGraphExec_t x) { return graph_nodes_.count(x) != 0; })) return oe;
    }
    return cudaGraphLaunch(graph, cs_);
}
#endif
cudaError_t Verifier::commit_launch(cudaGraphExec_t graph) {
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    if (last_batch_) return stream_op([graph, this] { return commit_exec(graph); });
    if (od_ != nullptr) return stream_op([graph, this] { return od_->launch_watched(graph); });
#endif
    cudaStream_t s = cs_;
    return stream_op([graph, s] { return cudaGraphLaunch(graph, s); });
}

cudaError_t Verifier::window_launched() {
    return launcher_ != nullptr ? launcher_->finish() : cudaSuccess;
}

Verifier::~Verifier() {
    launcher_.reset();   // #12: releases the GPU's waits if a launch is still pending, stops the launcher thread
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) window_sync();
#if __has_include("strata/core/geometry_selected.hpp")
    for (const auto& w : lazy_seen_)   // [claude 12-24] updates still pending outlive this stream: they settle on the card's default one
        if (const auto z = w.lock(); z && z->stream == (void*) cs_) z->stream = nullptr;
#endif
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    delete od_;   // [claude] q4aql (the stream is synchronized: no own packet still reads its buffers)
    od_ = nullptr;
#endif
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_l_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_l_)
        if (e) cudaGraphExecDestroy(e);
#if __has_include("strata/core/geometry_selected.hpp")
    hs_drop_alt();
#endif
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    if (tap_file_) std::fclose(tap_file_);
    if (tap_dev_) cudaFree(tap_dev_);
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (h_tap_) cudaFreeHost(h_tap_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (tp_flag_cs_) { const OnDevice on(tpl_.flag_dev); cudaStreamDestroy(tp_flag_cs_); }
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    if (arena_) cudaFree(arena_);
    if (peer_rows_) cudaFree(peer_rows_);
    if (h_peer_kind_) cudaFreeHost(h_peer_kind_);
    if (pf_log_) cudaFree(pf_log_);   // STRATA_TEST_L3_PF
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_pf_, h_pfr_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

// STRATA_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(h_tap_ + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ < g_->n_layers) return true;
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(STRATA_GPU_METAL)
    if (metal_ == nullptr) metal_ = strata::metal_engine::window_create();
    return strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_,
                                             err);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT) {   // [claude 12-15] W16: 9..16-row batch windows (all experts on the card)
#else
    if (max_t < 2 || max_t > strata::kernels::kVerifyMaxT || max_t > strata::kernels::cpu::MAXT) {
#endif
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
#if __has_include("strata/core/geometry_selected.hpp")
    if (const char* dc = std::getenv("STRATA_Q4_DIAG_SCORES_CELLS"); dc != nullptr && std::atoll(dc) > 0)   // [claude] q4ctx DIAGNOSTIC ONLY
        max_blocks_ = std::min<int64_t>(max_blocks_, std::atoll(dc) / s.idx_block + 2);
#endif
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
#if STRATA_QSA_DPF_LAYOUT
    // [claude lctx-20261211] DPF: only where the long (multi-CTA top-k) windows can run - contexts past STRATA_TOPK_SPLIT_MIN
    bool dpf_want = false;
    {
        const char* v = std::getenv("STRATA_TOPK_SPLIT_MIN");
        const int64_t split_min = v ? (int64_t) std::atoll(v) : 0;
        dpf_want = dpf_env_on() && kPosTail > 0 && split_min > 0 && (max_blocks_ - 2) * s.idx_block > split_min &&
                   g.n_qsa_layers() > 0;
    }
#endif

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * strata::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped((T * (NH + NKV + IQ) + kPosTail) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) strata::kernels::kVerifyMaxT * strata::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_mk_stall_, (void**) &m_mk_stall_) &&
              mapped(T * 4 + 16, (void**) &h_hchk_, (void**) &m_hchk_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint(); return false; }
    const char* peer_transport = std::getenv("STRATA_PEER_TRANSPORT");
    if (peer_transport && std::strcmp(peer_transport,"host") != 0) {
        if ((std::getenv("STRATA_VERIFY_DEVICE_PLAN") && std::atoi(std::getenv("STRATA_VERIFY_DEVICE_PLAN"))!=0) || remote_opt_) { err="peer transport: device-plan/remote-opt not supported in this experiment"; return false; }
        if (!mapped(T*K*4,(void**)&h_peer_kind_,(void**)&m_peer_kind_) ||
            cudaMalloc((void**)&peer_rows_,T*K*N*4)!=cudaSuccess) { err="peer transport: verifier buffer allocation"; return false; }
        std::memset(h_peer_kind_,0,T*K*4);
    }
    if (l3_prefetch_experts() > 0) {
        // C2a: the next layer's router logits, its predicted non-resident experts and their ready flags.
        // Capturing these buffers means the predictor's nodes join every window graph (record_window) -
        // which is why the enable decision is taken at argument time (include/strata/core/l3_prefetch.hpp).
        const size_t pb = (size_t) g.n_layers * T * kRouteProbeP * 4, rb = (size_t) g.n_layers * T * 4;
        if (cudaMalloc((void**) &pf_log_, (size_t) T * g.n_expert * 4) != cudaSuccess ||
            !mapped(pb, (void**) &h_pf_, (void**) &m_pf_) || !mapped(rb, (void**) &h_pfr_, (void**) &m_pfr_)) {
            err = "verify: L3 prefetch allocation failed";
            return false;
        }
        std::memset(h_pf_, 0xff, pb);
        std::memset(h_pfr_, 0, rb);   // the GPU raises a token's flag to 1; the host clears it back to 0
        std::fprintf(stderr, "strata l3 prefetch: predictor buffers on (M=%d, %s); its nodes join the window graphs at capture\n",
                     l3_prefetch_experts(), l3_prefetch_env_forced() ? "environment" : "auto");
    }
    // DFlash2 taps: set_taps (the drafter) or STRATA_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("STRATA_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    if ((tap_path != nullptr || !tap_req_.empty()) && lb_ == 0 && le_ == g.n_layers) {
        tap_layers_.clear();
        if (tap_path == nullptr) {
            // core/tap_plan.hpp: the requested ids (output style: the same layers as before) or the layer after each (block-input style)
            tap_layers_ = strata::core::tap_plan::stage_layers(tap_req_, tap_block_ ? strata::core::tap_plan::Style::BlockInput
                                                                                   : strata::core::tap_plan::Style::Output,
                                                               0, (int) g.n_layers, (int) g.n_layers);
        } else {
            const char* tl = std::getenv("STRATA_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ) + kPosTail); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        mk_counters_ = b.take<unsigned>(16);
        hv_own_ = b.take<float>(T * 4); hv_peer_ = b.take<float>(T * 4);   // STRATA_MEGAKERNEL: the persistent kernel's counters (it re-zeroes them itself)
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, (int) T));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, std::max(4, (int) T)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
#if STRATA_QSA_DPF_LAYOUT
        if (dpf_want) {   // [claude lctx-20261211] DPF: each QSA layer's list + control ints, one bit row, the bounds
            dpf_list_ = b.take<int32_t>(nQ * (uint64_t) max_blocks_); dpf_ctl_ = b.take<int32_t>(nQ * 4);
            dpf_bits_ = b.take<uint32_t>((uint64_t) strata::kernels::qsa_dpf_bits_words(max_blocks_)); dpf_L_ = b.take<float>(strata::kernels::kQsaDpfLFloats);
            dpf_hist_ = b.take<int32_t>((uint64_t) 8 * 65536);
        }
#endif
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * strata::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    prof_on_ = std::getenv("STRATA_VERIFY_PROFILE") != nullptr;
    if (const char* rs = std::getenv("STRATA_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) (kRsRows + 1) * (size_t) g.n_layers * kRsRows;
        if (cudaMalloc((void**) &rs_dev_, nrs * 8) == cudaSuccess) {
            cudaMemset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
#if __has_include("strata/core/geometry_selected.hpp")
            if (const char* f = std::getenv("STRATA_ROUTE_LOG"); f != nullptr && f[0] != 0 && g.n_expert == 256 &&
                cudaHostAlloc((void**) &rl_log_, (size_t) g.n_layers * kRouteLogMost * 32, cudaHostAllocPortable) == cudaSuccess &&
                cudaHostAlloc((void**) &rl_n_, (size_t) g.n_layers * sizeof(int), cudaHostAllocPortable) == cudaSuccess)
                std::memset(rl_n_, 0, (size_t) g.n_layers * sizeof(int));
            else { rl_log_ = nullptr; rl_n_ = nullptr; }
#endif
        } else {
            rs_dev_ = nullptr;
            cudaGetLastError();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        (void) cudaMemset(mk_counters_, 0, 16 * sizeof(unsigned));   // STRATA_MEGAKERNEL: zero once; the kernel re-zeroes on exit
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    // STRATA_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [](cudaStream_t* s) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        static const bool hi = [] {   // (STRATA_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
            const char* p = std::getenv("STRATA_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        static const bool cp = [] { const char* v = std::getenv("STRATA_COPY_HIP_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    strata_streams::mark_critical(cs_, "window", strata_streams::Role::window);   // [claude 12-25] its windows spin on this one (hip_compat/cuda_runtime.h)
#endif
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = tp_ ? tp_lb_ : lb_; l < (tp_ ? tp_le_ : le_) && all_ok; ++l) {   // TP: this card's layers
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude 12-20] q41g: one card whose missing experts all have virtual slots (their host blobs, planned as hits by the
            // same expert kernel) runs the zero-doorbell graph too - 4 of 10240 missing kept the doorbell graph on every window
            if (!all_ok && !tp_ && hits.virt_off != nullptr && hits.n_virt >= g.n_layers * g.n_expert) all_resident_ = true;
#endif
        }
    }
    if (g_side_mixer() > 0 &&
        (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (STRATA_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && std::atoi(v) != 0);
    }
    // (halo's STRATA_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (tp_gpu_only_) all_resident_ = false;   // (its own range is empty: the loop above saw nothing)
    if (all_resident_ || device_plan_ || tp_gpu_only_ || tp_dev_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
#if __has_include("strata/core/geometry_selected.hpp")
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {   // [claude] q4ctx: + the virtual slots' offsets
            const int64_t nv = hits.virt_off != nullptr ? hits.n_virt : 0;
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) (hits.n_slots + nv) * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess &&
                  (nv == 0 || cudaMemcpy(slot_off_d_ + hits.n_slots, hits.virt_off, (size_t) nv * sizeof(unsigned long long),
                                         cudaMemcpyHostToDevice) == cudaSuccess);
            virt_ = ok2 && nv > 0;
            virt_rings_ = hits.virt_rings;
            if (virt_) {   // [claude q4reg] the routed counts the tier folds in (usage_counts)
                const size_t nu = (size_t) g.n_layers * (size_t) g.n_expert;
                if (cudaMalloc((void**) &usage_d_, nu * sizeof(uint32_t)) != cudaSuccess || cudaMemset(usage_d_, 0, nu * sizeof(uint32_t)) != cudaSuccess) {
                    cudaGetLastError();
                    if (usage_d_ != nullptr) cudaFree(usage_d_);
                    usage_d_ = nullptr;
                }
            }
        }
#else
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
#endif
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    if (tp_) {   // the exchange epoch (host word, its device copy), the publish counter, the PLE flag
        if (!mapped(64, (void**) &h_tp_epoch_, (void**) &m_tp_epoch_) || !mapped(64, (void**) &h_ple_flag_, (void**) &m_ple_flag_) ||
            cudaMalloc((void**) &tp_epoch_d_, 64) != cudaSuccess || cudaMalloc((void**) &tp_cnt_, 64) != cudaSuccess ||
            cudaMemset(tp_epoch_d_, 0, 64) != cudaSuccess || cudaMemset(tp_cnt_, 0, 64) != cudaSuccess) {
            err = "verify: the tensor-parallel words could not be allocated";
            return false;
        }
        split_ = false;   // one token group: the exchanges are in window order on both cards
    }
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
#if __has_include("strata/core/geometry_selected.hpp")
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {   // a launch that is refused throws (kernels/launch_fail.hpp): the window is not recorded
    try {
        return record_window_body(T, cs, err);
    } catch (const std::exception& e) {
        err = std::string("verify window: ") + e.what();
        return false;
    }
}
bool Verifier::record_window_body(int T, cudaStream_t cs, std::string& err) {
#else
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
#endif
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    const int G = (split_ && T >= 2 && !batch_rec_) ? 2 : 1;   // a batch window is one group
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && !g_qfuse() && one_token_self_commit();   // see Verifier::commit
    static const bool dec_batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // STRATA_VERIFY_PROFILE_SEL=i,j,...: only these stamps (a low-overhead timeline of chosen points)
    static const uint64_t prof_sel = []() -> uint64_t {
        const char* v = std::getenv("STRATA_VERIFY_PROFILE_SEL");
        if (v == nullptr) return ~(uint64_t) 0;
        uint64_t m = 0;
        for (const char* q = v; *q;) { char* e = nullptr; const long i = std::strtol(q, &e, 10); if (e == q) break; if (i >= 0 && i < 64) m |= (uint64_t) 1 << i; q = *e ? e + 1 : e; }
        return m;
    }();
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q8xl-20261214: BF16 projections take the FP32-activation BF16 GEMV through mm() on `cs` only (the side
    // branches call the q8_1 GEMV directly)
    const bool bf16_dense = NativeDense::bf16_served();
    const int side_mixer_mode = bf16_dense ? 0 : g_side_mixer();
#else
    const int side_mixer_mode = g_side_mixer();
#endif
    const bool side_mixer = side_mixer_mode >= 1;
    const bool side_proj = side_mixer_mode >= 2 && !batch_rec_;   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line there
    const bool sidem = side_mixer && !batch_rec_;
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0 && ((prof_sel >> i) & 1)) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    auto lfuse_on = [&](int n) {
        return g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 &&
               shared_expert_native_bf16_enabled();
    };
    // STRATA_COMBINE_CPU=1: with CPU experts, the combine reads the CPU rows from the mapped buffer and the GPU's from
    // hit_out (no copy_rows_from_mapped / moe_hit_add launches) and applies the shared gate, which rides in the router
    // GEMV - bitwise the launches it replaces
    static const bool g_cfuse = [] { const char* v = std::getenv("STRATA_COMBINE_CPU"); return v != nullptr && v[0] == '1'; }();
    static const bool g_wait_fuse = [] { const char* v = std::getenv("STRATA_WAIT_FUSE"); return v != nullptr && v[0] == '1'; }();
    auto cfuse_on = [&](int n) {
        return g_cfuse && !ar_on() && !device_plan_ && !remote_opt_ && peer_rows_ == nullptr && K == 10 &&
               native_moe_combine_enabled() && dec_batch && n > 1 && n <= 8 && shared_expert_native_bf16_enabled() &&
               strata::kernels::cpu::expert_layout().native && (N & 3) == 0;
    };
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    if (!batch_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(G == 1 && pdl_supported());
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer   // STRATA_SIDE_MIXER wins
#if __has_include("strata/core/geometry_selected.hpp")
                    && !bf16_dense
#endif
        ;
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    // TENSOR PARALLEL: the window's epoch and the publish counter; the exchanges below are numbered in window order
    // (tp_k), the publishing ones separately (tp_pub: the counter's target) - the same sequence on both cards
    if (tp_) tp_window_begin(tp_epoch_d_, tp_cnt_, m_tp_epoch_, cs);
    uint32_t tp_k = 0, tp_pub = 0;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] tpslot4 12-12: exchange k uses inbox slot k % kTpSlots.  A send (mode 1) does not wait, so after the last
    // exchange that waited (all-reduce or receive) this card's writes can run ahead of the peer's reads by the sends in a
    // row plus the next exchange's own write; that lead must stay below kTpSlots or a write lands in the slot the peer is
    // still reading (the 2-slot race: rare greedy-reply flips at 1M).  Checked on every window build (host side, no GPU cost).
    // STRATA_TP_SLOTS=2 (test only): the old two-slot rotation, to show the race; the check below is skipped then.
    static const uint32_t tp_slots = [] {
        const char* v = std::getenv("STRATA_TP_SLOTS");
        return (v != nullptr && v[0] == '2') ? 2u : (uint32_t) strata::core::kTpSlots;
    }();
    uint32_t tp_sendrun = 0;
    auto tp_slot = [&](int mode) -> int {
        tp_sendrun = mode == 1 ? tp_sendrun + 1 : 0;
        if (tp_k >= 256) {   // the epoch moves on by 256 a window: a later exchange would meet the next window's numbers
            std::fprintf(stderr, "strata verify: FATAL: more than 256 TP exchanges in a window\n");
            std::fflush(stderr);
            std::abort();
        }
        if (tp_slots == (uint32_t) strata::core::kTpSlots && tp_sendrun + 1 >= tp_slots) {
            std::fprintf(stderr, "strata verify: FATAL: %u TP send-only exchanges in a row at exchange %u: the %d inbox slots "
                                 "cannot keep them apart (raise kTpSlots in core/tp.hpp)\n", tp_sendrun, tp_k, strata::core::kTpSlots);
            std::fflush(stderr);
            std::abort();
        }
        return (int) (tp_k % tp_slots);
    };
#endif
    // STRATA_TP_NOXCHG=1 (timing only, the output is wrong): no exchange kernels - the upper bound of what fusing them saves
    static const bool noxchg = [] { const char* v = std::getenv("STRATA_TP_NOXCHG"); return v != nullptr && v[0] == '1'; }();
    auto tp_xchg = [&](float* buf, int64_t n, int mode) {   // 0: all-reduce, 1: send (the MoE owner), 2: receive
        if (noxchg) return;
        ++tp_k;
        if (mode != 2) tp_pub += (uint32_t) tp_exchange_blocks(n);   // the blocks this card's sends have published
#if __has_include("strata/core/geometry_selected.hpp")
        const int par = tp_slot(mode);
#else
        const int par = (int) (tp_k & 1u);   // flash_next: unchanged two-slot parity
#endif
        tp_exchange(buf, tpl_.peer_inbox[par], tpl_.inbox[par], tpl_.peer_flag, tpl_.flag, tp_epoch_d_, tp_k, tp_pub,
                    tp_cnt_, n, tpl_.rank, mode, cs, tpl_.flag_h == nullptr && tpl_.flag_dev >= 0);
    };
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4tp2 STRATA_TP_XFUSE (default on): an all-reduce fused into the kernel that produces its data (tp_tail.cuh) -
    // the same exchange numbering and publish count as tp_xchg, the producer's grid as its publishing blocks
    static const bool xfuse = [] { const char* v = std::getenv("STRATA_TP_XFUSE"); return v == nullptr || v[0] != '0'; }();
    auto tp_xargs = [&](int blocks, int mode) {
        strata::kernels::TpXArgs a;
        a.trace = tp_xtrace_buf(device_);
        ++tp_k;
        if (mode != 2) tp_pub += (uint32_t) blocks;
#if __has_include("strata/core/geometry_selected.hpp")
        const int par = tp_slot(mode);
#else
        const int par = (int) (tp_k & 1u);   // flash_next: unchanged two-slot parity
#endif
        a.peer_inbox = tpl_.peer_inbox[par]; a.my_inbox = tpl_.inbox[par]; a.peer_flag = tpl_.peer_flag; a.my_flag = tpl_.flag;
        a.epoch_d = tp_epoch_d_; a.cnt = tp_cnt_; a.k = tp_k; a.pub = tp_pub; a.rank = tpl_.rank; a.mode = mode;
        a.vram = tpl_.flag_h == nullptr && tpl_.flag_dev >= 0;
        static int said[16] = {};
        if (device_ >= 0 && device_ < 16 && !said[device_]) {
            said[device_] = 1;
            std::fprintf(stderr, "strata verify: TP exchanges fused into their producers on CUDA%d (STRATA_TP_XFUSE; inbox %s%s)\n", device_,
                         a.vram ? "VRAM" : "host", a.trace ? ", traced" : "");
        }
        return a;
    };
    const bool xfuse_on = xfuse && tp_ && !noxchg && T <= 8;   // [claude 12-15] the fused exchange kernels take up to 8 columns
    // [claude 12-16] C4: the combine's fused all-reduce has no column limit (grid.y = rows); only the mapped GEMVs' does
    const bool xfuse_comb = xfuse && tp_ && !noxchg && (T <= 8 || !xfuse_comb8_env());
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] a block's sum over both cards is taken in by the mixer read that follows (gr_receive_attach): this card only sends its
    // half, the read loads its weights while the peer's half is on its way.  9..32 rows (STRATA_TP_RX_MIN); the wait keeps its place in the order, so the
    // inbox rotation stays as it was.  STRATA_TP_RX=0: the all-reduce ends before the read starts
    static const bool rx_env = [] { const char* e = std::getenv("STRATA_TP_RX"); return !(e && e[0] == '0'); }();
    static const int rx_env_min = [] { const char* e = std::getenv("STRATA_TP_RX_MIN"); return e ? std::max(1, std::atoi(e)) : 9; }();   // 5..8 rows: no gain at 4 streams, 2 streams 1 % slower (the narrow read is faster there)
    const int rx_min = batch_rec_ ? rx_env_min : 9;
    const bool rx_on = rx_env && tp_ && !noxchg && G == 1 && T >= rx_min && T <= 32 && tp_slots == (uint32_t) strata::core::kTpSlots;
    auto tp_sum = [&](float* buf, int64_t n_) {
        if (!rx_on) { tp_xchg(buf, n_, 0); return; }
        const int blocks = tp_exchange_blocks(n_);
        const strata::kernels::TpXArgs a = tp_xargs(blocks, 0);
        tp_exchange(buf, a.peer_inbox, a.my_inbox, a.peer_flag, a.my_flag, a.epoch_d, a.k, a.pub, a.cnt, n_, a.rank, 1, cs, a.vram);
        strata::kernels::gr_receive_attach(buf, n_, a);
    };
    strata::kernels::gr_receive_drop();   // (a build that failed half way)
#endif
    // the ring a layer's group rings on the host: counted from this card's first OWNED layer under TP
    auto ringof = [&](int64_t l, int grp) { return (uint32_t) ((l - (tp_ ? tp_lb_ : lb_)) * G + grp + 1); };
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    // Extra solo AQL overlap marks (disjoint prologue copies, PLE post_multi beside key/val, df2_tap_rows beside mixer).
    static const bool solo_extra_marks = [] {
        const char* e = std::getenv("STRATA_SOLO_EXTRA_MARKS");
        return !(e && e[0] == '0');
    }();
    if (solo_extra_marks && !br && !tp_ && !batch_rec_ && !prof_on_) strata::kernels::own_dispatch_mark(cs);
#endif
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
#if __has_include("strata/core/geometry_selected.hpp")
    if (solo_extra_marks && !br && !tp_ && !batch_rec_ && !prof_on_) strata::kernels::own_dispatch_mark(cs);
#endif
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ) + kPosTail, in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    bool down_beside = false;   // [claude 12-25] (route_both) the shared expert's down projection was the last launch: the experts may run beside it
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
#if __has_include("strata/core/geometry_selected.hpp")
            strata::kernels::gr_receive_settle(cs);
#endif
            if (grp == 0) {
                if (tp_) tp_wait_epoch(m_ple_flag_, tp_epoch_d_, 1, cs);   // the rows gathered once, for both cards
                else if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("STRATA_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("STRATA_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
#if __has_include("strata/core/geometry_selected.hpp")
                    strata::kernels::own_dispatch_mark(cs);   // (the value beside the key: both read ple_ only)
#endif
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("STRATA_DF_PLE");
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude 12-17] Qwen4: default on (=0: off) - the solo window's PLE in one pass, not 8 kernels a row: solo decode
                // 387 -> 398 tok/s (2 pairs, 4 prompts), replies identical
                return e == nullptr || std::atoi(e) != 0;
#else
                return e != nullptr && std::atoi(e) != 0;
#endif
            }();
            const bool ple_post = ple_batch_kv && ple_post_env && !batch_rec_;
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude 12-16] C4: a batch window's PLE in one window-wide pass per slot run (its rows are contiguous and advance
            // their own history), bitwise the per-token loop (harness verify_batch_parity); STRATA_BATCH_PLE_ROWS=1: per row
            static const bool ple_rows_env = std::getenv("STRATA_BATCH_PLE_ROWS") != nullptr;
            const bool ple_slots = ple_batch_kv && batch_rec_ && !ple_rows_env && n > 1;
#endif
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
#if __has_include("strata/core/geometry_selected.hpp")
            const bool multi_write = !ple_post && !ple_slots && dec_batch && !g_no_multi_gr && n > 1;
#else
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
#endif
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled()) {   // gr_write's native write for the n rows in one launch
#if __has_include("strata/core/geometry_selected.hpp")
                        // post_multi reads/writes Rt/bo_/inj2_, 100% disjoint from PLE key/value (ple_/xn_/z_).
                        if (solo_extra_marks && ple_batch_kv && !prof_on_) strata::kernels::own_dispatch_mark(cs);
#endif
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    } else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    native_ple_postops_batch_snap(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                  ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
#if __has_include("strata/core/geometry_selected.hpp")
            } else if (ple_slots) {
                try {
                    if (gr_native_mmvf_enabled())
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    // [claude 12-18] the per-row PLE kernels once over the window's rows, then each slot's conv + history
                    // (STRATA_PLE_ROWS=0: one batch_snap call per slot as before)
                    static const bool ple_rows = [] { const char* e = std::getenv("STRATA_PLE_ROWS"); return !(e && e[0] == '0'); }();
                    if (ple_rows)
                        native_ple_postops_rows(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.w, parts_ + (size_t) tb * K * N,
                                                hit_out_ + (size_t) tb * K * N, lo_ + (size_t) tb * g.hc_lr, te - tb, cs);
                    // [claude 12-24] ... and those in one launch for every slot (STRATA_PLE_TAIL=0: two launches a slot as before)
                    static const bool ple_tail = [] { const char* e = std::getenv("STRATA_PLE_TAIL"); return !(e && e[0] == '0'); }();
                    int t_first = tb;
                    if (ple_rows && ple_tail) {
                        strata::kernels::PleSlotTails sl;
                        for (int t0 = tb; t0 < te && sl.n < sl.kMax;) {
                            float* hist = slot_ss(t0).ple_hist;
                            int t1 = t0 + 1;
                            while (t1 < te && slot_ss(t1).ple_hist == hist) ++t1;
                            sl.history[sl.n] = hist; sl.first[sl.n] = t0 - tb; sl.ntok[sl.n] = t1 - t0; ++sl.n;
                            t0 = t_first = t1;
                        }
                        native_ple_postops_slots_tail(Rt(tb), sl, ss.ple.w, parts_ + (size_t) tb * K * N, hit_out_ + (size_t) tb * K * N,
                                                      hist_snap_ + (size_t) tb * HS, cs);
                    }
                    for (int t0 = t_first; t0 < te;) {
                        float* hist = slot_ss(t0).ple_hist;
                        int t1 = t0 + 1;
                        while (t1 < te && slot_ss(t1).ple_hist == hist) ++t1;
                        if (ple_rows)
                            native_ple_postops_slot_tail(Rt(t0), hist, ss.ple.w,   // (the rows pass's layout: token t at (t - tb) * HC * N)
                                                         parts_ + (size_t) tb * K * N + (size_t) (t0 - tb) * HC * N,
                                                         hit_out_ + (size_t) tb * K * N + (size_t) (t0 - tb) * HC * N,
                                                         t1 - t0, hist_snap_ + (size_t) t0 * HS, cs);
                        else
                        native_ple_postops_batch_snap(xn_ + (size_t) t0 * HC * N, Rt(t0), z_ + (size_t) t0 * N, hist, ss.ple.w,
                                                      parts_ + (size_t) t0 * K * N, hit_out_ + (size_t) t0 * K * N,
                                                      lo_ + (size_t) t0 * g.hc_lr, t1 - t0, hist_snap_ + (size_t) t0 * HS, cs);
                        t0 = t1;
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (slot runs): ") + e.what();
                    return false;
                }
            } else
#else
            } else
#endif
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            FusedGrArgs fa[strata::kernels::kVerifyMaxT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.r8_down = (const int8_t*) wd[half]->hc_r8; a.r8_up = (const int8_t*) wu[half]->hc_r8;
#if __has_include("strata/core/geometry_selected.hpp")
                a.up_bits = wu[half]->hc_bits;
                if (wi[half]->hc_r8 != nullptr) { a.w_inject = (const uint16_t*) wi[half]->hc_r8; a.q8_inj = true; }
#endif
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (strata::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
#if __has_include("strata/core/geometry_selected.hpp")
            {   // [claude 12-15] STRATA_TEST_NOHC=1: timing only (output WRONG) - the layers' hc reads skipped, to size their wall cost
                static const bool test_nohc = [] { const char* v = std::getenv("STRATA_TEST_NOHC"); return v != nullptr && v[0] == '1'; }();
                if (test_nohc) return false;
            }
            {   // [claude 12-15] STRATA_TEST_HC2=1: timing only, output EXACT - every hc read runs a second time into dummy outputs
                // (R read, never written), so the added wall time is the read's marginal cost on the critical path
                static const bool test_hc2 = [] { const char* v = std::getenv("STRATA_TEST_HC2"); return v != nullptr && v[0] == '1'; }();
                if (test_hc2) {
                    const bool r = fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, nullptr, 0);
                    static float* dum = nullptr;
                    const size_t per = (size_t) HC * N + (size_t) N + (size_t) g.hc_lr + 2 * (size_t) HC;
                    if (dum == nullptr) {   // first use may be inside the window's graph capture: allocate in relaxed mode
                        hipStreamCaptureMode md = hipStreamCaptureModeRelaxed;
                        hipThreadExchangeStreamCaptureMode(&md);
                        const bool ok = hipMalloc((void**) &dum, per * strata::kernels::kVerifyMaxT * sizeof(float)) == hipSuccess;
                        hipThreadExchangeStreamCaptureMode(&md);
                        if (!ok) std::exit(1);
                    }
                    FusedGrArgs fb[strata::kernels::kVerifyMaxT];
                    for (int t = 0; t < n; ++t) {
                        fb[t] = fa[t];
                        float* o = dum + (size_t) t * per;
                        fb[t].R_out = o; fb[t].mixed = o + (size_t) HC * N; fb[t].lo = o + (size_t) HC * N + N;
                        fb[t].rs = fb[t].lo + g.hc_lr; fb[t].inject_out = fb[t].rs + HC; fb[t].q8_mixed = nullptr; fb[t].q8_cnt = nullptr;
                    }
                    fused_gr_read_multi(fb, n, xn_ + (size_t) tb * HC * N, cs, nullptr, 0);
                    return r;
                }
            }
#endif
            return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0 && ((prof_sel >> 27) & 1)) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        // --draft-tap block-input (upstream bd90b8c52): the tensor this layer's attention reads, after the hyper-connection mix and per-stream
        // norm (gr_read above, into mixed_) and before any attention kernel - the Qwen4/RadixArk tap.  The default style taps the layer's
        // completed output after its FFN half instead (df2_tap_gr); each style writes the layer's own tap slot only.
#if defined(STRATA_HAVE_DFLASH2)
        bool tap_did = false;
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude ms-20261214] G4b: a batch window taps its rows too (set_batch_taps: the slots' DFlash2 drafters), row t at tap row t
        if (tap_on_ && tap_block_ && (!batch_rec_ || batch_taps_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
#else
        if (tap_on_ && tap_block_ && !batch_rec_ && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
#endif
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
            tap_did = true;
        }
#endif
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("STRATA_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
#if defined(STRATA_HAVE_DFLASH2) && __has_include("strata/core/geometry_selected.hpp")
            // df2_tap_rows only reads mixed_ and writes tap_dev_; the next mixer projection only reads mixed_/xq_
            // and never modifies mixed_ or reads tap_dev_, so it can run concurrently beside df2_tap_rows!
            if (tap_did && solo_extra_marks && !batch_rec_ && !prof_on_ && !inputs_pending && !sidem && !br && dummy == 0)
                strata::kernels::own_dispatch_mark(cs);
#endif
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        STRATA_Q8XL(const float* xf_cur = nullptr;)   // [claude] q8xl: the f32 rows xq_ was made from (the BF16 GEMV's input)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); STRATA_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
            STRATA_Q8XL(xf_cur = x;)
#if !defined(STRATA_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("STRATA_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                strata::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q8xl: two BF16 projections of the same f32 rows in ONE launch (q4_bf16_mmvf_pair, bitwise the two
        // mmvf calls) for windows of 3-6 rows (the rows q8xl_bf16_mmv leaves to the mmvf kernels); false: not taken
        // [claude 12-16] a BF16 TP slice read in place (STRATA_TP_BF16_MAP): its map in q8xl_bf16_mmvf_mapped's int layout
        // (an unmapped matrix: the identity map - pitch n_in, one row range)
        auto bfmap = [](const WeightRef* w, int n_in, int* a) {
            for (int k = 0; k < 21; ++k) a[k] = 0;
            if (w->map_pitch <= 0) { a[0] = n_in; a[1] = 1; return; }
            a[0] = w->map_pitch; a[1] = w->map_nr; a[2] = w->map_cw; a[3] = w->map_cgap; a[4] = w->map_cadd;
            for (int k = 0; k < 8; ++k) { a[5 + k] = w->map_rlo[k]; a[13 + k] = w->map_radd[k]; }
        };
        auto mm2 = [&](const WeightRef* w1, float* o1, int n1, const WeightRef* w2, float* o2, int n2, int n_in) {
            if (w1->native_type != 30 || w2->native_type != 30 || xf_cur == nullptr) return false;
            if (w1->map_pitch > 0 || w2->map_pitch > 0) {   // one mapped launch for both (each output bitwise its own mmvf call)
                if (strata::kernels::q8xl_split() || strata::kernels::q8xl_takes(n_in, n1) || strata::kernels::q8xl_takes(n_in, n2)) return false;
                int a1[21], a2[21];
                bfmap(w1, n_in, a1); bfmap(w2, n_in, a2);
                return strata::kernels::q8xl_bf16_mmvf_mapped(xf_cur, n_in, (const uint16_t*) w1->native_data, a1, o1, n1, n1,
                                                              (const uint16_t*) w2->native_data, a2, o2, n2, n2, n_in, n, cs);
            }
            static const bool pair8 = [] { const char* v = std::getenv("STRATA_Q8XL_PAIR8"); return v == nullptr || v[0] != '0'; }();
            if (pair8 && !strata::kernels::q8xl_split() && !strata::kernels::q8xl_takes(n_in, n1) && !strata::kernels::q8xl_takes(n_in, n2)) {
                // [claude 12-16] both on the mmvf order at every row count: one paired launch per 8 rows (was 3-6 rows only)
                for (int c0 = 0; c0 < n; c0 += 8) {
                    const int nc = n - c0 < 8 ? n - c0 : 8;
                    if (!strata::kernels::q4_bf16_mmvf_pair(xf_cur + (size_t) c0 * n_in, n_in, (const uint16_t*) w1->native_data,
                                                            o1 + (size_t) c0 * n1, n1, n1, (const uint16_t*) w2->native_data,
                                                            o2 + (size_t) c0 * n2, n2, n2, n_in, nc, cs)) {
                        if (c0 > 0) throw std::runtime_error("verify: a BF16 pair launch refused after its first rows");
                        return false;
                    }
                }
                return true;
            }
            // STRATA_Q8XL_PAIR8=0: the pair at 3-6 rows only (as before; bitwise the same outputs)
            return (strata::kernels::q8xl_split() || !(strata::kernels::q8xl_takes(n_in, n1) || strata::kernels::q8xl_takes(n_in, n2))) && n >= 3 && n <= 6 &&
                   strata::kernels::q4_bf16_mmvf_pair(xf_cur, n_in, (const uint16_t*) w1->native_data, o1, n1, n1,
                                                      (const uint16_t*) w2->native_data, o2, n2, n2, n_in, n, cs);
        };
#endif
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
#if __has_include("strata/core/geometry_selected.hpp")
            if (w->native_type == 30) {   // [claude] q8xl: BF16 weight x FP32 rows (llama.cpp's mmvf), exact
                if (xf_cur == nullptr) throw std::runtime_error("a BF16 projection without its f32 input");
                if (w->map_pitch > 0) {   // [claude 12-16] a BF16 TP slice read in place (STRATA_TP_BF16_MAP)
                    int a[21];
                    bfmap(w, n_in, a);
                    if (!strata::kernels::q8xl_bf16_mmvf_mapped(xf_cur, n_in, (const uint16_t*) w->native_data, a, out, n_out, n_out,
                                                                nullptr, nullptr, nullptr, 0, 0, n_in, n, cs))
                        throw std::runtime_error("verify: a mapped BF16 projection the kernel does not take (STRATA_TP_BF16_MAP=0)");
                    return;
                }
                if (!strata::kernels::q8xl_bf16_mmv(xf_cur, (const uint16_t*) w->native_data, out, n_in, n_out, n, cs))
                    strata::kernels::bf16_gemv_fp32_mmvf_cols(xf_cur, (const uint16_t*) w->native_data, out, n_in, n_out, n, cs);
                return;
            }
#endif
            if (w->map_pitch > 0) {   // [claude] a TP alias with a map (STRATA_TP_ALIAS_MAP): the mapped Q8_0 GEMV
                strata::kernels::q80_mmvq_mapped(w->native_data, mkmat_of(w), xq_, out, n_in, n_out, n, cs);
                return;
            }
            if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                auto gdn_ab_w = [](const WeightRef* r) -> strata::kernels::GdnAbW {   // the file's Q8_0 rows where they are loaded, else BF16
#if __has_include("strata/core/geometry_selected.hpp")
                    if (r->hc_r8 != nullptr) {
                        const uint8_t* const b = (const uint8_t*) r->hc_r8;
                        return {(const uint16_t*) b, (const uint16_t*) (b + (size_t) (r->ne0 * r->ne1 + 255) / 256 * 256)};
                    }
#endif
                    return (const uint16_t*) r->data;
                };
                // STRATA_MEGAKERNEL: the whole dense chain as one persistent kernel where it covers the case (one token group
                // from 0, no self-commit, no side branches/profile, Q8_0 projections, T <= 8); otherwise the six nodes
                // (TP verifiers or a single verifier over the whole model - one window at a time; the pipelined layer split overlaps two windows on a card, the
                // persistent kernel's blocks are then not all resident and every phase wait times out: 3 tok/s, 2026-10-22)
                const bool use_mk = g_megakernel() && (tp_ || (lb_ == 0 && le_ == g.n_layers && next_ == nullptr)) && !br && !sidem && !side_proj && !batch_rec_ && !self_commit && tb == 0 && n >= 1 &&
                                    n <= 8 && wqkv->native_type == 8 && wg->native_type == 8 && wout->native_type == 8
#if __has_include("strata/core/geometry_selected.hpp")
                                    // [claude] q4fuse: off in the q4 shape unless STRATA_Q4_MK=1 - with the fused node path
                                    // (qkv+z pair, conv+a/b per row) the six nodes beat the persistent kernel on the TP
                                    // pair: 6 interleaved 46-prompt pairs, 9.96 vs 10.06 ms/window, replies identical
                                    && q4_mk_on() && wa->data != nullptr && wb->data != nullptr   // (it reads BF16 alpha / beta rows)
#endif
                                    ;
                if (g_megakernel()) {   // once a verifier: whether the persistent kernel covers this window's layers, and why not
                    static int said = 0;
                    if (said < 4 && l == lb_ && grp == 0) {
                        ++said;
                        std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL %s (tp %d, layers [%lld, %lld), next %d, branch %d, batch %d, self-commit %d, tb %d, n %d, types %d/%d/%d)\n",
                                     use_mk ? "on" : "off", (int) tp_, (long long) lb_, (long long) le_, next_ != nullptr, (int) br,
                                     (int) batch_rec_, (int) self_commit, (int) tb, (int) n, wqkv->native_type, wg->native_type, wout->native_type);
                    }
                }
                if (use_mk) {
                    mk_in_graph_ = true;
                    strata::kernels::MkGdnArgs a;
                    a.x = xm; a.xq = xq_; a.w_qkv = wqkv->native_data; a.w_z = wg->native_data; a.w_out = wout->native_data;
                    a.m_qkv = mkmat_of(wqkv); a.m_z = mkmat_of(wg); a.m_out = mkmat_of(wout);
                    a.qkv = qkv; a.z = z_; a.hist = conv; a.w_conv = (const float*) wc->data; a.h = hb;
                    a.w_alpha = (const uint16_t*) wa->data; a.w_beta = (const uint16_t*) wb->data; a.dt = (const float*) wdt->data;
                    a.ssm_a = (const float*) wsa->data; a.gate = gate; a.beta = beta; a.state = state; a.gamma = (const float*) wnm->data;
                    a.y = y_; a.yq = xq_;   // the out projection's q8_1 input reuses xq_ (its last reader, the qkv/z phase, is done)
                    a.bo = bo_; a.n_embd = (int) N; a.conv_channels = (int) C; a.value_dim = (int) ZV; a.h_k = (int) HK; a.h_v = (int) HV;
                    a.eps = EPS; a.counters = mk_counters_; a.stall = m_mk_stall_;
                    if (q8_attn) a.diag |= 32;   // STRATA_QFUSE: xq_ already holds the input's q8_1 image - no quantize phase
#if __has_include("strata/core/geometry_selected.hpp")
                    const bool mk_x = xfuse_on && tb == 0;   // [claude] q4tp2: the all-reduce in the kernel's last block out
                    if (mk_x) { a.tx = tp_xargs(1, 0); a.tx_n = (int64_t) n * N; }
#endif
                    mk_gdn_dense(a, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);   // (profile: the kernel lands in stage 2)
                    il_ready = false;
#if __has_include("strata/core/geometry_selected.hpp")
                    if (tp_ && !mk_x) tp_xchg(bo_ + tb * N, (int64_t) n * N, 0);
#else
                    if (tp_) tp_xchg(bo_ + tb * N, (int64_t) n * N, 0);   // TP: the half-width partial sums added
#endif
                } else {
                    // [claude] a mapped TP alias: only mm() reads it (no side projection, branch or RDNA pair)
                    const bool mapped = wqkv->map_pitch > 0 || wg->map_pitch > 0 || wout->map_pitch > 0;
                    if (mapped && (side_proj || br)) { err = "verify: a mapped TP projection on a side branch (STRATA_TP_ALIAS_MAP=0)"; return false; }
                    if (sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                        if (!branch(mfork_, cs, side_, "fork")) return false;
                        gdn_ab_multi(xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                     (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                     (int) HV, n, side_);
                        if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                    }
                    if (!q8_attn) quant_in(xm, (int) N);
                    STRATA_Q8XL(xf_cur = xm;)
                    if (side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                        // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                        // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                        // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                        const bool g_il = g_mmvq_il() && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                        if (g_il && !il_ready && n >= 2) {
                            strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                            il_ready = true;
                        }
                        if (!branch(pfork_, cs, side2_, "fork")) return false;
                        mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                        if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                                  (int) N, (int) ZV, n, side2_);
                        else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                        if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                    }
                    if (br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                        fork(0);
                        gdn_ab_multi(xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                     (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                     (int) HV, n, df_side_[0]);
                        fork(1);
                        native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                    df_side_[1]);
                    }
                    const bool fuse_ab = fuse_convab_on() && !br && !batch_rec_ && !prof_on_ && !sidem;   // the side mixer computes the gates on its branch
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
                    // Solo GDN: run a/b beside qkv+z via own_dispatch_mark and fuse conv1d+L2 into the solo GDN recurrence.
                    // STRATA_SOLO_GDN_AB_BESIDE: 0 = off, 1 = after qkv+z, 2 = before qkv+z (default, hides ab tail inside qkv+z).
                    static const bool solo_conv_step_env = [] {
                        const char* e = std::getenv("STRATA_SOLO_GDN_CONV_STEP");
                        const char* sp = std::getenv("STRATA_GDN_SPLIT");
                        return !(e && e[0] == '0') && !(sp && sp[0] == '1');
                    }();
                    static const int solo_ab_beside_mode = [] {
                        const char* g = std::getenv("STRATA_GDN_AB_BESIDE");
                        if (g && g[0] == '0') return 0;
                        const char* e = std::getenv("STRATA_SOLO_GDN_AB_BESIDE");
                        return e ? std::atoi(e) : 2;
                    }();
                    const bool solo_conv_step = solo_conv_step_env && !batch_rec_ && fuse_ab && !self_commit && !side_proj &&
                                                tb == 0 && te == T && T >= 1 && T <= 8 && (int) HV <= 64 &&
                                                g.ssm_state_size == 128 && g.ssm_d_conv == 4 && C == g.ssm_state_size * (2 * HK + HV);
                    if (solo_conv_step && solo_ab_beside_mode >= 2) {
                        strata::kernels::gdn_ab_solo(xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                                     (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, cs);
                        strata::kernels::own_dispatch_mark(cs);
                    }
#endif
                    // STRATA_RDNA_PAIR: q/k/v and z (the same input) in one launch when they share an RDNA format and mm()
                    // would take native_mmvq for both (bitwise the two calls)
                    auto il_path = [&](const WeightRef* w, int n_out) {
                        return g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out);
                    };
                    const bool z_paired = !mapped && !br && !side_proj && wqkv->native_type == wg->native_type && !il_path(wqkv, (int) C) &&
                        !il_path(wg, (int) ZV) &&
                        strata::kernels::rdna_mmvq_pair(wqkv->native_type, wqkv->native_data, wg->native_data, xq_,
                                                        qkv + (size_t) tb * C, z_ + (size_t) tb * ZV, (int) N, (int) C,
                                                        (int) ZV, n, cs)
#if __has_include("strata/core/geometry_selected.hpp")   // [claude] q4fuse: Q8_0 qkv and z in one wave-exact launch (bitwise)
                        || (!mapped && !br && !side_proj && wqkv->native_type == 8 && wg->native_type == 8 &&
                            !il_path(wqkv, (int) C) && !il_path(wg, (int) ZV) &&
                            strata::kernels::q4_q80_wave_pair(wqkv->native_data, wg->native_data, xq_, qkv + (size_t) tb * C,
                                                              z_ + (size_t) tb * ZV, (int) N, (int) C, (int) ZV, n, cs))
                        || ((!mapped || wqkv->native_type == 30) && !br && !side_proj &&   // [claude] q8xl: BF16 qkv and z in one launch (12-16: mapped too)
                            mm2(wqkv, qkv + (size_t) tb * C, (int) C, wg, z_ + (size_t) tb * ZV, (int) ZV, (int) N))
#endif
                        ;
                    if (!side_proj && !z_paired) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with side_proj: above, first
                    stamp(l, 2, grp);
#if __has_include("strata/core/geometry_selected.hpp")
                    // [claude 12-15] plan step 1a: every slot's conv and the a/b rows in ONE launch (bitwise the per-slot conv calls +
                    // gdn_ab_multi: harness convgroups); STRATA_BATCH_CONVAB=0: the per-slot launches
                    static const bool convab_b_env = [] { const char* e = std::getenv("STRATA_BATCH_CONVAB"); return !(e && e[0] == '0'); }();
                    bool fuse_ab_b = false;
                    // [claude 12-25] the convolutions in the step's own launch (gdn_conv_step_lazy; STRATA_GDN_CONV_STEP=0: a launch of their own): held
                    // back here, launched there - or just before the step where that one is another
                    static const bool conv_step_on = [] { const char* e = std::getenv("STRATA_GDN_CONV_STEP"); return !(e && e[0] == '0'); }();
                    bool conv_held = false;
                    strata::kernels::GdnConvGroups conv_cg;
                    if (batch_rec_ && convab_b_env && fuse_convab_on() && !br && !sidem && tb == 0 && n <= 32) {   // [claude 12-15] also profiled (the conv stamp then holds conv + ab)
                        strata::kernels::GdnConvGroups cg;
                        bool fits = true;
                        for (int t = tb; t < te && fits;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            if (cg.n >= strata::kernels::kGdnSlotsMax) { fits = false; break; }
                            SessionState& sx = slot_ss(first);
                            cg.hist[cg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                            (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                            cg.first[cg.n] = first;
                            for (int k = first; k < t; ++k) cg.row_grp[k] = cg.n;
                            ++cg.n;
                        }
                        if (fits) {
                            // [claude 12-24] the a/b rows read this layer's input only: beside the qkv projection just launched (STRATA_GDN_AB_BESIDE=0: with the conv)
                            static const bool ab_beside_env = [] { const char* e = std::getenv("STRATA_GDN_AB_BESIDE"); return !(e && e[0] == '0'); }();
                            const bool ab_beside = ab_beside_env && !prof_on_ && !side_proj && (int64_t) N == 2048;
                            for (int part = ab_beside ? 1 : 0; part >= 0; part = part == 1 ? 2 : -1) {
                            if (part == 1) strata::kernels::own_dispatch_mark(cs);
                            if (part == 2 && conv_step_on && !keep_rows && te == T) { conv_held = true; conv_cg = cg; break; }
                            strata::kernels::gdn_conv_ab_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows,
                                                                xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                                                (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, cs, part);
                            }
                            fuse_ab_b = true;
                        }
                    }
                    if (fuse_ab_b) {
                    } else
#endif
                    if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                              (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                            gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                              hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                              keep_rows);
                        }
                    } else
                    // a one-token window keeps its token: it advances the conv history and the state itself (commit)
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
                    if (solo_conv_step) {
                        if (solo_ab_beside_mode < 2) {
                            if (solo_ab_beside_mode == 1) strata::kernels::own_dispatch_mark(cs);
                            strata::kernels::gdn_ab_solo(xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                                         (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, cs);
                        }
                    } else
#endif
                    if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                        gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                          xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                          (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                          (int) HV, cs);
                    else
                    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                      self_commit);
                    stamp(l, 3, grp);
                    if (br) {   // gate, beta and z, before the recurrence reads them
                        join(0);
                        join(1);
                    } else {
#if __has_include("strata/core/geometry_selected.hpp")
                    if (!fuse_ab && !sidem && !fuse_ab_b)   // [claude 12-15] (fuse_ab_b: the batch groups launch computed them)
#else
                    if (!fuse_ab && !sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
#endif
                    gdn_ab_multi(xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                                 n, cs);
                    stamp(l, 4, grp);
#if __has_include("strata/core/geometry_selected.hpp")
                    // [claude 12-24] (z beside the conv + a/b launch, own_dispatch_mark: slower - z 7.8 -> 18.8 us next to it, 3.6 us more for the two)
#endif
                    if (!side_proj && !z_paired) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                    stamp(l, 5, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the gate projection's branch could not join";
                        return false;
                    }
                    if (sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the GDN gates' branch could not join";
                        return false;
                    }
                    }
                    // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
#if __has_include("strata/core/geometry_selected.hpp")
                    bool gdn_grp_q = false;   // [claude 12-18] the groups launch stored the outputs' q8_1
#endif
                    static const bool gdn_groups_on = [] {   // STRATA_BATCH_GDN_GROUPS=1, all slots in one launch
                        const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
#if __has_include("strata/core/geometry_selected.hpp")
                        if (v == nullptr || v[0] == 0) return true;   // [claude ms-20261214] G5 default (env_default_on above)
#endif
                        return v != nullptr && std::atoi(v) != 0;
                    }();
#if __has_include("strata/core/geometry_selected.hpp")
                    int gdn_ns = 0;   // [claude 12-15] the groups launch's limit is 8 slots (runs of rows), not 8 rows
                    for (int t = tb; t < te; ++t) gdn_ns += t == tb || brow_[t] != brow_[t - 1];
                    // the held convolutions as a launch of their own: before any step that reads h
                    auto conv_now = [&] {
                        if (!conv_held) return;
                        conv_held = false;
                        strata::kernels::gdn_conv_ab_groups(conv_cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows,
                                                            xm, gdn_ab_w(wa), gdn_ab_w(wb), (const float*) wdt->data,
                                                            (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, cs, 2);
                    };
                    if (!(batch_rec_ && gdn_groups_on && gdn_ns <= strata::kernels::kGdnSlotsMax)) conv_now();
                    if (batch_rec_ && gdn_groups_on && gdn_ns <= strata::kernels::kGdnSlotsMax) {
#else
                    if (batch_rec_ && gdn_groups_on && te - tb <= 8) {
#endif
                        strata::kernels::GdnGroups gg;
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            gg.first[gg.n] = first;
                            gg.ntok[gg.n] = t - first;
#if __has_include("strata/core/geometry_selected.hpp")
                            gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // [claude 12-15] see below
#endif
                            ++gg.n;
                        }
                        // [claude 12-15] a self-committing window (keep_rows: one row per slot, no commit graph) must
                        // advance each slot's recurrence here, as the per-slot path below does with n_keep = one_ -
                        // with `false` the state stayed at the prompt's end and the replies looped back to their start
                        // (G5a defaults: STRATA_BATCH_SELF_COMMIT + STRATA_BATCH_GDN_GROUPS both on). commit=true runs
                        // the same kernel as gdn_step_norm_multi(n_keep = one_, t_out_begin 0): outputs + kept state.
#if __has_include("strata/core/geometry_selected.hpp")
                        // [claude 12-18] the groups' q8_1 by the kernel itself (STRATA_GDN_GROUPS_Q=0: the separate quantize as before)
                        static const bool grp_q = [] { const char* e = std::getenv("STRATA_GDN_GROUPS_Q"); return !(e && e[0] == '0'); }();
                        gdn_grp_q = grp_q && g_qfuse();
#endif
#if __has_include("strata/core/geometry_selected.hpp")
                        // [claude 12-24] a self-committing window: the state written back every few tokens (gdn_lazy.cuh, bitwise the same;
                        // STRATA_GDN_LAZY=0: every token)
                        static const bool lazy_on = [] { const char* e = std::getenv("STRATA_GDN_LAZY"); return !(e && e[0] == '0'); }();
                        bool lazy = lazy_on && keep_rows && !prof_on_;
                        strata::kernels::GdnPendRef gp;
                        for (int i = 0; lazy && i < gg.n; ++i) {
                            const SessionState& sx = slot_ss(gg.first[i]);
                            lazy = gg.ntok[i] == 1 && sx.gdn_lazy != nullptr && sx.gdn_lazy->h_v == (int) HV;
                            if (lazy) gp.pend[i] = sx.gdn_lazy->pend + (size_t) (gi - sx.gdn_ord0) * (size_t) sx.gdn_lazy->pend_stride;
                        }
                        // [claude 12-24] a window with drafts (rows checked before they count): its rows' updates left uncounted beside the state, the
                        // commit only counts the kept ones (gdn_step_lazy_multi_kernel; STRATA_GDN_LAZY_MULTI=0: the state read and rewritten by the commit)
                        static const bool lazy_multi_on = [] { const char* e = std::getenv("STRATA_GDN_LAZY_MULTI"); return !(e && e[0] == '0'); }();
                        bool lazy_m = lazy_on && lazy_multi_on && !keep_rows && !prof_on_ && tb == 0 && te == T;   // (the whole window in this launch: its commit counts every group)
                        for (int i = 0; lazy_m && i < gg.n; ++i) {
                            const SessionState& sx = slot_ss(gg.first[i]);
                            lazy_m = gg.ntok[i] <= strata::kernels::gdn_lazy_multi_rows() && sx.gdn_lazy != nullptr && sx.gdn_lazy->h_v == (int) HV;
                            if (lazy_m) gp.pend[i] = sx.gdn_lazy->pend + (size_t) (gi - sx.gdn_ord0) * (size_t) sx.gdn_lazy->pend_stride;
                        }
                        if (lazy) {
                            strata::kernels::gdn_step_norm_groups_lazy(gg, gp, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, cs,
                                                                       gdn_grp_q ? (void*) ((uint8_t*) xq_ - (size_t) tb * (size_t) (ZV / 32) * 36u) : nullptr);
                            rec_lazy_ = true;
                        } else if (lazy_m && conv_held && strata::kernels::gdn_conv_step_lazy(conv_cg, qkv, (const float*) wc->data, EPS, gg, gp, (int) C, gate, beta, z_,
                                                       (const float*) wnm->data, EPS, y_, (int) HK, (int) HV, cs,
                                                       gdn_grp_q ? (void*) ((uint8_t*) xq_ - (size_t) tb * (size_t) (ZV / 32) * 36u) : nullptr)) {
                            conv_held = false;
                            rec_lazy_ = true;
                            rec_lazy_multi_ = true;
                        } else if (conv_now(), lazy_m && strata::kernels::gdn_step_norm_groups_lazy_multi(gg, gp, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                                                                               (int) HV, cs, gdn_grp_q ? (void*) ((uint8_t*) xq_ - (size_t) tb * (size_t) (ZV / 32) * 36u) : nullptr)) {
                            rec_lazy_ = true;
                            rec_lazy_multi_ = true;
                        } else
#endif
                        strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
#if __has_include("strata/core/geometry_selected.hpp")
                                                              y_, (int) HK, (int) HV, keep_rows, cs,
                                                              gdn_grp_q ? (void*) ((uint8_t*) xq_ - (size_t) tb * (size_t) (ZV / 32) * 36u) : nullptr);   // 36 = one q8_1 block (half2 + 32 int8)
#else
                                                              y_, (int) HK, (int) HV, false, cs);
#endif
                    } else
                    if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                                beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                                (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                                (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                        }
                    } else
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP)
                    if (solo_conv_step) {
                        if (!strata::kernels::gdn_conv_step_split(state, conv, qkv, (const float*) wc->data, EPS, hb, (int) C,
                                                                  gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                                                  (int) HV, T, cs, g_qfuse() ? (void*) xq_ : nullptr)) {
                            gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb, self_commit);
                            gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                                (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr);
                        }
                    } else
#endif
                    gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                        (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr);
                    stamp(l, 6, grp);
                    // STRATA_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                    // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
#if __has_include("strata/core/geometry_selected.hpp")
                    if (gdn_grp_q) il_ready = false;   // [claude 12-18] the groups kernel stored the q8_1
                    else
#endif
                    if (!g_qfuse() || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                    else il_ready = false;
                    STRATA_Q8XL(xf_cur = y_ + (size_t) tb * ZV;)
#if __has_include("strata/core/geometry_selected.hpp")
#if __has_include("strata/core/geometry_selected.hpp")
                    if (xfuse_on && ((wout->map_pitch > 0 && wout->native_type == 8) || outx_ok(wout, (int) ZV))) {   // [claude 12-16] (BF16 maps: mm below)   // [claude] q4tp2: the all-reduce fused into the mapped GEMV
#else
                    if (xfuse_on && (wout->map_pitch > 0 || outx_ok(wout, (int) ZV))) {   // [claude] q4tp2: the all-reduce fused into the mapped GEMV
#endif
                        strata::kernels::TpXArgs xa = tp_xargs(strata::kernels::q80_mmvq_mapped_xchg_blocks((int) N), 0);
                        if (rx_on) xa.mode = 1;   // [claude 12-24] (the mixer read receives)
                        strata::kernels::q80_mmvq_mapped_xchg(wout->native_data, outx_mat(wout, (int) ZV), xq_, bo_ + tb * N, (int) ZV, (int) N, n, xa, cs);
                        if (rx_on) strata::kernels::gr_receive_attach(bo_ + tb * N, (long long) n * N, xa);
                    } else {
                        mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                        if (tp_) tp_sum(bo_ + tb * N, (int64_t) n * N);
                    }
#else
                    mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                    if (tp_) tp_xchg(bo_ + tb * N, (int64_t) n * N, 0);   // TP: the half-width partial sums added
#endif
                }
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("STRATA_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                if (!q8_attn) quant_in(xm, (int) N);
                STRATA_Q8XL(xf_cur = xm;)
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb;
                if (qbr) {
                    fork(0);
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib = indexer_of(st);
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
                            const QsaIndexerBuffers ib = indexer_of(sx);
#if __has_include("strata/core/geometry_selected.hpp")
                            const RopeTabAs own(batch_rec_ ? slot_rope_tab_ : nullptr, batch_rec_ ? rope0(brow_[t]) : 0);
#endif
                            native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                      (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                      rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                auto idx_select = [&](cudaStream_t ns) {
#if __has_include("strata/core/geometry_selected.hpp")
                    if (st.kv_pages != nullptr) {   // [claude 12-27] a view of the shared pool: the same scores, the keys found through its table
                        const float *kp[strata::kernels::kScoreRowsMax], *kd[strata::kernels::kScoreRowsMax];
                        const int32_t* pg[strata::kernels::kScoreRowsMax];
                        for (int i = 0; i < n; ++i) { kp[i] = st.idx_pooled; kd[i] = st.idx_dead; pg[i] = qsa_key_table(st); }
                        if (!qsa_block_scores_window(kp, kd, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, pg))
                            throw std::runtime_error("verify: the shared pool's block keys cannot be scored");
                        qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                        return;
                    }
#endif
                    flat_keys_only(st, "solo selection");
#if STRATA_QSA_DPF_LAYOUT
                    // [claude lctx-20261211] DPF: the long windows' selection through the int8 shadow (the same ids)
                    if (dpf_list_ != nullptr && long_ && !batch_rec_ && G == 1 && st.idx_shadow != nullptr &&
                        qsa_decode_select_dpf(st.idx_pooled, st.idx_dead, st.idx_shadow, qidx_ + tb * IQ * ID, step_ + tb * kStepCount,
                                              n, max_blocks_, cap_, s, scores_ + (size_t) tb * max_blocks_, sel_ + (size_t) tb * cap_,
                                              dpf_list_ + (size_t) qi * max_blocks_, dpf_ctl_ + (size_t) qi * 4,
                                              pos_ + MT * (NH + NKV + IQ), dpf_bits_, dpf_L_, dpf_hist_, ns))
                        return;
#endif
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns);
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns);
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                   qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                    else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                     (int) (NH * 2 * HD), n, ns);
                    if (qb) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4fuse: the query and indexer-query projections move up here, and the keys', queries' and indexer
                // queries' norm + RoPE (and the q/gate split copy) run as ONE launch (q4_norm_rope3, bitwise the separate
                // launches); q_chain / idx_query below are then skipped.  A one-token window or the batched rows only, no
                // branch / side mixer / rotated KV / fused AMD norm-rope.  The indexer's key and query projections (both
                // BF16 on mixed_) then also run as one launch (q4_bf16_mmvf_pair, bitwise the two).
                // [claude] q4dec4: q4_qsa_append's applicability and arguments (shared with q4_nr_append below)
                auto q4ap_want = [&]() {
                    return !sidem && dec_batch && !g_no_batch_kv && !batch_rec_ && st.kv_int8 && !st.kv_hybrid && !st.kv_q4 &&
                           st.max_cells <= INT32_MAX && strata::kernels::q4_qsa_append(strata::kernels::Q4QsaAppendArgs{}, s, rope_scaling(), cs);
                };
                auto q4ap_args = [&]() {
                    strata::kernels::Q4QsaAppendArgs a;
                    a.k_q = st.k_q; a.v_q = st.v_q; a.k_scale = st.k_scale; a.v_scale = st.v_scale; a.page_table = st.page_table;
                    a.kv_step = step_ + tb * kStepCount; a.kv_step_stride = kStepCount;
                    a.kcur = kcur_ + tb * NKV * HD; a.vcur = vcur_ + tb * NKV * HD; a.cur_stride = (int) (NKV * HD);
                    a.kv_heads = (int) s.n_head_kv; a.head_dim = (int) s.head_dim; a.page_size = (int) s.page_size; a.host = st.host;
                    a.raw = idx_raw + tb * ID; a.pos_dev = step_ + tb * kStepCount + kStepPos; a.pos_stride = kStepCount; a.n_steps = (int) n;
                    a.gamma = (const float*) wikn->data; a.eps = EPS;
                    a.ib = indexer_of(st);
                    a.max_cells = (int) st.max_cells;
                    if (grp == 0) { a.snap = tail_snap_ + (size_t) qi * TS; a.snap_n = (int) TS; }
                    return a;
                };
                bool nrap_done = false;
                // [claude ms-20261214] G5 item 5: a batch window's rows take the fused norm + RoPE + append too, each slot's
                // rows appending to its own state (q4_nr_append_slots); every slot an int8 resident K/V as the solo case
                bool q4ap_b = false;
                // [claude 12-15] the limit is on slots (runs of rows), not rows: a 16-32 row window of 4-8 slots takes it too
                int q4ap_ns = 0;
                for (int t = tb; t < te; ++t) q4ap_ns += t == tb || brow_[t] != brow_[t - 1];
                if (batch_rec_ && q4ap_ns <= strata::kernels::kGdnSlotsMax && st.kv_int8 && !st.kv_hybrid && !st.kv_q4 && !st.kv_rot) {
                    q4ap_b = !sidem && dec_batch && !g_no_batch_kv;
                    // [claude 12-17] streamed slots (kv_mode 1) take the fused norm + RoPE + append too (STRATA_MS_STREAM_FUSEAP=0: off) -
                    // its append writes the resident cell (page >= 0) and the host copy, as kv_append_q8_step does.  256K-cap C4 short
                    // prompts: run 11.12 -> 10.28 ms/window, replies identical; 4 x 217K: 7.1M blocks checked, 0 differ
                    static const bool fuse_streamed = [] { const char* v = std::getenv("STRATA_MS_STREAM_FUSEAP"); return v == nullptr || v[0] != '0'; }();
                    for (int t = tb; q4ap_b && t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        q4ap_b = sx.kv_int8 && !sx.kv_hybrid && !sx.kv_q4 && !sx.kv_rot && (sx.kv_mode == 0 || (fuse_streamed && sx.kv_mode == 1)) &&
                                 sx.max_cells <= INT32_MAX;
                    }
                }
                // [claude 12-17] 9..32 slots: chunks of kQ4SlotsMax slots, one launch each (the launch's argument block holds 8
                // slots); each chunk's norm + RoPE groups cover that chunk's rows only - every row and every slot as before
                auto q4ap_slots = [&](const strata::kernels::Q4NormRopeGroup* grp3) -> bool {
                    strata::kernels::Q4QsaAppendArgs as[strata::kernels::kGdnSlotsMax];
                    int first[strata::kernels::kGdnSlotsMax + 1];
                    int64_t r0s[strata::kernels::kGdnSlotsMax] = {};
                    int ns = 0;
                    for (int t = tb; t < te; ++t) {
                        if (t != tb && brow_[t] == brow_[t - 1]) continue;
                        if (ns >= strata::kernels::kGdnSlotsMax) return false;
                        r0s[ns] = rope0(brow_[t]);
                        int e = t + 1;
                        while (e < te && brow_[e] == brow_[t]) ++e;
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        strata::kernels::Q4QsaAppendArgs a;
                        a.k_q = sx.k_q; a.v_q = sx.v_q; a.k_scale = sx.k_scale; a.v_scale = sx.v_scale; a.page_table = sx.page_table;
                        a.kv_step = step_ + t * kStepCount; a.kv_step_stride = kStepCount;
                        a.kcur = kcur_ + t * NKV * HD; a.vcur = vcur_ + t * NKV * HD; a.cur_stride = (int) (NKV * HD);
                        a.kv_heads = (int) s.n_head_kv; a.head_dim = (int) s.head_dim; a.page_size = (int) s.page_size; a.host = sx.host;
                        a.raw = idx_raw + t * ID; a.pos_dev = step_ + t * kStepCount + kStepPos; a.pos_stride = kStepCount;
                        a.n_steps = e - t;
                        a.gamma = (const float*) wikn->data; a.eps = EPS;
                        a.ib = indexer_of(sx);
                        a.max_cells = (int) sx.max_cells;
                        if (!keep_rows) { a.snap = tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS; a.snap_n = (int) TS; }
                        first[ns] = t - tb;
                        as[ns++] = a;
                    }
                    first[ns] = te - tb;
                    if (ns <= strata::kernels::kQ4SlotsMax)
                        return strata::kernels::q4_nr_append_slots(grp3, (int) s.n_rot, EPS, as, first, ns, s, rope_scaling(), cs, r0s);
                    const int per_row[3] = {(int) NKV, (int) NH, (int) IQ};   // the three groups' rows per window row
                    for (int s0 = 0; s0 < ns; s0 += strata::kernels::kQ4SlotsMax) {
                        const int s1 = std::min(ns, s0 + strata::kernels::kQ4SlotsMax);
                        const int r0 = first[s0], r1 = first[s1];
                        strata::kernels::Q4NormRopeGroup g3[3];
                        for (int k = 0; k < 3; ++k) {
                            g3[k] = grp3[k];
                            g3[k].x += (size_t) r0 * per_row[k] * grp3[k].in_stride;
                            g3[k].out += (size_t) r0 * per_row[k] * grp3[k].cols;
                            g3[k].pos += (size_t) r0 * per_row[k];
                            g3[k].rows = (r1 - r0) * per_row[k];
                        }
                        int fc[strata::kernels::kQ4SlotsMax + 1];
                        for (int i = s0; i <= s1; ++i) fc[i - s0] = first[i] - r0;
                        if (s0 > 0) strata::kernels::own_dispatch_mark(cs);   // [claude 12-24] (other rows, other slots' states)
                        if (!strata::kernels::q4_nr_append_slots(g3, (int) s.n_rot, EPS, as + s0, fc, s1 - s0, s, rope_scaling(), cs, r0s + s0)) {
                            if (s0 > 0) throw std::runtime_error("verify: q4_nr_append_slots refused a later slot chunk");
                            return false;
                        }
                    }
                    return true;
                };
                bool q4nr = !sidem && !side_proj && !qbr && (!batch_rec_ || q4ap_b) && !fuse_nr && (qb || n == 1) && !st.kv_rot &&
                            !st.kv_hybrid && native_qsa_enabled() && native_rope_enabled() && wq->map_pitch == 0 &&
                            strata::kernels::q4_norm_rope3(nullptr, 0, (int) s.n_rot, EPS, rope_scaling(), cs);
                auto il_of = [&](const WeightRef* w, int64_t no) { return g_mmvq_il() && strata::kernels::native_mmvq_il_supported(w->native_type, n, (int) no); };
                static const bool solo_qsa_kvqi_env = [] {
                    const char* e = std::getenv("STRATA_SOLO_QSA_KVQI");
                    return !(e && e[0] == '0');
                }();
                // Launch small K(32) + V(32) + Q(128) BEFORE wide 640-blk idx(k+q) so K/V/Q start immediately on
                // all 96 CUs instead of waiting ~6 us behind 640-blk idx in the AQL ring (all 4 are independent).
                const bool kvqi_order = solo_qsa_kvqi_env && !batch_rec_ && q4nr && !prof_on_ && n <= 8 &&
                                        !il_of(wk, NKV * HD) && !il_of(wv, NKV * HD) && !il_of(wq, NH * 2 * HD) &&
                                        wk->native_type != 30 && wv->native_type != 30 && wq->native_type != 30;
                bool q4ik = false;
                if (q4nr && !kvqi_order) {
                    // [claude 12-15] wide batch windows: 8 rows a launch (the rows are independent; each as before)
                    q4ik = true;
                    for (int64_t c0 = 0; q4ik && c0 < n; c0 += 8) {
                        const int64_t t = tb + c0;
                        const int m = (int) std::min<int64_t>(8, n - c0);
                        if (c0 > 0) strata::kernels::own_dispatch_mark(cs);   // [claude 12-24] (other rows of the same projections)
                        const bool ok = strata::kernels::q4_bf16_mmvf_pair(mixed_ + t * N, N, (const uint16_t*) wik->data, idx_raw + t * ID, ID,
                                                                           ID, (const uint16_t*) wiq->data, qidx_ + t * IQ * ID, IQ * ID,
                                                                           IQ * ID, N, m, cs);
                        if (!ok && c0 > 0) { err = "verify: q4_bf16_mmvf_pair refused a later row chunk"; return false; }
                        q4ik = ok;
                    }
                }
                if (!sidem && !q4ik && !kvqi_order) idx_key(cs);
#else
                if (!sidem) idx_key(cs);
#endif
                stamp(l, 7, grp);
#if __has_include("strata/core/geometry_selected.hpp")
                if (!mm2(wk, kcur_ + tb * NKV * HD, (int) (NKV * HD), wv, vcur_ + tb * NKV * HD, (int) (NKV * HD), (int) N))
#endif
                {
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude 12-24] K, V and Q beside the indexer's projections: they read this layer's input only, each writes its own rows
                const bool kvq_beside = q4nr && q4ik && !il_of(wk, NKV * HD) && !il_of(wv, NKV * HD) && wk->native_type != 30 && wv->native_type != 30 && !prof_on_;
                if (kvq_beside) strata::kernels::own_dispatch_mark(cs);
#endif
                mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
#if __has_include("strata/core/geometry_selected.hpp")
                if (kvq_beside || kvqi_order) strata::kernels::own_dispatch_mark(cs);
#endif
                mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
#if __has_include("strata/core/geometry_selected.hpp")
                if ((kvq_beside && wq->native_type != 30 && !il_of(wq, NH * 2 * HD)) || kvqi_order) strata::kernels::own_dispatch_mark(cs);   // (mm(wq) is the next launch: q4nr)
#endif
                }
#if __has_include("strata/core/geometry_selected.hpp")
                if (q4nr) {
                    mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    if (kvqi_order) {
                        strata::kernels::own_dispatch_mark(cs);
                        q4ik = strata::kernels::q4_bf16_mmvf_pair(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID,
                                                                  ID, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                                  IQ * ID, N, (int) n, cs);
                        if (!q4ik && !sidem) idx_key(cs);
                    }
                    if (q4ik) {
                    } else if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                             IQ * ID, N, IQ * ID, n, cs);
                    else bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, (int) N,
                                             (int) (IQ * ID), cs);
                    // positions: the batched form's per-row arrays, or the one token's (as the per-token calls read them)
                    const strata::kernels::Q4NormRopeGroup grp3[3] = {
                        {kcur_ + tb * NKV * HD, (int) HD, (const float*) wkn->data, kcur_ + tb * NKV * HD, (int) (n * NKV), (int) HD,
                         qb ? pos_k + tb * NKV : pos_ + tb * NH},
                        {qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qcur_ + tb * NH * HD, (int) (n * NH),
                         (int) HD, pos_ + tb * NH},
                        {qidx_ + tb * IQ * ID, (int) ID, (const float*) wiqn->data, qidx_ + tb * IQ * ID, (int) (n * IQ), (int) ID,
                         qb ? pos_i + tb * IQ : pos_ + tb * NH}};
                    // [claude] q4dec4: with the append (q4_qsa_append's case) in the same launch where it applies
                    if (q4ap_b && q4ap_slots(grp3))
                        nrap_done = true;
                    else if (q4ap_want() && strata::kernels::q4_nr_append(grp3, (int) s.n_rot, EPS, q4ap_args(), s, rope_scaling(), cs))
                        nrap_done = true;
                    else if (!strata::kernels::q4_norm_rope3(grp3, 3, (int) s.n_rot, EPS, rope_scaling(), cs)) {
                        err = "verify: q4_norm_rope3 refused its groups";   // (the shapes are checked by the query above)
                        return false;
                    }
                } else
#endif
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4fuse: the tail snapshot, the int8 K/V cells and the indexer keys' append in ONE launch
                // (q4_qsa_append, bitwise the three); the batched int8 case without a side mixer only
                bool q4ap = nrap_done;   // [claude] q4dec4: q4_nr_append already appended
                if (!q4ap && q4ap_want()) q4ap = strata::kernels::q4_qsa_append(q4ap_args(), s, rope_scaling(), cs);
                if (q4ap) {
                } else {
                if (!sidem) idx_snap(cs);
#else
                if (!sidem) idx_snap(cs);
#endif
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token (a
                // batch's rows each have their own K/V, so that case keeps the loop)
                if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, &st.host);
                }
                if (!sidem) idx_append(cs);
#if __has_include("strata/core/geometry_selected.hpp")
                }   // q4ap
#endif
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
#if __has_include("strata/core/geometry_selected.hpp")
                    if (!q4nr) {
#endif
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
#if __has_include("strata/core/geometry_selected.hpp")
                    }
#endif
                }
                stamp(l, 10, grp);
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                bool gq_merged = false;   // [claude] q4dec4: the merge applied the gate + quantization (qsa_decode_attn_batch_gq)
                if (batch_rec_ && g_qsa_slots)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool attn_rows = [] {
                    const char* v = std::getenv("STRATA_BATCH_ATTN_ROWS");
#if __has_include("strata/core/geometry_selected.hpp")
                    if (v == nullptr || v[0] == 0) return true;   // [claude ms-20261214] G5 default (env_default_on above)
#endif
                    return v != nullptr && std::atoi(v) != 0;
                }();
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude 12-24] 17..32 rows too: one scores / top-k / attention / merge launch for the window (STRATA_BATCH_ATTN_ROWS32=0: 16, the
                // slots path's 8-row launches above that)
                static const int attn_rows_max = [] { const char* v = std::getenv("STRATA_BATCH_ATTN_ROWS32"); return v && v[0] == '0' ? 16 : strata::kernels::kAttnRowsMax; }();
                bool rows_ok = batch_rec_ && attn_rows && te - tb <= attn_rows_max;
                // [claude 12-24] rows whose slots keep their block keys in the shared K/V pool: one launch, a slot's keys read once for its rows
                const auto st_paged = [](const QsaState& x) { return x.kv_pages != nullptr; };
                const auto paged_scores = [&](int t0, int m) {
                    const float *kp[strata::kernels::kScoreRowsMax], *kd[strata::kernels::kScoreRowsMax];
                    const int32_t* pg[strata::kernels::kScoreRowsMax];
                    for (int i = 0; i < m; ++i) {
                        const QsaState& x = slot_ss(t0 + i).qsa_states[qi];
                        kp[i] = x.idx_pooled; kd[i] = x.idx_dead; pg[i] = qsa_key_table(x);
                    }
                    if (!qsa_block_scores_window(kp, kd, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m, max_blocks_, s,
                                                 scores_ + (size_t) t0 * max_blocks_, cs, pg))
                        throw std::runtime_error("verify: the shared pool's block keys cannot be scored");
                    return true;
                };
#else
                bool rows_ok = batch_rec_ && attn_rows && te - tb <= strata::kernels::kAttnRowsMax;
#endif
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude 12-17] STREAMED SLOTS on the rows path too (STRATA_MS_STREAM_ROWS=0: off): every row's slot streamed,
                // each slot's rows one run; their blocks are resolved in one launch per 8 slots between the top-k and the
                // attention (the per-row path's single-block resolve per row and layer cost ~+10 ms a C2 window at 217K).
                // Placement only: the attention reads the same bytes through each slot's page table.
                static const bool stream_rows = [] { const char* v = std::getenv("STRATA_MS_STREAM_ROWS"); return !(v != nullptr && v[0] == '0'); }();
                int sr_n = 0;
                const QsaState* sr_st[strata::kernels::kAttnRowsMax];
                int sr_q0[strata::kernels::kAttnRowsMax], sr_nq[strata::kernels::kAttnRowsMax];
                if (!rows_ok && streamed && stream_rows && batch_rec_ && attn_rows && te - tb <= strata::kernels::kAttnRowsMax) {
                    bool ok = true;
                    for (int t = tb; ok && t < te; ++t) {
                        const QsaState* sx = &slot_ss(t).qsa_states[qi];
                        if (sx->kv_mode != 1) continue;   // [claude 12-27] an ordinary seat beside streamed ones: nothing to resolve, the same launches read it
                        if (sr_n > 0 && sr_st[sr_n - 1] == sx && sr_q0[sr_n - 1] + sr_nq[sr_n - 1] == t) { ++sr_nq[sr_n - 1]; continue; }
                        for (int i = 0; i < sr_n; ++i) ok = ok && sr_st[i] != sx;   // a slot's rows must be one run
                        sr_st[sr_n] = sx; sr_q0[sr_n] = t; sr_nq[sr_n] = 1; ++sr_n;
                    }
                    // [claude 12-17] Fable: one epoch per slot must fit its resident cache - a slot's rows together name at most
                    // nq x (cap / page + 2) blocks; past its n_slots the per-row path (one row's blocks per call) is the one that fits
                    for (int i = 0; ok && i < sr_n; ++i)
                        ok = (int64_t) sr_nq[i] * (cap_ / s.page_size + 2) <= sr_st[i]->map.n_slots;
                    if (ok) rows_ok = true;
                    else sr_n = 0;
                }
#endif
                if (rows_ok) {
                    const int n_rows = te - tb;
#if __has_include("strata/core/geometry_selected.hpp")
                    strata::kernels::QsaAttnPoolsRows pr;
                    pr.n = n_rows;
                    for (int t = tb; t < te; ++t) pr.p[t - tb] = qsa_attn_pools(slot_ss(t).qsa_states[qi]);
                    // [claude 12-17] Codex c4800 #8: STRATA_MS_QSA_SLOTQUAD=1 - each slot's run of rows scores in ONE decode-scorer call
                    // (the solo path's quad kernel: the slot's pooled keys read once for its rows, the same score bits), not per row
                    // default: on for slots past 64K tokens of capacity (217K: run 15.71 -> 15.10 ms; 256K cap short prompts: equal;
                    // 32K cap: the per-row kernel is 0.24 ms faster), =1 on, =0 off
                    static const int slotquad_env = [] { const char* v = std::getenv("STRATA_MS_QSA_SLOTQUAD"); return v ? std::atoi(v) : -1; }();
                    const bool slotquad = slotquad_env >= 0 ? slotquad_env != 0 : (int64_t) max_blocks_ * s.idx_block > 65536;
                    // [claude 12-24] every row its own slot (no drafts): all rows' scores in one launch (STRATA_MS_SCORES_WINDOW=0: one launch a row)
                    static const bool scores_window = [] { const char* v = std::getenv("STRATA_MS_SCORES_WINDOW"); return !(v && v[0] == '0'); }();
                    const bool fit = b_fit_ && sr_n == 0;
                    bool scored = fit;
                    if (!fit && st_paged(slot_ss(tb).qsa_states[qi])) scored = paged_scores(tb, n_rows);   // the keys lie in the shared pool
                    if (!scored && slotquad && scores_window && n_rows > 1 && n_rows <= strata::kernels::kScoreRowsMax) {
                        const float *kp[strata::kernels::kScoreRowsMax], *kd[strata::kernels::kScoreRowsMax];
                        bool own = true;
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
                            kp[t - tb] = sx.idx_pooled; kd[t - tb] = sx.idx_dead;
                            own = own && (t == tb || kp[t - tb] != kp[t - tb - 1]);
                        }
                        // [claude 12-24] rows that share a slot (a stream's drafts) too: the launch is one block_scores_rows_kernel<1> a row, each
                        // with its own steps, so a second row of a slot reads the same keys as the first (STRATA_MS_SCORES_SHARED=0: a launch a slot)
                        static const bool scores_shared = [] { const char* v = std::getenv("STRATA_MS_SCORES_SHARED"); return !(v && v[0] == '0'); }();
                        own = own || scores_shared;
                        scored = own && qsa_block_scores_window(kp, kd, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                                                scores_ + (size_t) tb * max_blocks_, cs);
                    }
                    for (int t0 = tb; slotquad && !scored && t0 < te;) {
                        const QsaState& sx = slot_ss(t0).qsa_states[qi];
                        int m = 1;
                        while (t0 + m < te && slot_ss(t0 + m).qsa_states[qi].idx_pooled == sx.idx_pooled) ++m;
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m, max_blocks_, s,
                                         scores_ + (size_t) t0 * max_blocks_, cs);
                        t0 += m;
                    }
                    // the block scores' multi kernel takes 8 rows: 9..16-row windows score in 8-row launches (each row
                    // its own keys, bit-identical), then one top-k and one attention launch for every row
                    for (int t0 = tb; !slotquad && !scored && t0 < te; t0 += 8) {
                        const int m = std::min(te - t0, 8);
                        strata::kernels::QsaScoreRows sr;
                        sr.n = m;
                        for (int i = 0; i < m; ++i) {
                            const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                            sr.pooled[i] = sx.idx_pooled;
                            sr.dead[i] = sx.idx_dead;
                        }
                        qsa_block_scores_rows(sr, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m, max_blocks_, s,
                                              scores_ + (size_t) t0 * max_blocks_, cs);
                    }
#else
                    strata::kernels::QsaScoreRows sr;
                    strata::kernels::QsaAttnPoolsRows pr;
                    sr.n = pr.n = n_rows;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        sr.pooled[t - tb] = sx.idx_pooled;
                        sr.dead[t - tb] = sx.idx_dead;
                        pr.p[t - tb] = qsa_attn_pools(sx);
                    }
                    qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                          scores_ + (size_t) tb * max_blocks_, cs);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
                    if (fit && fit_sel_from_ == tb && fit_sel_to_ == te) {}   // these rows' selection stands from the window's first such layer
                    else {
                    if (fit) { fit_sel_from_ = tb; fit_sel_to_ = te; }
#else
                    {
#endif
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows, max_blocks_, cap_,
                                   s, sel_ + (size_t) tb * cap_, cs);
                    }
#if __has_include("strata/core/geometry_selected.hpp")
                    for (int i0 = 0; i0 < sr_n; i0 += strata::kernels::kKvResolveMaxMaps)   // streamed slots: their blocks resident
                        if (!qsa_kv_resolve_rows(sr_st + i0, sr_q0 + i0, sr_nq + i0, std::min(sr_n - i0, strata::kernels::kKvResolveMaxMaps),
                                                 *g_, sel_, step_, cap_, cs)) {
                            err = "verify: the streamed slots' K/V could not be resolved";
                            return false;
                        }
#endif
#if __has_include("strata/core/geometry_selected.hpp")
                    const bool gq = !st.kv_rot && !st.kv_hybrid && qb && strata::kernels::q4_gate_quantize_q8_1(nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr);
                    gq_merged = qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs, gq ? qfull_ + tb * NH * 2 * HD : nullptr,
                                               gq ? attn32_ + tb * NH * HD : nullptr, gq ? xq_ : nullptr);
#else
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
#endif
                } else
                if (batch_rec_ && g_qsa_slots && !streamed) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        const float* pooled[kQsaAttnMaxSlots];
                        const float* dead[kQsaAttnMaxSlots];
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) {
                            const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                            pooled[i] = sx.idx_pooled;
                            dead[i] = sx.idx_dead;
                            px.p[i] = qsa_attn_pools(sx);
                        }
                        // a launcher that would not run the per-row call's kernel launches nothing: per-row calls
#if __has_include("strata/core/geometry_selected.hpp")
                        if (st_paged(slot_ss(t0).qsa_states[qi])) (void) paged_scores(t0, m);
                        else
#endif
                        if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                    max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID, step_ + t * kStepCount,
                                                 1, max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                       cap_, s, sel_ + (size_t) t0 * cap_, cs);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
#if __has_include("strata/core/geometry_selected.hpp")
                        if (st_paged(sx)) (void) paged_scores(t, 1);
                        else
#endif
                        qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                         max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_ + t * kStepCount, 1, max_blocks_, cap_, s,
                                       sel_ + (size_t) t * cap_, cs);
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_ + t * kStepCount, 1, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_, step_ + t * kStepCount,
                                              cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                              attn_ + t * NH * HD, 1, cs);
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                if (!qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs)) {
                    err = "verify: " + std::to_string(n) + " rows of one conversation select more K/V blocks than stay in VRAM (--kv-resident)";
                    return false;
                }
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // STRATA_QSA_SPLIT_ATTN=1: the split tensor-core attention where it applies (int8 KV, sm_80+)
                static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                if (!(split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs))) {
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4dec4: the merge applies the gate and the out projection's quantization too (bitwise the
                // merge + q4_gate_quantize_q8_1 below); not with a KV rotation (its inverse runs between the two)
                if (!st.kv_rot && !st.kv_hybrid && (qb || (n == 1 && native_qsa_enabled())) &&
                    strata::kernels::q4_gate_quantize_q8_1(nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr) &&
                    strata::kernels::qsa_decode_attn_batch_gq(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                              step_ + tb * kStepCount, cap_, s,
                                                              attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                              attn_ + tb * NH * HD, n, qfull_ + tb * NH * 2 * HD,
                                                              attn32_ + tb * NH * HD, xq_, cs))
                    gq_merged = true;
                else
#endif
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                }
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4fuse: the gate and the out projection's quantization in one launch (bitwise the two)
                const bool q4gq = (qb || (n == 1 && native_qsa_enabled())) &&
                                  strata::kernels::q4_gate_quantize_q8_1(nullptr, nullptr, nullptr, nullptr, 0, 0, nullptr);
                if (q4gq) {
                    if (!gq_merged)   // [claude] q4dec4: else the merge did it
                    strata::kernels::q4_gate_quantize_q8_1(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                           xq_, (int) (n * NH), (int) HD, cs);
                    il_ready = false;
                } else
#endif
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
#if __has_include("strata/core/geometry_selected.hpp")
                if (!q4gq)
#endif
                quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
#if __has_include("strata/core/geometry_selected.hpp")
                xf_cur = attn32_ + tb * NH * HD;   // [claude] q8xl: q4_gate_quantize_q8_1 / the merge wrote these rows too
#if __has_include("strata/core/geometry_selected.hpp")
                if (xfuse_on && ((wo->map_pitch > 0 && wo->native_type == 8) || outx_ok(wo, (int) (NH * HD)))) {   // [claude 12-16] (BF16 maps: mm below)   // [claude] q4tp2: the all-reduce fused into the mapped GEMV
#else
                if (xfuse_on && (wo->map_pitch > 0 || outx_ok(wo, (int) (NH * HD)))) {   // [claude] q4tp2: the all-reduce fused into the mapped GEMV
#endif
                    strata::kernels::TpXArgs xa = tp_xargs(strata::kernels::q80_mmvq_mapped_xchg_blocks((int) N), 0);
                        if (rx_on) xa.mode = 1;   // [claude 12-24] (the mixer read receives)
                    strata::kernels::q80_mmvq_mapped_xchg(wo->native_data, outx_mat(wo, (int) (NH * HD)), xq_, bo_ + tb * N, (int) (NH * HD), (int) N, n, xa, cs);
                        if (rx_on) strata::kernels::gr_receive_attach(bo_ + tb * N, (long long) n * N, xa);
                } else {
                    mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
                    if (tp_) tp_sum(bo_ + tb * N, (int64_t) n * N);
                }
#else
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
                if (tp_) tp_xchg(bo_ + tb * N, (int64_t) n * N, 0);   // TP: the half-width partial sums added
#endif
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        if (!tp_own(l)) {   // TP: the other card routes and computes this layer's experts; post() receives its output
            stamp(l, 18, grp);
            return true;
        }
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("STRATA_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool sh_fork = sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on();
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            cudaEventRecord(ev_fork_, cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = (lfuse_on(n) || cfuse_on(n)) && g_lfuse_gate() ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        // STRATA_ROUTE_PUBLISH=1: the top-10 and the doorbell publish in one launch (the path doorbell_publish_res takes)
        static const bool g_rpub = [] { const char* v = std::getenv("STRATA_ROUTE_PUBLISH"); return v != nullptr && v[0] == '1'; }();
        const bool rpub_base = g_rpub && dec_batch && n > 1 && n <= 8 && w_router != nullptr && native_router_enabled() &&
                          NE == 512 && K == 10 && !ar_on() && !device_plan_ && !remote_opt_
#if defined(STRATA_USE_HIP)
                          && !g_doorbell_store
#endif
            ;
        const bool rpub = rpub_base && !always_publish_ && !tp_gpu_only_, rpub_all = rpub_base && always_publish_ && !tp_gpu_only_;
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q4tp2 (STRATA_TP_ROUTE_SHARE, default on): under TP the card with the shared expert (rank 1) does not route - it
        // runs the shared expert first and then takes rank 0's routing of the rows (w_ then ids_, one exchange), so the router
        // leaves the critical card's path (both cards routed before: the same kernel on the same bits, so the ids are the same).
        const bool my_shexp_q = !tp_ || tp_shexp_split() || (tp_shexp_mode() == 1) == (tpl_.rank == 1);
        const bool rshare = tp_ && !tp_shexp_split() && tp_route_share_on();
        // [claude 12-25] STRATA_TP_ROUTE_BOTH=k: from k rows on (to 16) both cards route, the same kernels on the same bits, and nothing
        // crosses the bus: on the card with the shared expert the router's projection runs beside gate / up, top-k and plan beside the
        // SwiGLU, and the down projection beside the experts.  0: rank 0 routes and sends
        static const int route_both_min = [] { const char* e = std::getenv("STRATA_TP_ROUTE_BOTH"); return e ? std::atoi(e) : 0; }();
        // (only what is the same on both cards may decide: a card that sends to one that does not receive stops the pair)
        const bool route_both = rshare && route_both_min > 0 && n >= std::max(2, route_both_min) && n <= 16 && dec_batch && !kFlashNextShape && NE == 256 && K == 8;
        const bool rs_recv = rshare && my_shexp_q && !route_both, rs_send = rshare && !my_shexp_q && !route_both;
        int pair_done = 0;
        auto route_part = [&](int part) {
            if (part == 0) bf16_gemv_fp32_mmvf_cols(mixed_ + tb * N, (const uint16_t*) w_router->data, logits_ + tb * NE, N, NE, n, cs);
            else router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
        };
        float* const rs_buf = w_ + tb * K;
        const int64_t rs_n = (int64_t) ((reinterpret_cast<const float*>(ids_) + (size_t) te * K) - rs_buf);
        bool rs_fused = false;   // [claude 12-18] the routing send is attached to the plan's launch
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        bool sh_done = false;
        bool rs_got = false;   // [claude 12-24] the routing's receive ran beside the shared expert's down projection
#if defined(STRATA_Q4TPX_UNION)
        const bool q4p_tp = tp_gpu_only_ || tp_r0_union(tp_dev_plan_, ar_off_);
#else
        const bool q4p_tp = tp_gpu_only_;
#endif
        // [claude 12-24] the card that takes the routing builds its plan in the receive's launch, and its combine applies the shared
        // expert's gate: two launches fewer before the experts, which this card started ~10 us after the other one in every layer
        // (d1048).  The same bits.  STRATA_TP_RS_PLAN=0: the receive, the sigmoid and the plan as launches of their own
        static const bool rs_plan_on = [] { const char* e = std::getenv("STRATA_TP_RS_PLAN"); return !(e && e[0] == '0'); }();
        static const bool rows_combine = [] { const char* e = std::getenv("STRATA_TP_NOMEMSET"); return e != nullptr && std::atoi(e) == 1; }();
        const bool rs_fuse_plan = rs_plan_on && rs_recv && q4p_tp && !noxchg && !kFlashNextShape && !rs_on_ && !prof_on_ && NE == 256 && K == 8 &&
                                  dec_batch && n > 1 && n * K <= 256 && (rs_n & 3) == 0 && ((uintptr_t) rs_buf & 15u) == 0;
        bool rs_planned = false, gate_left = false;
        // cold experts as groups of their own (set_cold_copy)
        auto cold_args = [&](strata::kernels::RouterPlanArgs& pa, int64_t layer) {
            if (!cold_copy_) return;
            pa.cold_from = (int) hits_.n_slots;
            pa.stage = (unsigned long long) staging_;
            pa.stage_stride = (long long) strata::kernels::cpu::expert_layout().blob_bytes(layer);
            pa.stage_n = (int) kStagingBlobs;
        };
        auto rs_take = [&]() {
            if (rs_fuse_plan) {
                strata::kernels::RouterPlanArgs pa{ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                                         hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                                         plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                                         nullptr, 0, nullptr, true};
                cold_args(pa, l);
                rs_planned = strata::kernels::router_recv_plan(rs_buf, rs_n, tp_xargs(1, 2), pa, cs);
                return;   // (rs_fuse_plan holds every condition it refuses on)
            }
            tp_xchg(rs_buf, rs_n, 2);
        };
        auto shexp_run = [&]() -> bool {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            if (rs_recv && batch_rec_ && !sh_fork && !noxchg) {
                nsw.beside = [](void* a) { (*static_cast<decltype(rs_take)*>(a))(); };
                nsw.beside_arg = &rs_take;
                nsw.beside_done = &rs_got;
                if (rs_fuse_plan && xfuse_comb && rows_combine) nsw.gate_left = &gate_left;
            }
            if (route_both && my_shexp_q && !sh_fork && w_router != nullptr) {
                nsw.pair = [](void* a, int part) { (*static_cast<decltype(route_part)*>(a))(part); };
                nsw.pair_arg = &route_part;
                nsw.pair_done = &pair_done;
                if (xfuse_comb && rows_combine) nsw.gate_left = &gate_left;
            }
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, tp_ && tp_shexp_split() ? g.n_ff / 2 : g.n_ff, sh_stream,
                                    qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_on(n) && g_lfuse_pair() ? 2 : 0));
                sg_gated_[grp] = sg_ready || gate_left;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) cudaEventRecord(ev_join_, sh_cs_);
            return true;
        };
        // [claude] q4topk: the device plan below built in the top-k's launch (one node fewer on the MoE's serial chain; ids,
        // weights and the plan bitwise the two launches').  Only where nothing between the routing and the plan reads or
        // writes the plan: Qwen4's routing (NE 256, K 8) in one window call, no STRATA_ROUTE_STATS
        strata::kernels::RouterPlanArgs q4pa{};
        const bool q4p_want = !kFlashNextShape && NE == 256 && K == 8 && dec_batch && n * K <= q4_plan_most() /* [claude 12-23] 32-row windows (16 before) */ && !rs_recv && !rs_on_ &&
                              (q4p_tp || ar_on());
        if (q4p_want) {
            q4pa = strata::kernels::RouterPlanArgs{ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                                   nullptr, 0, q4p_tp ? nullptr : m_plan_err_, q4p_tp,
                                                   usage_d_ != nullptr && (!q4p_tp || usage_tp_) ? usage_d_ + (size_t) l * (size_t) g.n_expert : nullptr};
#if __has_include("strata/core/geometry_selected.hpp")
            if (q4p_tp) cold_args(q4pa, l);
            // [claude 12-18] rank 0 of a routing share: the send rides in the plan's block (STRATA_TP_RS_FUSE=0: its own launch)
            static const bool rs_fuse = [] { const char* e = std::getenv("STRATA_TP_RS_FUSE"); return !(e && e[0] == '0'); }();
            if (rs_send && rs_fuse && !noxchg) {
                q4pa.xsend = rs_buf;
                q4pa.xsend_n = rs_n;
                q4pa.xa = tp_xargs(1, 1);
                rs_fused = true;
            }
#endif
            strata::kernels::router_top10_attach_plan(&q4pa);
        }
        // [claude] q4topk: on 1 GPU the shared expert's tiles join that launch too (recorded here, before the routing: it
        // reads only xm and its q8_1 image, both ready; any record the routing does not take is launched right after it)
        const bool q4s_cap = q4p_want && !q4p_tp && my_shexp_q && !sh_fork && strata::kernels::q4_shared_capture(true);
        if (q4s_cap) {
            if (!shexp_run()) return false;
            sh_done = true;
        }
        bool q4p_done = false;
        if (rs_recv) {
            if (!shexp_run()) return false;
            sh_done = true;
            if (!rs_got) rs_take();
            else if (!rs_planned) strata::kernels::own_dispatch_mark(cs);   // the plan (the next launch) beside the shared expert's sigmoid x rows
            q4p_done = rs_planned;
        } else if (route_both && my_shexp_q) {
            if (!shexp_run()) return false;
            sh_done = true;
            if (pair_done == 0 &&   // (the shared expert took its two launches)
                !moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs, err))
                return false;
            const bool nomem_rows = rows_combine;
            static const bool down_on = [] { const char* e = std::getenv("STRATA_TP_DOWN_BESIDE"); return !(e && e[0] == '0'); }();
            down_beside = down_on && pair_done == 3 && gate_left && qdedup && q4p_want && nomem_rows && batch_rec_;   // (nothing but the experts' launch follows)
        } else
#endif
        if (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10) {
            try {
                if (w_sgi != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                if (rpub_all)
                    native_router_top10_publish(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, xm, (int64_t) n * N,
                                                m_x_ + tb * N, m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
                else if (rpub)
                    native_router_top10_publish_res(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, xm,
                                                    hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr,
                                                    (int) g.n_expert, (int64_t) n * N, m_x_ + tb * N, m_ids_ + tb * K,
                                                    m_seq_, cs);
                else
                native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
#if defined(STRATA_HIP_GFX906)
        } else if (dec_batch) {
#else
        // [claude] q4route: any shape but Flash-Next's (Qwen4's 256 x 8) - the window's routing in one projection + one top-k
        // (bitwise the per-token calls, as on gfx906); was 2 launches a row a layer (~3.4 ms of a 7-row window on 1 XTX)
        } else if (!kFlashNextShape && dec_batch) {
#endif
            // gfx906: the Coder's 256-expert router (the native router is 512 x 10 only) for the whole window in one
            // multi-column BF16 projection and one top-k, bitwise the per-token calls (route_window_parity); ~3 ms
            // of a ~55 ms verify window on 2x MI50.  STRATA_ROUTE_PER_TOKEN=1: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if (q4p_want) q4p_done = strata::kernels::router_top10_plan_taken();
        if (q4s_cap) strata::kernels::q4_shared_flush(cs);
        if (rs_send && rs_fused && !q4p_done) {   // [claude 12-18] the plan's launch was not taken: the send as its own kernel, as numbered
            tp_pub += (uint32_t) tp_exchange_blocks(rs_n) - 1u;
            tp_exchange(rs_buf, q4pa.xa.peer_inbox, q4pa.xa.my_inbox, tpl_.peer_flag, tpl_.flag, tp_epoch_d_, q4pa.xa.k, tp_pub,
                        tp_cnt_, rs_n, tpl_.rank, 1, cs, tpl_.flag_h == nullptr && tpl_.flag_dev >= 0);
        } else
        if (rs_send && !rs_fused) tp_xchg(rs_buf, rs_n, 1);   // [claude] q4tp2: the routing to the shared expert's card
#endif
        if (rs_on_ && G == 1 && n <= kRsRows && T <= kRsRows)
            strata::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * kRsRows, cs);
#if __has_include("strata/core/geometry_selected.hpp")
        if (rl_log_ != nullptr && rl_n_ != nullptr && G == 1) strata::kernels::route_log(ids_ + tb * K, n * (int) K, rl_log_ + (size_t) l * kRouteLogMost * 8, rl_n_ + l, kRouteLogMost, cs);
#endif
#if defined(STRATA_Q4TPX_UNION)
        if (tp_gpu_only_ || tp_r0_union(tp_dev_plan_, ar_off_)) {   // TP by id: this card's resident experts planned on the device (the rest are the other card's)
#else
        if (tp_gpu_only_) {   // TP by id: this card's resident experts planned on the device (the rest are the other card's)
#endif
#if __has_include("strata/core/geometry_selected.hpp")
            if (!q4p_done && cold_copy_) {
                strata::kernels::RouterPlanArgs pa{ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                                   hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                                   plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, nullptr, true,
                                                   usage_d_ != nullptr && usage_tp_ ? usage_d_ + (size_t) l * (size_t) g.n_expert : nullptr};
                cold_args(pa, l);
                strata::kernels::resident_plan_split(pa, cs);
            } else if (!q4p_done)
#endif
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, nullptr, true
#if __has_include("strata/core/geometry_selected.hpp")
                          , usage_d_ != nullptr && usage_tp_ ? usage_d_ + (size_t) l * (size_t) g.n_expert : nullptr
#endif
                          );
            if (sh_fork_late) {   // the shared expert's fork, as the doorbell path records it after the publish
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
        } else if (ar_on()) {
#if __has_include("strata/core/geometry_selected.hpp")
            if (!q4p_done)
#endif
            resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                          plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
        } else {
            if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              ringof(l, grp), cs);
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, ringof(l, grp), cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            if (rpub_all) {
                // published with the routing above
            } else if (remote_opt_ || always_publish_)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else if (!rpub) {
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (pf_log_ != nullptr && G == 1 && l + 1 < le_ && hits_.d_res != nullptr && NE <= 1024) {
                // STRATA_TEST_L3_PF: the NEXT layer's router on this layer's MoE input, and its best non-resident
                // experts (Oct-15: 43-51 % of the CPU's experts within the first 6-8 predicted, STRATA_ROUTE_PROBE=2).
                // Inline right after the doorbell, where the GPU has the VRAM hits and the shared expert to run while
                // the CPU computes its experts (~0.6 ms/window); the same nodes on a side stream cost ~5 ms/window of
                // cross-stream waits on RDNA3 graphs.  Reads only: `mixed_` is rewritten by the NEXT layer's record,
                // which the stream order puts after this.
                const LayerView vn(wt, l + 1);
                const WeightRef* wrn = vn.get("ffn_gate_inp.weight");
                if (wrn != nullptr) {
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wrn->data, pf_log_, NE, N, NE, n, cs);
                    route_probe_topk(pf_log_, n, (int) NE, hits_.d_res + (l + 1) * g.n_expert,
                                     m_pf_ + ((size_t) (l + 1) * MT + tb) * kRouteProbeP, kRouteProbeP, cs,
                                     m_pfr_ + (size_t) (l + 1) * MT + tb);
                }
            }
            if (sh_fork_late) {
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
            if (tp_dev_plan_)   // TP by id: this card's resident experts planned here (the pool's plan is not waited for)
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, nullptr, true);
        }
        stamp(l, 17, grp);
#if __has_include("strata/core/geometry_selected.hpp")
        if (my_shexp_q && !sh_done && !shexp_run()) return false;   // [claude] q4tp2: (the route-share card ran it before the routing)
#else
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        // STRATA_TP_SHEXP: the shared expert whole on one card (the other skips it: its `shared_` rows stay zero), or split
        const bool my_shexp = !tp_ || tp_shexp_split() || (tp_shexp_mode() == 1) == (tpl_.rank == 1);
        if (my_shexp) {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && strata::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, tp_ && tp_shexp_split() ? g.n_ff / 2 : g.n_ff, sh_stream,
                                    qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_on(n) && g_lfuse_pair() ? 2 : 0));
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) cudaEventRecord(ev_join_, sh_cs_);
        }
#endif
        if (strata::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = strata::kernels::cpu::expert_layout().fmt[(size_t) l];
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("STRATA_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = ringof(l, grp);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf) {
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude 12-21] STRATA_TEST_NOEXP=1 (timing only, the output is wrong): every path's expert kernel off (was TP-only)
            static const bool test_noexp_all = [] {
                const char* v = std::getenv("STRATA_TEST_NOEXP"); const bool on = v != nullptr && v[0] == '1';
                if (on) std::fprintf(stderr, "strata verify: WARNING STRATA_TEST_NOEXP=1: the routed-expert kernel is OFF - replies are WRONG (timing test only)\n");
                return on; }();
            if (test_noexp_all) return;
#endif
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
                
#if __has_include("strata/core/geometry_selected.hpp")
                NativeExpertLayout L = native_expert_layout3(f.gu_type, f.u_type, f.d_type, f.n_embd, f.n_ff);
#else
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
#if __has_include("strata/core/geometry_selected.hpp")
                if (n > strata::kernels::kVerifyNarrowT) throw std::runtime_error("Q2_0 experts of the canonical pack take at most " + std::to_string(strata::kernels::kVerifyNarrowT) + " rows a window");   // (a group's further rows would be dropped)
#endif
                moe_grouped_s2(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                               hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs);
            }
        };
        bool hits_in_combine = false;
#if defined(STRATA_Q4TPX_UNION)
        if (tp_gpu_only_ || tp_r0_union(tp_dev_plan_, ar_off_)) {   // TP by id: this card's hits into zeroed rows, the combine with its half of the shared expert, the all-reduce
#else
        if (tp_gpu_only_) {   // TP by id: this card's hits into zeroed rows, the combine with its half of the shared expert, the all-reduce
#endif
            // [claude] STRATA_TP_NOMEMSET=1: no memset - the combine reads only the rows this card's experts wrote (the plan's
            // dst[0, counts[1])) and 0.0f for the rest: bitwise the same sums (native_moe_combine_multi_rows).  =2: both, and
            // the two outputs compared on the device (a check; the memset path's output is the one used)
            static const int nomemset = [] { const char* v = std::getenv("STRATA_TP_NOMEMSET"); return v != nullptr ? std::atoi(v) : 0; }();
            if (nomemset != 1 && cudaMemsetAsync(parts_out, 0, (size_t) n * K * N * sizeof(float), cs) != cudaSuccess) {
                err = "verify: the TP parts memset failed";
                return false;
            }
            stamp(l, 19, grp);
#if __has_include("strata/core/geometry_selected.hpp")
            if (cold_copy_) {   // the copy first, then beside it what is in VRAM: the copy has the bus to itself while the card computes
                strata::kernels::cold_fetch(pl, capx, (int) kStagingBlobs, (long long) lay.blob_bytes(l), cs);
                strata::kernels::own_dispatch_mark(cs);
            } else
            if (down_beside && nomemset == 1) strata::kernels::own_dispatch_mark(cs);   // (it reads the plan, two launches back, and writes its own rows)
            down_beside = false;
#endif
            grouped(p_ptr, p_start, p_counts, 0, parts_out);   // (STRATA_TEST_NOEXP=1: skipped inside)
#if __has_include("strata/core/geometry_selected.hpp")
            if (cold_copy_) grouped(p_ptr2, p_start2, p_counts + 2, 0, parts_out);
#endif
            stamp(l, 20, grp);
            if (sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr)
                cudaStreamWaitEvent(cs, ev_join_, 0);
#if __has_include("strata/core/geometry_selected.hpp")
            const float* rx_sg = sg_gated_[grp] ? sh_g_ + tb : nullptr;
            const bool rx_plain = K != 10;   // [claude 12-24] (the gate left by shexp_run: the sums of the call without one)
            const int rx_blocks = xfuse_comb && nomemset == 1 ?
                native_moe_combine_rows_xchg(parts_out, p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N, rx_sg, bo_ + tb * N, N, K, n,
                                             strata::kernels::TpXArgs{}, cs, true, !rx_plain) : -1;
            if (rx_blocks > 0) {   // [claude] q4tp2: the all-reduce fused into the combine (STRATA_TP_NOMEMSET=1's)
                try {
                    strata::kernels::TpXArgs xa = tp_xargs(rx_blocks, 0);
                    if (rx_on) xa.mode = 1;
                    native_moe_combine_rows_xchg(parts_out, p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N, rx_sg, bo_ + tb * N, N, K, n,
                                                 xa, cs, false, !rx_plain);
                    if (rx_on) strata::kernels::gr_receive_attach(bo_ + tb * N, (long long) n * N, xa);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else if (xfuse_comb && nomemset == 0) {   // [claude] q4tp2: the all-reduce fused into the combine
                try {
                    const bool gated = sg_gated_[grp];
                    const float* P = gated ? parts_out : parts_ + (size_t) tb * K * N;
                    const float* SG = gated ? sh_g_ + tb : nullptr;
                    const int blocks = native_moe_combine_xchg(P, w_ + tb * K, shared_ + tb * N, SG, bo_ + tb * N, N, K, n,
                                                               strata::kernels::TpXArgs{}, cs, true);
                    native_moe_combine_xchg(P, w_ + tb * K, shared_ + tb * N, SG, bo_ + tb * N, N, K, n, tp_xargs(blocks, 0), cs, false);
                } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            } else {
#endif
            try {   // (STRATA_LFUSE / STRATA_COMBINE_CPU: the shared expert's gate rode in the router GEMV: the combine applies it)
                if (nomemset != 1) {
                    if (sg_gated_[grp])
                        native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
                    else
                        native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
                }
                if (nomemset != 0) {
                    float* dst = nomemset == 1 ? bo_ + tb * N : hit_out;   // (=2: hit_out is unused on this path: the check's scratch)
                    native_moe_combine_multi_rows(parts_out, p_dst, p_counts + 1, w_ + tb * K, shared_ + tb * N,
                                                  sg_gated_[grp] ? sh_g_ + tb : nullptr, dst, N, K, n, cs);
                    if (nomemset == 2) tp_nomemset_check(bo_ + tb * N, hit_out, (int64_t) n * N, cs);
                }
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
            tp_xchg(bo_ + tb * N, (int64_t) n * N, 0);
#if __has_include("strata/core/geometry_selected.hpp")
            }
#endif
        } else if (!tp_own(l)) {   // TP: this layer's block output comes from the card that owns its experts
            tp_xchg(bo_ + tb * N, (int64_t) n * N, 2);
        } else {
        if (ar_on()) {
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, parts_out);
            stamp(l, 20, grp);
        } else {
            if (tp_dev_plan_) {
                // (the plan is this card's own, built in pre(); the CPU rows are waited for below)
            } else if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else if (g_wait_fuse) {   // the pool published this group's GPU plan: wait and copy in one launch
                wait_flag_copy_i32(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out);
            stamp(l, 20, grp);
            if (!pcie_off_) {   // with --pcie-frac 0 there is never a PCIe share: no flag-B wait, no empty launches
            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
            else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
            else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
            if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
#if __has_include("strata/core/geometry_selected.hpp")
                // [claude] q4ctx: past the staging slots the groups read their mapped host blobs in place (the host gives
                // the PCIe share more than `per` groups only at pcie_frac 1, where the CPU's rows are never used)
                fetch_blobs_cap(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                rebase_ptrs_cap((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
#else
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
#endif
            }
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
            if (!pcie_off_) grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out);
            stamp(l, 22, grp);
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else if (cfuse_on(n)) {
                // the CPU's share is in the mapped rows: the combine reads them (STRATA_WAIT_FUSE: and waits for them)
                if (!g_wait_fuse) wait_flag_ge(m_flag_, ring, cs);
                stamp(l, 23, grp);
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && peer_rows_ == nullptr && dec_batch && m_bal_ == nullptr;   // 143-amdk
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (peer_rows_)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t)tb*K*N, (int64_t)n*K, N,
                                          p_dst,p_counts+1,cs,peer_rows_+(size_t)tb*K*N,m_peer_kind_+(size_t)tb*K);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer); with
            // STRATA_COMBINE_CPU the CPU-row combine reads the hit rows itself
            hits_in_combine = !cfuse_on(n) && fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= 8 &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            if (!cfuse_on(n) && !hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_, 0);
        }
        if (!ar_on() && cfuse_on(n)) {
            try {
                native_moe_combine_multi_cpu(m_ymiss_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                             shared_ + tb * N, sg_gated_[grp] ? sh_g_ + tb : nullptr, bo_ + tb * N, N, n, cs,
                                             g_wait_fuse ? m_flag_ : nullptr, ring);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            try {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        if (tp_) tp_xchg(bo_ + tb * N, (int64_t) n * N, tp_mode_ == 2 ? 0 : 1);   // TP: the block output to / with the other card
        }   // tp_own
        stamp(l, 24, grp);
#if __has_include("strata/core/geometry_selected.hpp")
        if (l == le_ - 1 || cvec().covers(l) || (tap_on_ && !tap_block_ && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0))
            strata::kernels::gr_receive_settle(cs);   // the next reader of the block's sum is not a mixer read
#endif
        if (tap_on_ && !tap_block_ && !batch_rec_ && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs);
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
        }
        if (l == g.n_layers - 1) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
        }
    if (tp_ && !tp_head_) {   // TP: the other card runs the head (both hold the same residual)
        if (tp_head_half_ != nullptr && tp_head_half_->loaded()) {   // STRATA_TP_HEAD_SPLIT: vocabulary rows [row0, V) here
            const int64_t nq = (int64_t) T * (N / 32) * 36 / 4;
            tp_xchg((float*) xq_, nq, 2);   // the head card's q8_1 image of the head's input
            const int rows = tp_head_half_->rows();
            try {
                if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(tp_head_half_->type(), (int) T, rows)) {
                    if (T >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) T, cs);
                    strata::kernels::native_mmvq_il(tp_head_half_->type(), tp_head_half_->weights(), xq_, xil_, head_logits_,
                                                    (int) N, rows, (int) T, cs);
                } else
                native_mmvq(tp_head_half_->type(), tp_head_half_->weights(), xq_, head_logits_, (int) N, rows, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head (TP split): ") + e.what();
                return false;
            }
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude] q4fuse: the slice's pick over many blocks a row (bitwise head_argmax_part)
            if (!strata::kernels::q4_head_argmax_part_nf(head_logits_, T, rows, (int) tp_head_row0_, (int) n_vocab_, hv_own_,
                                                         nullptr, arg_scratch_, cs))
#endif
            head_argmax_part(head_logits_, T, rows, (int) tp_head_row0_, (int) n_vocab_, hv_own_, cs);
            tp_xchg(hv_own_, (int64_t) T * 4, 1);
        }
        return true;
    }
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        if (mix_q8) {
            FusedGrArgs fa[strata::kernels::kVerifyMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[strata::kernels::kVerifyMaxT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
#if __has_include("strata/core/geometry_selected.hpp")
                if (hd->hc_r8 != nullptr && hu->hc_r8 != nullptr) { a.r8_down = (const int8_t*) hd->hc_r8; a.r8_up = (const int8_t*) hu->hc_r8; a.f32_act = true; }
#endif
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[strata::kernels::kVerifyMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = Rt(t); fa[t].R_out = Rt(t); fa[t].apply = false;
                fa[t].w_norm = (const float*) hn->data; fa[t].w_down = (const uint16_t*) hd->data;
                fa[t].w_up = (const uint16_t*) hu->data; fa[t].eps = EPS;
                fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = head_mixed_ + t * N;
#if __has_include("strata/core/geometry_selected.hpp")
                if (hd->hc_r8 != nullptr && hu->hc_r8 != nullptr) {   // [claude 12-28] the file's Q8_0 rows (their BF16 copies are rounded)
                    fa[t].r8_down = (const int8_t*) hd->hc_r8; fa[t].r8_up = (const int8_t*) hu->hc_r8; fa[t].f32_act = true;
                }
#endif
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        // STRATA_TP_HEAD_SPLIT: this card's rows [0, row0); the other card's arrive as picks (no full logits here)
        const bool hsplit = tp_ && tp_head_ && tp_head_row0_ > 0 && head_ != nullptr && head_->loaded();
        const int head_rows = hsplit ? (int) tp_head_row0_ : (int) n_vocab_;
        if (hsplit) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                tp_xchg((float*) xq_, (int64_t) T * (N / 32) * 36 / 4, 1);   // the other card's half reads the same image
                if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) T, head_rows)) {
                    if (T >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) T, cs);
                    strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                    head_rows, (int) T, cs);
                } else
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, head_rows, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
#if __has_include("strata/core/geometry_selected.hpp")
            // [claude] q4fuse: the finite flags and the slice's pick in one multi-block launch (bitwise the two)
            if (!strata::kernels::q4_head_argmax_part_nf(head_logits_, T, head_rows, 0, (int) n_vocab_, hv_own_,
                                                         nan_guard_on() ? m_nf_ : nullptr, arg_scratch_, cs))
#endif
            {
            if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, head_rows, m_nf_, cs);
            head_argmax_part(head_logits_, T, head_rows, 0, (int) n_vocab_, hv_own_, cs);
            }
            tp_xchg(hv_peer_, (int64_t) T * 4, 2);
            head_argmax_combine(hv_own_, hv_peer_, T, (int32_t*) m_out_, nan_guard_on() ? m_nf_ : nullptr, cs);
            static const bool hchk = std::getenv("STRATA_TP_HEAD_CHECK") != nullptr;
            if (hchk) {   // the unsplit head's pick too (its logits over our half's): compared on the host after the window
                try {
                    if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) T, (int) n_vocab_)) {
                        strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                        (int) n_vocab_, (int) T, cs);
                    } else
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify head check: ") + e.what();
                    return false;
                }
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_hchk_, cs);
            }
            stamp(g.n_layers, 1, 0);
            return true;
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                if (g_mmvq_il() && strata::kernels::native_mmvq_il_supported(head_->type(), (int) T, (int) n_vocab_)) {
                    if (T >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) T, cs);
                    strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                    (int) n_vocab_, (int) T, cs);
                } else
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q4fuse: the pick and the finite flags in one multi-block launch (bitwise sampler_greedy_kernel's token and
        // logits_nonfinite_rows' words); the flags' launch below is then skipped
        const bool q4am = !argmax_rows_wanted() &&
                          strata::kernels::q4_argmax_nf(head_logits_, T, (int) n_vocab_, arg_scratch_, (int32_t*) m_out_,
                                                        nan_guard_on() ? m_nf_ : nullptr, cs);
        if (q4am) {
        } else
#endif
        if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
            argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
        }
        // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
#if __has_include("strata/core/geometry_selected.hpp")
        if (!q4am)
#endif
        if (nan_guard_on()) strata::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
    }
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up"};
    std::string out;
    char b[96];
    for (int T = 1; T <= strata::kernels::kVerifyMaxT; ++T) {
        if (prof_t_win_[T] == 0) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[T][k][i] <= 0) continue;
                total += prof_t_sum_[T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    std::memset(prof_t_sum_, 0, sizeof prof_t_sum_);
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
#if __has_include("strata/core/geometry_selected.hpp")
    if (rl_log_ != nullptr && rl_n_ != nullptr) {   // int32: layers, windows; then [layer][window][8 words] (all of the process so far)
        int32_t h2[2] = {(int32_t) g_->n_layers, kRouteLogMost};
        for (int64_t l = 0; l < g_->n_layers; ++l) h2[1] = std::min(h2[1], (int32_t) rl_n_[l]);
        const std::string fn = std::string(std::getenv("STRATA_ROUTE_LOG")) + "." + std::to_string(device_);
        if (FILE* f = std::fopen(fn.c_str(), "wb")) {
            std::fwrite(h2, 4, 2, f);
            for (int64_t l = 0; l < g_->n_layers; ++l) std::fwrite(rl_log_ + (size_t) l * kRouteLogMost * 8, 32, (size_t) h2[1], f);
            std::fclose(f);
        }
    }
#endif
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) (kRsRows + 1) * (size_t) L * kRsRows);
    cudaMemcpy(h.data(), rs_dev_, h.size() * 8, cudaMemcpyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= kRsRows; ++T) {   // (the route stats are kept for windows of <= kRsRows rows)
        if (rs_win_[T] == 0) continue;
        double row[kRsRows] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < kRsRows; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * kRsRows + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
#if __has_include("strata/core/geometry_selected.hpp")
        std::snprintf(b, sizeof b, "T%d (n=%lld): %.3f ms/window; distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T],
                      rs_ms_[T] / (double) rs_win_[T], sum);
#else
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
#endif
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    cudaMemset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
#if __has_include("strata/core/geometry_selected.hpp")
    std::memset(rs_ms_, 0, sizeof rs_ms_);
    rs_prev_t_ = 0;
#endif
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-13] unless the owner left this card's lost experts -1 (virt_rings_): then the checks below, as without virtual slots
    if (virt_ && (virt_rings_ == nullptr || !virt_rings_->load(std::memory_order_acquire))) {   // [claude] q4ctx: an expert out of the cache is planned at its virtual slot (its host blob): no doorbell
        if (ar_off_) ar_off_ = false;
        return;
    }
#endif
#if defined(STRATA_Q4TPX_UNION)
    if constexpr (!kFlashNextShape) {   // [claude] q4tpx: TP rank 0's union of both cards' tables (tp_r0_union)
        if (tp_dev_plan_ && tp_union_env() && tp_peer_ != nullptr && h_res_ != nullptr && tp_peer_->h_res_ != nullptr && g_ != nullptr) {
            const int64_t ne = g_->n_expert, n = (tp_le_ - tp_lb_) * ne;
            const int32_t *r0 = h_res_ + tp_lb_ * ne, *r1 = tp_peer_->h_res_ + tp_lb_ * ne;
            bool off = false;
            for (int64_t i = 0; i < n && !off; ++i) off = r0[i] < 0 && r1[i] < 0;
            if (off != ar_off_) {
                ar_off_ = off;
                std::fprintf(stderr, "strata verify: tensor parallel: %s\n",
                             off ? "an expert is on neither card: card 0 rings the host (the doorbell graph)"
                                 : "every expert is on one of the two cards: card 0 runs without the host (STRATA_TP_UNION=0: off)");
            }
            return;
        }
    }
#endif
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

void Verifier::refresh_long(int64_t pos0) {
    static const int64_t split_min = [] { const char* v = std::getenv("STRATA_TOPK_SPLIT_MIN"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    const bool l = split_min > 0 && pos0 >= split_min;
    if (l != long_) {
        static int said = 0;
        if (said < 4) {
            ++said;
            std::fprintf(stderr, "strata verify: windows from position %lld run the %s decode top-k graphs (STRATA_TOPK_SPLIT_MIN %lld)\n",
                         (long long) pos0, l ? "multi-CTA" : "one-CTA", (long long) split_min);
        }
    }
    long_ = l;
}

bool Verifier::capture(int T, std::string& err) {
    cudaGraphExec_t& exec_t = ex(T);
    if (exec_t != nullptr) return true;
    strata::kernels::qsa_topk_split_capture(long_);   // the record below picks the top-k kernels by it
    struct SplitReset { ~SplitReset() { strata::kernels::qsa_topk_split_capture(false); } } split_reset;
#if __has_include("strata/core/geometry_selected.hpp")
    // Solo own_dispatch_mark concurrency (QSA idx/K/V/Q, PLE key/val, GDN a/b beside qkv+z).
    // Guarded by STRATA_SOLO_OD_MARKS (default ON) and STRATA_OD_BESIDE (default ON).
    static const bool solo_od_marks = [] {
        const char* v = std::getenv("STRATA_SOLO_OD_MARKS");
        const char* b = std::getenv("STRATA_OD_BESIDE");
        return !(v && v[0] == '0') && !(b && b[0] == '0');
    }();
    struct SoloMarksReset { ~SoloMarksReset() { strata::kernels::own_dispatch_marks(false); } } solo_marks_reset;
    strata::kernels::own_dispatch_marks(solo_od_marks && own_dispatch_enabled() && !prof_on_);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4ctx cycle: a short window (below STRATA_TOPK_SPLIT_MIN) never reaches past the threshold: its top-k is picked
    // for that reach, not the K/V's - so a K/V that grows or shrinks leaves these graphs as they are (the same kernel as
    // the 64K config's: 98,312 cells fit the 33-key register kernel; the same ids at any reach)
    {
        static const int64_t split_min_c = [] { const char* v = std::getenv("STRATA_TOPK_SPLIT_MIN"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
        strata::kernels::qsa_topk_set_capture_reach(!long_ && split_min_c > 0 ? split_min_c + 64 : 0);
    }
    struct ReachReset { ~ReachReset() { strata::kernels::qsa_topk_set_capture_reach(0); } } reach_reset;
#endif
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); STRATA_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("STRATA_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
#if defined(STRATA_USE_HIP)   // a HIP debug listing (kernel names, counts)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess) {
                    const char* fn = hipKernelNameRefByPtr(kp.func, cs_);
                    name = fn ? fn : "kernel?";
                    name += " g" + std::to_string(kp.gridDim.x * kp.gridDim.y * kp.gridDim.z) + "b" + std::to_string(kp.blockDim.x * kp.blockDim.y);
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        (void) hipGetLastError();
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:\n", T, nn);
        for (size_t i = 0; i < v.size(); ++i) std::fprintf(stderr, "  %5d x %.160s\n", v[i].first, v[i].second.c_str());
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = window_sync();
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s)\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(STRATA_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("STRATA_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
        bool gdn_batched = false;
        if (commit_batch) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
#if __has_include("strata/core/geometry_selected.hpp")
                il.key_page[nq] = qsa_key_table(st);
#endif
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib = indexer_of(st);
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&commit_exec_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    size_t nodes = 0;   // #12: launch_threaded
    if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
    graph_nodes_[commit_exec_] = nodes;
    cudaGraphDestroy(graph);
    return true;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    last_t_ = T;
#if __has_include("strata/core/geometry_selected.hpp")
    if (rs_on_ && T >= 1 && T <= kRsRows) {
        ++rs_win_[T];
        // [claude 12-21] H2(ii) (Fable): the window time from the same run as the expert counts - the interval from the previous
        // window's stage to this one's (its draft, verify and commit), booked to the previous window's T; a gap > 1 s is a
        // pause between requests and is not booked
        const auto now = std::chrono::steady_clock::now();
        if (rs_prev_t_ >= 1) {
            const double ms = std::chrono::duration<double, std::milli>(now - rs_prev_at_).count();
            if (ms < 1000.0) rs_ms_[rs_prev_t_] += ms;
        }
        rs_prev_t_ = T;
        rs_prev_at_ = now;
    }
#else
    if (rs_on_ && T >= 1 && T <= kRsRows) ++rs_win_[T];
#endif
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4tp2 diagnostics: STRATA_PROF_DUMP=dir appends every window's raw stamps (int32 T, int32 n, n x uint64 ns)
    // to dir/prof-dev<device>.bin - the two TP cards' timelines, window by window
    static const char* dump_dir = std::getenv("STRATA_PROF_DUMP");
    if (dump_dir != nullptr) {
        const std::string fn = std::string(dump_dir) + "/prof-dev" + std::to_string(device_) + ".bin";
        if (FILE* f = std::fopen(fn.c_str(), "ab")) {
            const int32_t hdr[2] = {(int32_t) last_t_, (int32_t) prof_h_.size()};
            std::fwrite(hdr, 4, 2, f);
            std::fwrite(prof_h_.data(), 8, prof_h_.size(), f);
            std::fclose(f);
        }
    }
#endif
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= strata::kernels::kVerifyMaxT) {
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    while (adapt_gate_->reached() < layer) {
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000));
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}


bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    refresh_long(pos0);
    cudaGraphExec_t exec_t = ex(T);   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    const cudaError_t le = launch_window(exec_t);   // #12: returns while the launch may still be pending
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    (void) window_query();
    prelaunched_ = T;
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (tp_) {
        if (tp_peer_ == nullptr || tpl_.rank != 0) { err = "verify: run() drives a tensor-parallel pair from rank 0"; return false; }
        return run_tp(T, tokens, pos0, pool, user, out, err);
    }
#if defined(STRATA_GPU_METAL)
    (void) pool;
    (void) user;
    return strata::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err);
#endif
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    if (!pre) refresh_long(pos0);
    if (!capture(T, err) || !capture_commit(err)) return false;
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->refresh_long(pos0);
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
    }
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = lau(T);
    if (!pre && ar_on() && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    }
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        // A launch that blocks cannot also serve the graph's CPU doorbells (#12, and the CUDA instrumented launch).
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude] q4fuse STRATA_Q4_WTIME=1 (measurement only): the window graph's GPU time per T from an event pair
        // around its launch (read at the next window of the same T, long completed); printed every 100 windows
        static struct Q4WTime {
            bool on = false;
            cudaEvent_t b[kVerifyMaxT + 1] = {}, e[kVerifyMaxT + 1] = {};
            bool pend[kVerifyMaxT + 1] = {};
            double ms[kVerifyMaxT + 1] = {};
            int64_t n[kVerifyMaxT + 1] = {}, all = 0;
            Q4WTime() { const char* v = std::getenv("STRATA_Q4_WTIME"); on = v != nullptr && v[0] == '1'; }
        } q4wt;
        if (q4wt.on && T >= 1 && T <= kVerifyMaxT) {
            if (q4wt.b[T] == nullptr) { (void) cudaEventCreate(&q4wt.b[T]); (void) cudaEventCreate(&q4wt.e[T]); }
            if (q4wt.pend[T]) {
                float m = 0;
                if (cudaEventSynchronize(q4wt.e[T]) == cudaSuccess && cudaEventElapsedTime(&m, q4wt.b[T], q4wt.e[T]) == cudaSuccess) {
                    q4wt.ms[T] += m; ++q4wt.n[T];
                }
                q4wt.pend[T] = false;
                if (++q4wt.all % 100 == 0) {
                    std::fprintf(stderr, "strata verify: card %d window graph GPU ms:", device_);
                    for (int t = 1; t <= kVerifyMaxT; ++t)
                        if (q4wt.n[t] > 0) std::fprintf(stderr, " T%d:%.3f(n=%lld)", t, q4wt.ms[t] / (double) q4wt.n[t], (long long) q4wt.n[t]);
                    std::fprintf(stderr, "\n");
                }
            }
            (void) cudaEventRecord(q4wt.b[T], cs_);
        }
#endif
        const cudaError_t le = launch_window(ex(T));
#if __has_include("strata/core/geometry_selected.hpp")
        if (q4wt.on && T >= 1 && T <= kVerifyMaxT) { (void) cudaEventRecord(q4wt.e[T], cs_); q4wt.pend[T] = true; }
#endif
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        graph_launched = true;
        if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
        (void) window_query();
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = (le_ - lb_) * G;
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = window_query();
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                // #267: the caller ends the engine; no spin kernel may outlive it
                trace_ev("TIMEOUT", k, l, (int64_t) window_query());
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    if (tp_peer_ != nullptr) {   // a TP pair: the other card's words and breadcrumbs too (#12)
                        std::fprintf(stderr, "strata verify trace: the TP peer (card %d):\n", tp_peer_->device_);
                        tp_peer_->diag(stderr);
                    }
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0 &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (h_pf_ != nullptr && l + 1 < le_) {   // STRATA_TEST_L3_PF: the next layer's prediction, for after this layer
            RoutePrefetch& rq = route_prefetch();
            rq.ids = h_pf_ + ((size_t) (l + 1) * max_t_ + tb) * kRouteProbeP;
            rq.ready = h_pfr_ + (size_t) (l + 1) * max_t_ + tb;
            rq.n_tok = n;
            rq.layer = l + 1;
        }
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) *flag = want;
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const cudaError_t se = window_sync();
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
    const cudaError_t launch_result = window_launched();
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
    trace_ev("SYNC", -1, -1, 0);
    const bool ended = window_end("verify: ", err);
    trace_ev("SYNCED", -1, -1, ended ? 0 : 1);
    if (!ended) return false;
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        cudaStreamSynchronize(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if (cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess &&
                    cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, cs_) == cudaSuccess)
                    judged = sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, d_spec_, d_q, nq,
                                                m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (window_sync() != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

// run()'s service of this verifier's rings (the layers whose experts are its own: every layer, or under TP the owned
// ones), step for step; see run() for the words.  (The tensor-parallel loop's; run() keeps its own, overlapped-split aware)
bool Verifier::serve_rings(int T, PoolMultiFn pool, void* user, bool do_ple, const uint32_t* ple_rows, Verifier* ple_peer,
                           std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
#if __has_include("strata/core/geometry_selected.hpp")
    const int G = serve_one_group_ ? 1 : groups_[T] > 0 ? groups_[T] : 1;
#else
    const int G = groups_[T] > 0 ? groups_[T] : 1;
#endif
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t rb = tp_ ? tp_lb_ : lb_, re = tp_ ? tp_le_ : le_;
    const int64_t steps = (re - rb) * G;
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    // TP: the PLE rows gathered here serve both cards - copied into the peer's page, both PLE flags raised
    auto tp_ple_ready = [&](Verifier* peer) {
        std::memcpy(peer->h_ple_, h_ple_, (size_t) T * (size_t) g.n_embd * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (test_hang(windows)) return;
        *(volatile uint32_t*) h_ple_flag_ = tp_epoch_ + 1;
        *(volatile uint32_t*) peer->h_ple_flag_ = tp_epoch_ + 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
    };
#if defined(STRATA_Q4TPX_UNION)
    if ((ar_on() || tp_r0_union(tp_dev_plan_, ar_off_)) && !test_stall) {
#else
    if (ar_on() && !test_stall) {
#endif
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            if (ple_peer != nullptr) tp_ple_ready(ple_peer);
            if (!test_hang(windows)) *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = rb + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = window_query();
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                // #267: the caller ends the engine; no spin kernel may outlive it
                trace_ev("TIMEOUT", k, l, (int64_t) window_query());
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    if (tp_peer_ != nullptr) {   // a TP pair: the other card's words and breadcrumbs too (#12)
                        std::fprintf(stderr, "strata verify trace: the TP peer (card %d):\n", tp_peer_->device_);
                        tp_peer_->diag(stderr);
                    }
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0 &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            if (ple_peer != nullptr) tp_ple_ready(ple_peer);
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    return true;
}


// run()'s tail on the stage with the head: a sampled or penalized request's host-side sampling, the picks, the
// non-finite check.  The window's graph has finished (synced) by now.
bool Verifier::finish_head(int T, const int32_t* tokens, int64_t pos0, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    static const bool hchk = std::getenv("STRATA_TP_HEAD_CHECK") != nullptr;
    if (hchk && tp_ && tp_head_ && tp_head_row0_ > 0 && h_hchk_ != nullptr) {   // the split pick against the full one
        for (int t = 0; t < T; ++t) {
            ++hchk_rows_;
            if (((volatile int32_t*) h_out_)[t] != ((volatile int32_t*) h_hchk_)[t]) ++hchk_bad_;
        }
        if (hchk_rows_ % 512 < (long long) T)
            std::fprintf(stderr, "strata verify: TP head split check: %lld of %lld rows differ from the full head's pick\n",
                         hchk_bad_, hchk_rows_);
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
        if (tp_ && tp_head_ && tp_head_row0_ > 0 && head_ != nullptr && head_->loaded()) {
            // STRATA_TP_HEAD_SPLIT: the window computed rows [0, row0) only - the full logits again from the head's q8_1
            // image (xq_, the window's last writer), with the kernel the unsplit window uses
            const OnDevice on_device(device_);
            try {
                if (g_mmvq_il() && native_mmvq_il_supported(head_->type(), (int) T, (int) n_vocab_)) {
                    if (T >= 2) native_q8_1_interleave(xq_, xil_, (int) g_->n_embd, (int) T, cs_);
                    native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) g_->n_embd, (int) n_vocab_,
                                   (int) T, cs_);
                } else
                native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) g_->n_embd, (int) n_vocab_, T, cs_);
            } catch (const std::exception& e) {
                err = std::string("verify head (full logits): ") + e.what();
                return false;
            }
        }
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // STRATA_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + strata::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if (cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess &&
                    cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * strata::core::kSpecQStride * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, cs_) == cudaSuccess)
                    judged = sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, d_spec_, d_q, nq,
                                                m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (window_sync() != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    if (static const bool dbg = std::getenv("STRATA_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "strata dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    return true;
}

// ================================ TENSOR PARALLEL (see verify.hpp set_tp, core/tp.hpp) ================================

bool Verifier::set_tp(const TpLink& link, int64_t own_lb, int64_t own_le, bool head, Verifier* peer, std::string& err,
                      int mode) {
    if (g_ != nullptr) { err = "verify: set_tp must come before init"; return false; }
    if (peer == nullptr || peer == this || own_lb < 0 || own_le < own_lb || (link.rank != 0 && link.rank != 1) ||
        (mode != 1 && mode != 2) || (mode == 1 && own_le == own_lb)) {
        err = "verify: set_tp arguments";
        return false;
    }
    tp_ = true;
    tp_mode_ = mode;
    tp_gpu_only_ = mode == 2 && link.rank == 1;   // rank 1 by id: rings nothing (own_lb == own_le)
    // STRATA_TP_DEVPLAN=0: card 0 waits for the host's plan as before (~0.3 ms a window of host latency, 2 nodes a layer)
    static const bool devplan = [] { const char* v = std::getenv("STRATA_TP_DEVPLAN"); return v == nullptr || v[0] != '0'; }();
    tp_dev_plan_ = mode == 2 && link.rank == 0 && devplan;
    tpl_ = link;
    if (const char* nm = std::getenv("STRATA_TP_NOMEMSET"); nm != nullptr && std::atoi(nm) == 2) tp_nomemset_init();   // (before the captures)
    if (link.flag_h == nullptr && link.flag_dev >= 0) {   // [claude] STRATA_TP_INBOX=vram: the host's flag writes go through this stream
        const OnDevice on(link.flag_dev);
        if (cudaStreamCreateWithFlags(&tp_flag_cs_, cudaStreamNonBlocking) != cudaSuccess) { tp_flag_cs_ = nullptr; (void) cudaGetLastError(); }
    }
    tp_lb_ = own_lb;
    tp_le_ = own_le;
    tp_head_ = head;
    tp_peer_ = peer;
    next_ = head ? nullptr : peer;   // the head-side accessors (final_R, logits, sampling) forward to the head card
    next_user_ = nullptr;
    split_ = false;
    return true;
}

// Both cards' windows at once: each graph is launched, then the host serves the rings of the card that owns the first
// layers and then the other's (a card's exchanges with its peer are inside its graph), then both are synced and the
// head card's picks are read.  The epoch that the exchanges and the PLE flag wait on advances by 256 a window (a
// window exchanges at most 2 x 48 + 1 times), and starts over (with the flags reset while nothing runs) before it
// could wrap.
bool Verifier::run_tp(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                      std::string& err) {
    using namespace strata::kernels;
    Verifier* v[2] = {this, tp_peer_};
    if (T < 1 || T > max_t_ || T > tp_peer_->max_t_) { err = "verify: window size out of range"; return false; }
    for (Verifier* x : v) {
        x->last_batch_ = false;
        if (x->released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
        if (x->g_ == nullptr || !x->tp_) { err = "verify: the tensor-parallel peer is not initialized"; return false; }
        if (pos0 + T > x->ss_->qsa_states[x->ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    }
    if (tp_head_ == tp_peer_->tp_head_) { err = "verify: exactly one tensor-parallel card runs the head"; return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    {   // [claude] q4tp2: the split head for a greedy window, the whole head on the head card for a sampled or penalized one
        const Verifier* hv = tp_head_ ? this : tp_peer_;
        if (hs_avail_ && tp_peer_->hs_avail_) {
            const bool want = hv->tp_hs_wants_split();
            for (Verifier* x : v)
                if (x->hs_mode_ != want) x->tp_hs_mode(want);
        }
    }
#endif
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
#if __has_include("strata/core/geometry_selected.hpp")
        (void) tp_xtrace_buf(x->device_);   // (allocated outside a capture)
#endif
        x->refresh_ar();
        x->refresh_long(pos0);
        if (!x->capture(T, err) || !x->capture_commit(err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    for (Verifier* x : v) {
        if (!x->staged_) x->stage_inputs(T, tokens, pos0);
        x->staged_ = false;
    }
    SessionState& ss = *ss_;
    const ModelGeometry& g = *g_;
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
    }
    // the epoch (both graphs are idle here: the previous window was synced)
    if (tp_epoch_ > 0xF0000000u) {
        for (Verifier* x : v) {
            if (x->tpl_.flag_h != nullptr) *(volatile uint32_t*) x->tpl_.flag_h = 0;
            else if (x->tpl_.flag_dev >= 0) tp_flag_store(nullptr, x->tpl_.flag, x->tpl_.flag_dev, 0, nullptr);   // (the VRAM word, synchronous)
            *(volatile uint32_t*) x->h_ple_flag_ = 0;
        }
        tp_epoch_ = 0;
    }
    tp_epoch_ += 256;
    for (Verifier* x : v) {
        x->tp_epoch_ = tp_epoch_;
        *(volatile uint32_t*) x->h_tp_epoch_ = tp_epoch_;
#if defined(STRATA_TP_RACE_TEST)
        static const uint32_t race_delay = [] { const char* v = std::getenv("STRATA_TP_RACE_DELAY"); return v ? (uint32_t) std::atoi(v) : 0u; }();
        ((volatile uint32_t*) x->h_tp_epoch_)[1] = race_delay;
#endif
        if (x->trace_h_ != nullptr) std::memset(x->trace_h_, 0, x->trace_n_ * 8);
        if (x->ar_on() && x->h_plan_err_ != nullptr) *(volatile uint32_t*) x->h_plan_err_ = 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    for (Verifier* x : v)
        if (x->adapt_gate_ != nullptr && x->adapt_gate_->active.load(std::memory_order_acquire) && x->ar_on() &&
            !x->adapt_gate_wait((int32_t) g.n_layers, err))
            return false;
    {   // (the two launches' host time: a graph of ~1,100 nodes costs the runtime per node; ms_launch reports it)
        const Clock::time_point tl = Clock::now();
        for (Verifier* x : v) {
            const OnDevice on(x->device_);
            const cudaError_t le = x->launch_window(x->ex(T));
            x->trace_ev("LAUNCHED", -1, -1, (int64_t) le);
            if (le != cudaSuccess) {
                err = std::string("verify: launch: ") + cudaGetErrorString(le);
                // [claude] review M4: the card launched first spins on the rings: let it go (else ~Verifier waits forever)
                for (Verifier* y : v) if (y != x) (void) y->release_gpu_waits(5000);
                return false;
            }
            (void) x->window_query();
        }
        ms_launch += ms_since(tl);
    }
    // the card whose layers come first is served first (its layer 0 gathers the PLE rows for both)
    Verifier* first = tp_lb_ <= tp_peer_->tp_lb_ ? this : tp_peer_;
    Verifier* second = first == this ? tp_peer_ : this;
    // [claude] review M4: a failure while serving leaves both windows spinning: release both cards' waits
    if (!first->serve_rings(T, pool, user, do_ple, ple_rows, second, err) ||
        !second->serve_rings(T, pool, user, false, nullptr, nullptr, err)) {
        for (Verifier* x : v) (void) x->release_gpu_waits(5000);
        return false;
    }
    progress_at("verify window: waiting for the GPUs to finish the window", (int64_t) T);
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
        x->trace_ev("SYNC", -1, -1, 0);
        const bool ended = x->window_end("verify: ", err, x == v[0] ? v[1] : v[0]);
        x->trace_ev("SYNCED", -1, -1, ended ? 0 : 1);
        if (!ended) return false;
        if (x->ar_on() && x->h_plan_err_ != nullptr && *(volatile uint32_t*) x->h_plan_err_ != 0) {
            *(volatile uint32_t*) x->h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        x->commit_pending_ = false;
        if (x->copy_used_) {
            cudaStreamSynchronize(x->copy_);
            x->copy_used_ = false;
        }
        if (x->prof_on_) x->collect_profile();
#if __has_include("strata/core/geometry_selected.hpp")
        tp_xtrace_dump(x->device_, T);
#endif
        ++x->windows;
    }
    Verifier* h = tp_head_ ? this : tp_peer_;
    const OnDevice on_h(h->device_);
    if (!h->finish_head(T, tokens, pos0, out, err)) return false;
    VDBG("window done\n");
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.staging_cap = per;
    const int tb = (last_batch_ || grp==0) ? 0 : (last_t_+1)/2;
    sink_.peer_x = peer_rows_ ? mixed_ + (size_t)tb*g_->n_embd : nullptr;
    sink_.peer_rows = peer_rows_ ? peer_rows_ + (size_t)tb*ss_->k*g_->n_embd : nullptr;
    sink_.peer_kind = h_peer_kind_ ? h_peer_kind_ + (size_t)tb*ss_->k : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    volatile long* f = (volatile long*) flag;
#if defined(_WIN32)
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { raise_flag(v->h_flagB_, want); return; }
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // STRATA_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = strata::core::dma_batch_mode();
    if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    } else {
        const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
    fs.flag = v->h_flagB_;
    fs.value = want;
    cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
}

#if __has_include("strata/core/geometry_selected.hpp")
bool Verifier::settle_copy() {
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
    // a window spins on flag B until fetch_dma's copies are through: behind the window on one hardware queue they never start, and the
    // first window with a missed expert ended the engine ("timed out at layer 1", a file larger than the card)
    if (copy_ == nullptr || sink_.pcie_mode != 0) return true;
    cudaStreamSynchronize(copy_);
    return strata_streams::settle(&copy_, nullptr, 0, "verify.cpp", __LINE__) >= 0;
#else
    return true;
#endif
}
#endif

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    _mm_sfence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(STRATA_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // STRATA_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("STRATA_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false, g_commit_async_tp = false; }
void Verifier::set_commit_async(bool on, bool tp) {
    g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr;
    g_commit_async_tp = tp && std::getenv("STRATA_COMMIT_SYNC") == nullptr;
}

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
    if (!commit_one(n_keep, err)) return false;
    Verifier* nx = tp_ ? (tpl_.rank == 0 ? tp_peer_ : nullptr) : next_;   // TP: rank 0 commits both cards
    return nx == nullptr || nx->commit(n_keep, err);
}

bool Verifier::megakernel_stall_take() {
    bool hit = false;
    for (Verifier* v : {this, tp_ ? tp_peer_ : nullptr}) {
        if (v == nullptr || v->h_mk_stall_ == nullptr) continue;
        const unsigned w = *(volatile unsigned*) v->h_mk_stall_;
        if (w != 0) {
            std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL: phase %u of the persistent kernel never completed on CUDA%d "
                                 "(not every block was resident: another kernel held CUs)\n", w - 1, v->device_);
            *(volatile unsigned*) v->h_mk_stall_ = 0;
            hit = true;
        }
    }
    static const long test_n = [] { const char* e = std::getenv("STRATA_TEST_MK_STALL"); return e != nullptr ? std::atol(e) : 0L; }();
    static long test_seen = 0;
    if (test_n > 0 && g_megakernel() && (mk_in_graph_ || (tp_ && tp_peer_ != nullptr && tp_peer_->mk_in_graph_)) && ++test_seen == test_n) {
        std::fprintf(stderr, "strata verify: STRATA_TEST_MK_STALL=%ld: this window reports a persistent-kernel stall\n", test_n);
        hit = true;
    }
    return hit;
}

#if __has_include("strata/core/geometry_selected.hpp")
void Verifier::drop_long_graphs() {
    for (Verifier* v : {this, tp_ ? tp_peer_ : nullptr}) {
        if (v == nullptr) continue;
        const OnDevice on(v->device_);
        if (v->cs_) (void) cudaStreamSynchronize(v->cs_);
        for (auto* arr : {v->exec_l_, v->exec_nr_l_})
            for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t)
                if (arr[t] != nullptr) { v->graph_nodes_.erase(arr[t]); (void) cudaGraphExecDestroy(arr[t]); arr[t] = nullptr; }
    }
}
unsigned Verifier::base_mask() const {
    unsigned m = 0;
    for (int t = 1; t <= strata::kernels::kVerifyMaxT && t < 32; ++t) if (exec_[t] != nullptr) m |= 1u << t;   // [claude 12-15] W32: a 32-row graph is not in the mask
    return m;
}
bool Verifier::precapture_base(unsigned mask, std::string& err) {
    for (Verifier* v : {this, tp_ ? tp_peer_ : nullptr}) {
        if (v == nullptr) continue;
        const OnDevice on(v->device_);
        if (v->tp_) (void) tp_xtrace_buf(v->device_);   // (allocated outside a capture, as run_tp does)
        const bool long_was = v->long_, ar_was = v->ar_off_;
        v->long_ = false;
        v->ar_off_ = false;
        bool ok = true;
        for (int t = 1; ok && t <= v->max_t_ && t <= strata::kernels::kVerifyMaxT && t < 32; ++t)
            if (mask & (1u << t)) ok = v->capture(t, err);
        ok = ok && v->capture_commit(err);
        v->long_ = long_was;
        v->ar_off_ = ar_was;
        if (!ok) return false;
    }
    return true;
}
void Verifier::drop_graphs() {
    for (Verifier* v : {this, tp_ ? tp_peer_ : nullptr}) {
        if (v == nullptr) continue;
        const OnDevice on(v->device_);
        if (v->cs_) (void) cudaStreamSynchronize(v->cs_);
        for (auto* arr : {v->exec_, v->exec_nr_, v->exec_l_, v->exec_nr_l_})
            for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t)
                if (arr[t] != nullptr) { v->graph_nodes_.erase(arr[t]); (void) cudaGraphExecDestroy(arr[t]); arr[t] = nullptr; }
        v->hs_drop_alt();
    }
}
#endif
void Verifier::megakernel_off() {
    if (!g_mk_off.exchange(true))
        std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL is off for the rest of this process: the windows are captured "
                             "again with the plain kernels (issue #18)\n");
    for (Verifier* v : {this, tp_ ? tp_peer_ : nullptr}) {
        if (v == nullptr) continue;
        const OnDevice on(v->device_);
        if (v->cs_) (void) cudaStreamSynchronize(v->cs_);
        v->mk_in_graph_ = false;
        for (auto* arr : {v->exec_, v->exec_nr_, v->exec_l_, v->exec_nr_l_})
            for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t)
                if (arr[t] != nullptr) { v->graph_nodes_.erase(arr[t]); (void) cudaGraphExecDestroy(arr[t]); arr[t] = nullptr; }
#if __has_include("strata/core/geometry_selected.hpp")
        v->hs_drop_alt();
#endif
    }
}

bool Verifier::commit_one(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (h_mk_stall_ != nullptr && *(volatile unsigned*) h_mk_stall_ != 0) {   // the window just read is wrong: never commit it
        err = "verify: STRATA_MEGAKERNEL: phase " + std::to_string(*(volatile unsigned*) h_mk_stall_ - 1) +
              " of the persistent kernel never completed (not every block was resident: another kernel held CUs)";
        *(volatile unsigned*) h_mk_stall_ = 0;   // [claude] review M7: reported - the next window may run (it was sticky)
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    // [claude] the same test as the window's own self_commit (record_window): with STRATA_QFUSE (or a batch's per-slot
    // recurrence) the window did NOT advance the state, and skipping the commit here lost a one-token window's GDN step
    if (last_t_ == 1 && !always_publish_ && !batch_rec_ && !g_qfuse() && one_token_self_commit()) {
        // a one-token window has advanced the state itself (record_window): no commit graph
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        static const bool cpart = std::getenv("STRATA_COMMIT_TIMING") != nullptr;   // host time of the launch / event / query
        const Clock::time_point tl0 = Clock::now();
        const cudaError_t le = commit_launch(commit_exec_);
        const Clock::time_point tl1 = Clock::now();
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        // TP (set_commit_async's `tp`): each card's commit asynchronous - its next window follows it on the card's own stream,
        // the drafter reads only the window's final rows; it was synchronous until 2026-10-22 because the global switch
        // is off on every multi-GPU run (the layer split's stages hand rows over) and that waited ~0.6 ms a card a window
        const bool async = tp_ ? g_commit_async_tp : (g_commit_async && next_ == nullptr);
        if (!async) {
            const cudaError_t se = window_sync();
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            const Clock::time_point tl2 = Clock::now();
            (void) window_query();
            commit_pending_ = true;
            if (cpart) {
                ct_launch_ += ms_since(tl0) - ms_since(tl1); ct_event_ += ms_since(tl1) - ms_since(tl2); ct_query_ += ms_since(tl2); ++ct_n_;
                if (ct_n_ % 200 == 0)
                    std::fprintf(stderr, "strata verify: card %d commit host ms: launch %.3f event %.3f query %.3f (%lld commits)\n", device_,
                                 ct_launch_ / ct_n_, ct_event_ / ct_n_, ct_query_ / ct_n_, ct_n_);
            }
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

bool Verifier::wait_commit(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude 12-24] bounded: between two windows the engine's watchdog may not be watching (it is on while a window or a request runs)
        cudaError_t se = cudaErrorNotReady;
        uint32_t looks = 0;
        if (!wait_bounded([&] { if ((looks++ & 15u) == 0) se = cudaEventQuery(commit_done_); return se != cudaErrorNotReady; }, [] { _mm_pause(); }, gpu_stall_s())) {
            err = "verify: a batch window's commit did not end within " + std::to_string((int) gpu_stall_s()) + " s: the card hangs" +
                  released_note(release_gpu_waits(2000));
            return false;
        }
#else
        const cudaError_t se = cudaEventSynchronize(commit_done_);
#endif
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    Verifier* nx = tp_ ? (tpl_.rank == 0 ? tp_peer_ : nullptr) : next_;
    return nx == nullptr || nx->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots) {
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude ms-20261214] --batch-context: a slot may hold fewer cells than the stage's own session (never more: the
        // window buffers are sized from it); every row checks its own slot's context (batch_rows: "runs past its context")
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells > ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
#else
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
#endif
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
// [claude 12-24] launch_list.hpp: a new batch layout as a tape of its launches, no HIP graph (STRATA_OWN_TAPES=0: a graph, as before)
#define STRATA_OWN_TAPES 1
static bool own_tapes_on(bool prof) {
    static const bool on = [] { const char* e = std::getenv("STRATA_OWN_TAPES"); return !(e && e[0] == '0'); }();
    return on && !prof && own_dispatch_enabled();
}
#endif
bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    const RopeTabAs rope_as(slot_rope_tab_);   // [claude 12-22] each slot's own positions
#endif
    cudaGraphExec_t& ex = exec_bm_[bkey(rows, S, hbase)];
    if (ex != nullptr) return true;
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t0 = std::chrono::steady_clock::now();   // [claude 12-17] what a new window shape costs
#endif
#if STRATA_OWN_TAPES
    LaunchList ll;
    std::string why;
    for (int way = own_tapes_on(prof_on_) && od_ != nullptr && od_->learned() > 0 ? 0 : 1; way < 2; ++way) {   // 0: the launches as a list, 1: a HIP graph
    if (way == 0) ll.begin(LaunchList::RECORD, cs_);
    else
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
#if STRATA_OWN_TAPES
    if (way == 1 && own_tapes_on(prof_on_)) ll.begin(LaunchList::OBSERVE, cs_);
#endif
    batch_rec_ = true;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] own_dispatch_mark.hpp (STRATA_OD_BESIDE=0: every launch waits for the one before)
    static const bool od_beside = [] { const char* v = std::getenv("STRATA_OD_BESIDE"); return !(v && v[0] == '0'); }();
    strata::kernels::own_dispatch_marks(od_beside && own_dispatch_enabled() && !prof_on_);
#endif
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
#if __has_include("strata/core/geometry_selected.hpp")
    strata::kernels::qsa_topk_set_capture_reach(b_deep_ ? max_blocks_ * shapes_of(*g_).idx_block : strata::kernels::kTopkSmallCells);
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    rec_lazy_ = false;
    rec_lazy_multi_ = false;
    fit_sel_from_ = fit_sel_to_ = -1;
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t1 = std::chrono::steady_clock::now();
#endif
    const bool ok = record_window(S, cs_, rerr);
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t2 = std::chrono::steady_clock::now();
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    lazy_bm_[bkey(rows, S, hbase)] = rec_lazy_;
    lazy_multi_bm_[bkey(rows, S, hbase)] = rec_lazy_multi_;
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    strata::kernels::qsa_topk_set_capture_reach(0);
#endif
    batch_rec_ = false;
#if __has_include("strata/core/geometry_selected.hpp")
    strata::kernels::own_dispatch_marks(false);
#endif
    row_base_ = 0;
#if STRATA_OWN_TAPES
    LaunchList::end();
    if (way == 0) {
        if (!ok) { err = rerr; return false; }
        const cudaGraphExec_t tk = launch_token();
        if (!od_->adopt(tk, ll, [this](cudaGraphExec_t x) { return graph_nodes_.count(x) != 0; }, why)) {
            static int told = 0;
            if (told++ < 40) std::fprintf(stderr, "strata verify: CUDA%d: this layout needs a HIP graph: %s\n", device_, why.c_str());
            continue;
        }
        ex = tk;
        graph_nodes_[tk] = ll.v.size();
        ++made_tapes;
        static const bool on = std::getenv("STRATA_TRACE") != nullptr;
        if (on) std::fprintf(stderr, "strata verify: a tape of %zu launches over %d rows in %.2f ms (record %.2f), %zu layouts held, CUDA%d\n", ll.v.size(), S,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count(),
                             std::chrono::duration<double, std::milli>(cap_t2 - cap_t1).count(), exec_bm_.size(), device_);
        return true;
    }
#endif
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t3 = std::chrono::steady_clock::now();
#endif
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP) && !defined(_WIN32) && __has_include("strata/core/geometry_selected.hpp")
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // [claude 12-17] the batch window graph's kernels (as capture()'s listing)
        static int listed = 0;
        if (listed++ < 2) {
            size_t nn = 0;
            hipGraphGetNodes(graph, nullptr, &nn);
            std::vector<hipGraphNode_t> nodes(nn);
            hipGraphGetNodes(graph, nodes.data(), &nn);
            std::map<std::string, int> kinds;
            for (hipGraphNode_t nd : nodes) {
                hipGraphNodeType ty;
                hipGraphNodeGetType(nd, &ty);
                std::string name = "type" + std::to_string((int) ty);
                if (ty == hipGraphNodeTypeKernel) {
                    hipKernelNodeParams kp{};
                    if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                        const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                        if (fn != nullptr) name = fn;
                    }
                }
                ++kinds[name];
            }
            std::vector<std::pair<int, std::string>> v;
            for (auto& [k2, c] : kinds) v.push_back({c, k2});
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "strata verify: the batch window graph (%d rows) has %zu nodes:", S, nn);
            for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
            std::fprintf(stderr, "\n");
        }
    }
#endif
    const bool made = instantiate_evicting(ex, graph, bkey(rows, S, hbase), "verify: batch instantiate: ", err);
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t4 = std::chrono::steady_clock::now();
#endif
    cudaGraphDestroy(graph);
    if (!made) return false;
#if STRATA_OWN_TAPES
    if (own_tapes_on(prof_on_)) {
        if (od_ == nullptr) od_ = new OwnDispatch(device_, cs_);
        od_->observe(ex, std::move(ll));
    }
#endif
    cudaGraphUpload(ex, cs_);
#if __has_include("strata/core/geometry_selected.hpp")
    const auto cap_t5 = std::chrono::steady_clock::now();
#endif
    window_sync();
#if __has_include("strata/core/geometry_selected.hpp")
    ++made_graphs;
    {   // [claude 12-24] where a capture's time goes
        static const bool on = std::getenv("STRATA_TRACE") != nullptr;
        const auto d = [](auto a, auto z) { return std::chrono::duration<double, std::milli>(z - a).count(); };
        if (on) std::fprintf(stderr, "strata verify: capture steps (ms): begin %.2f record %.2f end %.2f instantiate %.2f upload %.2f sync %.2f\n", d(cap_t0, cap_t1), d(cap_t1, cap_t2),
                             d(cap_t2, cap_t3), d(cap_t3, cap_t4), d(cap_t4, cap_t5), d(cap_t5, std::chrono::steady_clock::now()));
    }
#endif
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
#if __has_include("strata/core/geometry_selected.hpp")
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s in %.1f ms (%zu graphs held, CUDA%d, %llu MiB free)\n", list.c_str(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count(), exec_bm_.size(), device_,
                 (unsigned long long) (device_free_bytes() >> 20));
#else
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list.c_str());
#endif
    return true;
#if STRATA_OWN_TAPES
    }
    return false;
#endif
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
#if __has_include("strata/core/geometry_selected.hpp")
    const RopeTabAs rope_as(slot_rope_tab_);   // [claude 12-22] each slot's own positions
#endif
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
#if STRATA_OWN_TAPES
    LaunchList ll;
    std::string why;
    for (int way = own_tapes_on(prof_on_) && od_ != nullptr && od_->learned() > 0 ? 0 : 1; way < 2; ++way) {
    if (way == 0) ll.begin(LaunchList::RECORD, cs_);
    else
#endif
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
#if STRATA_OWN_TAPES
    if (way == 1 && own_tapes_on(prof_on_)) ll.begin(LaunchList::OBSERVE, cs_);
#endif
    bool ok = true;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-24] the commit in two waves (own_dispatch_mark): the kept counts of every slot, then the conv states, the recurrence
    // counts, each slot's indexer appends and token history beside each other - every launch writes its own state of its own slot, none
    // reads what another writes.  48 launches of ~3 us one after another took 0.33 ms a window (STRATA_COMMIT_BESIDE=0: as before)
    static const bool beside_on = [] { const char* v = std::getenv("STRATA_COMMIT_BESIDE"), *w = std::getenv("STRATA_OD_BESIDE"); return !(v && v[0] == '0') && !(w && w[0] == '0'); }();
    struct Marks { ~Marks() { strata::kernels::own_dispatch_marks(false); } } marks_off;
    strata::kernels::own_dispatch_marks(beside_on && own_dispatch_enabled() && !prof_on_);
#endif
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1]) {
#if __has_include("strata/core/geometry_selected.hpp")
                if (t > 0) strata::kernels::own_dispatch_mark(cs_);
#endif
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
            }
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
#if __has_include("strata/core/geometry_selected.hpp")
        bool slots_done = false, lazy_commit = false;
        {   // [claude 12-15] every GDN layer's conv commit and the multi-row groups' recurrence commits: two launches for the window
            int64_t nG = 0;
            for (int64_t l = lb_; l < le_; ++l) nG += !is_qsa_layer(g, l);
            strata::kernels::GdnCommitSlots cg;
            cg.conv_off = (long long) ((uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size);
            bool any_multi = false;
            for (int t = 0; t < S && cg.n < strata::kernels::kGdnSlotsMax;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                SessionState& sx = *slots_[(size_t) rows[first]];
                cg.state[cg.n] = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                cg.keep[cg.n] = commitb_ + (size_t) rows[first] * CB;
                cg.first[cg.n] = first;
                cg.multi[cg.n] = t - first > 1;
                any_multi = any_multi || t - first > 1;
                ++cg.n;
                if (t < S && cg.n == strata::kernels::kGdnSlotsMax) { cg.n = 0; break; }   // more groups than the table: per layer as before
            }
            // [claude 12-24] the window left its rows' recurrence updates uncounted beside the state (gdn_step_lazy_multi_kernel): the kept rows are
            // counted, the state itself is neither read nor written here
            {
                const auto lz = lazy_multi_bm_.find(bkey(rows, S, hbase));
                lazy_commit = lz != lazy_multi_bm_.end() && lz->second && nG > 0;
            }
            if (lazy_commit && cg.n < 1) { err = "verify: a lazy window's commit has more slot groups than its table"; ok = false; }
            if (cg.n > 0 && nG > 0)
                slots_done = gdn_commit_slots(cg, (int64_t) gdn_floats, qkv_L_ + (size_t) gdn_index * MT * C, MT * C, h_L_ + (size_t) gdn_index * MT * C,
                                              MT * C, gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C,
                                              (int) g.ssm_k_heads, (int) HV, (int) nG, any_multi && !lazy_commit, cs_);
            if (lazy_commit && ok) {
                strata::kernels::GdnPendRef gp;
                int64_t pstride = 0;
                for (int i = 0; i < cg.n && ok; ++i) {
                    const SessionState& sx = *slots_[(size_t) rows[cg.first[i]]];
                    if (sx.gdn_lazy == nullptr) { err = "verify: a lazy window's slot has no pending block"; ok = false; break; }
                    gp.pend[i] = sx.gdn_lazy->pend + (size_t) (gdn_index - sx.gdn_ord0) * (size_t) sx.gdn_lazy->pend_stride;
                    pstride = sx.gdn_lazy->pend_stride;
                }
                if (ok && slots_done) strata::kernels::own_dispatch_mark(cs_);
                if (ok) strata::kernels::gdn_lazy_keep(cg, gp, pstride, (int) HV, (int) nG, cs_);
            }
        }
        bool qsa_slots_done = false;
        {   // [claude 12-15] each slot group's QSA tail restores + indexer appends for every QSA layer in one launch (the solo commit's
            // append_steps_layers, its rows as steps)
            static const bool on = [] { const char* e = std::getenv("STRATA_COMMIT_SLOTS"); return !(e && e[0] == '0'); }();
            bool fits = on && !g_no_batch_kv;
            std::vector<std::pair<int, int>> grp_rows;
            for (int t = 0; t < S;) { const int first = t; while (t < S && rows[t] == rows[first]) ++t; grp_rows.emplace_back(first, t - first); }
            std::vector<QsaIndexerLayers> ils(grp_rows.size());
            std::string kerr;
            int nq = 0;
            std::vector<int64_t> mc(grp_rows.size(), -1);   // (seats of different lengths: each group its own)
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", kerr);
                if (!wikn || nq >= QsaIndexerLayers::kMax) { fits = false; break; }
                for (size_t k = 0; k < grp_rows.size() && fits; ++k) {
                    const int row = rows[grp_rows[k].first];
                    const QsaState& st = slots_[(size_t) row]->qsa_states[qi];
                    if (mc[k] >= 0 && st.max_cells != mc[k]) { fits = false; break; }
                    mc[k] = st.max_cells;
                    QsaIndexerLayers& il = ils[k];
                    il.gamma[nq] = (const float*) wikn->data;
                    il.tail_src[nq] = tail_snap_b_ + ((size_t) row * nQ + qi) * TS;
                    il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled; il.block_pos[nq] = st.idx_block_pos; il.key_page[nq] = qsa_key_table(st);
                }
                ++nq;
                ++qi;
            }
            // [claude 12-22] this capture's own error only: `err` is the caller's and may still hold an earlier request's text (a prompt
            // read cancelled between windows left "cancelled"; the next new slot layout then failed here and the engine exited)
            if (!kerr.empty()) { err = kerr; ok = false; fits = false; }
            if (fits && nq > 0) {
                for (size_t k = 0; k < grp_rows.size(); ++k) {
                    const int first = grp_rows[k].first, row = rows[first];
                    const RopeTabAs own(slot_rope_tab_, rope0(row));
                    if (k > 0 || slots_done) strata::kernels::own_dispatch_mark(cs_);
                    native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) (qsa_index * MT + first) * ID, MT * ID, commitb_ + (size_t) row * CB + 2, 1,
                                                           grp_rows[k].second, 0, EPS, ils[k], nq, s, mc[k], rope_scaling(), cs_);
                }
                qsa_slots_done = true;
            }
        }
#endif
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
#if __has_include("strata/core/geometry_selected.hpp")
            if (is_qsa_layer(g, l) && qsa_slots_done) { ++qsa_index; continue; }
#endif
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // STRATA_BATCH_GDN_GROUPS=1: one-row groups (no --batch-mtp proposals) commit their recurrence
                // in one launch for all slots; the conv commits stay per slot
                static const bool gdn_groups_on = [] {
                    const char* v = std::getenv("STRATA_BATCH_GDN_GROUPS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool one_row = S <= 8;
                for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
                strata::kernels::GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
#if __has_include("strata/core/geometry_selected.hpp")
                    if (!slots_done)
                        gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                        (int) C, keep, cs_);
                    if (slots_done && t - first > 1) continue;   // committed above (gdn_commit_slots)
                    if (lazy_commit) continue;                   // [claude 12-24] counted above (gdn_lazy_keep)
#else
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
#endif
                    if (gdn_groups_on && one_row) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib = indexer_of(st);
#if __has_include("strata/core/geometry_selected.hpp")
                    const RopeTabAs own(slot_rope_tab_, rope0(rows[first]));
#endif
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
#if __has_include("strata/core/geometry_selected.hpp")
                if (first > 0) strata::kernels::own_dispatch_mark(cs_);
                else if (qsa_slots_done && slots_done) strata::kernels::own_dispatch_mark(cs_);
#endif
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
#if STRATA_OWN_TAPES
    LaunchList::end();
    if (way == 0) {
        if (!ok) return false;
        const cudaGraphExec_t tk = launch_token();
        if (!od_->adopt(tk, ll, [this](cudaGraphExec_t x) { return graph_nodes_.count(x) != 0; }, why)) {
            static int told = 0;
            if (told++ < 40) std::fprintf(stderr, "strata verify: CUDA%d: this layout's commit needs a HIP graph: %s\n", device_, why.c_str());
            continue;
        }
        cex = tk;
        graph_nodes_[tk] = ll.v.size();
        return true;
    }
#endif
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
#if STRATA_OWN_TAPES
    if (made && own_tapes_on(prof_on_)) {
        if (od_ == nullptr) od_ = new OwnDispatch(device_, cs_);
        od_->observe(cex, std::move(ll));
    }
#endif
    return made;
#if STRATA_OWN_TAPES
    }
    return false;
#endif
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (window_sync() != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) { graph_nodes_.erase(old->second); cudaGraphExecDestroy(old->second); }
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
#if __has_include("strata/core/geometry_selected.hpp")
    lazy_bm_.erase(old_key);
    lazy_multi_bm_.erase(old_key);
#endif
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) { graph_nodes_.erase(commit_old->second); cudaGraphExecDestroy(commit_old->second); }
        commit_bm_.erase(commit_old);
    }
    evicted = true;
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    const OnDevice on_device(device_);   // (serve calls it on the main thread for every stage's verifier)
    if (prelaunched_ != 0 || fl_active_ || b_running_.load(std::memory_order_acquire)) {
        err = "verify: a window is prelaunched or in flight; its graph cannot be dropped";
        return false;
    }
    // a graph exec may not be destroyed while it runs: the stream first (window_sync: behind a pending launch, too)
    if (cs_ != nullptr && window_sync() != cudaSuccess) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
    auto drop = [&](cudaGraphExec_t& e) {
        if (e == nullptr) return;
        graph_nodes_.erase(e);
        (void) cudaGraphExecDestroy(e);
        e = nullptr;
        ++dropped;
    };
    for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t) {
        for (cudaGraphExec_t* e : {&exec_[t], &exec_nr_[t], &exec_l_[t], &exec_nr_l_[t]}) drop(*e);
        launched_[t] = launched_nr_[t] = launched_l_[t] = launched_nr_l_[t] = false;   // a cold first launch again
#if __has_include("strata/core/geometry_selected.hpp")
        for (int a = 0; a < 4; ++a) { drop(hs_alt_[a][t]); hs_alt_lau_[a][t] = false; }   // [claude] q4tp2: the other head mode's too
#endif
    }
    // the batch layouts go in pairs: evict_batch_graph destroys a key's window and commit graph together and looks for the
    // key in exec_bm_ only, so a commit graph left without its window graph could never be evicted
    for (auto& kv : exec_bm_) drop(kv.second);
    for (auto& kv : commit_bm_) drop(kv.second);
    exec_bm_.clear();
    commit_bm_.clear();
    bm_used_.clear();
#if __has_include("strata/core/geometry_selected.hpp")
    lazy_bm_.clear();
    lazy_multi_bm_.clear();
#endif
    (void) cudaGetLastError();
    return true;
}

bool Verifier::set_pcie_off(bool off, std::string* err) {
    if (off == pcie_off_) return true;
    int dropped = 0;
    std::string e;
    if (!drop_window_graphs(dropped, e)) {
        if (err != nullptr) *err = e;
        return false;
    }
    pcie_off_ = off;
    if (dropped > 0)
        std::fprintf(stderr, "strata verify: CUDA%d: the PCIe share path is now %s: %d window graphs dropped, each is captured "
                             "again at its next window (#23)\n", device_, off ? "left out" : "back in", dropped);
    return true;
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
#if __has_include("strata/core/geometry_selected.hpp")
    if (!slots_.empty()) {
        uint64_t f = device_free_bytes();
        int none = 0;   // (a graph the runtime keeps the memory of, for the next one, frees nothing we can see)
        for (bool evicted = true; evicted && f < kGraphFloorBytes && none < 4;) {
            if (!evict_batch_graph(key, evicted, err)) return false;
            const uint64_t now = device_free_bytes();
            none = now > f ? 0 : none + 1;
            f = now;
        }
    }
#endif
    cudaError_t ie = cudaGraphInstantiate(&ex, graph, 0);
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&ex, graph, 0);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    if (ie != cudaSuccess) {
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    size_t nodes = 0;   // #12: launch_threaded compares it with the hardware queue
    if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
    graph_nodes_[ex] = nodes;
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
    if (od_ != nullptr) od_->forget(ex);   // [claude] q4aql: a new exec (maybe at a destroyed one's address)
#endif
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-24] STRATA_WIN_PHASES=1: where the host's part of a tensor-parallel batch window goes (us a window, every 256)
namespace {
struct WinPhases {
    enum { OUT, STAGE_A, STAGE_B, LAUNCH_A, LAUNCH_B, SERVE, SYNC_A, SYNC_B, PICK, N };
    bool on = [] { const char* e = std::getenv("STRATA_WIN_PHASES"); return e && e[0] == '1'; }();
    double us[N] = {}, ple = 0;
    int64_t n = 0;
    std::chrono::steady_clock::time_point last{};
    void at(int k) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double d = std::chrono::duration<double, std::micro>(now - last).count();
        if (last.time_since_epoch().count() != 0 && !(k == OUT && d > 5000.0)) us[k] += d;   // (a prompt read between windows is not counted)
        last = now;
    }
    void end() {
        if (!on || ++n % 256 != 0) return;
        std::fprintf(stderr, "strata window phases, us a window: between %.0f, stage %.0f + %.0f (ngram rows %.0f), launch %.0f + %.0f, serve %.0f, "
                             "wait %.0f + %.0f, picks %.0f\n", us[OUT] / 256, us[STAGE_A] / 256, us[STAGE_B] / 256, ple / 256, us[LAUNCH_A] / 256,
                     us[LAUNCH_B] / 256, us[SERVE] / 256, us[SYNC_A] / 256, us[SYNC_B] / 256, us[PICK] / 256);
        for (double& u : us) u = 0;
        ple = 0;
    }
} g_wph;
}  // namespace
#endif

#if __has_include("strata/core/geometry_selected.hpp")
bool Verifier::prepare_batch(const int* rows, int S, int hbase, const int64_t* pos, std::string& err) {
    bf_ = BatchFail::fatal;   // (until a failure is known to be less)
#else
bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
#endif
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyMaxT rows, or set_handoff_rows' (a stage that hands rows on or takes them)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), max_t_, hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyMaxT)) {
        err = why;
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t)
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
#if __has_include("strata/core/geometry_selected.hpp")
            bf_ = BatchFail::slot;
            bf_slot_ = rows[t];
#endif
            return false;
        }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude 12-22] the top-k kernel of a batch window follows its OWN rows' positions.  It followed the solo session's K/V size
    // (qsa_topk_set_decode_reach): a short prompt read trims that to 64K, and a layout captured after it scanned only the first
    // 135,168 cells of a longer slot - wrong replies for slots past 135K beside newer requests
    b_deep_ = false;
    for (int t = 0; t < S; ++t) b_deep_ = b_deep_ || pos[t] >= kTopkSmallCells;
    // [claude 12-24] a row of n_kv <= width cells selects all of them (block_topk_reg_kernel reads no score then): a window of such rows
    // launches no block scores, and one selection for all its layers (STRATA_MS_FIT_SKIP=0: scores and top-k in every layer)
    static const bool fit_skip = [] { const char* v = std::getenv("STRATA_MS_FIT_SKIP"); return !(v && v[0] == '0'); }();
    b_fit_ = fit_skip;
    { const auto qs = shapes_of(g); for (int t = 0; t < S; ++t) b_fit_ = b_fit_ && pos[t] + 1 <= qs.idx_top_k + qs.idx_block - 1; }
    b_facts_ = kFactsSeed;
    for (int t = 0; t < S; ++t)
        if (t == 0 || rows[t] != rows[t - 1]) b_facts_ = session_facts(b_facts_, *slots_[(size_t) rows[t]]);
#endif
    const auto key = bkey(rows, S, hbase);
    bool evicted = false;
    if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
        !evict_batch_graph(key, evicted, err))
        return false;
    bm_used_[key] = ++bm_tick_;
#if __has_include("strata/core/geometry_selected.hpp")
    // TEST: STRATA_TEST_LAYOUT_FAIL=<n>[,<m>]: the captures n .. m of new layouts on a pair's second card (one card: the card) find no VRAM
    static const std::pair<int, int> no_room = [] {
        const char* e = std::getenv("STRATA_TEST_LAYOUT_FAIL");
        const int a = e ? std::atoi(e) : 0;
        const char* c = e ? std::strchr(e, ',') : nullptr;
        return std::pair<int, int>{a, c ? std::atoi(c + 1) : a};
    }();
    if (no_room.first > 0 && (!tp_ || tpl_.rank == 1)) {
        static int fresh = 0;
        const auto had = exec_bm_.find(key);
        if ((had == exec_bm_.end() || had->second == nullptr) && ++fresh >= no_room.first && fresh <= no_room.second) {
            void* p = nullptr;
            (void) cudaMalloc(&p, (size_t) 1 << 45);   // (leaves the runtime's error set, as a real one does)
            err = "verify: batch instantiate: out of memory (STRATA_TEST_LAYOUT_FAIL)";
            bf_ = BatchFail::layout;
            return false;
        }
    }
    if (!capture_batch(rows, S, hbase, err) || !capture_commit_batch(rows, S, hbase, err)) {
        bf_ = BatchFail::layout;
        if (const auto it = exec_bm_.find(key); it != exec_bm_.end() && it->second == nullptr) {   // nothing was made: no entry that counts as a held layout
            exec_bm_.erase(it);
            bm_used_.erase(key);
            lazy_bm_.erase(key);
            lazy_multi_bm_.erase(key);
        }
        return false;
    }
    return true;
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    using namespace strata::kernels;
    if (!b_prepared_ && !prepare_batch(rows, S, hbase, pos, err)) return false;
    b_prepared_ = false;
    bf_ = BatchFail::fatal;
    const ModelGeometry& g = *g_;
    const auto key = bkey(rows, S, hbase);
#else
    if (!capture_batch(rows, S, hbase, err) || !capture_commit_batch(rows, S, hbase, err)) return false;
#endif
#if __has_include("strata/core/geometry_selected.hpp")
    {   // [claude 12-24] gdn_lazy: this window leaves its slots' updates pending, or needs none pending from the windows before it
        const auto lz = lazy_bm_.find(key);
        const bool lazy = lz != lazy_bm_.end() && lz->second;
        if (window_launched() != cudaSuccess) { err = "verify batch: the window before could not be launched"; return false; }
        const auto lm = lazy_multi_bm_.find(key);
        const bool multi = lazy && lm != lazy_multi_bm_.end() && lm->second;   // a window with drafts: its commit may fill the pending block
        for (int t = 0; t < S; ++t) {
            if (t > 0 && rows[t] == rows[t - 1]) continue;
            SessionState::GdnLazy* const z = slots_[(size_t) rows[t]]->gdn_lazy.get();
            if (z == nullptr) continue;
            // (a one-row step replays one update fewer than a draft window's commit can leave: written back first, on this stream behind that commit)
            if (z->dirty && (!lazy || z->stream != (void*) cs_ || (z->full && !multi))) gdn_settle(*slots_[(size_t) rows[t]], z->stream != (void*) cs_);
            if (!lazy) continue;
            z->stream = (void*) cs_; z->device = device_; z->dirty = true; z->full = z->full || multi;
            const std::shared_ptr<SessionState::GdnLazy>& zp = slots_[(size_t) rows[t]]->gdn_lazy;
            bool known = false;
            for (const auto& w : lazy_seen_) known = known || (!w.owner_before(zp) && !zp.owner_before(w));
            if (!known) lazy_seen_.push_back(zp);
        }
    }
#endif
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
#if __has_include("strata/core/geometry_selected.hpp")
        const int32_t rp = (int32_t) (pos[t] + rope0(rows[t]));   // a rotary position is looked up in the slot's own part of the table
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rp;
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rp;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rp;
#else
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
#endif
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
#if __has_include("strata/core/geometry_selected.hpp")
        if (ple_later_) pl_ple_rows_.assign(ple_rows, ple_rows + (size_t) S * PLE_N_HEADS);   // read once the window runs (run_slot_rows_tp)
        else
#endif
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) {
#if __has_include("strata/core/geometry_selected.hpp")
            bf_ = BatchFail::window;   // (nothing launched; whose row could not be read is not known)
#endif
            return false;
        }
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
#if __has_include("strata/core/geometry_selected.hpp")
    if (rs_on_ && S >= 1 && S <= kRsRows) { ++rs_win_[S]; rs_prev_t_ = 0; }   // [claude 12-23] batch windows count too (their rows were recorded, never reported)
#endif
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err, bool concurrent_read) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
#if __has_include("strata/core/geometry_selected.hpp")
    bf_ = BatchFail::fatal;
#endif
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, 0, tokens, pos, err)) {
#if __has_include("strata/core/geometry_selected.hpp")
        if (lb_ > 0) bf_ = BatchFail::fatal;   // a later stage of a layer split: the stages before it have run this window
#endif
        return false;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    bf_ = BatchFail::fatal;
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;   // [claude 12-19] #871 as run_slot_rows_tp
#endif
    // A prompt upload can hold the driver lock while waiting for this graph.
    // Keep the thread serving host waits out of HIP until the last flag is up.
    const bool serve_only = concurrent_read && !ar_on();
    const cudaError_t le = launch_window(exec_bm_[bkey(rows, S, 0)], nullptr, serve_only);
#if __has_include("strata/core/geometry_selected.hpp")
    if (le == cudaErrorLaunchTimeout) (void) release_gpu_waits(2000);   // [claude 12-24] a queue that stands still (own_dispatch.hpp): the engine leaves
#endif
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    if (!serve_only) (void) window_query();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            _mm_sfence();
            if (!test_hang(windows)) *flag = 1;
        }
        if (!window_end("verify batch: ", err)) return false;
#if __has_include("strata/core/geometry_selected.hpp")
        if (h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // [claude 12-19] #871: never a silent wrong window
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            if (next_ == nullptr && lb_ == 0) bf_ = BatchFail::window;
            return false;
        }
#endif
        cudaStreamSynchronize(copy_);
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
#if __has_include("strata/core/geometry_selected.hpp")
        if (!sample_rows(S, err)) { bf_ = lb_ == 0 ? BatchFail::window : BatchFail::fatal; return false; }
        bf_ = BatchFail::none;
#else
        if (!sample_rows(S, err)) return false;
#endif
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            _mm_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = serve_only ? launcher_->query() : window_query();
                if (q != cudaErrorNotReady && (!serve_only || q != cudaSuccess) && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    if (!window_end("verify batch: ", err)) return false;
    cudaStreamSynchronize(copy_);
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
#if __has_include("strata/core/geometry_selected.hpp")
    if (!sample_rows(S, err)) { bf_ = lb_ == 0 ? BatchFail::window : BatchFail::fatal; return false; }
    bf_ = BatchFail::none;
#else
    if (!sample_rows(S, err)) return false;
#endif
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-15] TP batch: a batch window on the tensor-parallel pair (rank 0 drives).  Each card has its slot sessions
// (init_slots on both); both capture the layout's graphs (stage_batch), take one epoch, launch, and are served as run_tp
// serves them (one group); the head card's picks, each row's own sampling on its whole-head logits.
bool Verifier::run_slot_rows_tp(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                                void* user, int32_t* out, std::string& err) {
    using namespace strata::kernels;
    Verifier* v[2] = {this, tp_peer_};
    bf_ = BatchFail::fatal;
    if (!tp_ || tp_peer_ == nullptr) { err = "verify: run_slot_rows_tp without a tensor-parallel pair"; return false; }
    if (tp_head_ == tp_peer_->tp_head_) { err = "verify: exactly one tensor-parallel card runs the head"; return false; }
    {   // [claude 12-15] the split head (each card half the vocabulary, the picks merged - run_tp's greedy form) when every row of
        // the window is greedy; the whole head on the head card when a row samples (sample_rows reads its logits there).
        // STRATA_TPB_HEAD_SPLIT=0: always the whole head (before)
        static const bool hsb = [] { const char* e = std::getenv("STRATA_TPB_HEAD_SPLIT"); return !(e && e[0] == '0'); }();
        const Verifier* hh = tp_head_ ? this : tp_peer_;
        bool want = hsb && hs_avail_ && tp_peer_->hs_avail_;
        for (int t = 0; want && t < S; ++t) {
            if (hh->slot_draws(rows[t])) want = false;
        }
        for (Verifier* x : v)
            if (x->hs_avail_ && x->hs_mode_ != want) x->tp_hs_mode(want);
    }
    g_wph.at(WinPhases::OUT);
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    // [claude 12-24] the n-gram rows are read from the table after the launch, once for both cards: layer 1 waits for them at
    // the PLE flag, and layer 0 runs meanwhile.  Before, both cards idled through two equal reads (267 us a 16-row window on a
    // 9950X3D).  STRATA_PLE_LATE=0: before the launch, a read a card
    static const bool late_on = [] { const char* e = std::getenv("STRATA_PLE_LATE"); return !(e && e[0] == '0'); }();
    const auto has_ple = [](const Verifier* x) { return x->ss_->ple.ready() && x->ple_stage(); };
    const bool ple_later = late_on && has_ple(v[0]) && has_ple(v[1]);
    // [claude 12-24] both cards' checks and graphs before either stages: a layout the second card has no room for leaves the first as it was
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
        x->b_prepared_ = false;
        if (!x->prepare_batch(rows, S, 0, pos, err)) { bf_ = x->bf_; bf_slot_ = x->bf_slot_; return false; }
    }
    for (Verifier* x : v) x->b_prepared_ = true;
    std::string lost;   // why this window's rows cannot be used, once it has run to its end on both cards
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
        (void) tp_xtrace_buf(x->device_);
        x->ple_later_ = ple_later;
        const bool staged = x->stage_batch(rows, S, 0, tokens, pos, err);
        x->ple_later_ = false;
        if (!staged) { bf_ = x->bf_; for (Verifier* y : v) y->b_prepared_ = false; return false; }
        g_wph.at(x == v[0] ? WinPhases::STAGE_A : WinPhases::STAGE_B);
    }
    if (tp_epoch_ > 0xF0000000u) {
        for (Verifier* x : v) {
            if (x->tpl_.flag_h != nullptr) *(volatile uint32_t*) x->tpl_.flag_h = 0;
            else if (x->tpl_.flag_dev >= 0) tp_flag_store(nullptr, x->tpl_.flag, x->tpl_.flag_dev, 0, nullptr);
            *(volatile uint32_t*) x->h_ple_flag_ = 0;
        }
        tp_epoch_ = 0;
    }
    tp_epoch_ += 256;
    for (Verifier* x : v) {
        x->tp_epoch_ = tp_epoch_;
        *(volatile uint32_t*) x->h_tp_epoch_ = tp_epoch_;
        if (x->trace_h_ != nullptr) std::memset(x->trace_h_, 0, x->trace_n_ * 8);
        if (x->ar_on() && x->h_plan_err_ != nullptr) *(volatile uint32_t*) x->h_plan_err_ = 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    for (Verifier* x : v)   // each card gathered its rows' PLE inputs (stage_batch): both PLE waits open
        if (!ple_later && has_ple(x) && !test_hang(windows)) *(volatile uint32_t*) x->h_ple_flag_ = tp_epoch_ + 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    _mm_sfence();
    for (Verifier* x : v)
        if (x->adapt_gate_ != nullptr && x->adapt_gate_->active.load(std::memory_order_acquire) && x->ar_on() &&
            !x->adapt_gate_wait((int32_t) g_->n_layers, err))
            return false;
    {
        const Clock::time_point tl = Clock::now();
        for (Verifier* x : v) {
            const OnDevice on(x->device_);
            const cudaError_t le = x->launch_window(x->exec_bm_[x->bkey(rows, S, 0)]);
            if (le != cudaSuccess) {
                err = std::string("verify: TP batch launch: ") + cudaGetErrorString(le);
                for (Verifier* y : v) (void) y->release_gpu_waits(5000);   // (both: a queue that stands still is this card's own)
                return false;
            }
            (void) x->window_query();
            g_wph.at(x == v[0] ? WinPhases::LAUNCH_A : WinPhases::LAUNCH_B);
        }
        ms_launch += ms_since(tl);
    }
    if (ple_later) {
        const Clock::time_point tg = Clock::now();
        static int no_ple = [] { const char* e = std::getenv("STRATA_TEST_PLE_FAIL"); return e ? std::atoi(e) : 0; }();   // TEST: the n-th window's read fails
        const bool fail_ple = no_ple > 0 && --no_ple == 0;
        if (fail_ple) lost = "the n-gram table could not be read (STRATA_TEST_PLE_FAIL)";
        if (fail_ple || !v[0]->ss_->ple.table->gather_batch(v[0]->pl_ple_rows_.data(), (size_t) S, v[0]->h_ple_, lost)) {
            // [claude 12-24] both cards wait for the rows: zeros let the window run to its end, and it is not used (letting the waits go for good
            // ended the engine)
            if (lost.empty()) lost = "the n-gram table could not be read";
            std::memset(v[0]->h_ple_, 0, (size_t) S * PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float));
        }
        std::memcpy(v[1]->h_ple_, v[0]->h_ple_, (size_t) S * PLE_N_HEADS * PLE_HEAD_DIM * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (!test_hang(windows))
            for (Verifier* x : v) *(volatile uint32_t*) x->h_ple_flag_ = tp_epoch_ + 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        g_wph.ple += ms_since(tg) * 1000.0;
    }
    Verifier* first = tp_lb_ <= tp_peer_->tp_lb_ ? this : tp_peer_;
    Verifier* second = first == this ? tp_peer_ : this;
    first->serve_one_group_ = second->serve_one_group_ = true;
    const bool served = first->serve_rings(S, pool, user, false, nullptr, nullptr, err) &&
                        second->serve_rings(S, pool, user, false, nullptr, nullptr, err);
    first->serve_one_group_ = second->serve_one_group_ = false;
    if (!served) {
        for (Verifier* x : v) (void) x->release_gpu_waits(5000);
        return false;
    }
    g_wph.at(WinPhases::SERVE);
    for (Verifier* x : v) {
        const OnDevice on(x->device_);
        const bool ended = x->window_end("verify TP batch: ", err, x == v[0] ? v[1] : v[0]);
        g_wph.at(x == v[0] ? WinPhases::SYNC_A : WinPhases::SYNC_B);
        if (!ended) return false;
        if (x->ar_on() && x->h_plan_err_ != nullptr && *(volatile uint32_t*) x->h_plan_err_ != 0) {
            *(volatile uint32_t*) x->h_plan_err_ = 0;
            lost = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        }
        {   // TEST: STRATA_TEST_WINDOW_LOST=<n>: the n-th window meets such an expert
            static int lose = [] { const char* e = std::getenv("STRATA_TEST_WINDOW_LOST"); return e ? std::atoi(e) : 0; }();
            if (x == v[1] && lose > 0 && --lose == 0) lost = "verify: an expert is not in VRAM (STRATA_TEST_WINDOW_LOST)";
        }
        cudaStreamSynchronize(x->copy_);
        x->copy_used_ = false;
        if (x->prof_on_) x->collect_profile();
        tp_xtrace_dump(x->device_, S);   // [claude 12-19] STRATA_TP_XTRACE for batch windows too (nothing when unset)
        ++x->windows;
    }
    if (!lost.empty()) { err = lost; bf_ = BatchFail::window; return false; }   // (after both cards' ends: it returned before the second one's)
    Verifier* h = tp_head_ ? this : tp_peer_;
    const OnDevice on_h(h->device_);
    if (!h->sample_rows(S, err)) { bf_ = BatchFail::window; return false; }
    bf_ = BatchFail::none;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h->h_out_)[t];
    h->note_nonfinite(S, h->last_pos_b_);
    g_wph.at(WinPhases::PICK);
    g_wph.end();
    progress_at("decode");
    progress_beat();
    return true;
}
#endif

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!batch_self_commits(last_rows_, S)) {   // (else the window has kept its rows)
        const cudaError_t le = commit_launch(commit_bm_[bkey(last_rows_, S, row_base_)]);
#if __has_include("strata/core/geometry_selected.hpp")
        if (le == cudaErrorLaunchTimeout) (void) release_gpu_waits(2000);
#endif
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude 12-15] the batch commit runs on behind the host's emit and the slots' drafts (they read the window's
        // taps / tokens, not the committed state); the next window is ordered after it on this stream, and every reader of a
        // slot's state waits first (wait_commit: the batch step, the slot copies).  STRATA_BATCH_COMMIT_SYNC=1: as before.
        static const bool bsync = [] { const char* e = std::getenv("STRATA_BATCH_COMMIT_SYNC"); return e && e[0] == '1'; }();
        // [claude 12-15] plan step 2 (first part): a TP pair's batch commit too - each card's on its own stream, the next window
        // ordered behind it there; wait_commit (rank 0) waits for both.  STRATA_TPB_COMMIT_SYNC=1: synchronous as before
        static const bool tpb_sync = [] { const char* e = std::getenv("STRATA_TPB_COMMIT_SYNC"); return e && e[0] == '1'; }();
        if (!bsync && ((g_commit_async && next_ == nullptr && !tp_) || (tp_ && g_commit_async_tp && !tpb_sync))) {
            const cudaError_t sl = window_launched();
            if (sl != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(sl); return false; }
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: batch commit event: ") + cudaGetErrorString(re); return false; }
            commit_pending_ = true;
        } else
#endif
        {
        const cudaError_t se = window_sync();
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
        }
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::sample_rows(int S, std::string& err) {
    bool any = false;
#if __has_include("strata/core/geometry_selected.hpp")
    // STRATA_SAMPLE_TIMING=1: the window's end waited for first (its cost apart), then the launches and the picks
    static const bool timing = std::getenv("STRATA_SAMPLE_TIMING") != nullptr;
    static double t_wait = 0, t_launch = 0, t_sync = 0; static int64_t t_n = 0, t_joint = 0;
    const auto ts0 = Clock::now();
    if (timing && window_sync() != cudaSuccess) { err = "verify batch: the window failed"; return false; }
    const auto ts1 = Clock::now();
#endif
    for (int t = 0; t < S; ++t) {
        strata::kernels::SamplerParams sp = slot_sp_[(size_t) last_rows_[t]];
#if __has_include("strata/core/geometry_selected.hpp")
        if (!slot_draws(last_rows_[t])) continue;
        // [claude 12-23] neighbouring rows that sample go in one launch (STRATA_SAMPLE_ROWS=0: row by row);
        // 16 streams at temperature 0.6 spent 1.5 ms a window on 32 launches
        static const bool together = [] { const char* e = std::getenv("STRATA_SAMPLE_ROWS"); return !(e && e[0] == '0'); }();
        if (together) {
            strata::kernels::SamplerParams rp[strata::kernels::kVerifyMaxT];
            const int* rh[strata::kernels::kVerifyMaxT] = {};
            int rl[strata::kernels::kVerifyMaxT] = {};
            int n = 0;
            for (; t + n < S && n < strata::kernels::kVerifyMaxT; ++n) {
                const int r = last_rows_[t + n];
                rp[n] = slot_sp_[(size_t) r];
                if (!slot_draws(r) || rp[n].greedy || rp[n].temperature <= 0.0f || rp[n].top_k != rp[0].top_k) break;
                rp[n].counter = (uint64_t) last_pos_b_[t + n];
                if ((size_t) r < slot_hist_.size() && slot_hist_[(size_t) r].h > 0) {
                    int j = 0;   // the row's place among its slot's rows
                    while (j < t + n && last_rows_[t + n - j - 1] == r) ++j;
                    rl[n] = slot_hist_[(size_t) r].h;
                    rh[n] = slot_hist_[(size_t) r].rows + (size_t) j * (size_t) rl[n];
                } else rp[n].penalty_last_n = 0;
            }
            if (n > 1 && strata::kernels::sample_tokens_rows(head_logits_ + (size_t) t * (size_t) n_vocab_, n, (int) n_vocab_, rp, rh, rl, m_out_ + t, cs_)) {
                any = true;
                ++t_joint;
                t += n - 1;
                continue;
            }
        }
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
        if (const SlotHist hs = (size_t) last_rows_[t] < slot_hist_.size() ? slot_hist_[(size_t) last_rows_[t]] : SlotHist{}; hs.h > 0) {
            int j = 0;   // the row's place among its slot's rows
            while (j < t && last_rows_[t - j - 1] == last_rows_[t]) ++j;
            strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hs.rows + (size_t) j * (size_t) hs.h,
                                           hs.h, sp, m_out_ + t, cs_);
            any = true;
            continue;
        }
#else
        if (sp.greedy || sp.temperature <= 0.0f) continue;
        sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
#endif
        sp.penalty_last_n = 0;
        strata::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, nullptr, 0, sp,
                                       m_out_ + t, cs_);
        any = true;
    }
#if __has_include("strata/core/geometry_selected.hpp")
    const auto ts2 = Clock::now();
#endif
    if (any && window_sync() != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
#if __has_include("strata/core/geometry_selected.hpp")
    if (timing && any) {
        const auto us = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        t_wait += us(ts0, ts1); t_launch += us(ts1, ts2); t_sync += us(ts2, Clock::now());
        if (++t_n % 256 == 0) {
            std::fprintf(stderr, "strata batch sampling: %lld windows (%lld joint launches), ms a window: wait for the window %.3f, launches %.3f, picks %.3f\n",
                         (long long) t_n, (long long) t_joint, t_wait / 256, t_launch / 256, t_sync / 256);
            t_wait = t_launch = t_sync = 0;
        }
    }
#endif
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
#if __has_include("strata/core/geometry_selected.hpp")
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;   // [claude 12-25] as run_slot_rows; batch_poll reads it
#endif
    // The commit behind this window keeps every row: its record.  Written here only: elsewhere commit_slot_prefixes writes the window's own once its
    // results are known.  Staging wrote it for every window, while the commit of the window before - asynchronous, and behind the drafts' round -
    // could still have to read it: a late card would have kept rejected rows at the next window's positions [claude 12-25, review 4]
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S; ++t) {
        int32_t* c = h_commitb_ + (size_t) rows[t] * CB;
        c[0] = 1;
        c[1] = 0;
        c[2] = (int32_t) pos[t];
        for (int64_t j = 1; j < max_t_; ++j) c[2 + j] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // (#12: both on the launcher; the commit right behind the window: every row is kept - unless the window kept them itself)
    cudaError_t le = launch_window(exec_bm_[bkey(rows, S, base)],
                                   batch_self_commits(rows, S) ? nullptr : commit_bm_[bkey(rows, S, base)]);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) window_query();
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (!test_hang(windows)) *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = window_query();
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = window_query();
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = window_query();
    if (q == cudaErrorNotReady) {
#if __has_include("strata/core/geometry_selected.hpp")
        // [claude 12-25] every layer is served (or none rings): the window's own end was waited for without a bound
        if (std::chrono::duration<double>(Clock::now() - last_ring()).count() > gpu_stall_s()) {
            err = "verify batch: the window did not end within " + std::to_string((int) gpu_stall_s()) + " s" + released_note(release_gpu_waits(2000));
            b_running_ = false;
            return -1;
        }
#endif
        return 0;
    }
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
#if __has_include("strata/core/geometry_selected.hpp")
    if (ar_on() && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // [claude 12-25] never a silent wrong window
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify batch: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        b_running_ = false;
        return -1;
    }
#endif
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    const volatile uint32_t* f = h_nf_;
    for (int t = 0; t < T && t < strata::kernels::kVerifyMaxT; ++t)
        for (int b = 0; b < strata::kernels::kNonfiniteBlocks; ++b)
            if (f[t * strata::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

#if __has_include("strata/core/geometry_selected.hpp")
int64_t Verifier::copy_fresh_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_fresh_logits(t, host);
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return 0;
    const int64_t stride = tp_ && tp_head_row0_ > 0 ? tp_head_row0_ : (int64_t) n_vocab_;       // the last window's layout
    const int64_t n = hs_avail_ && hs_row0_ > 0 ? hs_row0_ : stride;
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) stride, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess ? n : 0;
}
#endif

bool Verifier::copy_whole_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_whole_logits(t, host);   // the head card
    if (!(tp_ && tp_head_ && tp_head_row0_ > 0)) return copy_logits(t, host);
    const Verifier* o = tp_peer_;
    if (o == nullptr || o->tp_head_half_ == nullptr || o->head_logits_ == nullptr || head_logits_ == nullptr || t < 0) return false;
    const size_t lo = (size_t) tp_head_row0_, hi = (size_t) o->tp_head_half_->rows();
    if (lo + hi != (size_t) n_vocab_) return false;
    { const OnDevice on(device_);
      if (cudaMemcpy(host, head_logits_ + (size_t) t * lo, lo * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false; }
    const OnDevice on(o->device_);
    return cudaMemcpy(host + lo, o->head_logits_ + (size_t) t * hi, hi * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture(T, err)) return false;
    // [claude] N2: STRATA_TOPK_SPLIT_MIN's long twins (exec_l_, the ones pl_launch runs past the threshold) are captured
    // here too, while nothing is in flight - captured on first use inside the pipelined loop (the other stage's window
    // and this verifier's previous work in flight) the capture failed now and then ("operation failed due to a previous
    // error during capture") and the request with it.  STRATA_TOPK_SPLIT_EAGER=0: on first use as before
    {
        static const int64_t split_min = [] { const char* v = std::getenv("STRATA_TOPK_SPLIT_MIN"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
        static const bool eager = [] { const char* v = std::getenv("STRATA_TOPK_SPLIT_EAGER"); return v == nullptr || std::atoi(v) != 0; }();
        if (split_min > 0 && eager && eager_long_) {
            const bool long_was = long_, ar_was = ar_off_;
            long_ = true;
            ar_off_ = false;
            bool ok = true;
            for (int T = 1; ok && T <= max_t_; ++T) ok = capture(T, err);
            long_ = long_was;
            ar_off_ = ar_was;
            if (!ok) return false;
        }
    }
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    {   // [claude] STRATA_TOPK_SPLIT_MIN: the pipelined windows run exec_ (never the doorbell variant); its long twin on first use.
        // #23: capture() is a no-op when the graph is there, so this also captures again a graph drop_window_graphs destroyed.
        const bool ar_was = ar_off_;
        ar_off_ = false;
        refresh_long(pos0);
        const bool ok_l = capture(T, err);
        ar_off_ = ar_was;
        if (!ok_l) return false;
    }
    if ((long_ ? exec_l_[T] : exec_[T]) == nullptr) {
        err = "verify: pipelined window not prepared (capture)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    const cudaError_t le = launch_window(long_ ? exec_l_[T] : exec_[T]);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    {   // (#12: behind the launch, on its thread while it is pending)
        cudaStream_t cs = cs_;
        cudaEvent_t ev = ev_done_;
        void* pin = prof_pin_;
        const void* src = prof_;
        const size_t nb = prof_h_.size() * 8;
        const bool prof = fl_prof_;
        if (stream_op([=] {
                if (prof) (void) cudaMemcpyAsync(pin, src, nb, cudaMemcpyDeviceToHost, cs);
                return cudaEventRecord(ev, cs);
            }) != cudaSuccess) { err = "verify: event record failed"; return false; }
    }
    (void) window_query();   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = (launch_pending() ? cudaErrorNotReady : cudaEventQuery(ev_done_));
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) window_query();
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (h_pf_ != nullptr && l + 1 < le_) {   // STRATA_TEST_L3_PF: the next layer's prediction, for after this layer
            RoutePrefetch& rq = route_prefetch();
            rq.ids = h_pf_ + ((size_t) (l + 1) * max_t_ + tb) * kRouteProbeP;
            rq.ready = h_pfr_ + (size_t) (l + 1) * max_t_ + tb;
            rq.n_tok = n;
            rq.layer = l + 1;
        }
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        _mm_sfence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = (launch_pending() ? cudaErrorNotReady : cudaEventQuery(ev_done_));
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) window_query(); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (window_sync() != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    if (h_mk_stall_ != nullptr && *(volatile unsigned*) h_mk_stall_ != 0) {
        err = "verify: STRATA_MEGAKERNEL: a phase of the persistent kernel never completed";
        *(volatile unsigned*) h_mk_stall_ = 0;   // [claude] review M7: reported, not sticky
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        const Clock::time_point w0 = Clock::now();
        for (uint32_t looks = 0; (q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady; _mm_pause())
            if ((++looks & 1023u) == 0 && Clock::now() - w0 > std::chrono::seconds(20)) {
                err = "verify: the commit before did not end within 20 s" + released_note(release_gpu_waits(2000));
                return false;
            }
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = commit_launch(commit_exec_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    {
        cudaEvent_t ev = ev_commit_;
        cudaStream_t cs = cs_;
        if (stream_op([ev, cs] { return cudaEventRecord(ev, cs); }) != cudaSuccess) { err = "verify: event record failed"; return false; }
    }
    (void) window_query();
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4tp2: finish_head's full-logits case (a sampled or penalized request, a logit bias) wants the whole head in the window
bool Verifier::tp_hs_wants_split() const {
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    return !(head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr));
}

// the window graphs of the other head mode come in, this mode's are kept aside (both cards switch together: run_tp)
void Verifier::tp_hs_mode(bool split) {
    if (split == hs_mode_ || !hs_avail_) return;
    cudaGraphExec_t* sets[4] = {exec_, exec_nr_, exec_l_, exec_nr_l_};
    bool* laus[4] = {launched_, launched_nr_, launched_l_, launched_nr_l_};
    for (int a = 0; a < 4; ++a)
        for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t) {
            std::swap(sets[a][t], hs_alt_[a][t]);
            std::swap(laus[a][t], hs_alt_lau_[a][t]);
        }
    hs_mode_ = split;
    tp_head_half_ = split ? hs_half_ : nullptr;
    tp_head_row0_ = split ? hs_row0_ : 0;
}

void Verifier::hs_drop_alt() {
    for (int a = 0; a < 4; ++a)
        for (int t = 0; t <= strata::kernels::kVerifyMaxT; ++t) {
            if (hs_alt_[a][t] != nullptr) { graph_nodes_.erase(hs_alt_[a][t]); (void) cudaGraphExecDestroy(hs_alt_[a][t]); hs_alt_[a][t] = nullptr; }
            hs_alt_lau_[a][t] = false;
        }
}
#endif

}  // namespace strata::core
