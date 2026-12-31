// include/strata/core/own_dispatch.hpp - [claude] q4aql-20261207: "own-packet" decode dispatch (B2) for the verify window.
//
// Compiled only into a selected-geometry build (verify.cpp includes it under __has_include(geometry_selected.hpp)); the
// Flash-Next shape never sees it.  HIP only.
//
// What it does.  A verify window graph is instantiated once and replayed with fixed kernel arguments.  hipGraphLaunch
// submits each kernel node as an AQL packet with barrier bit 1, acquire AGENT and release AGENT; the command processor's
// agent acquire (L0 / GL1 / scalar-cache invalidation after the predecessor's end-of-pipe) costs ~0.8 us per kernel
// boundary on gfx1100 (aqlreal-REPORT).  The kernels of the window carry an in-kernel agent acquire instead
// (STRATA_KACQ(), strata/kernels/kacq.cuh: every wave invalidates its CU's L0, the GL1 and the scalar cache), so the
// packets can drop theirs: bitwise the same results.  The kernel runs the invalidation only when its arguments carry
// STRATA_KACQ_MAGIC at byte 24 of the hidden argument block, which only our own argument copies do (build()): prefill
// and every hipGraphLaunch keep the packet acquire and skip the in-kernel one.
//
//   capture  the 2nd and 3rd launch of a window exec go through hipGraphLaunch inline; the packets HIP writes into the
//            stream's own HSA queue are copied (write index before / after the call).  Both copies must agree packet for
//            packet (kernel object, dims, segment sizes, kernarg bytes), count exactly the graph's nodes as kernel
//            packets, and end in barrier-AND packets without dependencies - else the exec stays on hipGraphLaunch.
//            The kernel arguments are copied into one VRAM buffer of our own (HIP's graph kernarg memory is not used).
//   replay   from then on the window's packets are written into the SAME HSA queue HIP uses for the stream (found once
//            by a probe kernel reading its queue pointer), so no extra hardware queue competes with HIP's (an extra
//            user queue was hit by 1-2.6 ms over-subscription stalls in the harness).  Per packet:
//              - barrier bit 1, but on a packet marked by own_dispatch_mark (own_dispatch_mark.hpp);
//              - acquire NONE when the kernel's code begins with the in-kernel acquire (checked by reading the first
//                instructions of its code: buffer_gl1_inv, buffer_gl0_inv, s_gl1_inv, s_dcache_inv), else AGENT as HIP
//                had it (blit kernels, any kernel without the prologue); the magic goes into such a kernel's arguments;
//              - the first packet acquires SYSTEM (host-written inputs), the last releases SYSTEM and decrements our
//                completion signal;
//              - release AGENT elsewhere (as HIP).
//            Then hipStreamWaitValue64 on that signal's value: a HIP-tracked operation behind the window, so
//            cudaStreamQuery / cudaStreamSynchronize / events on the stream see the window exactly as before.
//   memory   host-written flags the window waits on are mapped pinned memory read with volatile loads and system fences
//            in the kernels (unchanged); kernel arguments are written once at capture through hipMemcpy (no per-window
//            BAR writes, so no HDP flush is needed per window); peer-written TP inboxes are covered by the kernels'
//            own system-scope acquires (tp_tail.cuh), as with HIP's agent-scope packets today.
//
// STRATA_OWN_DISPATCH=0: every window through hipGraphLaunch (the prologue stays compiled in; it reads one argument and skips).  STRATA_OWN_DISPATCH_LOG=1:
// one line per captured exec, and the names of the kernels that keep the packet acquire.
#pragma once

#if defined(STRATA_USE_HIP) && !defined(_WIN32)

#include <cuda_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa_ven_amd_loader.h>
#include "strata/kernels/kacq.cuh"   // STRATA_KACQ_MAGIC
#include "strata/kernels/own_dispatch_mark.hpp"
#include "strata/core/launch_list.hpp"
#include "strata/core/bounded_wait.hpp"
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
// verify_kernels.cu (selected-geometry builds): one wave writes its queue pointer and dispatch packet address to out[0..1]
void own_dispatch_probe(unsigned long long* out, cudaStream_t stream);
}

namespace strata::core {

inline bool own_dispatch_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_OWN_DISPATCH"); return v == nullptr || v[0] != '0'; }();
    return on;
}
inline bool own_dispatch_log() {
    static const bool on = [] { const char* v = std::getenv("STRATA_OWN_DISPATCH_LOG"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// Re-probe `stream_` when ROCm dynamic graph queue collision resolution migrates `stream_` off `q_`.
inline bool own_dispatch_reprobe_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_OWN_DISPATCH_REPROBE"); return v == nullptr || v[0] != '0'; }();
    return on;
}

// [claude 12-24] STRATA_OWN_DISPATCH_PROF=PREFIX: every packet of a replayed window carries a signal of its own, whose start / end stamps
// the packet processor writes; after 200 windows of one graph the per-packet means go to PREFIX.cardN.gM.csv (index, kernel, grid, group,
// us running, us since the packet before ended).  No stamp kernels: the window's own launches, with one more end-of-pipe write each.
inline const char* own_dispatch_prof() {
    static const char* const p = [] { const char* v = std::getenv("STRATA_OWN_DISPATCH_PROF"); return v != nullptr && v[0] != 0 ? v : nullptr; }();
    return p;
}

// ROCr's API, taken from the copy HIP already loaded (the executable does not link libhsa-runtime64 itself)
struct OwnDispatchHsa {
    uint64_t (*add_write_index)(const hsa_queue_t*, uint64_t) = nullptr;
    uint64_t (*load_write_index)(const hsa_queue_t*) = nullptr;
    uint64_t (*load_read_index)(const hsa_queue_t*) = nullptr;
    void (*store_doorbell)(hsa_signal_t, hsa_signal_value_t) = nullptr;
    hsa_status_t (*memory_copy)(void*, const void*, size_t) = nullptr;
    hsa_status_t (*ext_table)(uint16_t, uint16_t, size_t, void*) = nullptr;
    bool ok = false;
    static const OwnDispatchHsa& get() {
        static const OwnDispatchHsa h = [] {
            OwnDispatchHsa r;
            void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (lib == nullptr) return r;
            r.add_write_index = (uint64_t (*)(const hsa_queue_t*, uint64_t)) dlsym(lib, "hsa_queue_add_write_index_scacq_screl");
            r.load_write_index = (uint64_t (*)(const hsa_queue_t*)) dlsym(lib, "hsa_queue_load_write_index_scacquire");
            r.load_read_index = (uint64_t (*)(const hsa_queue_t*)) dlsym(lib, "hsa_queue_load_read_index_scacquire");
            r.store_doorbell = (void (*)(hsa_signal_t, hsa_signal_value_t)) dlsym(lib, "hsa_signal_store_screlease");
            r.memory_copy = (hsa_status_t (*)(void*, const void*, size_t)) dlsym(lib, "hsa_memory_copy");
            r.ext_table = (hsa_status_t (*)(uint16_t, uint16_t, size_t, void*)) dlsym(lib, "hsa_system_get_major_extension_table");
            r.ok = r.add_write_index && r.load_write_index && r.load_read_index && r.store_doorbell && r.memory_copy;
            return r;
        }();
        return h;
    }
};

class OwnDispatch {
public:
    OwnDispatch(int device, cudaStream_t stream) : device_(device), stream_(stream) { std::lock_guard<std::mutex> lk(all_mu()); all().push_back(this); }
    OwnDispatch(const OwnDispatch&) = delete;
    OwnDispatch& operator=(const OwnDispatch&) = delete;
    ~OwnDispatch() {   // (the verifier synchronized its stream first)
        { std::lock_guard<std::mutex> lk(all_mu()); all().erase(std::remove(all().begin(), all().end(), this), all().end()); }
        if (probe_ != nullptr && stream_ != nullptr && (reprobe_pending_ || ((volatile unsigned long long*) probe_)[2] != 1))
            (void) cudaStreamSynchronize(stream_);
        for (char* p : slabs_) (void) cudaFree(p);
        if (sig_ != nullptr) (void) cudaFree(sig_);
        if (probe_ != nullptr) (void) cudaFreeHost(probe_);
        for (void* p : stages_) (void) cudaFreeHost(p);
    }

    // Launches `graph` via HIP while watching whether `stream_` migrated off `q_`.
    // When ROCm 10.2 reassigns `stream_` to another HSA queue during hipGraphLaunch, `q_`'s write index does not
    // advance; an async probe is queued behind the launch so the next call refreshes `q_` without ever blocking here.
    cudaError_t launch_watched(cudaGraphExec_t graph) {
        (void) consume_probe();
        hsa_queue_t* const q = cur_q();
        if (!own_dispatch_reprobe_enabled() || broken_ || q == nullptr || reprobe_pending_)
            return cudaGraphLaunch(graph, stream_);
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        const uint64_t w0 = h.load_write_index(q);
        const cudaError_t err = cudaGraphLaunch(graph, stream_);
        const uint64_t w1 = h.load_write_index(q);
        if (err == cudaSuccess && w1 == w0) (void) schedule_reprobe();
        return err;
    }

    // Launches `graph` (a verify window exec with `nodes` graph nodes) on the stream.  Returns false when the caller must
    // launch it itself (the normal path: not captured yet, or not capturable); true when it was launched here (own
    // packets, or a capturing hipGraphLaunch) with `err` its result.  `alive(x)`: is exec x still instantiated
    // (tapes of destroyed execs are dropped).
    bool launch(cudaGraphExec_t graph, size_t nodes, cudaError_t& err, const std::function<bool(cudaGraphExec_t)>& alive) {
        if (nodes == 0) nodes = noted(graph);
        if (broken_ || nodes == 0) return false;
        if (!consume_probe()) return false;   // async queue re-probe still in flight on stream_
        Tape& t = tapes_[graph];
        if (t.dead) {
            if (own_dispatch_reprobe_enabled() && cur_q() != nullptr) {
                err = launch_watched(graph);
                return true;
            }
            return false;
        }
        if (t.ready) return replay(t, err);
        ++t.launches;
        if (!setup()) return false;
        if (t.launches < kFirstCapture) {   // [claude 12-24] its kernels are learned from the first launch on (learn() checks every packet against the list)
            if (seen_.count(graph) == 0) {
                if (!own_dispatch_reprobe_enabled()) return false;
                err = launch_watched(graph);
                return true;
            }
            Tape one;
            const SnapRes sr = snap(graph, one.cap, err);
            const int nk = sr == SnapRes::Ok && err == cudaSuccess ? kernel_prefix(one.cap) : -1;
            if (nk > 0 && (size_t) nk == nodes) {
                one.cap.resize((size_t) nk);
                if (snap_args(one.cap, one.cap_args)) learn(graph, one);
            }
            return true;   // launched
        }
        prune(graph, alive);
        return capture(graph, t, nodes, err);
    }
    // the node count of an exec instantiated outside the verifier's table (the DFlash2 round graphs): launch(graph, 0, ..)
    // looks it up; noting an exec also forgets any old tape at that address
    void note(cudaGraphExec_t graph, size_t nodes) {
        forget(graph);
        nodes_[graph] = nodes;
    }
    size_t noted(cudaGraphExec_t graph) const {
        auto it = nodes_.find(graph);
        return it == nodes_.end() ? 0 : it->second;
    }
    // a new exec instantiated at `graph` (an address may be reused): its old tape is invalid
    void forget(cudaGraphExec_t graph) {
        seen_.erase(graph);
        auto it = tapes_.find(graph);
        if (it == tapes_.end()) return;
        retire(it->second);
        tapes_.erase(it);
    }

    // [claude 12-24] tapes without a HIP graph (launch_list.hpp).  Every launch of a window is: a kernel object, segment sizes and hidden
    // arguments that belong to the kernel and the card, and blocks, group and explicit arguments that belong to the launch.  The first
    // part is learned from the packets HIP writes for a captured graph whose launches were listed as they were recorded (observe()):
    // paired in order, accepted only where the explicit arguments agree byte for byte.  Each later sight of a kernel checks the rule
    // for the hidden block against HIP's own bytes; a kernel that once disagrees is never used.
    void observe(cudaGraphExec_t graph, LaunchList&& l) {
        if (l.foreign == nullptr) seen_[graph] = std::move(l);
    }
    // `l` as the tape of `token`.  False: the caller captures a graph (why: a kernel not learned yet, no queue yet, ...)
    bool adopt(cudaGraphExec_t token, const LaunchList& l, const std::function<bool(cudaGraphExec_t)>& alive, std::string& why) {
        if (l.foreign != nullptr) { why = l.foreign; return false; }
        if (!consume_probe()) { why = "the queue is re-probing"; return false; }
        hsa_queue_t* const q = cur_q();
        if (broken_ || q == nullptr || l.v.empty()) { why = "the queue is not known yet"; return false; }
        if (l.v.size() + 64 > q->size) { why = "more packets than the queue holds"; return false; }
        Tape t;
        t.cap.resize(l.v.size());
        t.cap_args.resize(l.v.size());
        for (size_t i = 0; i < l.v.size(); ++i) {
            const auto it = known_.find(l.v[i].fn);
            if (it == known_.end() || it->second.bad) {
                const char* const nm = hipKernelNameRefByPtr(l.v[i].fn, stream_);
                why = std::string(it == known_.end() ? "a kernel not seen yet: " : "a kernel whose packets are not understood: ") + (nm != nullptr ? nm : "?");
                return false;
            }
            if (!make_packet(l, l.v[i], it->second, t.cap[i], t.cap_args[i])) { why = "a launch unlike the ones seen of its kernel"; return false; }
        }
        prune(token, alive);
        build(token, t, l.v.size());
        if (!t.ready) { why = "no memory for its arguments"; return false; }
        tapes_[token] = std::move(t);
        return true;
    }
    // Launches a token's tape.  There is no graph to fall back to, so a full ring is waited for: only earlier work of this card is in it, all
    // of it launched and served, so it drains by itself.
    cudaError_t launch_tape(cudaGraphExec_t token) {
        const auto it = tapes_.find(token);
        if (it == tapes_.end() || !it->second.ready) return hipErrorInvalidResourceHandle;
        if (reprobe_pending_) {
            StallClock still(gpu_stall_s());
            while (!consume_probe())
                if (still.stuck(0)) return stalled("a queue re-probe did not finish");
        }
        cudaError_t err = cudaSuccess;
        StallClock still(gpu_stall_s());   // for as long as the ring moves (it was 5 s in all, and a slow card ended every stream)
        while (!replay(it->second, err))
            if (still.stuck(OwnDispatchHsa::get().load_read_index(cur_q()))) return stalled("a full queue did not move");
        return err;
    }
    long long learned() const { return (long long) known_.size(); }

    // [claude 12-24] the watchdog's: every queue of ours with packets left, the kernels around its read index (the packet processor moves it on when
    // all of a packet's groups are placed), and the counters of the grid barriers (`words`: a card's, or null).  Another thread's, on a stopped engine
    static void stall_report(std::FILE* f, const std::function<const void*(int)>& words) {
        std::lock_guard<std::mutex> lk(all_mu());
        std::vector<hsa_queue_t*> done;
        for (OwnDispatch* d : all()) {
            hsa_queue_t* const q = d->cur_q();
            if (q == nullptr || std::find(done.begin(), done.end(), q) != done.end()) continue;
            done.push_back(q);
            const uint64_t w = OwnDispatchHsa::get().load_write_index(q), r = OwnDispatchHsa::get().load_read_index(q);
            if (r >= w) continue;
            std::fprintf(f, "  card %d, queue %p: %llu packets not started (write %llu read %llu)\n", d->device_, (void*) q, (unsigned long long) (w - r),
                         (unsigned long long) w, (unsigned long long) r);
            const auto* ring = (const hsa_kernel_dispatch_packet_t*) q->base_address;
            for (uint64_t i = r > 3 ? r - 3 : 0; i < w && i < r + 3; ++i) {
                const hsa_kernel_dispatch_packet_t p = ring[i & (q->size - 1)];
                const int type = (p.header >> HSA_PACKET_HEADER_TYPE) & 0xff;
                std::fprintf(f, "    %s packet %llu: type %d barrier %d, grid %u %u %u, group %u, %s\n", i == r ? "->" : "  ", (unsigned long long) i, type,
                             (p.header >> HSA_PACKET_HEADER_BARRIER) & 1, p.grid_size_x, p.grid_size_y, p.grid_size_z, (unsigned) p.workgroup_size_x,
                             type == HSA_PACKET_TYPE_KERNEL_DISPATCH || type == HSA_PACKET_TYPE_INVALID ? d->kname(p.kernel_object).c_str() : "-");
            }
            std::fflush(f);
            uint32_t b[16];
            const void* const at = words ? words(d->device_) : nullptr;
            if (at != nullptr && d->dev_read(b, at, sizeof b)) {
                std::fprintf(f, "    grid barrier counters:");
                for (uint32_t x : b) std::fprintf(f, " %u", x);
                std::fprintf(f, "\n");
            }
            std::fflush(f);
        }
    }

private:
    static std::mutex& all_mu() { static std::mutex m; return m; }
    static std::vector<OwnDispatch*>& all() { static std::vector<OwnDispatch*> v; return v; }
    static constexpr int kFirstCapture = 2;   // launches 2 and 3 are captured (the first may carry one-time work)
    static constexpr size_t kKargAlign = 256;
    struct Tape {
        int launches = 0;
        int migrations = 0;
        bool dead = false, ready = false;
        std::vector<hsa_kernel_dispatch_packet_t> cap;     // the first capture's kernel packets
        std::vector<std::vector<uint8_t>> cap_args;        // their kernel arguments
        std::vector<hsa_kernel_dispatch_packet_t> pk;      // the replay packets (headers in hdr)
        std::vector<uint32_t> hdr;                         // header | setup << 16
        char* karg = nullptr;
        size_t karg_len = 0;                               // its block (arg_take)
        amd_signal_t* ps = nullptr;                        // STRATA_OWN_DISPATCH_PROF: a signal per packet (mapped host memory)
        std::vector<double> run, gap;
        int pn = 0;                                        // windows summed (-1: written)
        bool pending = false;
    };
    hsa_queue_t* cur_q() const { return q_.load(std::memory_order_acquire); }

    void enable_prof_on(hsa_queue_t* q) {
        if (q == nullptr || own_dispatch_prof() == nullptr) return;
        if (std::find(prof_qs_.begin(), prof_qs_.end(), q) != prof_qs_.end()) return;
        auto on = (hsa_status_t (*)(hsa_queue_t*, int)) dlsym(dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD), "hsa_amd_profiling_set_profiler_enabled");
        if (on == nullptr || on(q, 1) != HSA_STATUS_SUCCESS)
            std::fprintf(stderr, "strata own-dispatch: the queue's profiling could not be enabled\n");
        else
            prof_qs_.push_back(q);
    }

    // Queue an async probe behind the launch that just ran on `stream_` (never waits on the GPU).
    bool schedule_reprobe() {
        if (!own_dispatch_reprobe_enabled() || reprobe_pending_ || probe_ == nullptr) return false;
        probe_[0] = 0;
        probe_[1] = 0;
        probe_[2] = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata::kernels::own_dispatch_probe(probe_, stream_);
        if (cudaGetLastError() != cudaSuccess) return false;
        reprobe_pending_ = true;
        return true;
    }

    // Poll a pending re-probe without blocking; returns true when no re-probe is in flight.
    bool consume_probe() {
        if (!reprobe_pending_) return true;
        if (((volatile unsigned long long*) probe_)[2] != 1) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        auto* q = (hsa_queue_t*) (uintptr_t) probe_[0];
        const uint64_t pkt = probe_[1];
        reprobe_pending_ = false;
        if (q != nullptr && q->base_address != nullptr && q->size != 0 && (q->size & (q->size - 1)) == 0 &&
            pkt >= (uint64_t) (uintptr_t) q->base_address && pkt < (uint64_t) (uintptr_t) q->base_address + 64ull * q->size) {
            hsa_queue_t* const prev = q_.load(std::memory_order_relaxed);
            if (q != prev) {
                q_.store(q, std::memory_order_release);
                if (own_dispatch_log())
                    std::fprintf(stderr, "strata own-dispatch: card %d: stream HSA queue migrated %p -> %p (%u packets)\n",
                                 device_, (void*) prev, (void*) q, q->size);
                if (prof_enabled_) enable_prof_on(q);
            }
        }
        return true;
    }

    // STRATA_OWN_DISPATCH_PROF: the window before is summed (when all of it has ended), its signals are armed again
    void prof_window(Tape& t) {
        const size_t n = t.pk.size();
        if (t.pn < 0) return;
        if (t.ps == nullptr) {
            if (cudaHostAlloc((void**) &t.ps, n * sizeof(amd_signal_t), cudaHostAllocMapped) != cudaSuccess) { t.ps = nullptr; t.pn = -1; return; }
            prof_enabled_ = true;
            enable_prof_on(cur_q());
            t.run.assign(n, 0.0); t.gap.assign(n, 0.0);
        } else if (t.pending) {
            for (size_t i = 0; i + 1 < n; ++i) if (((volatile int64_t&) t.ps[i].value) != 0) return;   // still running: this window is not counted
            for (size_t i = 0; i + 1 < n; ++i) {
                t.run[i] += (double) (t.ps[i].end_ts - t.ps[i].start_ts) / 100.0;
                if (i > 0) t.gap[i] += ((double) t.ps[i].start_ts - (double) t.ps[i - 1].end_ts) / 100.0;
            }
            // STRATA_OWN_DISPATCH_PROF_N: windows a graph is summed over (batch windows change their layout often: few of each)
            static const int most = [] { const char* v = std::getenv("STRATA_OWN_DISPATCH_PROF_N"); return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : 200; }();
            if (++t.pn == most) {
                static int id = 0;
                const std::string f = std::string(own_dispatch_prof()) + ".card" + std::to_string(device_) + ".g" + std::to_string(id++) + ".csv";
                if (FILE* o = std::fopen(f.c_str(), "w")) {
                    for (size_t i = 0; i + 1 < n; ++i)
                        std::fprintf(o, "%zu,%s,%u,%u,%.2f,%.2f\n", i, kname(t.pk[i].kernel_object).c_str(),
                                     t.pk[i].grid_size_x * t.pk[i].grid_size_y * t.pk[i].grid_size_z,
                                     (unsigned) t.pk[i].workgroup_size_x * t.pk[i].workgroup_size_y * t.pk[i].workgroup_size_z, t.run[i] / t.pn, t.gap[i] / t.pn);
                    std::fclose(o);
                }
                t.pn = -1;
                for (size_t i = 0; i + 1 < n; ++i) t.pk[i].completion_signal.handle = 0;
                return;
            }
        }
        for (size_t i = 0; i + 1 < n; ++i) {
            std::memset(&t.ps[i], 0, sizeof(amd_signal_t));
            t.ps[i].kind = AMD_SIGNAL_KIND_USER;
            t.ps[i].value = 1;
            t.pk[i].completion_signal.handle = (uint64_t) (uintptr_t) &t.ps[i];
        }
        t.pending = true;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    // The stream's HSA queue: a probe kernel (queued on the stream ahead of an earlier window's launch, so it has run by
    // the time a later launch asks; nothing here waits for the GPU) reports its queue pointer and its packet's address.
    bool setup() {
        if (cur_q() != nullptr) return true;
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        if (!h.ok) return fail("ROCr queue functions not found");
        if (probe_ == nullptr) {
            if (cudaHostAlloc((void**) &probe_, 64, cudaHostAllocMapped) != cudaSuccess) { probe_ = nullptr; return fail("probe buffer"); }
            std::memset(probe_, 0, 64);
            strata::kernels::own_dispatch_probe(probe_, stream_);
            if (cudaGetLastError() != cudaSuccess) return fail("probe kernel launch");
            return false;
        }
        if (((volatile unsigned long long*) probe_)[2] != 1) return false;   // not run yet: ask again at the next launch
        std::atomic_thread_fence(std::memory_order_acquire);
        auto* q = (hsa_queue_t*) (uintptr_t) probe_[0];
        const uint64_t pkt = probe_[1];
        if (q == nullptr || q->base_address == nullptr || q->size == 0 || (q->size & (q->size - 1)) != 0 ||
            pkt < (uint64_t) (uintptr_t) q->base_address || pkt >= (uint64_t) (uintptr_t) q->base_address + 64ull * q->size)
            return fail("the stream's queue was not identified");
        q_.store(q, std::memory_order_release);
        // the window's completion signal: a user signal in VRAM, counted down by one per window (never reset)
        if (cudaMalloc((void**) &sig_, sizeof(amd_signal_t)) != cudaSuccess) { sig_ = nullptr; return fail("signal"); }
        amd_signal_t s;
        std::memset(&s, 0, sizeof s);
        s.kind = AMD_SIGNAL_KIND_USER;
        s.value = sig_next_ = (int64_t) 1 << 60;
        if (cudaMemcpy(sig_, &s, sizeof s, cudaMemcpyHostToDevice) != cudaSuccess) return fail("signal init");
        if (own_dispatch_log())
            std::fprintf(stderr, "strata own-dispatch: card %d: the stream's HSA queue %p (%u packets)\n", device_, (void*) q, q->size);
        return true;
    }
    bool fail(const char* why) {
        broken_ = true;
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata own-dispatch: card %d: %s - windows stay on hipGraphLaunch\n", device_, why);
        return false;
    }
    // [claude] q4ctx 12-08: every device read goes through pinned staging (hipHostMalloc, kept until the destructor).  hsa_memory_copy
    // into a pageable destination (these were a stack array and std::vectors) makes ROCr register and GPU-map that host range for
    // the copy and drop it after: ~850 KFD SVM registrations of a main-thread stack page and small heap ranges a run (IOMMU-strict
    // trial, strace -k: OwnDispatch::kinfo / snap_args).  Pinned staging: no pageable host memory is ever mapped for the GPU.
    bool dev_read(void* dst, const void* src, size_t n) {
        if (n == 0) return true;
        if (!stage(n) || OwnDispatchHsa::get().memory_copy(stage_, src, n) != HSA_STATUS_SUCCESS) return false;
        std::memcpy(dst, stage_, n);
        return true;
    }
    bool stage(size_t n) {
        if (n > stage_cap_) {   // grow (power of two, >= 64 KiB); the old buffer stays until the destructor
            size_t cap = (size_t) 64 << 10;
            while (cap < n) cap <<= 1;
            void* p = nullptr;
            if (cudaHostAlloc(&p, cap, cudaHostAllocPortable) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            stages_.push_back(p);
            stage_ = p;
            stage_cap_ = cap;
        }
        return true;
    }
    // [claude 12-24] the tapes' argument memory: blocks cut from 16 MiB slabs and used again, so a new layout asks the driver for nothing
    // (an allocation is what makes a capture slow on some machines).  A block comes back only when its exec is gone, i.e. after its last window.
    char* arg_take(size_t n, size_t& len) {
        n = (n + 65535) / 65536 * 65536;
        size_t best = free_.size();
        for (size_t i = 0; i < free_.size(); ++i)
            if (free_[i].second >= n && (best == free_.size() || free_[i].second < free_[best].second)) best = i;
        if (best < free_.size() && free_[best].second <= 2 * n) {
            char* const p = free_[best].first;
            len = free_[best].second;
            free_.erase(free_.begin() + (long) best);
            return p;
        }
        if (slab_left_ < n) {
            const size_t want = std::max<size_t>(n, (size_t) 16 << 20);
            char* p = nullptr;
            if (cudaMalloc((void**) &p, want) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
            if (slab_left_ > 0) free_.push_back({slab_at_, slab_left_});
            slabs_.push_back(p);
            slab_at_ = p;
            slab_left_ = want;
        }
        char* const p = slab_at_;
        slab_at_ += n;
        slab_left_ -= n;
        len = n;
        return p;
    }
    void retire(Tape& t) {
        if (t.karg != nullptr) free_.push_back({t.karg, t.karg_len});
        t.karg = nullptr;
    }
    bool dev_write(void* dst, const void* src, size_t n) {   // through pinned staging, on no stream (as dev_read)
        return stage(n) && (std::memcpy(stage_, src, n), OwnDispatchHsa::get().memory_copy(dst, stage_, n) == HSA_STATUS_SUCCESS);
    }
    struct Known {
        hsa_kernel_dispatch_packet_t p;     // one of its packets, and that packet's arguments
        std::vector<uint8_t> args;
        bool bad = false;
    };
    // the launch's packet and arguments from what is known of its kernel.  Hidden block (code object v5, from the first 8-byte boundary behind the
    // explicit arguments): block counts u32 x 3 at 0, group sizes u16 x 3 at 12, remainders u16 x 3 at 18; the rest does not depend on the launch
    static bool make_packet(const LaunchList& l, const LaunchList::Launch& x, const Known& k, hsa_kernel_dispatch_packet_t& p, std::vector<uint8_t>& a) {
        p = k.p;
        a = k.args;
        const uint16_t was[3] = {p.workgroup_size_x, p.workgroup_size_y, p.workgroup_size_z};
        const uint32_t grid[3] = {p.grid_size_x, p.grid_size_y, p.grid_size_z};
        p.workgroup_size_x = (uint16_t) x.group[0]; p.workgroup_size_y = (uint16_t) x.group[1]; p.workgroup_size_z = (uint16_t) x.group[2];
        p.grid_size_x = x.blocks[0] * x.group[0]; p.grid_size_y = x.blocks[1] * x.group[1]; p.grid_size_z = x.blocks[2] * x.group[2];
        if (x.arg_len > a.size()) return false;
        for (const auto& q : *x.params) std::memcpy(a.data() + q.off, l.args.data() + x.arg_at + q.off, q.len);
        const size_t h = (x.arg_len + 7u) / 8u * 8u;
        for (int d = 0; d < 3; ++d) {
            uint32_t n = 0;
            uint16_t g = 0, r = 0;
            if (h + 12 <= a.size()) {
                std::memcpy(&n, a.data() + h + 4 * d, 4);
                if (n != 0 && (was[d] == 0 || n != grid[d] / was[d])) return false;
                if (n != 0) std::memcpy(a.data() + h + 4 * d, &x.blocks[d], 4);
            }
            if (h + 24 <= a.size()) {
                std::memcpy(&g, a.data() + h + 12 + 2 * d, 2);
                std::memcpy(&r, a.data() + h + 18 + 2 * d, 2);
                if ((g != 0 && g != was[d]) || r != 0) return false;
                const uint16_t w = (uint16_t) x.group[d];
                if (g != 0) std::memcpy(a.data() + h + 12 + 2 * d, &w, 2);
            }
        }
        return true;
    }
    // a captured tape beside the list of its launches: what each kernel's packets look like
    void learn(cudaGraphExec_t graph, const Tape& t) {
        const auto it = seen_.find(graph);
        if (it == seen_.end()) return;
        const LaunchList l = std::move(it->second);
        seen_.erase(it);
        bool same = l.v.size() == t.cap.size();
        for (size_t i = 0; same && i < l.v.size(); ++i) {
            const auto& x = l.v[i];
            const auto& p = t.cap[i];
            same = p.grid_size_x == x.blocks[0] * x.group[0] && p.grid_size_y == x.blocks[1] * x.group[1] && p.grid_size_z == x.blocks[2] * x.group[2] &&
                   p.workgroup_size_x == x.group[0] && p.workgroup_size_y == x.group[1] && p.workgroup_size_z == x.group[2] && x.arg_len <= t.cap_args[i].size();
            for (const auto& q : *x.params) same = same && std::memcmp(t.cap_args[i].data() + q.off, l.args.data() + x.arg_at + q.off, q.len) == 0;
        }
        if (!same) {
            ++unpaired_;
            if (unpaired_ == 1) std::fprintf(stderr, "strata own-dispatch: card %d: a window's packets are not in the order of its launches: nothing learned from it\n", device_);
            return;
        }
        hsa_kernel_dispatch_packet_t p;
        std::vector<uint8_t> a;
        for (size_t i = 0; i < l.v.size(); ++i) {
            const auto& x = l.v[i];
            const auto& c = t.cap[i];
            auto k = known_.find(x.fn);
            if (k == known_.end()) {
                Known n;
                n.p = c;
                if (n.p.setup == 0) n.p.setup = 3;   // (consumed: the header dword is gone; the unused dimensions are 1)
                n.args = t.cap_args[i];
                // the rule must give this very packet back
                if (!make_packet(l, x, n, p, a) || !same_args(x, a, t.cap_args[i])) n.bad = true;
                known_.emplace(x.fn, std::move(n));
                continue;
            }
            if (k->second.bad) continue;
            ++checked_;
            if (!make_packet(l, x, k->second, p, a) || !same_args(x, a, t.cap_args[i]) || p.kernel_object != c.kernel_object ||   // (setup: 3 where the ring no longer had it)
                p.private_segment_size != c.private_segment_size || p.group_segment_size != c.group_segment_size) {
                k->second.bad = true;
                const auto& b = t.cap_args[i];
                std::string at;
                for (size_t z = 0; z < std::max(a.size(), b.size()) && at.size() < 160; ++z)
                    if (z >= a.size() || z >= b.size() || a[z] != b[z]) at += " " + std::to_string(z) + ":" + (z < a.size() ? std::to_string(a[z]) : "-") + "/" + (z < b.size() ? std::to_string(b[z]) : "-");
                std::fprintf(stderr, "strata own-dispatch: rule / HIP: %zu / %zu bytes, explicit %u; object %d, private %u / %u, group %u / %u; bytes%s\n", a.size(), b.size(), x.arg_len,
                             p.kernel_object == c.kernel_object, p.private_segment_size, c.private_segment_size, p.group_segment_size, c.group_segment_size, at.c_str());
                std::fprintf(stderr, "strata own-dispatch: card %d: %s: a packet unlike the rule - windows with it are captured through HIP\n", device_, kname(c.kernel_object).c_str());
            }
        }
    }
    // equal but for the bytes between two explicit arguments (whatever the host's stack held)
    static bool same_args(const LaunchList::Launch& x, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        if (a.size() != b.size()) return false;
        for (const auto& q : *x.params) if (std::memcmp(a.data() + q.off, b.data() + q.off, q.len) != 0) return false;
        // of the hidden block what it defines and our kernels can use: 0-23 counts, sizes, remainders; 40-65 global offsets, grid dims; 80- hostcall, heap,
        // queues, apertures.  24-39, 66-71 are reserved and 72-79 is printf's: HIP leaves there whatever its buffer held before
        const size_t h = (size_t) (x.arg_len + 7u) / 8u * 8u;
        for (const auto& r : {std::pair<size_t, size_t>{0, 24}, {40, 66}, {80, 256}}) {
            const size_t lo = std::min(a.size(), h + r.first), hi = std::min(a.size(), h + r.second);
            if (std::memcmp(a.data() + lo, b.data() + lo, hi - lo) != 0) return false;
        }
        return true;
    }
    void prune(cudaGraphExec_t keep, const std::function<bool(cudaGraphExec_t)>& alive) {
        for (auto it = tapes_.begin(); it != tapes_.end();) {
            if (it->first != keep && !alive(it->first)) {
                retire(it->second);
                it = tapes_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // the kernel descriptor of a kernel object: kernarg size and whether its code begins with the in-kernel acquire
    struct KInfo { uint32_t karg = 0; bool pro = false; bool ok = false; };
    const KInfo& kinfo(uint64_t kobj) {
        auto it = kinfo_.find(kobj);
        if (it != kinfo_.end()) return it->second;
        KInfo k;
        uint8_t kd[64];
        if (dev_read(kd, (const void*) (uintptr_t) kobj, sizeof kd)) {
            uint32_t ka;
            int64_t entry;
            std::memcpy(&ka, kd + 8, 4);
            std::memcpy(&entry, kd + 16, 8);
            k.karg = ka;
            k.ok = true;
            // the prologue (kacq.cuh) as the compiler emits it on gfx11: buffer_gl1_inv; buffer_gl0_inv (the agent acquire
            // fence) and s_gl1_inv; s_dcache_inv (inline asm), within the first instructions (only kernarg s_loads and a
            // waitcnt may come first).  Each is 8 bytes; look for all four in order.
            uint32_t code[96];
            // [claude q4reg 12-10, issue #31] the code read only for a plausible entry offset (a garbage descriptor must not send a
            // host read to a wild address); the descriptor itself is the 64 bytes above, nothing past it
            if (entry > -((int64_t) 1 << 32) && entry < ((int64_t) 1 << 32) && dev_read(code, (const void*) (uintptr_t) (kobj + (uint64_t) entry), sizeof code)) {
                static const uint32_t want[4][2] = {{0xE0B00000u, 0}, {0xE0AC0000u, 0}, {0xF4800000u, 0}, {0xF4840000u, 0}};
                int m = 0;
                for (int i = 0; i + 1 < 96 && m < 4; ++i)
                    if (code[i] == want[m][0] && code[i + 1] == want[m][1]) { ++m; ++i; }
                k.pro = m == 4 && ka >= 256 + 8;   // and its arguments carry the hidden block the magic goes in
            }
        }
        return kinfo_.emplace(kobj, k).first->second;
    }

    std::string kname(uint64_t kobj) {   // log only: the loader's symbol name
        if (names_.empty()) {
            const OwnDispatchHsa& h = OwnDispatchHsa::get();
            hsa_ven_amd_loader_1_03_pfn_t ld;
            std::memset(&ld, 0, sizeof ld);
            if (h.ext_table != nullptr && h.ext_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof ld, &ld) == HSA_STATUS_SUCCESS &&
                ld.hsa_ven_amd_loader_iterate_executables != nullptr) {
                void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
                using SymFn = hsa_status_t (*)(hsa_executable_t, hsa_status_t (*)(hsa_executable_t, hsa_executable_symbol_t, void*), void*);
                using InfoFn = hsa_status_t (*)(hsa_executable_symbol_t, hsa_executable_symbol_info_t, void*);
                static SymFn iter = lib ? (SymFn) dlsym(lib, "hsa_executable_iterate_symbols") : nullptr;
                static InfoFn info = lib ? (InfoFn) dlsym(lib, "hsa_executable_symbol_get_info") : nullptr;
                if (iter != nullptr && info != nullptr) {
                    struct Ctx { std::map<uint64_t, std::string>* names; } ctx{&names_};
                    ld.hsa_ven_amd_loader_iterate_executables(
                        [](hsa_executable_t ex, void* d) -> hsa_status_t {
                            iter(ex, [](hsa_executable_t, hsa_executable_symbol_t s, void* d2) -> hsa_status_t {
                                hsa_symbol_kind_t k;
                                if (info(s, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &k) != HSA_STATUS_SUCCESS || k != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
                                uint32_t len = 0;
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
                                std::string n(len, '\0');
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &n[0]);
                                uint64_t obj = 0;
                                info(s, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &obj);
                                (*((Ctx*) d2)->names)[obj] = n;
                                return HSA_STATUS_SUCCESS;
                            }, d);
                            return HSA_STATUS_SUCCESS;
                        },
                        &ctx);
                }
            }
            names_[0] = "?";
        }
        auto it = names_.find(kobj);
        return it == names_.end() ? std::string("?") : it->second;
    }

    // the packets HIP wrote into the queue for one inline hipGraphLaunch
    enum class SnapRes { Ok, Migrated, Failed };
    SnapRes snap(cudaGraphExec_t graph, std::vector<hsa_kernel_dispatch_packet_t>& out, cudaError_t& err) {
        hsa_queue_t* const q = cur_q();
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        const uint64_t w0 = h.load_write_index(q);
        err = cudaGraphLaunch(graph, stream_);
        const uint64_t w1 = h.load_write_index(q);
        out.clear();
        if (err != cudaSuccess) return SnapRes::Failed;
        if (w1 == w0) return schedule_reprobe() ? SnapRes::Migrated : SnapRes::Failed;
        if (w1 < w0 || w1 - w0 > q->size) return SnapRes::Failed;
        const auto* ring = (const hsa_kernel_dispatch_packet_t*) q->base_address;
        out.reserve(w1 - w0);
        for (uint64_t k = w0; k < w1; ++k) out.push_back(ring[k & (q->size - 1)]);
        return SnapRes::Ok;
    }
    // [claude q4reg 12-10, issue #31] true when every page of [lo, hi) is mapped in this process (mincore: ENOMEM for a hole;
    // one syscall, no /proc/self/maps).  A host read through hsa_memory_copy of an unmapped source is a plain memcpy -> SIGSEGV.
    static bool host_mapped(uint64_t lo, uint64_t hi) {
        if (hi <= lo) return true;
        const uint64_t pg = (uint64_t) sysconf(_SC_PAGESIZE);
        const uint64_t a = lo & ~(pg - 1), n = (hi - a + pg - 1) / pg;
        unsigned char vec[256];
        for (uint64_t i = 0; i < n; i += sizeof vec) {
            const uint64_t m = std::min<uint64_t>(sizeof vec, n - i);
            if (mincore((void*) (uintptr_t) (a + i * pg), (size_t) (m * pg), vec) != 0) return false;
        }
        return true;
    }
    // [claude q4reg 12-10, issue #31] each packet's own kernarg range [a, a + karg), sorted, coalesced only where the ranges
    // overlap or lie less than a page apart (the bytes between are then on the two ranges' own pages, which are read anyway); one read per run.  Before: one copy
    // of the whole [lo, hi) span - a TP window graph's arguments sit in 2+ HIP kernarg pools with an unmapped gap between them
    // (packets 0-477 in one, 478-625 ~3 MiB below), and the span copy read into the gap: SIGSEGV in libc memcpy at the end of a
    // ~213K TP prefill.  A run that is not mapped: no read, the window stays on hipGraphLaunch (logged).
    bool snap_args(const std::vector<hsa_kernel_dispatch_packet_t>& p, std::vector<std::vector<uint8_t>>& args) {
        args.assign(p.size(), {});
        struct R { uint64_t a, b; size_t i; };
        std::vector<R> r;
        r.reserve(p.size());
        for (size_t i = 0; i < p.size(); ++i) {
            const KInfo& k = kinfo(p[i].kernel_object);
            if (!k.ok) return false;
            args[i].resize(k.karg);
            if (k.karg == 0) continue;
            if (p[i].kernarg_address == nullptr) return false;
            const uint64_t a = (uint64_t) (uintptr_t) p[i].kernarg_address;
            r.push_back({a, a + k.karg, i});
        }
        if (r.empty()) return true;
        std::sort(r.begin(), r.end(), [](const R& x, const R& y) { return x.a < y.a; });
        const uint64_t pg = (uint64_t) sysconf(_SC_PAGESIZE);
        std::vector<uint8_t> buf;
        for (size_t s = 0; s < r.size();) {
            uint64_t lo = r[s].a, hi = r[s].b;
            size_t e = s + 1;
            while (e < r.size() && (r[e].a <= hi || r[e].a - hi < pg) && r[e].b - lo <= ((uint64_t) 16 << 20)) {
                hi = std::max(hi, r[e].b);
                ++e;
            }
            if (!host_mapped(lo, hi)) {
                std::fprintf(stderr, "strata own-dispatch: card %d: kernel arguments [%#llx, %#llx) are not mapped - the window stays on "
                                     "hipGraphLaunch\n", device_, (unsigned long long) lo, (unsigned long long) hi);
                return false;
            }
            buf.resize(hi - lo);
            if (!dev_read(buf.data(), (const void*) (uintptr_t) lo, buf.size())) return false;
            for (size_t j = s; j < e; ++j) std::memcpy(args[r[j].i].data(), buf.data() + (r[j].a - lo), r[j].b - r[j].a);
            s = e;
        }
        return true;
    }
    // kernel packets first, then 1-2 dependency-free barrier-AND packets.  Classified by the packet body: the command
    // processor overwrites a consumed packet's header with INVALID, and the first packets may already have run when the
    // ring is read.  A kernel dispatch has dimensions 1-3 in setup and a kernel object; a barrier-AND has zeros there
    // (reserved0 / dep_signal[3]) and no dependency signals.
    // (The CP overwrites the whole first dword, header AND setup, so a consumed packet's dimension count is lost: it is
    // taken from the other capture when that one still had it, else 3 - the extents of the unused dimensions are 1.)
    static bool is_kernel(const hsa_kernel_dispatch_packet_t& p) { return p.kernel_object != 0 && p.workgroup_size_x != 0; }
    static int kernel_prefix(const std::vector<hsa_kernel_dispatch_packet_t>& p) {
        size_t nk = 0;
        while (nk < p.size() && is_kernel(p[nk])) ++nk;
        if (nk == p.size() || p.size() - nk > 2) return -1;
        for (size_t i = nk; i < p.size(); ++i) {
            const auto* b = (const hsa_barrier_and_packet_t*) &p[i];
            if (b->reserved0 != 0) return -1;
            for (int d = 0; d < 5; ++d) if (b->dep_signal[d].handle != 0) return -1;
        }
        return (int) nk;
    }
    bool capture(cudaGraphExec_t graph, Tape& t, size_t nodes, cudaError_t& err) {
        std::vector<hsa_kernel_dispatch_packet_t> p;
        const SnapRes sr = snap(graph, p, err);
        if (err != cudaSuccess) return true;   // the launch itself failed: the caller reports it
        if (sr == SnapRes::Migrated) {
            // ROCm 10.2 migrated stream_ to another HSA queue; an async re-probe is queued behind this launch.
            // Do not burn a capture retry or mark the tape dead.
            if (++t.migrations <= 16) --t.launches;
            return true;
        }
        const int nk = sr == SnapRes::Ok ? kernel_prefix(p) : -1;
        auto give_up = [&](const char* why) {
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            if (own_dispatch_log())
                std::fprintf(stderr, "strata own-dispatch: card %d: exec %p (%zu nodes) stays on hipGraphLaunch: %s\n", device_,
                             (void*) graph, nodes, why);
            return true;
        };
        if (nk < 0 || (size_t) nk != nodes) {
            // another stream's packets in the same queue, a node HIP does not submit as one kernel packet, or a queue
            // migration masked by another stream writing to stale q_: re-probe before retrying
            (void) schedule_reprobe();
            if (t.launches < kFirstCapture + 3) return true;
            return give_up("its packets do not map one kernel packet per node");
        }
        p.resize(nk);
        std::vector<std::vector<uint8_t>> args;
        if (!snap_args(p, args)) return give_up("kernel arguments not readable");
        if (t.cap.empty()) {
            t.cap = std::move(p);
            t.cap_args = std::move(args);
            return true;
        }
        // the second capture must match the first packet for packet
        bool same = t.cap.size() == p.size();
        for (size_t i = 0; same && i < p.size(); ++i) {
            const auto &a = t.cap[i], &b = p[i];
            same = (a.setup == b.setup || a.setup == 0 || b.setup == 0) && a.workgroup_size_x == b.workgroup_size_x &&
                   a.workgroup_size_y == b.workgroup_size_y && a.workgroup_size_z == b.workgroup_size_z &&
                   a.grid_size_x == b.grid_size_x && a.grid_size_y == b.grid_size_y && a.grid_size_z == b.grid_size_z &&
                   a.private_segment_size == b.private_segment_size && a.group_segment_size == b.group_segment_size &&
                   a.kernel_object == b.kernel_object && t.cap_args[i] == args[i];
        }
        for (size_t i = 0; same && i < p.size(); ++i) if (t.cap[i].setup == 0) t.cap[i].setup = p[i].setup != 0 ? p[i].setup : 3;
        if (!same) {
            t.cap = std::move(p);   // compare the next launch with this one
            t.cap_args = std::move(args);
            if (t.launches < kFirstCapture + 4) return true;
            return give_up("two launches did not submit the same packets");
        }
        return build(graph, t, nodes);
    }
    // [claude 12-24] the empty kernels of own_dispatch_mark: dropped here, the packet behind one loses its barrier bit
    static std::vector<char> take_marks(Tape& t) {
        std::vector<char> beside;
        size_t o = 0;
        bool mark = false;
        for (size_t i = 0; i < t.cap.size(); ++i) {
            const auto& p = t.cap[i];
            uint64_t m = 0;
            if (t.cap_args[i].size() >= sizeof m) std::memcpy(&m, t.cap_args[i].data(), sizeof m);
            if (m == STRATA_OD_MARK_MAGIC && p.grid_size_x == 1 && p.workgroup_size_x == 1 && p.grid_size_y == 1 && p.grid_size_z == 1) { mark = o > 0; continue; }
            if (o != i) { t.cap[o] = t.cap[i]; t.cap_args[o] = std::move(t.cap_args[i]); }
            beside.push_back(mark);
            mark = false;
            ++o;
        }
        t.cap.resize(o);
        t.cap_args.resize(o);
        return beside;
    }
    bool build(cudaGraphExec_t graph, Tape& t, size_t nodes) {
        learn(graph, t);
        const std::vector<char> beside = take_marks(t);
        const size_t n = t.cap.size();
        std::vector<size_t> off(n);
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) {
            off[i] = total;
            total += (t.cap_args[i].size() + kKargAlign - 1) / kKargAlign * kKargAlign;
        }
        std::vector<uint8_t> host(total ? total : kKargAlign, 0);
        for (size_t i = 0; i < n; ++i) if (!t.cap_args[i].empty()) std::memcpy(host.data() + off[i], t.cap_args[i].data(), t.cap_args[i].size());
        // the in-kernel acquire runs only when it finds the magic in the hidden argument block (kacq.cuh); a prologue
        // kernel's arguments end with that 256-byte block (kinfo checks the size), so its packet may drop the acquire
        for (size_t i = 0; i < n; ++i)
            if (kinfo(t.cap[i].kernel_object).pro) {
                const uint64_t m = STRATA_KACQ_MAGIC;
                std::memcpy(host.data() + off[i] + t.cap_args[i].size() - 256 + STRATA_KACQ_MAGIC_OFFSET, &m, sizeof m);
            }
        t.karg = arg_take(host.size(), t.karg_len);
        if (t.karg == nullptr || !dev_write(t.karg, host.data(), host.size())) {
            retire(t);
            t.dead = true;
            return true;
        }
        t.pk = t.cap;
        t.hdr.resize(n);
        int keep = 0;
        std::map<std::string, int> kept;
        for (size_t i = 0; i < n; ++i) {
            auto& p = t.pk[i];
            p.kernarg_address = t.karg + off[i];
            p.reserved2 = 0;
            const bool first = i == 0, last = i + 1 == n;
            p.completion_signal.handle = last ? (uint64_t) (uintptr_t) sig_ : 0;
            const bool pro = kinfo(p.kernel_object).pro;
            const int acq = first ? HSA_FENCE_SCOPE_SYSTEM : pro ? HSA_FENCE_SCOPE_NONE : HSA_FENCE_SCOPE_AGENT;
            const int rel = last ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            if (!pro) {
                ++keep;
                if (own_dispatch_log()) ++kept[kname(p.kernel_object)];
            }
            const uint16_t h = (uint16_t) ((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | ((beside[i] && !last ? 0 : 1) << HSA_PACKET_HEADER_BARRIER) |
                                           (acq << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) | (rel << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE));
            t.hdr[i] = (uint32_t) h | ((uint32_t) t.cap[i].setup << 16);
        }
        t.cap.clear();
        t.cap_args.clear();
        t.ready = true;
        if (own_dispatch_log()) {
            std::fprintf(stderr, "strata own-dispatch: card %d: exec %p (%zu nodes) captured: %zu packets, %d keep the packet acquire\n",
                         device_, (void*) graph, nodes, n, keep);
            for (auto& kv : kept) std::fprintf(stderr, "strata own-dispatch:   keeps acquire x%d %s\n", kv.second, kv.first.c_str());
        }
        return true;
    }
    cudaError_t stalled(const char* what) const {
        std::fprintf(stderr, "strata own-dispatch: card %d: %s for %.0f s: the card hangs\n", device_, what, gpu_stall_s());
        return hipErrorLaunchTimeOut;
    }
    bool replay(Tape& t, cudaError_t& err) {
        hsa_queue_t* const q = cur_q();
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        const uint64_t n = t.pk.size();
        // room in the ring: the launch must never wait for the GPU (the window waits on host flags this thread serves)
        if (h.load_write_index(q) + n + 64 > h.load_read_index(q) + q->size) return false;
        if (own_dispatch_prof() != nullptr) prof_window(t);
        const uint64_t w = h.add_write_index(q, n);
        {   // (another producer raced in: its packets drain on their own)
            StallClock still(gpu_stall_s());
            for (uint64_t r; w + n > (r = h.load_read_index(q)) + q->size;)
                if (still.stuck(r)) {
                    // the claimed slots can no longer be filled in order: nothing behind them ever runs, and every later wait (a destructor's
                    // too) would hang.  The process ends here; the server starts a new engine.
                    err = stalled("a queue did not make room for packets already claimed");
                    std::fflush(nullptr);
                    std::_Exit(1);
                }
        }
        auto* ring = (hsa_kernel_dispatch_packet_t*) q->base_address;
        const uint64_t mask = q->size - 1;
        for (uint64_t i = 0; i < n; ++i) {
            hsa_kernel_dispatch_packet_t* p = &ring[(w + i) & mask];
            std::memcpy(((char*) p) + 4, ((const char*) &t.pk[i]) + 4, sizeof(*p) - 4);
            __atomic_store_n((uint32_t*) p, t.hdr[i], __ATOMIC_RELEASE);
        }
        h.store_doorbell(q->doorbell_signal, (hsa_signal_value_t) (w + n - 1));
        --sig_next_;
        err = hipStreamWaitValue64(stream_, (void*) &sig_->value, (uint64_t) sig_next_, hipStreamWaitValueEq, ~0ull);
        return true;
    }

    int device_;
    cudaStream_t stream_;
    bool broken_ = false;
    std::atomic<hsa_queue_t*> q_{nullptr};
    bool reprobe_pending_ = false;
    bool prof_enabled_ = false;
    std::vector<hsa_queue_t*> prof_qs_;
    amd_signal_t* sig_ = nullptr;
    int64_t sig_next_ = 0;
    unsigned long long* probe_ = nullptr;
    std::unordered_map<cudaGraphExec_t, Tape> tapes_;
    std::unordered_map<uint64_t, KInfo> kinfo_;
    std::map<uint64_t, std::string> names_;
    std::vector<char*> slabs_;
    std::vector<std::pair<char*, size_t>> free_;
    char* slab_at_ = nullptr;
    size_t slab_left_ = 0;
    std::unordered_map<const void*, Known> known_;            // by host function
    std::unordered_map<cudaGraphExec_t, LaunchList> seen_;    // captured graphs whose packets were not read yet
    long long unpaired_ = 0, checked_ = 0;
    std::vector<void*> stages_;   // pinned staging of dev_read (every size it grew to)
    void* stage_ = nullptr;
    size_t stage_cap_ = 0;
    std::unordered_map<cudaGraphExec_t, size_t> nodes_;
};

}  // namespace strata::core

#endif  // STRATA_USE_HIP && !_WIN32
