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
//              - barrier bit 1 everywhere (no chaining);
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
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa_ven_amd_loader.h>
#include "strata/kernels/kacq.cuh"   // STRATA_KACQ_MAGIC
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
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
    OwnDispatch(int device, cudaStream_t stream, bool sync_on_capture = false)
        : device_(device), stream_(stream), sync_on_capture_(sync_on_capture) {}
    OwnDispatch(const OwnDispatch&) = delete;
    OwnDispatch& operator=(const OwnDispatch&) = delete;
    ~OwnDispatch() {   // (the verifier synchronized its stream first)
        for (auto& kv : tapes_) if (kv.second.karg != nullptr) (void) cudaFree(kv.second.karg);
        for (char* p : retired_) (void) cudaFree(p);
        if (sig_ != nullptr) (void) cudaFree(sig_);
        if (probe_ != nullptr) (void) cudaFreeHost(probe_);
        for (void* p : stages_) (void) cudaFreeHost(p);
    }

    // Launches `graph` (a verify window exec with `nodes` graph nodes) on the stream.  Returns false when the caller must
    // launch it itself (the normal path: not captured yet, or not capturable); true when it was launched here (own
    // packets, or a capturing hipGraphLaunch) with `err` its result.  `alive(x)`: is exec x still instantiated
    // (tapes of destroyed execs are dropped).
    bool launch(cudaGraphExec_t graph, size_t nodes, cudaError_t& err, const std::function<bool(cudaGraphExec_t)>& alive) {
        if (nodes == 0) nodes = noted(graph);
        if (broken_ || nodes == 0) return false;
        Tape& t = tapes_[graph];
        if (t.dead) return false;
        if (t.ready) return replay(t, err);
        ++t.launches;
        if (!setup() || t.launches < kFirstCapture) return false;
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
        auto it = tapes_.find(graph);
        if (it == tapes_.end()) return;
        retire(it->second.karg);
        tapes_.erase(it);
    }

private:
    static constexpr int kFirstCapture = 2;   // launches 2 and 3 are captured (the first may carry one-time work)
    static constexpr size_t kKargAlign = 256;
    struct Tape {
        int launches = 0;
        bool dead = false, ready = false;
        hsa_queue_t* q = nullptr;                          // HSA queue captured on (defaults to q_)
        std::vector<hsa_kernel_dispatch_packet_t> cap;     // the first capture's kernel packets
        std::vector<std::vector<uint8_t>> cap_args;        // their kernel arguments
        std::vector<hsa_kernel_dispatch_packet_t> pk;      // the replay packets (headers in hdr)
        std::vector<uint32_t> hdr;                         // header | setup << 16
        char* karg = nullptr;
    };

    // The stream's HSA queue: a probe kernel (queued on the stream ahead of an earlier window's launch, so it has run by
    // the time a later launch asks; nothing here waits for the GPU) reports its queue pointer and its packet's address.
    bool setup() {
        if (q_ != nullptr) return true;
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
        q_ = q;
        // the window's completion signal: a user signal in VRAM, counted down by one per window (never reset)
        if (cudaMalloc((void**) &sig_, sizeof(amd_signal_t)) != cudaSuccess) { sig_ = nullptr; return fail("signal"); }
        amd_signal_t s;
        std::memset(&s, 0, sizeof s);
        s.kind = AMD_SIGNAL_KIND_USER;
        s.value = sig_next_ = (int64_t) 1 << 60;
        if (cudaMemcpy(sig_, &s, sizeof s, cudaMemcpyHostToDevice) != cudaSuccess) return fail("signal init");
        if (own_dispatch_log())
            std::fprintf(stderr, "strata own-dispatch: card %d: the stream's HSA queue %p (%u packets)\n", device_, (void*) q_, q_->size);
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
        if (n > stage_cap_) {   // grow (power of two, >= 64 KiB); the old buffer stays until the destructor
            size_t cap = (size_t) 64 << 10;
            while (cap < n) cap <<= 1;
            void* p = nullptr;
            if (cudaHostAlloc(&p, cap, cudaHostAllocPortable) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            stages_.push_back(p);
            stage_ = p;
            stage_cap_ = cap;
        }
        if (OwnDispatchHsa::get().memory_copy(stage_, src, n) != HSA_STATUS_SUCCESS) return false;
        std::memcpy(dst, stage_, n);
        return true;
    }
    void retire(char* p) { if (p != nullptr) retired_.push_back(p); }   // no cudaFree while windows run (it synchronizes)
    void prune(cudaGraphExec_t keep, const std::function<bool(cudaGraphExec_t)>& alive) {
        for (auto it = tapes_.begin(); it != tapes_.end();) {
            if (it->first != keep && !alive(it->first)) {
                retire(it->second.karg);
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

    // the packets HIP wrote into the queue for one inline hipGraphLaunch (checks q_ and all known stream queues, since
    // ROCclr may submit an instantiated graph on a different hardware queue than the initial probe kernel ran on)
    bool snap(cudaGraphExec_t graph, size_t nodes, std::vector<hsa_kernel_dispatch_packet_t>& out,
              hsa_queue_t*& q_used, cudaError_t& err, uint64_t* w0_out = nullptr, uint64_t* w1_out = nullptr) {
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        std::vector<hsa_queue_t*> qs;
        qs.push_back(q_);
#if __has_include("strata/core/geometry_selected.hpp")
        for (unsigned long long qa : strata_streams::known_queues()) {
            auto* q = (hsa_queue_t*) (uintptr_t) qa;
            if (q == nullptr || q->base_address == nullptr || q->size == 0 || (q->size & (q->size - 1)) != 0) continue;
            bool seen = false;
            for (auto* e : qs) seen |= e == q;
            if (!seen) qs.push_back(q);
        }
#endif
        std::vector<uint64_t> w0(qs.size(), 0), w1(qs.size(), 0);
        (void) cudaStreamQuery(stream_);
        for (size_t i = 0; i < qs.size(); ++i) w0[i] = h.load_write_index(qs[i]);
        err = cudaGraphLaunch(graph, stream_);
        if (err == cudaSuccess) {
            if (sync_on_capture_) (void) cudaStreamSynchronize(stream_);
            else (void) cudaStreamQuery(stream_);
        }
        for (size_t i = 0; i < qs.size(); ++i) w1[i] = h.load_write_index(qs[i]);
        out.clear();
        q_used = q_;
        if (w0_out) *w0_out = w0[0];
        if (w1_out) *w1_out = w1[0];
        if (err != cudaSuccess) return false;
        size_t best_adv = qs.size();
        for (size_t i = 0; i < qs.size(); ++i) {
            if (w1[i] <= w0[i] || w1[i] - w0[i] > qs[i]->size) continue;
            if (best_adv == qs.size()) best_adv = i;
            const auto* ring = (const hsa_kernel_dispatch_packet_t*) qs[i]->base_address;
            std::vector<hsa_kernel_dispatch_packet_t> cand;
            cand.reserve(w1[i] - w0[i]);
            for (uint64_t k = w0[i]; k < w1[i]; ++k) cand.push_back(ring[k & (qs[i]->size - 1)]);
            size_t lead = 0, nk = 0;
            if (kernel_slice(cand, nodes, lead, nk)) {
                out = std::move(cand);
                q_used = qs[i];
                if (w0_out) *w0_out = w0[i];
                if (w1_out) *w1_out = w1[i];
                return true;
            }
        }
        if (best_adv < qs.size()) {
            const auto* ring = (const hsa_kernel_dispatch_packet_t*) qs[best_adv]->base_address;
            out.reserve(w1[best_adv] - w0[best_adv]);
            for (uint64_t k = w0[best_adv]; k < w1[best_adv]; ++k) out.push_back(ring[k & (qs[best_adv]->size - 1)]);
            q_used = qs[best_adv];
            if (w0_out) *w0_out = w0[best_adv];
            if (w1_out) *w1_out = w1[best_adv];
            return true;
        }
        return false;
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
    static bool kernel_slice(const std::vector<hsa_kernel_dispatch_packet_t>& p, size_t nodes, size_t& lead, size_t& nk) {
        // Allow up to 2 leading non-kernel sync/barrier packets (e.g. from prior hipStreamWaitValue64/hipStreamWaitEvent
        // on this stream) before the contiguous run of `nodes` kernel packets, followed by 1-2 dependency-free barrier-ANDs.
        lead = 0;
        while (lead < p.size() && lead < 4 && !is_kernel(p[lead])) ++lead;
        nk = 0;
        while (lead + nk < p.size() && is_kernel(p[lead + nk])) ++nk;
        if (nk != nodes) return false;
        const size_t tail = p.size() - (lead + nk);
        if (tail == 0 || tail > 3) return false;
        for (size_t i = lead + nk; i < p.size(); ++i) {
            const auto* b = (const hsa_barrier_and_packet_t*) &p[i];
            if (b->reserved0 != 0) return false;
            for (int d = 0; d < 5; ++d) if (b->dep_signal[d].handle != 0) return false;
        }
        return true;
    }
    bool capture(cudaGraphExec_t graph, Tape& t, size_t nodes, cudaError_t& err) {
        std::vector<hsa_kernel_dispatch_packet_t> p;
        hsa_queue_t* q_used = q_;
        uint64_t w0 = 0, w1 = 0;
        const bool got = snap(graph, nodes, p, q_used, err, &w0, &w1);
        if (err != cudaSuccess) return true;   // the launch itself failed: the caller reports it
        size_t lead = 0, nk = 0;
        const bool ok = got && kernel_slice(p, nodes, lead, nk);
        auto give_up = [&](const char* why) {
            t.dead = true;
            t.cap.clear();
            t.cap_args.clear();
            if (own_dispatch_log())
                std::fprintf(stderr, "strata own-dispatch: card %d: exec %p (%zu nodes) stays on hipGraphLaunch: %s\n", device_,
                             (void*) graph, nodes, why);
            return true;
        };
        if (!ok) {
            if (own_dispatch_log()) {
                size_t ktot = 0, kfirst = p.size(), klast = 0;
                for (size_t i = 0; i < p.size(); ++i)
                    if (is_kernel(p[i])) { ++ktot; if (kfirst == p.size()) kfirst = i; klast = i; }
                std::fprintf(stderr, "strata own-dispatch: card %d: exec %p (%zu nodes) capture try %d miss: got=%d q=%p w=[%llu..%llu] total=%zu lead=%zu nk=%zu ktot=%zu kspan=[%zu..%zu]\n",
                             device_, (void*) graph, nodes, t.launches, (int) got, (void*) q_used, (unsigned long long) w0, (unsigned long long) w1, p.size(), lead, nk, ktot, kfirst, klast);
            }
            // another stream's packets in the same queue, or a node HIP does not submit as one kernel packet: retry before giving up
            if (t.launches < kFirstCapture + 12) return true;
            return give_up("its packets do not map one kernel packet per node");
        }
        if (lead > 0) p.erase(p.begin(), p.begin() + (std::ptrdiff_t) lead);
        p.resize(nk);
        std::vector<std::vector<uint8_t>> args;
        if (!snap_args(p, args)) return give_up("kernel arguments not readable");
        if (t.cap.empty()) {
            t.q = q_used;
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
            t.q = q_used;
            t.cap = std::move(p);   // compare the next launch with this one
            t.cap_args = std::move(args);
            if (t.launches < kFirstCapture + 4) return true;
            return give_up("two launches did not submit the same packets");
        }
        t.q = q_used;
        return build(graph, t, nodes);
    }
    bool build(cudaGraphExec_t graph, Tape& t, size_t nodes) {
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
        if (cudaMalloc((void**) &t.karg, host.size()) != cudaSuccess) {
            t.karg = nullptr;
            (void) cudaGetLastError();
            t.dead = true;
            return true;
        }
        if (cudaMemcpy(t.karg, host.data(), host.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            retire(t.karg);
            t.karg = nullptr;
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
            const uint16_t h = (uint16_t) ((HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
                                           (acq << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE) | (rel << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE));
            t.hdr[i] = (uint32_t) h | ((uint32_t) t.cap[i].setup << 16);
        }
        t.cap.clear();
        t.cap_args.clear();
        t.ready = true;
        if (own_dispatch_log()) {
            std::fprintf(stderr, "strata own-dispatch: card %d: exec %p (%zu nodes) captured on q=%p: %zu packets, %d keep the packet acquire\n",
                         device_, (void*) graph, nodes, (void*) (t.q != nullptr ? t.q : q_), n, keep);
            for (auto& kv : kept) std::fprintf(stderr, "strata own-dispatch:   keeps acquire x%d %s\n", kv.second, kv.first.c_str());
        }
        return true;
    }
    bool replay(Tape& t, cudaError_t& err) {
        const OwnDispatchHsa& h = OwnDispatchHsa::get();
        hsa_queue_t* rq = t.q != nullptr ? t.q : q_;
        const uint64_t n = t.pk.size();
        // room in the ring: the launch must never wait for the GPU (the window waits on host flags this thread serves)
        if (h.load_write_index(rq) + n + 64 > h.load_read_index(rq) + rq->size) return false;
        const uint64_t w = h.add_write_index(rq, n);
        while (w + n > h.load_read_index(rq) + rq->size) {}   // (another producer raced in: its packets drain on their own)
        auto* ring = (hsa_kernel_dispatch_packet_t*) rq->base_address;
        const uint64_t mask = rq->size - 1;
        for (uint64_t i = 0; i < n; ++i) {
            hsa_kernel_dispatch_packet_t* p = &ring[(w + i) & mask];
            std::memcpy(((char*) p) + 4, ((const char*) &t.pk[i]) + 4, sizeof(*p) - 4);
            __atomic_store_n((uint32_t*) p, t.hdr[i], __ATOMIC_RELEASE);
        }
        h.store_doorbell(rq->doorbell_signal, (hsa_signal_value_t) (w + n - 1));
        --sig_next_;
        err = hipStreamWaitValue64(stream_, (void*) &sig_->value, (uint64_t) sig_next_, hipStreamWaitValueEq, ~0ull);
        return true;
    }

    int device_;
    cudaStream_t stream_;
    bool sync_on_capture_ = false;
    bool broken_ = false;
    hsa_queue_t* q_ = nullptr;
    amd_signal_t* sig_ = nullptr;
    int64_t sig_next_ = 0;
    unsigned long long* probe_ = nullptr;
    std::unordered_map<cudaGraphExec_t, Tape> tapes_;
    std::unordered_map<uint64_t, KInfo> kinfo_;
    std::map<uint64_t, std::string> names_;
    std::vector<char*> retired_;
    std::vector<void*> stages_;   // pinned staging of dev_read (every size it grew to)
    void* stage_ = nullptr;
    size_t stage_cap_ = 0;
    std::unordered_map<cudaGraphExec_t, size_t> nodes_;
};

}  // namespace strata::core

#endif  // STRATA_USE_HIP && !_WIN32
