#pragma once
// Included only by STRATA_ENABLE_HIP builds. CUDA builds use NVIDIA headers.
#if defined(_WIN32)
// hip_runtime.h pulls in <windows.h> on Windows: keep its min/max macros and the rarely used APIs out of the engine.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
#endif
#include "host_lock.hpp"   // cudaHostAlloc / cudaMallocHost blocks are mlock'ed; after the #undef above: it includes libstdc++ headers (#65)
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/platform/capture_gate.hpp"   // [claude 12-28] synchronous calls wait while another thread records a graph, and the other way round
namespace strata::hip_compat {
inline hipError_t sync_memcpy(void* d, const void* s, size_t n, hipMemcpyKind k) { const capture_gate::Sync g; return hipMemcpy(d, s, n, k); }
inline hipError_t sync_memset(void* d, int v, size_t n) { const capture_gate::Sync g; return hipMemset(d, v, n); }
inline hipError_t sync_device() { const capture_gate::Sync g; return hipDeviceSynchronize(); }
inline hipError_t capture_begin(hipStream_t s, hipStreamCaptureMode m) {
    capture_gate::capture_enter();
    const hipError_t e = hipStreamBeginCapture(s, m);
    if (e != hipSuccess) capture_gate::capture_leave();
    return e;
}
inline hipError_t capture_end(hipStream_t s, hipGraph_t* g) {
    const hipError_t e = hipStreamEndCapture(s, g);
    capture_gate::capture_leave();
    return e;
}
}  // namespace strata::hip_compat
#define STRATA_CAPTURE_GATE 1
#endif
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaDeviceProp hipDeviceProp_t
#if defined(STRATA_CAPTURE_GATE)
#define cudaDeviceSynchronize ::strata::hip_compat::sync_device
#else
#define cudaDeviceSynchronize hipDeviceSynchronize
#endif
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorLaunchTimeout hipErrorLaunchTimeOut
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost ::strata::hip_compat::host_free   // forgets the lock record, then hipHostFree / hipFreeHost
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphUpload hipGraphUpload
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc ::strata::hip_compat::host_alloc   // hipHostMalloc, then mlock (host_lock.hpp)
#if HIP_VERSION_MAJOR < 7
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#else
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostAllocPortable hipHostAllocPortable
#endif
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaHostUnregister hipHostUnregister
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMalloc hipMalloc
#define cudaMallocHost(...) (::strata::hip_compat::malloc_host(__VA_ARGS__))
#if defined(_WIN32)
// Windows: hipMemGetInfo counts this process's own allocations only, so the desktop's and other programs' share of
// the card is invisible to it, and VRAM sized by it overfills the card (WDDM then moves memory out to system RAM and
// the GPU slows down).  Its free figure is lowered by what Windows' video memory budget for this process withholds
// (src/core/device.cu; STRATA_WDDM_BUDGET=0: hipMemGetInfo as it is).
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes);
}
#define cudaMemGetInfo ::strata::hip_compat::mem_get_info
#else
#define cudaMemGetInfo hipMemGetInfo
#endif
#if defined(STRATA_CAPTURE_GATE)
#define cudaMemcpy ::strata::hip_compat::sync_memcpy
#else
#define cudaMemcpy hipMemcpy
#endif
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#if defined(STRATA_CAPTURE_GATE)
#define cudaMemset ::strata::hip_compat::sync_memset
#else
#define cudaMemset hipMemset
#endif
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#if defined(STRATA_CAPTURE_GATE)
#define cudaStreamBeginCapture ::strata::hip_compat::capture_begin
#else
#define cudaStreamBeginCapture hipStreamBeginCapture
#endif
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#if __has_include("strata/core/geometry_selected.hpp") && defined(__cplusplus)
// [claude 12-21] rel21b (Fable K1): every stream is recorded with its creation site and, probed once while it is still empty,
// the hardware queue HIP gave it - so a verify window spinning on a queue another stream shares is named at READY and in a
// stall report (strata_streams::report).  The probe comes from the kernel library (g_probe; null in binaries without it).
#include <cstdio>
#include <ctime>
#include <hsa/amd_hsa_queue.h>
#include <mutex>
#include <vector>
namespace strata_streams {
struct Rec { hipStream_t s; const char* file; int line; unsigned long long queue; };
inline std::mutex g_mu;
inline std::vector<Rec> g_recs;
inline void (*g_probe)(unsigned long long* out, hipStream_t s) = nullptr;
inline bool g_ready = false;   // before READY streams are only recorded: a probe would give each queue its first work in
                               // creation order and move the queues' pipe placement off the primed one (Q8 192K prefill
                               // -2.3 % in 2 of 3 starts); probe_all() at READY probes them after the load has used them
inline unsigned long long probe_one(hipStream_t s) {
    unsigned long long q = 0;
    if (g_probe != nullptr) {
        unsigned long long* buf = nullptr;
        // portable: the stream may belong to another card than the current one (TP: card 1's streams were probed from card 0)
        if (hipHostMalloc((void**) &buf, 64, hipHostMallocMapped | hipHostMallocPortable) == hipSuccess) {
            for (int i = 0; i < 8; ++i) buf[i] = 0;
            // launch from the stream's own card (TP: card 1's 12 streams did not probe from card 0's context)
            int cur = -1, dev = -1;
            (void) hipGetDevice(&cur);
            if (s != nullptr && hipStreamGetDevice(s, &dev) == hipSuccess && dev >= 0 && dev != cur) (void) hipSetDevice(dev);
            (void) hipGetLastError();
            g_probe(buf, s);
            const bool launched = hipGetLastError() == hipSuccess;
            if (dev >= 0 && dev != cur && cur >= 0) (void) hipSetDevice(cur);
            if (!launched) { (void) hipHostFree(buf); return 2; }   // 2 = the probe could not be launched on this stream
            // poll, never block: a stream created while a window spins on the queue it landed on would wait forever
            bool done = false;
            for (int i = 0; i < 2000 && !done; ++i) {
                done = ((volatile unsigned long long*) buf)[2] == 1;
                if (!done) { struct timespec ts{0, 100000}; nanosleep(&ts, nullptr); }
            }
            if (done) { q = buf[0]; (void) hipHostFree(buf); }
            else q = 1;   // 1 = the probe did not run within 200 ms (the queue is busy or spinning); buf stays (the kernel owns it)
        }
        (void) hipGetLastError();
    }
    return q;
}
inline void note(hipStream_t s, const char* file, int line) {
    const unsigned long long q = g_ready ? probe_one(s) : 0;
    std::lock_guard<std::mutex> lk(g_mu);
    g_recs.push_back({s, file, line, q});
}
// What a stream is for (the critical ones below)
enum class Role { window, prompt, beside };
struct Crit { hipStream_t s; const char* name; Role role; };
inline std::vector<Crit> g_crit;
inline void drop(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (size_t i = 0; i < g_crit.size(); ++i) if (g_crit[i].s == s) { g_crit.erase(g_crit.begin() + (long) i); break; }
    for (size_t i = 0; i < g_recs.size(); ++i) if (g_recs[i].s == s) { g_recs.erase(g_recs.begin() + (long) i); break; }
}
inline unsigned long long queue_of(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Rec& r : g_recs) if (r.s == s) return r.queue;
    return 0;
}
// The critical streams (Fable K1 rule H*).  window: a stream verify windows run and spin on - each Verifier's own, on every
// card (Verifier::init marks it; [claude 12-25] the engine's main stream was taken for it until then, but that one carries
// the prompt path).  beside: a stream whose work the host may wait for WHILE a window spins - each card's expert-adapt
// stream, the MTP draft stream.  prompt: the engine's main stream.  A `beside` stream must have a hardware queue apart from
// every other critical stream.  All three known hangs had two of them on one queue (main + MTP, MTP + adapt, main + adapt)
// with every queue drained (AQL write == read at the stall): a kernel at the head of a shared queue waits for CUs the
// spinning window holds, and the work behind it (what the host waits for) never starts.  DFlash2's draft streams are not
// critical: their rounds run between windows, and production one-card DFlash2 has shared df2b + adapt for months.  A
// violation = WARNING + the stall report's first line; other sharing is listed only.
inline void mark_critical(hipStream_t s, const char* name, Role role) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Crit& c : g_crit) if (c.s == s) return;   // (verifiers that share one stream)
    g_crit.push_back({s, name, role});
}
inline unsigned long long queue_locked(hipStream_t s) {
    for (const Rec& r : g_recs) if (r.s == s) return r.queue;
    return 0;
}
// is `q` a hardware queue verify windows spin on?  A stream made after READY that lands on one is recreated (the runtime
// hands queues out in turn, so holding the first attempt moves the next one on), at most 3 times, and named if it still
// shares (Fable K1 self-heal)
inline bool window_queue_locked(unsigned long long q) {
    if (q <= 2) return false;
    for (const Crit& c : g_crit) if (c.role == Role::window && queue_locked(c.s) == q) return true;
    return false;
}
inline bool window_queue(unsigned long long q) { std::lock_guard<std::mutex> lk(g_mu); return window_queue_locked(q); }
// at READY: probe every stream recorded during the load, then probe (and heal) each later stream at its creation
inline void probe_all() {
    std::vector<hipStream_t> todo;
    { std::lock_guard<std::mutex> lk(g_mu); for (const Rec& r : g_recs) if (r.queue == 0) todo.push_back(r.s); }
    for (hipStream_t s : todo) {
        const unsigned long long q = probe_one(s);
        std::lock_guard<std::mutex> lk(g_mu);
        for (Rec& r : g_recs) if (r.s == s) r.queue = q;
    }
    g_ready = true;
}
inline void warn_shared(hipStream_t s, const char* file, int line) {
    const unsigned long long q = queue_of(s);
    if (q <= 1) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!window_queue_locked(q)) return;   // sharing among the other streams is normal (one-card DFlash2 always ran so); READY lists it
    for (const Rec& r : g_recs)
        if (r.s != s && r.queue == q) {
            std::fprintf(stderr, "strata streams: WARNING: the stream made at %s:%d shares hardware queue %#llx with %s:%d (a verify "
                         "windows' queue: a window can wait forever for work behind it)\n", file, line, q, r.file, r.line);
            return;
        }
}
template <class Make>
inline hipError_t create_healed(hipStream_t* s, Make make, const char* file, int line) {
    hipError_t e = make(s);
    if (e != hipSuccess) return e;
    note(*s, file, line);
    std::vector<hipStream_t> held;
    while (g_ready && window_queue(queue_of(*s)) && held.size() < 3) {
        hipStream_t t = nullptr;
        if (make(&t) != hipSuccess) { (void) hipGetLastError(); break; }
        note(t, file, line);
        held.push_back(*s);
        *s = t;
    }
    for (hipStream_t h : held) { drop(h); (void) hipStreamDestroy(h); }
    if (!held.empty())
        std::fprintf(stderr, "strata streams: the stream made at %s:%d was recreated %zu time(s) to leave the verify windows' queue%s\n",
                     file, line, held.size(), window_queue(queue_of(*s)) ? " - it still shares it" : "");
    warn_shared(*s, file, line);
    return e;
}
inline hipError_t create(hipStream_t* s, unsigned flags, const char* file, int line) {
    return create_healed(s, [flags](hipStream_t* t) { return hipStreamCreateWithFlags(t, flags); }, file, line);
}
inline hipError_t destroy(hipStream_t s) { drop(s); return hipStreamDestroy(s); }
inline hipError_t create_prio(hipStream_t* s, unsigned flags, int prio, const char* file, int line) {
    return create_healed(s, [flags, prio](hipStream_t* t) { return hipStreamCreateWithPriority(t, flags, prio); }, file, line);
}
// [claude 12-23] after READY: is `s` on the hardware queue of one of `apart` (or of the verify windows)?  Then make it again (the runtime hands
// queues out in turn: held attempts move the next one on), at most `tries` times.  Roles, not a queue count, decide who may share
// a queue.  Call it with the stream's card current.  The result: how many times it was made again, or -(that + 1) when it still shares
inline int settle(hipStream_t* s, const hipStream_t* apart, int n_apart, const char* file, int line, int tries = 12) {
    auto clash = [&](unsigned long long q) {
        if (q <= 2) return false;
        if (window_queue(q)) return true;
        for (int i = 0; i < n_apart; ++i) if (apart[i] != nullptr && queue_of(apart[i]) == q) return true;
        return false;
    };
    if (!g_ready || *s == nullptr) return 0;
    std::vector<hipStream_t> held;
    int made = 0;
    while (clash(queue_of(*s)) && made < tries) {
        hipStream_t t = nullptr;
        if (hipStreamCreateWithFlags(&t, hipStreamNonBlocking) != hipSuccess) { (void) hipGetLastError(); break; }
        note(t, file, line);
        held.push_back(*s); *s = t; ++made;
    }
    const bool left = clash(queue_of(*s));
    for (hipStream_t h : held) { drop(h); (void) hipStreamDestroy(h); }
    return left ? -made - 1 : made;
}
// [claude 12-27] after READY: makes `s` again until it is on `with`'s hardware queue (at most `tries` times); true when it is
inline bool settle_onto(hipStream_t* s, hipStream_t with, const char* file, int line, int tries = 12) {
    const unsigned long long want = queue_of(with);
    if (!g_ready || *s == nullptr || want <= 2) return false;
    std::vector<hipStream_t> held;
    while (queue_of(*s) != want && (int) held.size() < tries) {
        hipStream_t t = nullptr;
        if (hipStreamCreateWithFlags(&t, hipStreamNonBlocking) != hipSuccess) { (void) hipGetLastError(); break; }
        note(t, file, line);
        held.push_back(*s); *s = t;
    }
    for (hipStream_t h : held) { drop(h); (void) hipStreamDestroy(h); }
    return queue_of(*s) == want;
}
// [claude 12-25] a critical stream nothing has been captured on yet (the expert-adapt streams), at READY and with its card current: made again
// until its queue is apart from every other critical stream's.  The caller hands the new handle to whoever kept the old one
inline int settle_critical(hipStream_t* s, const char* file, int line) {
    std::vector<hipStream_t> apart;
    Crit self{nullptr, nullptr, Role::beside};
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (const Crit& c : g_crit) if (c.s == *s) self = c; else apart.push_back(c.s);
    }
    if (self.name == nullptr) return 0;
    const int r = settle(s, apart.data(), (int) apart.size(), file, line);
    if (r < 0) (void) settle(s, nullptr, 0, file, line);   // more critical streams than queues: at least off the windows'
    mark_critical(*s, self.name, self.role);   // (drop took the old handle out; a new stream may have its address)
    return r;
}
inline bool critical_shared_locked() {
    for (size_t i = 0; i < g_crit.size(); ++i)
        for (size_t j = i + 1; j < g_crit.size(); ++j) {
            if (g_crit[i].role != Role::beside && g_crit[j].role != Role::beside) continue;
            const unsigned long long q = queue_locked(g_crit[i].s);
            if (q > 2 && q == queue_locked(g_crit[j].s)) return true;
        }
    return false;
}
inline bool critical_shared() { std::lock_guard<std::mutex> lk(g_mu); return critical_shared_locked(); }
// every hardware queue with more than one live stream, with the streams' creation sites (no GPU work)
inline void report(std::FILE* f, const char* when) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::vector<unsigned long long> qs;
    for (const Rec& r : g_recs) { bool seen = false; for (auto q : qs) seen |= q == r.queue; if (!seen) qs.push_back(r.queue); }
    const bool crit_shared = critical_shared_locked();
    size_t nq = 0;
    for (auto q : qs) nq += q > 2;
    std::fprintf(f, "strata streams (%s): %zu streams on %zu hardware queues%s\n", when, g_recs.size(), nq,
                 crit_shared ? " - WARNING: an expert-adapt or MTP draft stream shares a hardware queue with a verify window's, the prompt's "
                 "or another of them; a verify window can then wait forever (raise GPU_MAX_HW_QUEUES to the card's slots)" : "");
    int unk = 0;
    for (const Rec& r : g_recs) unk += r.queue <= 2;
    if (unk > 0) std::fprintf(f, "  %d stream(s) not identified (not probed yet, the probe did not run within 200 ms, or could not launch)\n", unk);
    for (auto q : qs) {
        if (q <= 2) continue;
        int n = 0;
        for (const Rec& r : g_recs) n += r.queue == q;
        if (n < 2) continue;
        std::fprintf(f, "  queue %#llx shared by %d:", q, n);
        for (const Rec& r : g_recs) if (r.queue == q) {
            const char* b = r.file; for (const char* c = r.file; *c; ++c) if (*c == '/') b = c + 1;
            const char* cn = nullptr;
            for (const Crit& c : g_crit) if (c.s == r.s) cn = c.name;
            std::fprintf(f, " %s:%d%s%s%s", b, r.line, cn ? " [" : "", cn ? cn : "", cn ? "]" : "");
        }
        if (q > 2) {   // Fable: which stream is stuck behind which - the queue's AQL write / read indexes
            const amd_queue_t* aq = (const amd_queue_t*) (uintptr_t) q;
            std::fprintf(f, " (write %llu read %llu)", (unsigned long long) aq->write_dispatch_id, (unsigned long long) aq->read_dispatch_id);
        }
        std::fprintf(f, "\n");
    }
}
}  // namespace strata_streams
#define hipStreamCreateWithPriority(s, f, p) strata_streams::create_prio((s), (f), (p), __FILE__, __LINE__)
#define cudaStreamCreate(s) strata_streams::create((s), hipStreamDefault, __FILE__, __LINE__)
#define cudaStreamCreateWithFlags(s, f) strata_streams::create((s), (f), __FILE__, __LINE__)
#define cudaStreamDestroy(s) strata_streams::destroy((s))
#else
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#endif
#if defined(STRATA_CAPTURE_GATE)
#define cudaStreamEndCapture ::strata::hip_compat::capture_end
#else
#define cudaStreamEndCapture hipStreamEndCapture
#endif
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

namespace strata::hip_compat {
template <typename T>
inline hipError_t malloc_host(T** pointer, size_t bytes) {
    return host_alloc(pointer, bytes, hipHostMallocDefault);
}
}  // namespace strata::hip_compat

template <typename Kernel>
inline hipError_t cudaFuncSetAttribute(Kernel kernel, hipFuncAttribute attribute, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                     hipGraphNode_t* error, char* log, size_t size) {
    return hipGraphInstantiate(exec, graph, error, log, size);
}
#define __trap() __builtin_trap()   // the compiled-out sm_80 paths (never selected on AMD)
#if defined(STRATA_CAPTURE_GATE)
#define cudaMemcpyToSymbol(symbol, ...) ::strata::capture_gate::synced([&] { return hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__); })
#else
#define cudaMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#endif
#if defined(STRATA_CAPTURE_GATE)
#define cudaMemcpyFromSymbol(dst, symbol, ...) ::strata::capture_gate::synced([&] { return hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__); })
#else
#define cudaMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)
#endif

#include "intrinsics.hpp"
