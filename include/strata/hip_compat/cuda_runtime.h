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
#include "host_lock.hpp"   // cudaHostAlloc / cudaMallocHost blocks are mlock'ed (Fable review-fable-memlock Q1)
// Do not let HIP's legacy macro corrupt libstdc++ attribute names.
#ifdef __noinline__
#undef __noinline__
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
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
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
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#if __has_include("strata/core/geometry_selected.hpp") && defined(__cplusplus)
// [claude 12-21] rel21b (Fable K1): every stream is recorded with its creation site and, probed once while it is still empty,
// the hardware queue HIP gave it - so a verify window spinning on a queue another stream shares is named at READY and in a
// stall report (strata_streams::report).  The probe comes from the kernel library (g_probe; null in binaries without it).
#include <cstdio>
#include <ctime>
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
        if (hipHostMalloc((void**) &buf, 64, hipHostMallocMapped) == hipSuccess) {
            for (int i = 0; i < 8; ++i) buf[i] = 0;
            g_probe(buf, s);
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
inline void drop(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (size_t i = 0; i < g_recs.size(); ++i) if (g_recs[i].s == s) { g_recs.erase(g_recs.begin() + (long) i); break; }
}
inline unsigned long long queue_of(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Rec& r : g_recs) if (r.s == s) return r.queue;
    return 0;
}
// The stream the verify windows spin on (generate.cpp's main stream): a later stream that lands on its queue is
// recreated (the runtime hands queues out in turn, so holding the first attempt moves the next one on), at most 3
// times, and named if it still shares (Fable K1 self-heal).
inline unsigned long long g_spin_q = 0;
inline hipStream_t g_spin_s = nullptr;
inline void mark_spin(hipStream_t s) { g_spin_s = s; }
// The streams the host waits on mid-window (the MTP draft stream): both known hangs had it on a shared queue (21a IQ4:
// with the verify windows' queue; one-card Q4 at 4 queues: with the expert-adapt stream).  Its queue shared with any
// stream = WARNING (Fable K1 hazard rule); other sharing is production-normal (one-card DFlash2) and only listed.
inline std::vector<hipStream_t> g_crit;
inline void mark_critical(hipStream_t s) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_crit.push_back(s);
}
// at READY: probe every stream recorded during the load, then probe (and heal) each later stream at its creation
inline void probe_all() {
    std::vector<hipStream_t> todo;
    { std::lock_guard<std::mutex> lk(g_mu); for (const Rec& r : g_recs) if (r.queue == 0) todo.push_back(r.s); }
    for (hipStream_t s : todo) {
        const unsigned long long q = probe_one(s);
        std::lock_guard<std::mutex> lk(g_mu);
        for (Rec& r : g_recs) if (r.s == s) r.queue = q;
    }
    if (g_spin_s != nullptr) g_spin_q = queue_of(g_spin_s);
    g_ready = true;
}
inline void warn_shared(hipStream_t s, const char* file, int line) {
    const unsigned long long q = queue_of(s);
    if (q <= 1) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (q != g_spin_q) return;   // sharing among the other streams is normal (one-card DFlash2 always ran so); READY lists it
    for (const Rec& r : g_recs)
        if (r.s != s && r.queue == q) {
            std::fprintf(stderr, "strata streams: WARNING: the stream made at %s:%d shares hardware queue %#llx with %s:%d%s\n", file, line, q,
                         r.file, r.line, q == g_spin_q ? " (the verify windows' queue: a window can wait forever for work behind it)" : "");
            return;
        }
}
template <class Make>
inline hipError_t create_healed(hipStream_t* s, Make make, const char* file, int line) {
    hipError_t e = make(s);
    if (e != hipSuccess) return e;
    note(*s, file, line);
    std::vector<hipStream_t> held;
    while (g_spin_q > 1 && queue_of(*s) == g_spin_q && held.size() < 3) {
        hipStream_t t = nullptr;
        if (make(&t) != hipSuccess) { (void) hipGetLastError(); break; }
        note(t, file, line);
        held.push_back(*s);
        *s = t;
    }
    for (hipStream_t h : held) { drop(h); (void) hipStreamDestroy(h); }
    if (!held.empty())
        std::fprintf(stderr, "strata streams: the stream made at %s:%d was recreated %zu time(s) to leave the verify windows' queue%s\n",
                     file, line, held.size(), queue_of(*s) == g_spin_q ? " - it still shares it" : "");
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
inline bool critical_shared() {
    std::lock_guard<std::mutex> lk(g_mu);
    for (hipStream_t c : g_crit) {
        unsigned long long cq = 0;
        for (const Rec& r : g_recs) if (r.s == c) cq = r.queue;
        int n = 0;
        for (const Rec& r : g_recs) n += cq > 1 && r.queue == cq;
        if (n > 1) return true;
    }
    return false;
}
// every hardware queue with more than one live stream, with the streams' creation sites (no GPU work)
inline void report(std::FILE* f, const char* when) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::vector<unsigned long long> qs;
    for (const Rec& r : g_recs) { bool seen = false; for (auto q : qs) seen |= q == r.queue; if (!seen) qs.push_back(r.queue); }
    bool crit_shared = false;
    for (hipStream_t c : g_crit) {
        unsigned long long cq = 0;
        for (const Rec& r : g_recs) if (r.s == c) cq = r.queue;
        int n = 0;
        for (const Rec& r : g_recs) n += cq > 1 && r.queue == cq;
        crit_shared |= n > 1;
    }
    std::fprintf(f, "strata streams (%s): %zu streams on %zu hardware queues%s (0 = not probed)\n", when, g_recs.size(), qs.size(),
                 crit_shared ? " - WARNING: the MTP draft stream shares its hardware queue; a verify window can then wait "
                 "forever for work queued behind it (raise GPU_MAX_HW_QUEUES to the card's slots)" : "");
    for (auto q : qs) {
        int n = 0;
        for (const Rec& r : g_recs) n += r.queue == q;
        if (n < 2 && q != 0) continue;
        std::fprintf(f, "  queue %#llx shared by %d:", q, n);
        for (const Rec& r : g_recs) if (r.queue == q) {
            const char* b = r.file; for (const char* c = r.file; *c; ++c) if (*c == '/') b = c + 1;
            std::fprintf(f, " %s:%d", b, r.line);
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
#define cudaStreamEndCapture hipStreamEndCapture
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
#define cudaMemcpyToSymbol(symbol, ...) hipMemcpyToSymbol(HIP_SYMBOL(symbol), __VA_ARGS__)
#define cudaMemcpyFromSymbol(dst, symbol, ...) hipMemcpyFromSymbol(dst, HIP_SYMBOL(symbol), __VA_ARGS__)

#include "intrinsics.hpp"
