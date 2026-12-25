// src/core/launch_list.cpp - [claude 12-24] launch_list.hpp.  Built into selected-geometry HIP builds only (CMakeLists.txt adds the --wrap options).
#include "strata/core/launch_list.hpp"
#include "strata/core/vmm.hpp"

#if defined(STRATA_USE_HIP) && !defined(_WIN32) && __has_include("strata/core/geometry_selected.hpp")
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace strata::core {
namespace {
thread_local LaunchList* g_list = nullptr;
thread_local LaunchList::Mode g_mode = LaunchList::OFF;

const std::vector<LaunchList::Param>* params_of(const void* fn) {
    static std::mutex mu;
    static std::unordered_map<const void*, std::unique_ptr<std::vector<LaunchList::Param>>>& tab = *new std::unordered_map<const void*, std::unique_ptr<std::vector<LaunchList::Param>>>;
    std::lock_guard<std::mutex> lk(mu);
    auto it = tab.find(fn);
    if (it != tab.end()) return it->second.get();
    std::unique_ptr<std::vector<LaunchList::Param>> p;
    hipFunction_t f = nullptr;
    if (hipGetFuncBySymbol(&f, fn) == hipSuccess && f != nullptr) {
        p = std::make_unique<std::vector<LaunchList::Param>>();
        for (size_t i = 0;; ++i) {
            size_t off = 0, len = 0;
            if (hipKernelGetParamInfo((hipKernel_t) f, i, &off, &len) != hipSuccess) break;   // past the last one
            p->push_back({(uint32_t) off, (uint32_t) len});
        }
        (void) hipGetLastError();
    }
    return tab.emplace(fn, std::move(p)).first->second.get();
}
void take(const void* fn, dim3 blocks, dim3 group, void** a, size_t shared, hipStream_t s) {
    LaunchList& l = *g_list;
    if (l.foreign != nullptr) return;
    if (s != l.stream) { l.foreign = "a launch on another stream"; return; }
    if (shared != 0) { l.foreign = "a launch with dynamic shared memory"; return; }
    const std::vector<LaunchList::Param>* p = params_of(fn);
    if (p == nullptr) { l.foreign = "a kernel HIP does not describe"; return; }
    LaunchList::Launch x;
    x.fn = fn; x.params = p;
    x.blocks[0] = blocks.x; x.blocks[1] = blocks.y; x.blocks[2] = blocks.z;
    x.group[0] = group.x; x.group[1] = group.y; x.group[2] = group.z;
    for (const auto& q : *p) x.arg_len = std::max(x.arg_len, q.off + q.len);
    x.arg_at = (uint32_t) l.args.size();
    l.args.resize(l.args.size() + x.arg_len, 0);
    for (size_t i = 0; i < p->size(); ++i) std::memcpy(l.args.data() + x.arg_at + (*p)[i].off, a[i], (*p)[i].len);
    l.v.push_back(x);
}
bool swallowed(const char* what) {   // true: recording, the call does not go to HIP
    if (g_mode == LaunchList::OFF) return false;
    if (g_list->foreign == nullptr) g_list->foreign = what;
    return g_mode == LaunchList::RECORD;
}
}  // namespace

void LaunchList::begin(Mode m, cudaStream_t s) {
    v.clear(); args.clear(); foreign = nullptr; stream = s;
    g_list = this; g_mode = m;
}
void LaunchList::end() { g_mode = OFF; g_list = nullptr; }

cudaGraphExec_t launch_token() {
    static std::atomic<uintptr_t> n{0};
    return (cudaGraphExec_t) ((++n << 4) | 1u);
}
}  // namespace strata::core

using strata::core::g_list;
using strata::core::g_mode;
using strata::core::LaunchList;
using strata::core::swallowed;
extern "C" {
hipError_t __real_hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t);
hipError_t __wrap_hipLaunchKernel(const void* f, dim3 blocks, dim3 group, void** a, size_t shared, hipStream_t s) {
    if (g_mode != LaunchList::OFF) {
        strata::core::take(f, blocks, group, a, shared, s);
        if (g_mode == LaunchList::RECORD) return hipSuccess;
    }
    return __real_hipLaunchKernel(f, blocks, group, a, shared, s);
}
hipError_t __real_hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus*);
hipError_t __wrap_hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) {
    if (g_mode == LaunchList::RECORD && st != nullptr) { *st = hipStreamCaptureStatusActive; return hipSuccess; }
    return __real_hipStreamIsCapturing(s, st);
}
#define STRATA_LL_CALL(name, decl, args) \
    hipError_t __real_##name decl;       \
    hipError_t __wrap_##name decl { return swallowed(#name) ? hipSuccess : __real_##name args; }
// (a chunk of the elastic memory is open to its own card only: to the copy's cards before it is queued, vmm.hpp)
bool copy_reaches(const void* d, uint64_t dn, const void* s, uint64_t sn, hipStream_t q, int dd, int sd) {
    const int od = strata::core::vmm_owner(d), os = strata::core::vmm_owner(s);
    if (od < 0 && os < 0) return true;
    hipDevice_t on = -1;
    if ((q != nullptr ? hipStreamGetDevice(q, &on) : hipGetDevice(&on)) != hipSuccess) { (void) hipGetLastError(); on = -1; }
    for (const int c : {(int) on, dd, sd, od, os}) {
        if (c < 0) continue;
        if (od >= 0 && c != od && !strata::core::vmm_peer_ready(d, dn, c, true)) return false;
        if (os >= 0 && c != os && !strata::core::vmm_peer_ready(s, sn, c, true)) return false;
    }
    return true;
}
hipError_t __real_hipMemcpyPeerAsync(void* d, int dd, const void* s, int sd, size_t n, hipStream_t q);
hipError_t __wrap_hipMemcpyPeerAsync(void* d, int dd, const void* s, int sd, size_t n, hipStream_t q) {
    if (swallowed("hipMemcpyPeerAsync")) return hipSuccess;
    return copy_reaches(d, n, s, n, q, dd, sd) ? __real_hipMemcpyPeerAsync(d, dd, s, sd, n, q) : hipErrorInvalidValue;
}
hipError_t __real_hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t q);
hipError_t __wrap_hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t q) {
    if (swallowed("hipMemcpyAsync")) return hipSuccess;
    if (k != hipMemcpyHostToDevice && k != hipMemcpyDeviceToHost && !copy_reaches(d, n, s, n, q, -1, -1)) return hipErrorInvalidValue;
    return __real_hipMemcpyAsync(d, s, n, k, q);
}
hipError_t __real_hipMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t q);
hipError_t __wrap_hipMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t q) {
    if (swallowed("hipMemcpy2DAsync")) return hipSuccess;
    if (h > 0 && k != hipMemcpyHostToDevice && k != hipMemcpyDeviceToHost && !copy_reaches(d, dp * (h - 1) + w, s, sp * (h - 1) + w, q, -1, -1)) return hipErrorInvalidValue;
    return __real_hipMemcpy2DAsync(d, dp, s, sp, w, h, k, q);
}
STRATA_LL_CALL(hipMemsetAsync, (void* d, int v, size_t n, hipStream_t q), (d, v, n, q))
STRATA_LL_CALL(hipMemsetD32Async, (hipDeviceptr_t d, int v, size_t n, hipStream_t q), (d, v, n, q))
STRATA_LL_CALL(hipEventRecord, (hipEvent_t e, hipStream_t q), (e, q))
STRATA_LL_CALL(hipStreamWaitEvent, (hipStream_t q, hipEvent_t e, unsigned int f), (q, e, f))
STRATA_LL_CALL(hipLaunchHostFunc, (hipStream_t q, hipHostFn_t f, void* u), (q, f, u))
STRATA_LL_CALL(hipStreamWaitValue64, (hipStream_t q, void* p, uint64_t v, unsigned int f, uint64_t m), (q, p, v, f, m))
#undef STRATA_LL_CALL
hipError_t __real_hipGraphLaunch(hipGraphExec_t, hipStream_t);
hipError_t __wrap_hipGraphLaunch(hipGraphExec_t x, hipStream_t s) {
    if (strata::core::is_launch_token(x)) return hipErrorInvalidHandle;
    return swallowed("hipGraphLaunch") ? hipSuccess : __real_hipGraphLaunch(x, s);
}
hipError_t __real_hipGraphExecDestroy(hipGraphExec_t);
hipError_t __wrap_hipGraphExecDestroy(hipGraphExec_t x) { return strata::core::is_launch_token(x) ? hipSuccess : __real_hipGraphExecDestroy(x); }
}
#endif
