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

// ---- copies of the elastic memory between the cards (vmm.hpp): a chunk is open to its own card only
extern "C" {
hipError_t __real_hipMemcpyPeerAsync(void* d, int dd, const void* s, int sd, size_t n, hipStream_t q);
hipError_t __real_hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t q);
hipError_t __real_hipMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t q);
hipError_t __real_hipEventRecord(hipEvent_t e, hipStream_t q);
hipError_t __real_hipStreamWaitEvent(hipStream_t q, hipEvent_t e, unsigned int f);
hipError_t __real_hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus*);
}
namespace strata::core {
namespace {
constexpr size_t kWirePiece = 16u << 20;
constexpr int kWireSlots = 8;
struct Wire {   // a card's buffer that every card reaches, and a stream of its own for the half of a copy the asking stream's card cannot do
    std::mutex mu;
    std::atomic<uint8_t*> buf{nullptr};
    hipStream_t q = nullptr;
    // (an event is recorded on the card it was made on only: one of each for every card)
    struct Slot { std::mutex mu; hipEvent_t in[8] = {}, out[8] = {}; hipEvent_t last = nullptr; } slot[kWireSlots];
    std::atomic<unsigned> next{0};
};
Wire* wire_of(int c) { static Wire* const w = new Wire[8]; return c >= 0 && c < 8 ? &w[c] : nullptr; }
struct Block { void* d; size_t dp; const void* s; size_t sp; size_t w, h; };   // h rows of w bytes (h = 1: a plain copy)
hipError_t put(const Block& b, hipStream_t q) {
    return b.h == 1 ? __real_hipMemcpyAsync(b.d, b.s, b.w, hipMemcpyDeviceToDevice, q)
                    : __real_hipMemcpy2DAsync(b.d, b.dp, b.s, b.sp, b.w, b.h, hipMemcpyDeviceToDevice, q);
}
// One piece through card `c`'s buffer, in the order of `q`: `pull` - c holds the source: its stream packs, q unpacks; else c holds the
// destination: q packs, its stream unpacks and q waits.  A failure leaves nothing half done that a second try would not write again.
hipError_t wire_piece(Wire& w, int wc, const Block& b, hipStream_t q, int qc, bool pull) {
    const unsigned k = w.next.fetch_add(1) % kWireSlots;
    Wire::Slot& s = w.slot[k];
    std::lock_guard<std::mutex> own(s.mu);
    hipError_t e;
    if (s.last != nullptr && (e = hipEventSynchronize(s.last)) != hipSuccess) return e;
    uint8_t* const at = w.buf.load() + (size_t) k * kWirePiece;
    const Block pack{at, b.w, b.s, b.sp, b.w, b.h}, unpack{b.d, b.dp, at, b.w, b.w, b.h};
    const hipEvent_t q0 = s.out[qc], q1 = s.in[qc], w0 = s.in[wc], w1 = s.out[wc];   // recorded on the asking stream's card, on the buffer's
    std::lock_guard<std::mutex> lk(w.mu);   // the card's stream takes one piece's calls together
    if (pull) {
        s.last = w0;
        if ((e = __real_hipEventRecord(q1, q)) != hipSuccess || (e = __real_hipStreamWaitEvent(w.q, q1, 0)) != hipSuccess) return e;
        e = put(pack, w.q);
        if (const hipError_t r = __real_hipEventRecord(w0, w.q); e == hipSuccess) e = r;
        if (e != hipSuccess || (e = __real_hipStreamWaitEvent(q, w0, 0)) != hipSuccess) return e;
        e = put(unpack, q);
        if (const hipError_t r = __real_hipEventRecord(q0, q); e == hipSuccess) e = r;
        s.last = q0;
        return e;
    }
    s.last = q1;
    e = put(pack, q);
    if (const hipError_t r = __real_hipEventRecord(q1, q); e == hipSuccess) e = r;
    if (e != hipSuccess || (e = __real_hipStreamWaitEvent(w.q, q1, 0)) != hipSuccess) return e;
    e = put(unpack, w.q);
    if (const hipError_t r = __real_hipEventRecord(w1, w.q); e == hipSuccess) e = r;
    s.last = w1;
    return e != hipSuccess ? e : __real_hipStreamWaitEvent(q, w1, 0);
}
enum { DIRECT, OWN, WIRED, FAILED };
/// Before a copy on `q`: DIRECT - every card it needs reaches both sides (chunks are opened for it where that is cheap); OWN - only `q`'s card
/// is known to (opening is slow here): a plain copy on `q`, as the buffer's halves are, not one between two named cards; WIRED - done here.
int cross(const Block& b, hipStream_t q, int dd, int sd, hipError_t& err) {
    const int od = vmm_owner(b.d), os = vmm_owner(b.s);
    if (od < 0 && os < 0) return DIRECT;
    const size_t dn = b.dp * (b.h - 1) + b.w, sn = b.sp * (b.h - 1) + b.w;
    hipDevice_t on = -1;
    if ((q != nullptr ? hipStreamGetDevice(q, &on) : hipGetDevice(&on)) != hipSuccess) { (void) hipGetLastError(); on = -1; }
    if (vmm_peers_slow() && on >= 0) {
        const bool d_far = od >= 0 && od != (int) on && !vmm_open_to(b.d, dn, on), s_far = os >= 0 && os != (int) on && !vmm_open_to(b.s, sn, on);
        if (!d_far && !s_far) return OWN;
        Wire* const w = wire_of(d_far ? od : os);
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (d_far != s_far && w != nullptr && w->buf.load() != nullptr && (b.h == 1 || b.w <= kWirePiece) &&
            (q == nullptr || __real_hipStreamIsCapturing(q, &cap) == hipSuccess) && cap == hipStreamCaptureStatusNone) {
            const size_t rows = b.h == 1 ? 1 : kWirePiece / b.w;
            for (size_t r = 0; r < b.h; r += rows)
                for (size_t x = 0; x < b.w; x += b.h == 1 ? kWirePiece : b.w) {
                    const size_t bytes = b.h == 1 ? std::min(kWirePiece, b.w - x) : b.w, n = std::min(rows, b.h - r);
                    const Block p{(uint8_t*) b.d + r * b.dp + x, b.dp, (const uint8_t*) b.s + r * b.sp + x, b.sp, bytes, n};
                    if ((err = wire_piece(*w, d_far ? od : os, p, q, (int) on, s_far)) != hipSuccess) return FAILED;
                }
            return WIRED;
        }
        (void) hipGetLastError();
    }
    for (const int c : {(int) on, dd, sd, od, os}) {
        if (c < 0) continue;
        if ((od >= 0 && c != od && !vmm_peer_ready(b.d, dn, c, true)) || (os >= 0 && c != os && !vmm_peer_ready(b.s, sn, c, true))) { err = hipErrorInvalidValue; return FAILED; }
    }
    return DIRECT;
}
}
void peer_wire_ready(const int* cards, int n) {
    int was = 0;
    (void) hipGetDevice(&was);
    for (int i = 0; i < n; ++i) {
        Wire* const w = wire_of(cards[i]);
        if (w == nullptr || w->buf.load() != nullptr || hipSetDevice(cards[i]) != hipSuccess) continue;
        void* p = nullptr;
        bool ok = hipStreamCreateWithFlags(&w->q, hipStreamNonBlocking) == hipSuccess;
        for (int c = 0; ok && c < n; ++c) {
            if (cards[c] < 0 || cards[c] >= 8 || hipSetDevice(cards[c]) != hipSuccess) { ok = false; break; }
            for (auto& s : w->slot)
                ok = ok && hipEventCreateWithFlags(&s.in[cards[c]], hipEventDisableTiming) == hipSuccess && hipEventCreateWithFlags(&s.out[cards[c]], hipEventDisableTiming) == hipSuccess;
        }
        ok = ok && hipSetDevice(cards[i]) == hipSuccess;
        ok = ok && hipMalloc(&p, kWirePiece * kWireSlots) == hipSuccess;
        if (ok) w->buf = (uint8_t*) p;
        else (void) hipGetLastError();   // no buffer: the chunks are opened as elsewhere
    }
    (void) hipSetDevice(was);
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
hipError_t __wrap_hipMemcpyPeerAsync(void* d, int dd, const void* s, int sd, size_t n, hipStream_t q) {
    if (swallowed("hipMemcpyPeerAsync")) return hipSuccess;
    hipError_t e = hipSuccess;
    const int how = n == 0 ? strata::core::DIRECT : strata::core::cross({d, n, s, n, n, 1}, q, dd, sd, e);
    if (how == strata::core::OWN) return __real_hipMemcpyAsync(d, s, n, hipMemcpyDeviceToDevice, q);
    return how == strata::core::DIRECT ? __real_hipMemcpyPeerAsync(d, dd, s, sd, n, q) : e;
}
hipError_t __wrap_hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind k, hipStream_t q) {
    if (swallowed("hipMemcpyAsync")) return hipSuccess;
    hipError_t e = hipSuccess;
    const int how = n == 0 || k == hipMemcpyHostToDevice || k == hipMemcpyDeviceToHost ? strata::core::DIRECT : strata::core::cross({d, n, s, n, n, 1}, q, -1, -1, e);
    return how <= strata::core::OWN ? __real_hipMemcpyAsync(d, s, n, k, q) : e;
}
hipError_t __wrap_hipMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t q) {
    if (swallowed("hipMemcpy2DAsync")) return hipSuccess;
    hipError_t e = hipSuccess;
    const int how = w == 0 || h == 0 || k == hipMemcpyHostToDevice || k == hipMemcpyDeviceToHost ? strata::core::DIRECT : strata::core::cross({d, dp, s, sp, w, h}, q, -1, -1, e);
    return how <= strata::core::OWN ? __real_hipMemcpy2DAsync(d, dp, s, sp, w, h, k, q) : e;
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
