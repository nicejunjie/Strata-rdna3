#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

uint64_t vmm_spare_bytes() { return 0; }
void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

#include "strata/core/address_book.hpp"
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4ctx-20261208: the elastic K/V on a tensor-parallel pair - each card's chunks on that card (the device
// current at the call, not the first one), and every range readable and writable from every card that can reach it
// (the prompt path copies K/V pages card to card).  12-25: from another card only once a copy needs it (vmm_peer_ready)
#define STRATA_VMM_PER_DEVICE 1
#else
#define STRATA_VMM_PER_DEVICE 0
#endif
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
#if STRATA_VMM_PER_DEVICE
    int n_dev = 1;
#endif
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* off = std::getenv("STRATA_HIP_VMM");
        if (off != nullptr && off[0] == '0') return;
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
#if STRATA_VMM_PER_DEVICE
        if (hipGetDeviceCount(&a.n_dev) != hipSuccess || a.n_dev < 1) { (void) hipGetLastError(); a.n_dev = 1; }
#endif
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

#if STRATA_VMM_PER_DEVICE
namespace {
// [claude] q4ctx safety: STRATA_VMM_TRACE=1 logs every range reserve and the arena's use
bool vmm_trace() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VMM_TRACE"); return e != nullptr && e[0] == '1'; }();
    return on;
}
// [claude] q4ctx safety (debug, STRATA_Q4_VMM_CHECK=1): every unmap / release waits for every card to go idle first and
// says so when a card still had work queued - a chunk unmapped or released under a copy or kernel still using it is how a
// GPU writes where it should not
void vmm_check_idle(const char* what) {
    static const bool on = [] { const char* e = std::getenv("STRATA_Q4_VMM_CHECK"); return e != nullptr && e[0] == '1'; }();
    if (!on) return;
    int cur = 0, nd = 1;
    if (hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); cur = 0; }
    if (hipGetDeviceCount(&nd) != hipSuccess) { (void) hipGetLastError(); nd = 1; }
    for (int d = 0; d < nd; ++d) {
        if (hipSetDevice(d) != hipSuccess) { (void) hipGetLastError(); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        const hipError_t e = hipDeviceSynchronize();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (e != hipSuccess || us > 2000.0)
            std::fprintf(stderr, "strata vmm: CHECK %s on CUDA%d: the card was busy (%.0f us to idle%s%s)\n", what, d, us,
                         e != hipSuccess ? ", " : "", e != hipSuccess ? hipGetErrorString(e) : "");
    }
    (void) hipSetDevice(cur);
}
}  // namespace
#endif

#if STRATA_VMM_PER_DEVICE
namespace {
// [claude 12-28] chunks given back wait here for the next one asked for on their card: the driver keeps an unmapped and released chunk's memory until its whole
// address range is freed (HIP 7: 840 MiB released, not one of them free again before hipMemAddressFree), and the arena of ranges below never is
struct Spares {
    std::mutex m;
    std::map<VmmChunk, int> dev;   // every chunk made here and its card
    std::vector<std::vector<VmmChunk>> free;
};
Spares& spares() {
    static Spares& s = *new Spares;   // never destroyed (the ranges release from static destructors)
    return s;
}
}  // namespace
uint64_t vmm_spare_bytes() {
    int cur = 0;
    if (!api().ok || hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); return 0; }
    Spares& s = spares();
    std::lock_guard<std::mutex> lk(s.m);
    return (size_t) cur < s.free.size() ? (uint64_t) s.free[(size_t) cur].size() * api().gran : 0;
}
#else
uint64_t vmm_spare_bytes() { return 0; }
#endif
VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
#if STRATA_VMM_PER_DEVICE
    int cur = a.dev;
    if (hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); cur = a.dev; }
    {
        Spares& s = spares();
        std::lock_guard<std::mutex> lk(s.m);
        if ((size_t) cur < s.free.size() && !s.free[(size_t) cur].empty()) {
            const VmmChunk h = s.free[(size_t) cur].back();
            s.free[(size_t) cur].pop_back();
            return h;
        }
    }
    const hipMemAllocationProp prop = alloc_prop(cur);
#else
    const hipMemAllocationProp prop = alloc_prop(a.dev);
#endif
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
#if STRATA_VMM_PER_DEVICE
    { std::lock_guard<std::mutex> lk(spares().m); spares().dev[(VmmChunk) (uintptr_t) h] = cur; }
#endif
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
#if STRATA_VMM_PER_DEVICE
    if (h != 0) vmm_check_idle("release");
    if (h != 0) {
        Spares& s = spares();
        std::lock_guard<std::mutex> lk(s.m);
        if (const auto it = s.dev.find(h); it != s.dev.end()) {
            if (s.free.size() <= (size_t) it->second) s.free.resize((size_t) it->second + 1);
            s.free[(size_t) it->second].push_back(h);
            return;
        }
    }
#endif
    if (h != 0 && api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

#if STRATA_VMM_PER_DEVICE
namespace {
struct VaArena {
    std::mutex m;
    uint64_t base = 0;
    AddressBook book;
};
VaArena& va_arena() {
    static VaArena& v = *new VaArena;   // never destroyed (the ranges release from static destructors)
    return v;
}
bool in_arena(uint64_t p) {
    const VaArena& v = va_arena();
    return v.base != 0 && p >= v.base && p < v.base + v.book.size();
}
}  // namespace
bool vmm_reserve_arena(uint64_t bytes) {
    const Api& a = api();
    VaArena& v = va_arena();
    std::lock_guard<std::mutex> lk(v.m);
    if (!a.ok || v.base != 0 || bytes == 0) return v.base != 0;
    const uint64_t n = (bytes + a.gran - 1) / a.gran * a.gran;
    void* p = nullptr;
    if (hipMemAddressReserve(&p, (size_t) n, 0, nullptr, 0) != hipSuccess || p == nullptr) { (void) hipGetLastError(); return false; }
    v.base = (uint64_t) (uintptr_t) p;
    v.book.reset(n);
    return true;
}
#endif

#if STRATA_VMM_PER_DEVICE
namespace {
struct Ranges {
    std::mutex m;
    std::vector<VmmRange*> all;
};
Ranges& ranges() {
    static Ranges& r = *new Ranges;   // never destroyed (as the arena)
    return r;
}
}  // namespace
int vmm_owner(const void* p) {
    const Api& a = api();
    if (!a.ok) return -1;
    const uint64_t at = (uint64_t) (uintptr_t) p;
    {   // almost every copy: outside the arena, where no range is
        static const bool all_in = [] { const char* e = std::getenv("STRATA_VMM_ARENA_FALLBACK"); return !(e != nullptr && e[0] == '1'); }();
        if (all_in && va_arena().base != 0 && !in_arena(at)) return -1;
    }
    Ranges& rs = ranges();
    std::lock_guard<std::mutex> lk(rs.m);
    for (const VmmRange* r : rs.all)
        if (at >= r->base_ && at < r->base_ + r->h_.size() * a.gran) return r->dev_;
    return -1;
}
bool vmm_open_to(const void* p, uint64_t bytes, int dev) {
    const Api& a = api();
    if (!a.ok || bytes == 0 || dev < 0 || dev >= 8) return true;
    const uint64_t at = (uint64_t) (uintptr_t) p;
    Ranges& rs = ranges();
    std::lock_guard<std::mutex> lk(rs.m);
    for (const VmmRange* r : rs.all) {
        if (at < r->base_ || at >= r->base_ + r->h_.size() * a.gran) continue;
        const size_t lo = (size_t) ((at - r->base_) / a.gran), hi = std::min<size_t>(r->h_.size(), (size_t) ((at + bytes - r->base_ + a.gran - 1) / a.gran));
        for (size_t c = lo; c < hi; ++c)
            if (r->h_[c] != 0 && !(r->on_[c] >> dev & 1)) return false;
        return true;
    }
    return true;
}
namespace {
std::atomic<bool> g_peers_slow{false};
}
bool vmm_peers_slow() { return g_peers_slow.load(std::memory_order_relaxed); }
void vmm_peer_probe(const int* cards, int n) {
    const char* const e = std::getenv("STRATA_PEER_WIRE");
    const Api& a = api();
    if (!a.ok || n < 2 || (e != nullptr && e[0] == '0')) return;
    double worst = 0;
    int was = 0;
    if (hipGetDevice(&was) != hipSuccess) { (void) hipGetLastError(); return; }
    if (e == nullptr)
        for (int i = 0; i < n; ++i) {
            if (hipSetDevice(cards[i]) != hipSuccess) { (void) hipGetLastError(); continue; }
            VmmRange r;
            constexpr int64_t kTry = 96;
            if (!r.reserve((uint64_t) kTry * a.gran) || !r.map_range(0, kTry, [] { return (VmmChunk) 0; })) continue;
            for (int64_t c = 0; c < kTry; ++c) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!vmm_peer_ready(r.base() + (uint64_t) c * a.gran, a.gran, cards[(i + 1) % n], true)) break;
                worst = std::max(worst, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    (void) hipSetDevice(was);
    if (e == nullptr && worst < 10.0) return;
    g_peers_slow = true;
    peer_wire_ready(cards, n);
    std::fprintf(stderr, "strata vmm: opening memory to the other card takes up to %.0f ms here: copies between the cards go through a buffer both reach "
                         "(STRATA_PEER_WIRE=0: they do not)\n", worst);
}
bool vmm_peer_ready(const void* p, uint64_t bytes, int dev, bool copying) {
    const Api& a = api();
    if (!a.ok || bytes == 0 || dev < 0 || dev >= 8) return true;
    if (!copying && vmm_peers_slow()) return true;   // the copy itself sees to it
    const uint64_t at = (uint64_t) (uintptr_t) p;
    Ranges& rs = ranges();
    std::lock_guard<std::mutex> lk(rs.m);
    for (VmmRange* r : rs.all) {
        if (at < r->base_ || at >= r->base_ + r->h_.size() * a.gran) continue;
        const int64_t lo = (int64_t) ((at - r->base_) / a.gran), hi = std::min<int64_t>(r->chunks(), (int64_t) ((at + bytes - r->base_ + a.gran - 1) / a.gran));
        int64_t given = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t c = lo; c < hi; ++c) {
            // on_ 0 with a chunk in it: its own thread has mapped it and not yet opened it to its card (set_access), and what is given
            // here would be taken away by that call; nothing copies to a chunk before it is there
            if (r->h_[(size_t) c] == 0 || r->on_[(size_t) c] == 0 || (r->on_[(size_t) c] >> dev & 1)) continue;
            hipMemAccessDesc dl[8];
            int nd = 0;
            const uint8_t on = (uint8_t) (r->on_[(size_t) c] | 1u << dev);
            for (int d = 0; d < 8; ++d) if (on >> d & 1) {
                dl[nd] = hipMemAccessDesc{};
                dl[nd].location.type = hipMemLocationTypeDevice;
                dl[nd].location.id = d;
                dl[nd++].flags = hipMemAccessFlagsProtReadWrite;
            }
            if (const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (r->base_ + (uint64_t) c * a.gran), (size_t) a.gran, dl, (size_t) nd); e != hipSuccess) {
                fail("hipMemSetAccess (the other card)", e);
                return false;
            }
            r->on_[(size_t) c] = on;
            ++given;
        }
        if (given > 0) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms > 20.0 || vmm_trace())
                std::fprintf(stderr, "strata vmm: %lld chunks opened to CUDA%d in %.1f ms%s\n", (long long) given, dev, ms,
                             copying ? " for a copy" : "");
            // the start's measurement can miss it (the same machine takes 0.3 ms at one start and 150 at the next), and many calls of 15 ms
            // each add up as well: from here on through the buffer
            static double all_ms = 0, said_ms = 0;   // (under the ranges' lock)
            static int64_t all_n = 0;
            all_ms += ms;
            all_n += given;
            if (all_ms - said_ms > 500.0) {
                std::fprintf(stderr, "strata vmm: %.1f s so far spent on opening %lld chunks to the other card\n", all_ms / 1000.0, (long long) all_n);
                said_ms = all_ms;
            }
            static const bool may = [] { const char* e = std::getenv("STRATA_PEER_WIRE"); return !(e && e[0] == '0'); }();
            if (may && all_ms > 40.0 && all_ms / (double) all_n > 2.0 && !g_peers_slow.load() && r->dev_ >= 0) {
                const int two[2] = {r->dev_, dev};
                peer_wire_ready(two, 2);
                g_peers_slow = true;
                std::fprintf(stderr, "strata vmm: opening memory to the other card is slow (%.0f ms for %lld chunks): copies between the cards go through a "
                                     "buffer both reach from here on\n", all_ms, (long long) all_n);
            }
        }
        return true;
    }
    return true;
}
#endif

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
#if STRATA_VMM_PER_DEVICE
    {   // from the start-up arena while it lasts (vmm_reserve_arena)
        VaArena& v = va_arena();
        std::lock_guard<std::mutex> lk(v.m);
        if (v.base != 0)
            if (const uint64_t at = v.book.take(n * a.gran); at != AddressBook::kNone) p = (void*) (uintptr_t) (v.base + at);
        if (vmm_trace())
            std::fprintf(stderr, "strata vmm: reserve %.3f GiB %s (arena %.1f of %.1f GiB used)\n", (double) (n * a.gran) / 1073741824.0,
                         p != nullptr ? "from the arena" : "OUTSIDE the arena", (double) v.book.used() / 1073741824.0, (double) v.book.size() / 1073741824.0);
        // [claude] q4ctx safety (12-08 host-memory corruption): once the arena exists, a range reserved later outside it can
        // land on the addresses of a freed pageable host buffer that was a copy source (vmm.hpp) - the GPU's stale view of
        // that buffer and the new chunks share addresses.  Refused (the caller reports an allocation failure) unless
        // STRATA_VMM_ARENA_FALLBACK=1.
        if (p == nullptr && v.base != 0) {
            static const bool fallback = [] { const char* e = std::getenv("STRATA_VMM_ARENA_FALLBACK"); return e != nullptr && e[0] == '1'; }();
            std::fprintf(stderr, "strata vmm: ERROR the address arena is full (%.1f of %.1f GiB used, %.3f GiB asked): %s\n",
                         (double) v.book.used() / 1073741824.0, (double) v.book.size() / 1073741824.0, (double) (n * a.gran) / 1073741824.0,
                         fallback ? "reserved outside it (STRATA_VMM_ARENA_FALLBACK=1)" : "refused");
            if (!fallback) return false;
        }
    }
    if (p == nullptr)
#endif
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
#if STRATA_VMM_PER_DEVICE
    on_.assign((size_t) n, 0);
    Ranges& rs = ranges();
    std::lock_guard<std::mutex> lk(rs.m);
    rs.all.push_back(this);
#endif
    return true;
}


void VmmRange::release() {
    if (base_ == 0) return;
#if STRATA_VMM_PER_DEVICE
    {
        Ranges& rs = ranges();
        std::lock_guard<std::mutex> lk(rs.m);
        rs.all.erase(std::remove(rs.all.begin(), rs.all.end(), this), rs.all.end());
    }
#endif
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    const uint64_t bytes = (uint64_t) h_.size() * a.gran;
    if (const int64_t left = mapped_count(); left > 0) {   // a chunk that did not unmap: nothing else may be put at its addresses
        std::fprintf(stderr, "strata: HIP virtual memory: %lld chunks did not unmap; their range of %.3f GiB of addresses is not used again\n",
                     (long long) left, (double) bytes / 1073741824.0);
    } else
#if STRATA_VMM_PER_DEVICE
    if (in_arena(base_)) {   // back to the arena, for the next range (never to the driver: see reserve)
        VaArena& v = va_arena();
        std::lock_guard<std::mutex> lk(v.m);
        v.book.give(base_ - v.base, bytes);
    } else
#endif
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) bytes);
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
#if STRATA_VMM_PER_DEVICE
    std::lock_guard<std::mutex> lk(ranges().m);   // read by the other card's copies (vmm_peer_ready, vmm_open_to)
#endif
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
#if STRATA_VMM_PER_DEVICE
    // the card the chunks are on, and every card that can reach it
    int cur = a.dev;
    if (hipGetDevice(&cur) != hipSuccess) { (void) hipGetLastError(); cur = a.dev; }
    hipMemAccessDesc dl[8];
    int nd = 0;
    // [claude 12-25] this card only; another one when a copy needs it (vmm_peer_ready).  STRATA_VMM_PEER=1: every card at once, as before
    static const bool peers = [] { const char* e = std::getenv("STRATA_VMM_PEER"); return e && std::atoi(e) != 0; }();
    uint8_t on = 0;
    for (int d = 0; d < a.n_dev && nd < 8; ++d) {
        if (d != cur && !peers) continue;
        int can = d == cur ? 1 : 0;
        if (d != cur && hipDeviceCanAccessPeer(&can, d, cur) != hipSuccess) { (void) hipGetLastError(); can = 0; }
        if (!can) continue;
        dl[nd] = hipMemAccessDesc{};
        dl[nd].location.type = hipMemLocationTypeDevice;
        dl[nd].location.id = d;
        dl[nd].flags = hipMemAccessFlagsProtReadWrite;
        ++nd;
        on |= (uint8_t) (1u << d);
    }
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         dl, (size_t) nd);
#else
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
#endif
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
#if STRATA_VMM_PER_DEVICE
    if (ok) {
        std::lock_guard<std::mutex> lk(ranges().m);
        std::fill(on_.begin() + (ptrdiff_t) lo, on_.begin() + (ptrdiff_t) hi, on);
        dev_ = cur;
    }
#endif
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
#if STRATA_VMM_PER_DEVICE
    vmm_check_idle("unmap");
#endif
    const VmmChunk h = h_[(size_t) i];
#if STRATA_VMM_PER_DEVICE
    // gone from the book before it is gone from the addresses: vmm_peer_ready opens a chunk to its card under this lock, and must not
    // find one that is being unmapped
    uint8_t on;
    {
        std::lock_guard<std::mutex> lk(ranges().m);
        on = on_[(size_t) i];
        h_[(size_t) i] = 0;
        on_[(size_t) i] = 0;
    }
#endif
    if (const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran); e != hipSuccess) {
        fail("hipMemUnmap", e);
#if STRATA_VMM_PER_DEVICE
        std::lock_guard<std::mutex> lk(ranges().m);
        h_[(size_t) i] = h;
        on_[(size_t) i] = on;
#endif
        return 0;
    }
#if !STRATA_VMM_PER_DEVICE
    h_[(size_t) i] = 0;
#endif
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
uint64_t vmm_spare_bytes() { return 0; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
