// The book of which card may reach which chunk (vmm.cpp), with a stand-in driver: another card's copy that opens chunks while their own
// thread maps or unmaps them.  Needs the HIP headers, no GPU and no HIP library; only the build with per-device chunks has the book:
//   g++ -std=c++20 -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -Iinclude -I<build>/strata_geometry -isystem <rocm>/include \
//       tests/core/vmm_access_test.cpp -o vmm_access_test
#include "../../src/core/vmm.cpp"

#include <functional>
#include <map>
#include <utility>

#if STRATA_VMM_PER_DEVICE
namespace {
struct Chunk { bool leaving = false; unsigned cards = 0; };
std::map<uint64_t, Chunk> g_map;                       // mapped chunk address -> what the driver holds
constexpr uint64_t kGran = 2ull << 20;
uint64_t g_next = 1ull << 40;
uintptr_t g_handle = 0;
int g_taken = 0, g_bad = 0, g_unmap_fails = 0;         // access taken away again; access asked for a chunk that is not there
std::function<void(uint64_t)> g_in_access, g_in_unmap; // what the other card's thread does meanwhile
thread_local int t_dev = 0;
}
extern "C" {
hipError_t hipGetDevice(int* d) { *d = t_dev; return hipSuccess; }
hipError_t hipSetDevice(int d) { t_dev = d; return hipSuccess; }
hipError_t hipGetDeviceCount(int* n) { *n = 2; return hipSuccess; }
hipError_t hipGetLastError() { return hipSuccess; }
const char* hipGetErrorString(hipError_t) { return "stand-in"; }
hipError_t hipDeviceSynchronize() { return hipSuccess; }
hipError_t hipDeviceCanAccessPeer(int* can, int, int) { *can = 1; return hipSuccess; }
hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t, int) { *v = 1; return hipSuccess; }
hipError_t hipMemGetAllocationGranularity(size_t* g, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) { *g = kGran; return hipSuccess; }
hipError_t hipMemAddressReserve(void** p, size_t n, size_t, void*, unsigned long long) { *p = (void*) g_next; g_next += n; return hipSuccess; }
hipError_t hipMemAddressFree(void*, size_t) { return hipSuccess; }
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* h, size_t, const hipMemAllocationProp*, unsigned long long) { *h = (hipMemGenericAllocationHandle_t) ++g_handle; return hipSuccess; }
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t) { return hipSuccess; }
hipError_t hipMemMap(void* p, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) { g_map[(uint64_t) p] = {}; return hipSuccess; }
hipError_t hipMemUnmap(void* p, size_t) {
    if (g_unmap_fails > 0) { --g_unmap_fails; return hipErrorUnknown; }
    g_map[(uint64_t) p].leaving = true;
    if (g_in_unmap) { auto f = std::exchange(g_in_unmap, nullptr); f((uint64_t) p); }
    g_map.erase((uint64_t) p);
    return hipSuccess;
}
hipError_t hipMemSetAccess(void* p, size_t n, const hipMemAccessDesc* d, size_t nd) {
    if (g_in_access) { auto f = std::exchange(g_in_access, nullptr); f((uint64_t) p); }
    unsigned cards = 0;
    for (size_t i = 0; i < nd; ++i) cards |= 1u << d[i].location.id;
    for (uint64_t at = (uint64_t) p; at < (uint64_t) p + n; at += kGran) {
        const auto it = g_map.find(at);
        if (it == g_map.end() || it->second.leaving) { ++g_bad; continue; }
        if (it->second.cards & ~cards) ++g_taken;
        it->second.cards = cards;
    }
    return hipSuccess;
}
}
namespace strata::core { void peer_wire_ready(const int*, int) {} }

int main() {
    using namespace strata::core;
    int bad = 0;
    const auto check = [&](bool ok, const char* what) { std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what); bad += !ok; };
    const auto none = [] { return (VmmChunk) 0; };
    const auto open_in_driver = [](const uint8_t* p, int dev) { const auto it = g_map.find((uint64_t) p); return it != g_map.end() && (it->second.cards >> dev & 1); };
    VmmRange r;
    check(vmm_available() && r.reserve(8 * kGran), "a range");
    g_in_access = [](uint64_t p) { vmm_peer_ready((const void*) p, 2 * kGran, 1, true); };
    check(r.map_range(0, 4, none), "chunks mapped while the other card asks for them");
    check(g_taken == 0, "no access that was given is taken away again");
    for (int c = 0; c < 4; ++c)
        check(vmm_open_to(r.base() + c * kGran, 1, 1) == open_in_driver(r.base() + c * kGran, 1), "the book says what the driver holds");
    check(vmm_peer_ready(r.base(), 4 * kGran, 1, true) && open_in_driver(r.base(), 1) && open_in_driver(r.base() + 3 * kGran, 1), "opened once they are there");
    check(open_in_driver(r.base(), 0) && vmm_owner(r.base()) == 0, "still open to their own card");
    g_in_unmap = [](uint64_t p) { vmm_peer_ready((const void*) p, 1, 1, true); };
    r.map_range(4, 5, none);                            // open to its own card only, so the other card would ask for it
    vmm_chunk_free(r.unmap(4));
    check(g_bad == 0, "a chunk on its way out is not opened");
    check(!r.mapped(4) && r.mapped_count() == 4, "it is gone from the book");
    g_unmap_fails = 1;
    check(r.unmap(0) == 0 && r.mapped(0) && vmm_open_to(r.base(), 1, 1), "an unmap that failed leaves the chunk as it was");
    r.release();
    check(g_map.empty(), "everything unmapped");
    std::printf("%s\n", bad ? "FAILED" : "all passed");
    return bad != 0;
}
#else
int main() { std::printf("skipped: this build keeps no book of the cards\n"); }
#endif
