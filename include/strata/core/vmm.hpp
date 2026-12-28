#pragma once
// CUDA virtual memory (the elastic K/V, --kv-grow): an address range reserved once, whose physical memory is mapped and
// unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks the
// expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls
// are reached through the runtime's entry-point query, so nothing links the driver library.  Not under HIP.

#include <cstdint>
#include <vector>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);
/// The current card's memory in chunks given back and not asked for again: vmm_chunk_new() takes them first (the driver does not count it as free).
uint64_t vmm_spare_bytes();
#if __has_include("strata/core/geometry_selected.hpp")
/// [claude] q4ctx-20261208: reserves `bytes` of addresses once, at start-up before any host-to-device copy, from which every
/// later VmmRange takes its addresses (and gives them back: address_book.hpp).  HIP: a range reserved later can land on the addresses of a
/// freed pageable host buffer that was a copy source, and the GPU then faults in chunks mapped there ("page not present",
/// the TP pair's elastic K/V).  False: not reserved (the ranges reserve their own addresses, as before).
bool vmm_reserve_arena(uint64_t bytes);
/// [claude 12-25] a range's chunks are mapped on their own card only.  Another card is given its access to the chunks of [p, p + bytes) here:
/// a read opens the buffers it exchanges before it starts, while nothing uses them (Prefill::run_tp); any other copy is prepared when it is
/// queued (launch_list.cpp: vmm_owner).  A copy that touches a chunk its card cannot reach never ends, without a word from the driver.
/// It is an import of each 2 MiB chunk: 0.3 ms, on some kernels 20 to 100 - for the whole expert cache and K/V, minutes at the start.
/// Addresses outside every range: true, nothing to do.
bool vmm_peer_ready(const void* p, uint64_t bytes, int dev, bool copying = false);
int vmm_owner(const void* p);   ///< the card a range's chunk at `p` is on (-1: not in a range)
bool vmm_open_to(const void* p, uint64_t bytes, int dev);   ///< `dev` reaches all of [p, p + bytes) already
/// Where opening a chunk is slow (one custom kernel: 0.3 or 200 ms, no telling which) nothing is opened while requests run: the copies between
/// the cards go through a small buffer on the receiving or the sending card that both reach since the start (launch_list.cpp).  `vmm_peer_probe`
/// measures it, before anything else is allocated.  STRATA_PEER_WIRE=1 / 0: always / never.
void vmm_peer_probe(const int* cards, int n);
bool vmm_peers_slow();
void peer_wire_ready(const int* cards, int n);   ///< launch_list.cpp: allocates those buffers
#endif

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);
    /// The physical chunk mapped at chunk i (0: none).  [claude] q4ctx: an alias range maps another range's chunks.
    VmmChunk handle(int64_t i) const { return mapped(i) ? h_[(std::size_t) i] : 0; }

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
#if __has_include("strata/core/geometry_selected.hpp")
    friend bool vmm_peer_ready(const void* p, uint64_t bytes, int dev, bool copying);
    friend int vmm_owner(const void* p);
    friend bool vmm_open_to(const void* p, uint64_t bytes, int dev);
    std::vector<uint8_t> on_;   // per chunk: the cards it is mapped on (bit = card)
    int dev_ = -1;              // the card its chunks are on
#endif
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0) h = vmm_chunk_new();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
