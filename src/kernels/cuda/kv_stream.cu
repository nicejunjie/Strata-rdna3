// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/launch_fail.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#if __has_include("strata/core/geometry_selected.hpp")
#include <cstring>
#include <vector>
#endif

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        strata::kernels::launch_failed("kv_stream: %s: %s\n", what, cudaGetErrorString(e));
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
#if __has_include("strata/core/geometry_selected.hpp")
    int step;   // the source's blocks lie `step` lengths apart (an image with more heads a page than the slots)
#endif
};
#if __has_include("strata/core/geometry_selected.hpp")
#define KV_RUN_STEP(r) * (r).step
#else
#define KV_RUN_STEP(r)
#endif

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
#if __has_include("strata/core/geometry_selected.hpp")
    r.step = host.head_step;
#endif
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

#if __has_include("strata/core/geometry_selected.hpp")
__device__ __forceinline__ int slot_page(const KvStreamMap& m, int j) { return m.runs == nullptr ? j : (int) (m.runs[j / (int) m.unit] * m.unit + j % (int) m.unit); }
#else
template <class T> __device__ __forceinline__ T slot_page(const KvStreamMap&, T j) { return j; }
#endif

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = slot_page(m, (int) (((long long) hand + threadIdx.x) % n));
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b KV_RUN_STEP(r) * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long k = i0; k < m.n_slots; k += st) {
        const auto i = slot_page(m, k);
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

#if __has_include("strata/core/geometry_selected.hpp")
__global__ void runs_off_kernel(KvStreamMap m, const int32_t* __restrict__ runs, int n, bool loses) {
    const int unit = (int) m.unit;
    for (long long k = (long long) blockIdx.x * blockDim.x + threadIdx.x; k < (long long) n * unit; k += (long long) gridDim.x * blockDim.x) {
        const long long p = (long long) runs[k / unit] * unit + k % unit;
        const int b = m.slot_block[p];
        if (loses && b >= 0 && b < m.n_blocks && m.page_table[b] == (int) p) m.page_table[b] = -1;
        m.slot_block[p] = -1;
        m.slot_stamp[p] = -1;
        m.slot_ref[p] = 0;
    }
}
#endif
__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}


#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-17] STREAMED BATCH SLOTS: up to kKvResolveMaxMaps slots' maps resolved in ONE launch, one block each (block i: map
// i, queries [q0[i], q0[i] + nq[i])) - the per-row single-block launches cost ~0.2 ms each (+10 ms a C2 window at 217K).  The
// body is resolve_kernel's, unchanged (one map per block: the maps share nothing); copy_kernel's likewise, the map on y.
struct MultiArgs {
    KvStreamMap m[kKvResolveMaxMaps];
    Runs r[kKvResolveMaxMaps];
    int q0[kKvResolveMaxMaps];
    int nq[kKvResolveMaxMaps];
};
__global__ void __launch_bounds__(RT) resolve_multi_kernel(MultiArgs A, const int32_t* __restrict__ ids0,
                                                           const int32_t* __restrict__ steps0, int cap, int page_size) {
    const KvStreamMap m = A.m[blockIdx.x];
    const int n_q = A.nq[blockIdx.x];
    const int32_t* ids = ids0 + (long long) A.q0[blockIdx.x] * cap;
    const int32_t* steps = steps0 + (long long) A.q0[blockIdx.x] * kStepCount;
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = slot_page(m, (int) (((long long) hand + threadIdx.x) % n));
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] = 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}
__global__ void copy_multi_kernel(MultiArgs A) {
    const KvStreamMap m = A.m[blockIdx.y];
    const Runs r = A.r[blockIdx.y];
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b KV_RUN_STEP(r) * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}
// [claude 12-17] DEBUG (STRATA_MS_STREAM_CHECK=1), capturable: every slot this epoch stamped (the blocks the attention reads next)
// compared with its host copy (mapped memory) - counts in device globals, read outside any capture (kv_stream_check_counts)
__device__ unsigned long long g_stream_check[2];   // [0] blocks compared, [1] blocks that differ
__global__ void check_multi_kernel(MultiArgs A) {
    const KvStreamMap m = A.m[blockIdx.y];
    const Runs r = A.r[blockIdx.y];
    const int epoch = m.ctl[0];
    for (long long k = blockIdx.x; k < m.n_slots; k += gridDim.x) {
        const long long j = slot_page(m, k);
        const int b = m.slot_block[j];
        if (m.slot_stamp[j] != epoch || b < 0) continue;   // (uniform across the block)
        int diff = 0;
        for (int a = 0; a < r.n; ++a) {
            const uint4* h = reinterpret_cast<const uint4*>(r.src[a] + (long long) b KV_RUN_STEP(r) * r.len[a]);
            const uint4* d = reinterpret_cast<const uint4*>(r.dst[a] + j * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) {
                const uint4 x = h[i], y = d[i];
                diff |= (x.x != y.x) | (x.y != y.y) | (x.z != y.z) | (x.w != y.w);
            }
        }
        diff = __syncthreads_or(diff);
        if (threadIdx.x == 0) {
            atomicAdd(&g_stream_check[0], 1ull);
            if (diff) atomicAdd(&g_stream_check[1], 1ull);
        }
    }
}
#endif
}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
#if __has_include("strata/core/geometry_selected.hpp")
    if (m.slot_block == nullptr || m.n_slots <= 0) return;   // a state that is only read (its K/V in host RAM, no blocks of its own in VRAM)
#endif
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        strata::kernels::launch_failed("kv_stream: a block's scale run must be a multiple of 16 bytes\n");
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        strata::kernels::launch_failed("kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
    }
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

#if __has_include("strata/core/geometry_selected.hpp")
void kv_stream_resolve_multi(const KvStreamMap* maps, const QsaAttnPools* slots, const KvHostPools* hosts, int fmt,
                             const int* q0, const int* nq, int n, const int32_t* ids, const int32_t* steps, int64_t cap,
                             const QsaShapes& s, void* stream, bool check_on) {
    if (n <= 0) return;
    if (n > kKvResolveMaxMaps || s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        strata::kernels::launch_failed("kv_stream: resolve_multi: %d maps (at most %d) or a scale run not a multiple of 16 bytes\n", n, kKvResolveMaxMaps);
    }
    MultiArgs A{};
    for (int i = 0; i < n; ++i) {
        if (maps[i].n_slots < RT) {
            strata::kernels::launch_failed("kv_stream: %lld slots is fewer than the resolve block (%d)\n", (long long) maps[i].n_slots, RT);
        }
        A.m[i] = maps[i];
        A.r[i] = runs_of(slots[i], hosts[i], fmt, s);
        A.q0[i] = q0[i];
        A.nq[i] = nq[i];
    }
    resolve_multi_kernel<<<n, RT, 0, (cudaStream_t) stream>>>(A, ids, steps, (int) cap, (int) s.page_size);
    check("resolve multi");
    copy_multi_kernel<<<dim3(48, (unsigned) n), 128, 0, (cudaStream_t) stream>>>(A);
    check("copy multi");
    if (check_on) {
        check_multi_kernel<<<dim3(96, (unsigned) n), 128, 0, (cudaStream_t) stream>>>(A);
        check("stream check");
    }
}
bool kv_stream_check_counts(unsigned long long* compared, unsigned long long* differ) {
    unsigned long long c[2] = {0, 0};
    if (cudaMemcpyFromSymbol(c, g_stream_check, sizeof c) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    *compared = c[0];
    *differ = c[1];
    return true;
}
#endif
#if __has_include("strata/core/geometry_selected.hpp")
void kv_stream_runs_off(const KvStreamMap& m, const int32_t* runs, int n, bool loses, void* stream) {
    if (n <= 0) return;
    if (m.unit <= 0) strata::kernels::launch_failed("kv_stream: runs_off on a map without runs\n");
    runs_off_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(m, runs, n, loses);
    check("runs off");
}
#endif
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
#if __has_include("strata/core/geometry_selected.hpp")
    if (r.step != 1) strata::kernels::launch_failed("kv_stream: a whole run is copied from an image with as many heads a page as the slots\n");
#endif
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
#if __has_include("strata/core/geometry_selected.hpp")
    if (r.step != 1) strata::kernels::launch_failed("kv_stream: a whole run is copied from an image with as many heads a page as the slots\n");
#endif
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
#if __has_include("strata/core/geometry_selected.hpp")
    if (r.step != 1) strata::kernels::launch_failed("kv_stream: a whole run is copied from an image with as many heads a page as the slots\n");
#endif
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    return r;
}

}  // namespace strata::kernels
