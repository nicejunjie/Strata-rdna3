// engine/src/nemochonk/nc_tp_allreduce.hpp - 2-GPU / 4-GPU Hierarchical NVLink + Mapped-Host AllReduce
// Designed for 2x NVLink pairs (0<->1, 2<->3) bridged over PCIe host RAM with:
//   1. Fast CUDA-graph-capturable zero-host-sync kernel (T <= 16, <= 256 KiB):
//      - Protocol 0: Symmetric 2-Half Butterfly (all 4 GPUs symmetric)
//      - Protocol 1: Pair-Master Hierarchical (0<->2 host bridge, 1/3 pure NVLink)
//      Quad-buffered with monotonic device sequence counter so captured CUDA graphs replay infinitely.
//   2. High-bandwidth DMA-pipelined large-payload path (prefill T > 16, up to tens of MiB):
//      - Overlaps NVLink P2P intra-pair reduce, full-duplex PCIe D2H/H2D across both PEX switches,
//        final sum, and NVLink P2P broadcast with zero host synchronization.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Arguments carried by a producer kernel that performs the 2-GPU mapped-host
// all-reduce itself (last CTA epilogue). Pod, passed by value to the kernel.
struct NcTpProducerAr {
    int enabled = 0;
    int total_v4 = 0;
    int n_f32_v4 = 0;
    int vector_peer_read = 0;
    float* local_f32 = nullptr;
    __nv_bfloat16* local_bf16 = nullptr;
    uint8_t* my_host_buf = nullptr;
    const uint8_t* peer_host_buf = nullptr;
    uint32_t* my_flag = nullptr;
    const uint32_t* peer_flag = nullptr;
    uint32_t* d_seq = nullptr;
    uint32_t* d_counter = nullptr;
    uint32_t* d_err = nullptr;
};

struct NcTpAllReduce {
    static constexpr int MAX_RANKS = 4;
    static constexpr int FAST_SLOTS = 4;
    static constexpr size_t FAST_MAX_BYTES = 256 * 1024;          // 256 KiB per slot
    static constexpr size_t LARGE_BUF_BYTES = 32 * 1024 * 1024;   // 32 MiB staging per pair master
    static constexpr int LARGE_MAX_CHUNKS = 8;

    size_t large_buf_bytes = LARGE_BUF_BYTES;
    bool initialized = false;
    int tp_size = 1;                 // 1, 2, or 4
    int dev_ids[MAX_RANKS] = {0, 1, 2, 3};
    int fast_mode = 0;               // 0 = symmetric 2-half butterfly (fastest), 1 = pair-master hierarchical (override via STRATA_NC_AR_MODE)

    // --- Fast path (CUDA-graph capturable, quad-buffered) ---
    // Per-GPU NVLink P2P staging buffers (4 slots * FAST_MAX_BYTES)
    uint8_t*  d_peer_in[MAX_RANKS]      = {};
    uint8_t*  d_peer_out[MAX_RANKS]     = {};
    uint32_t* d_peer_in_flag[MAX_RANKS] = {};
    uint32_t* d_peer_out_flag[MAX_RANKS]= {};
    uint32_t* d_seq[MAX_RANKS]          = {};
    uint32_t* d_prod_counter[MAX_RANKS] = {};
    uint32_t* d_timeout_err[MAX_RANKS]  = {};

    // Zero-copy mapped pinned host memory for cross-pair bridge (0<->2 and 1<->3)
    uint8_t*  h_bridge_buf[MAX_RANKS]   = {};
    uint8_t*  d_bridge_buf[MAX_RANKS][MAX_RANKS] = {}; // [calling_rank][owner_rank]
    uint32_t* h_bridge_flag             = nullptr;     // 4 x 64B cache-line separated flags (stride 16 u32s)
    uint32_t* d_bridge_flag[MAX_RANKS]  = {};

    // --- Large path (Prefill DMA-pipelined) ---
    uint8_t*  d_large_peer[MAX_RANKS]   = {};          // allocated on pair masters (0 and 2) or both for tp=2
    uint8_t*  h_large_buf[2]            = {};          // pinned host staging for pair 0 (0+1) and pair 1 (2+3)
    cudaStream_t dma_d2h[2]             = {};          // pair master 0 (dev 0) and pair master 1 (dev 2)
    cudaStream_t dma_h2d[2]             = {};
    cudaStream_t ar_in_stream[2]        = {};          // dedicated NVLink stage-1 reduce stream (allows overlap with compute!)
    cudaStream_t reduce_stream[2]       = {};
    cudaEvent_t  ev_ready[MAX_RANKS]    = {};
    cudaEvent_t  ev_copy_done[MAX_RANKS] = {}; // TP2: peer pull finished, source may be overwritten
    cudaEvent_t  ev_pair_done[2][LARGE_MAX_CHUNKS] = {};
    cudaEvent_t  ev_d2h[2][LARGE_MAX_CHUNKS]       = {};
    cudaEvent_t  ev_h2d[2][LARGE_MAX_CHUNKS]       = {};
    cudaEvent_t  ev_done[2]             = {};

    // Initialize for 2 or 4 GPUs. Reorders nothing externally; validates peer access for pairs (0,1) and (2,3).
    bool init(const std::vector<int>& gpus, std::string& err, size_t max_payload_bytes = LARGE_BUF_BYTES);
    void destroy();

    ~NcTpAllReduce() { destroy(); }

    // Check if payload fits in fast zero-host-sync CUDA-graph path
    static inline size_t packed_fast_bytes(int64_t n_f32, int64_t n_bf16) {
        size_t b_f32 = ((size_t)n_f32 * sizeof(float) + 15) & ~size_t(15);
        size_t b_bf16 = ((size_t)n_bf16 * sizeof(__nv_bfloat16) + 15) & ~size_t(15);
        return b_f32 + b_bf16;
    }

    // Per-rank fast CUDA-graph-capturable kernel launch (caller must have cudaSetDevice(dev_ids[rank])).
    // All ranks MUST invoke the same sequence of fast launches (either eagerly on all streams or via graph replay).
    void launch_fast_bf16(int rank, __nv_bfloat16* buf, int64_t n_bf16, cudaStream_t stream, int mode_override = -1) const;
    void launch_fast_f32_bf16(int rank, float* f32_buf, int64_t n_f32,
                              __nv_bfloat16* bf16_buf, int64_t n_bf16,
                              cudaStream_t stream, int mode_override = -1) const;

    // Producer-fused fast all-reduce epilogue (HIP 2-GPU mapped-host path).
    bool producer_supported() const {
#if defined(STRATA_USE_HIP)
        return initialized && tp_size == 2;
#else
        return false;
#endif
    }
    NcTpProducerAr producer_ar(int rank, float* f32_buf, int64_t n_f32,
                               __nv_bfloat16* bf16_buf, int64_t n_bf16) const {
        NcTpProducerAr a{};
        if (!producer_supported() || rank < 0 || rank >= tp_size) return a;
        if ((n_f32 & 3) != 0 || (n_bf16 & 7) != 0) return a;
        const int nf = (int)(n_f32 >> 2);
        const int nb = (int)(n_bf16 >> 3);
        if (nf + nb <= 0) return a;
        if (packed_fast_bytes(n_f32, n_bf16) > FAST_MAX_BYTES) return a;
        const int peer = rank ^ 1;
        a.enabled = 1;
        // The mapped slots are aligned and addressed in 16-byte units.
        static const int vector_peer_read = [] {
            const char* e = std::getenv("STRATA_NC_AR_VECTOR_READ");
            const int mode = e ? std::atoi(e) : 0;
            return (mode == 1 || mode == 2) ? mode : 0;
        }();
        a.vector_peer_read = vector_peer_read;
        a.n_f32_v4 = nf;
        a.total_v4 = nf + nb;
        a.local_f32 = nf ? f32_buf : nullptr;
        a.local_bf16 = nb ? bf16_buf : nullptr;
        a.my_host_buf = d_bridge_buf[rank][rank];
        a.peer_host_buf = d_bridge_buf[rank][peer];
        a.my_flag = d_bridge_flag[rank] + rank * 16;
        a.peer_flag = d_bridge_flag[rank] + peer * 16;
        a.d_seq = d_seq[rank];
        a.d_counter = d_prod_counter[rank];
        a.d_err = d_timeout_err[rank];
        return a;
    }

    // Multi-GPU large-payload (prefill) AllReduce across all tp_size GPUs.
    // Non-blocking on host. Use begin/wait variants to overlap AllReduce PCIe DMA with independent SM compute (Shortcut MoE!).
    void allreduce_large_bf16(__nv_bfloat16* const* ptrs, int64_t n_bf16, const cudaStream_t* streams) const;
    void allreduce_large_f32(float* const* ptrs, int64_t n_f32, const cudaStream_t* streams) const;
    void allreduce_large_f32_bf16(float* const* f32_ptrs, int64_t n_f32,
                                  __nv_bfloat16* const* bf16_ptrs, int64_t n_bf16,
                                  const cudaStream_t* streams) const;
    void allreduce_large_bf16_begin(__nv_bfloat16* const* ptrs, int64_t n_bf16, const cudaStream_t* streams) const;
    void allreduce_large_f32_begin(float* const* ptrs, int64_t n_f32, const cudaStream_t* streams) const;
    void allreduce_large_wait(const cudaStream_t* streams) const;

    // Check whether any rank hit the spin-wait watchdog timeout (returns sum of error counters).
    uint32_t check_timeouts() const;
};

} // namespace strata::nemochonk
