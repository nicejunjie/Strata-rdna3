#pragma once

#include "nc_sampling.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace strata::nemochonk {

// Only used on the two gfx1100 vocabulary shards. The full logits remain
// available for a lossless fallback until both packets have been checked.
struct NcLogitPacket {
    static constexpr int blocks = 64;
    static constexpr int capacity = 1024;
    struct Entry { int id; float logit; };
    int count;
    float maxima[blocks];
    Entry entries[capacity];
};

inline bool nc_screen_supported(const NcSamplingParams& sp) {
    return sp.top_k == 0 && sp.temp >= 0.01f && sp.temp <= 10.f &&
           sp.min_p >= 1.e-8f && sp.min_p < 1.f;
}

static __global__ void nc_screen_max(const float* logits, int width, NcLogitPacket* packets) {
    const int row = blockIdx.y;
    auto& p = packets[row];
    const int t = threadIdx.x;
    if (blockIdx.x == 0 && t == 0) p.count = 0;
    float high = -INFINITY;
    for (int i = blockIdx.x * blockDim.x + t; i < width; i += gridDim.x * blockDim.x) {
        const float x = logits[row * width + i];
        // Non-finite or out-of-range data takes the original path.
        high = fabsf(x) <= 65536.f ? fmaxf(high, x) : INFINITY;
    }
    __shared__ float waves[8];
    for (int d = 16; d; d >>= 1)
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    if ((t & 31) == 0) waves[t >> 5] = high;
    __syncthreads();
    if (t == 0) {
        float m = waves[0];
        for (int i = 1; i < 8; ++i) m = fmaxf(m, waves[i]);
        p.maxima[blockIdx.x] = m;
    }
}

static __global__ void nc_screen_collect(const float* logits, int width, float offset,
                                         NcLogitPacket* packets) {
    const int row = blockIdx.y;
    auto& p = packets[row];
    const int t = threadIdx.x;
    // Each wave can compute the shard maximum locally, without another launch.
    const int lane = t & 31;
    float high = fmaxf(p.maxima[lane], p.maxima[lane + 32]);
    for (int d = 16; d; d >>= 1)
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    if (high == INFINITY) return;
    const float cut = high + offset;
    for (int i = blockIdx.x * blockDim.x + t; i < width; i += gridDim.x * blockDim.x) {
        const float v = logits[row * width + i];
        if (v >= cut) {
            const int j = atomicAdd(&p.count, 1);
            if (j < NcLogitPacket::capacity) p.entries[j] = {i, v};
        }
    }
}

inline void nc_screen_launch(const float* logits, int width, int rows, const NcSamplingParams& sp,
                             NcLogitPacket* packets, cudaStream_t stream) {
    // A shard maximum never exceeds the global maximum. Keep an additional
    // 0.125 logit margin (over 15 ulps at the magnitude bound above) for
    // rounding of the offset and fused CPU cutoff. The CPU reapplies min-p.
    const float offset = sp.temp * std::log(sp.min_p) - 0.125f;
    const dim3 grid(NcLogitPacket::blocks, rows);
    nc_screen_max<<<grid, 256, 0, stream>>>(logits, width, packets);
    nc_screen_collect<<<grid, 256, 0, stream>>>(logits, width, offset, packets);
}

inline bool nc_screen_valid(const NcLogitPacket& p) {
    return p.count > 0 && p.count <= NcLogitPacket::capacity;
}

inline void nc_screen_dist(NcLogitPacket& left, NcLogitPacket& right, int width,
                           const NcSamplingParams& sp, NcSamplingDist& dist) {
    // Undo atomic arrival order before the original sort, including ties.
    // The compressed vocabulary has the exact same candidate order.
    float logits[2 * NcLogitPacket::capacity];
    int n = 0;
    for (auto* p : {&left, &right}) {
        std::sort(p->entries, p->entries + p->count,
                  [](const auto& a, const auto& b) { return a.id < b.id; });
        for (int j = 0; j < p->count; ++j) logits[n++] = p->entries[j].logit;
    }
    nc_sampling_dist(logits, n, sp, dist);
    for (auto& id : dist.ids)
        id = id < left.count ? left.entries[id].id : width + right.entries[id - left.count].id;
}

} // namespace strata::nemochonk
