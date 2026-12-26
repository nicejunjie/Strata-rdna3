// src/nemochonk/hip_matvec.cpp - first HIP accelerator: quantized matrix-vector kernels
// for F32, F16, Q8_0 and MXFP4. One 64-lane wavefront per output row, four rows per block.
// Weights are copied per call from the mmapped GGUF slice (prototype: no persistent VRAM cache).
#include "strata/nemochonk/hip_backend.hpp"
#include "strata/nemochonk/accel.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>

namespace strata::nemochonk {
namespace {

constexpr int kThreads = 256; // 4 wavefronts on gfx1100
constexpr int kWaves = 4;

__device__ __forceinline__ float f16_to_f32_dev(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | (uint32_t)(e + 127) << 23 | m << 13;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | mant << 13;
    else bits = sign | (exp + 112u) << 23 | mant << 13;
    return __uint_as_float(bits);
}

__constant__ int8_t kMxfp4Dev[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <int TYPE>
__global__ void matvec_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                              float* __restrict__ y, int64_t rows, int64_t n) {
    __shared__ float smem[kThreads];
    const int tid = (int)threadIdx.x;
    const int wave = tid / 64;
    const int lane = tid % 64;
    const int64_t row = (int64_t)blockIdx.x * kWaves + wave;
    const bool active = row < rows;
    float local = 0.0f;
    if (active) {
        uint64_t row_bytes = 0;
        if constexpr (TYPE == 0) row_bytes = (uint64_t)n * 4;
        else if constexpr (TYPE == 1) row_bytes = (uint64_t)n * 2;
        else if constexpr (TYPE == 8) row_bytes = (uint64_t)(n / 32) * 34;
        else if constexpr (TYPE == 39) row_bytes = (uint64_t)(n / 32) * 17;
        const uint8_t* rowp = W + (uint64_t)row * row_bytes;
        if constexpr (TYPE == 0) {
            const float* p = (const float*)rowp;
            for (int64_t i = lane; i < n; i += 64) local += p[i] * x[i];
        } else if constexpr (TYPE == 1) {
            const uint16_t* p = (const uint16_t*)rowp;
            for (int64_t i = lane; i < n; i += 64) local += f16_to_f32_dev(p[i]) * x[i];
        } else if constexpr (TYPE == 8) {
            const int64_t nb = n / 32;
            for (int64_t b = lane; b < nb; b += 64) {
                const uint8_t* blk = rowp + b * 34;
                const uint16_t dh = *(const uint16_t*)blk;
                const float d = f16_to_f32_dev(dh);
                const int8_t* q = (const int8_t*)(blk + 2);
                float sub = 0.0f;
                for (int j = 0; j < 32; ++j) sub += (float)q[j] * x[b * 32 + j];
                local += d * sub;
            }
        } else if constexpr (TYPE == 39) {
            const int64_t nb = n / 32;
            for (int64_t b = lane; b < nb; b += 64) {
                const uint8_t* blk = rowp + b * 17;
                const uint8_t e = blk[0];
                const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
                const float d = __uint_as_float(bits);
                float sub = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = blk[1 + j];
                    sub += (float)kMxfp4Dev[q & 0xf] * x[b * 32 + j];
                    sub += (float)kMxfp4Dev[q >> 4] * x[b * 32 + j + 16];
                }
                local += d * sub;
            }
        }
    }
    smem[tid] = local;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (lane < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (active && lane == 0) y[row] = smem[tid];
}

__device__ __forceinline__ float relu_clamp_sqr_dev(float v) {
    if (v <= 0.0f) return 0.0f;
    if (v > 16.0f) v = 16.0f;
    return v * v;
}

// Fused routed-expert step 1: hidden[o] = relu_clamp16((W_up_expert * x)[o])^2.
__global__ void expert_up_relu_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ hidden, int64_t rows, int64_t n) {
    __shared__ float smem[kThreads];
    const int tid = (int)threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int64_t row = (int64_t)blockIdx.x * kWaves + wave;
    const bool active = row < rows;
    float local = 0.0f;
    if (active) {
        const int64_t nb = n / 32;
        const int64_t row_bytes = nb * 17;
        const uint8_t* rowp = W + (uint64_t)row * row_bytes;
        for (int64_t b = lane; b < nb; b += 64) {
            const uint8_t* blk = rowp + b * 17;
            const uint8_t e = blk[0];
            const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
            const float d = __uint_as_float(bits);
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[1 + j];
                sub += (float)kMxfp4Dev[q & 0xf] * x[b * 32 + j];
                sub += (float)kMxfp4Dev[q >> 4] * x[b * 32 + j + 16];
            }
            local += d * sub;
        }
    }
    smem[tid] = local;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (lane < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (active && lane == 0) hidden[row] = relu_clamp_sqr_dev(smem[tid]);
}

// Fused routed-expert step 2: acc[row] += weight * (W_down_expert * hidden)[row].
__global__ void expert_down_acc_kernel(const uint8_t* __restrict__ W, const float* __restrict__ hidden,
                                       float* __restrict__ acc, int64_t rows, int64_t n, float weight) {
    __shared__ float smem[kThreads];
    const int tid = (int)threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int64_t row = (int64_t)blockIdx.x * kWaves + wave;
    const bool active = row < rows;
    float local = 0.0f;
    if (active) {
        const int64_t nb = n / 32;
        const int64_t row_bytes = nb * 17;
        const uint8_t* rowp = W + (uint64_t)row * row_bytes;
        for (int64_t b = lane; b < nb; b += 64) {
            const uint8_t* blk = rowp + b * 17;
            const uint8_t e = blk[0];
            const uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
            const float d = __uint_as_float(bits);
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[1 + j];
                sub += (float)kMxfp4Dev[q & 0xf] * hidden[b * 32 + j];
                sub += (float)kMxfp4Dev[q >> 4] * hidden[b * 32 + j + 16];
            }
            local += d * sub;
        }
    }
    smem[tid] = local;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (lane < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (active && lane == 0) acc[row] += weight * smem[tid];
}

struct DevBuffers {
    uint8_t* w = nullptr;
    float* x = nullptr;
    float* y = nullptr;
    size_t wcap = 0, xcap = 0, ycap = 0;
};
DevBuffers g;
double g_t_w = 0, g_t_x = 0, g_t_launch = 0, g_t_wait = 0, g_t_moe = 0;
uint64_t g_calls = 0, g_hits = 0, g_stream_bytes = 0, g_moe_calls = 0;
uint64_t g_exp_hits = 0, g_exp_misses = 0; size_t g_exp_bytes = 0;
using ProfClock = std::chrono::steady_clock;
static double sec_since(ProfClock::time_point t) {
    return std::chrono::duration<double>(ProfClock::now() - t).count();
}
struct HipProfilePrinter {
    ~HipProfilePrinter() {
        if (!std::getenv("STRATA_NEMOCHONK_HIP_PROFILE")) return;
        std::fprintf(stderr,
            "[nemochonk hip profile] matvec calls=%llu cache_hits=%llu streamed_MiB=%.1f | "
            "weights+sched=%.3fs x_h2d=%.3fs launch=%.3fs kernel+y_d2h=%.3fs | fused_moe calls=%llu total=%.3fs "
            "expert_cache hits=%llu misses=%llu cached_GiB=%.2f\n",
            (unsigned long long)g_calls, (unsigned long long)g_hits, (double)g_stream_bytes / 1048576.0,
            g_t_w, g_t_x, g_t_launch, g_t_wait, (unsigned long long)g_moe_calls, g_t_moe,
            (unsigned long long)g_exp_hits, (unsigned long long)g_exp_misses,
            (double)g_exp_bytes / (1024.0 * 1024.0 * 1024.0));
    }
} g_profile_printer;

// Persistent VRAM cache for full non-MXFP4 matrices (embeddings, output head, attention,
// SSM, dense FFN, shared experts, norms). Total payload of those types is ~5.1 GiB.
// Routed MXFP4 expert slices are larger than VRAM as a whole and stay per-call streaming.
struct CachedMatrix {
    const uint8_t* key = nullptr;
    uint32_t type = 0;
    uint64_t n = 0, rows = 0;
    uint8_t* d = nullptr;
    size_t bytes = 0;
};
std::vector<CachedMatrix> g_cache;
size_t g_cached_bytes = 0;
constexpr size_t kCacheBudget = 7ull << 30; // 7 GiB

CachedMatrix* find_cached(const uint8_t* W, uint32_t type, uint64_t n, uint64_t rows) {
    for (auto& c : g_cache)
        if (c.key == W && c.type == type && c.n == n && c.rows == rows) return &c;
    return nullptr;
}

bool ensure_bufs(size_t wbytes, size_t xcount, size_t ycount) {
    if (wbytes > g.wcap) {
        if (g.w) { (void)hipFree(g.w); g.w = nullptr; g.wcap = 0; }
        if (hipMalloc((void**)&g.w, wbytes) != hipSuccess) { g.w = nullptr; return false; }
        g.wcap = wbytes;
    }
    if (xcount > g.xcap) {
        if (g.x) { (void)hipFree(g.x); g.x = nullptr; g.xcap = 0; }
        if (hipMalloc((void**)&g.x, xcount * sizeof(float)) != hipSuccess) { g.x = nullptr; return false; }
        g.xcap = xcount;
    }
    if (ycount > g.ycap) {
        if (g.y) { (void)hipFree(g.y); g.y = nullptr; g.ycap = 0; }
        if (hipMalloc((void**)&g.y, ycount * sizeof(float)) != hipSuccess) { g.y = nullptr; return false; }
        g.ycap = ycount;
    }
    return true;
}

bool hip_matvec(const uint8_t* W, uint32_t type, uint64_t n, uint64_t rows, uint64_t first_row,
                const float* x, float* y) {
    if (!W || !x || !y || rows == 0 || n == 0) return false;
    if (rows * n < 262144ull) return false; // tiny ops: launch/copy overhead exceeds CPU
    uint64_t row_bytes = 0;
    switch (type) {
    case 0: row_bytes = n * 4; break;
    case 1: row_bytes = n * 2; break;
    case 8: if (n % 32) return false; row_bytes = (n / 32) * 34; break;
    case 39: if (n % 32) return false; row_bytes = (n / 32) * 17; break;
    default: return false;
    }
    ++g_calls;
    auto tp0 = ProfClock::now();
    const size_t wbytes = (size_t)(rows * row_bytes);
    const uint8_t* wsrc = W + (size_t)(first_row * row_bytes);
    const uint8_t* dweights = nullptr;
    const bool cacheable = (type != 39 && first_row == 0);
    if (cacheable) {
        if (CachedMatrix* hit = find_cached(W, type, n, rows)) {
            dweights = hit->d;
            ++g_hits;
        } else if (g_cached_bytes + wbytes <= kCacheBudget) {
            CachedMatrix c;
            c.key = W; c.type = type; c.n = n; c.rows = rows; c.bytes = wbytes;
            if (hipMalloc((void**)&c.d, wbytes) == hipSuccess) {
                if (hipMemcpy(c.d, wsrc, wbytes, hipMemcpyHostToDevice) == hipSuccess) {
                    dweights = c.d;
                    g_cached_bytes += wbytes;
                    g_cache.push_back(c);
                    if (std::getenv("STRATA_NEMOCHONK_HIP_TRACE"))
                        std::fprintf(stderr, "[nemochonk hip] cached %zu bytes (total %.2f GiB)\n", wbytes,
                                     (double)g_cached_bytes / (1024.0 * 1024.0 * 1024.0));
                } else { (void)hipFree(c.d); return false; }
            }
        }
    }
    if (!dweights) {
        if (!ensure_bufs(wbytes, (size_t)n, (size_t)rows)) {
            std::fprintf(stderr, "[nemochonk hip] device allocation failed (%zu bytes weights); falling back to CPU\n", wbytes);
            g_matvec_accel = nullptr;
            return false;
        }
        if (hipMemcpy(g.w, wsrc, wbytes, hipMemcpyHostToDevice) != hipSuccess) return false;
        g_stream_bytes += wbytes;
        dweights = g.w;
    } else if (!ensure_bufs(0, (size_t)n, (size_t)rows)) {
        std::fprintf(stderr, "[nemochonk hip] device activation allocation failed; falling back to CPU\n");
        g_matvec_accel = nullptr;
        return false;
    }
    g_t_w += sec_since(tp0);
    auto tp1 = ProfClock::now();
    if (hipMemcpy(g.x, x, (size_t)n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    g_t_x += sec_since(tp1);
    auto tp2 = ProfClock::now();
    const dim3 blocks((unsigned)((rows + kWaves - 1) / kWaves));
    switch (type) {
    case 0: hipLaunchKernelGGL(matvec_kernel<0>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 1: hipLaunchKernelGGL(matvec_kernel<1>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 8: hipLaunchKernelGGL(matvec_kernel<8>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 39: hipLaunchKernelGGL(matvec_kernel<39>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    }
    if (hipGetLastError() != hipSuccess) return false;
    g_t_launch += sec_since(tp2);
    auto tp3 = ProfClock::now();
    if (hipMemcpy(y, g.y, (size_t)rows * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    g_t_wait += sec_since(tp3);
    return true;
}

bool hip_matvec_batch(const MatvecBatchJob* jobs, int count, const float* x) {
    if (!jobs || !x || count <= 0) return false;
    const uint64_t n = jobs[0].n;
    std::vector<const uint8_t*> dw((size_t)count);
    std::vector<uint64_t> off((size_t)count);
    uint64_t total_rows = 0;
    for (int i = 0; i < count; ++i) {
        const auto& j = jobs[i];
        if (j.n != n || !j.W || !j.y) return false;
        uint64_t rb;
        if (j.type == 0) rb = n * 4;
        else if (j.type == 1) rb = n * 2;
        else if (j.type == 8 && n % 32 == 0) rb = (n / 32) * 34;
        else return false;
        const size_t wb = (size_t)(j.rows * rb);
        if (CachedMatrix* hit = find_cached(j.W, j.type, n, j.rows)) { dw[(size_t)i] = hit->d; ++g_hits; }
        else {
            if (g_cached_bytes + wb > kCacheBudget) return false;
            CachedMatrix c; c.key = j.W; c.type = j.type; c.n = n; c.rows = j.rows; c.bytes = wb;
            if (hipMalloc((void**)&c.d, wb) != hipSuccess) return false;
            if (hipMemcpy(c.d, j.W, wb, hipMemcpyHostToDevice) != hipSuccess) { (void)hipFree(c.d); return false; }
            g_cached_bytes += wb; c.key = j.W;
            dw[(size_t)i] = c.d; g_cache.push_back(c);
        }
        off[(size_t)i] = total_rows; total_rows += j.rows;
    }
    if (!ensure_bufs(0, (size_t)n, (size_t)total_rows)) return false;
    if (hipMemcpy(g.x, x, (size_t)n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    for (int i = 0; i < count; ++i) {
        const auto& j = jobs[i];
        float* y = g.y + off[(size_t)i];
        const dim3 blocks((unsigned)((j.rows + kWaves - 1) / kWaves));
        if (j.type == 0) hipLaunchKernelGGL(matvec_kernel<0>, blocks, dim3(kThreads), 0, 0, dw[(size_t)i], g.x, y, (int64_t)j.rows, (int64_t)n);
        else if (j.type == 1) hipLaunchKernelGGL(matvec_kernel<1>, blocks, dim3(kThreads), 0, 0, dw[(size_t)i], g.x, y, (int64_t)j.rows, (int64_t)n);
        else hipLaunchKernelGGL(matvec_kernel<8>, blocks, dim3(kThreads), 0, 0, dw[(size_t)i], g.x, y, (int64_t)j.rows, (int64_t)n);
    }
    if (hipGetLastError() != hipSuccess) return false;
    std::vector<float> out((size_t)total_rows);
    if (hipMemcpy(out.data(), g.y, (size_t)total_rows * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    for (int i = 0; i < count; ++i)
        std::memcpy(jobs[i].y, out.data() + off[(size_t)i], (size_t)jobs[i].rows * sizeof(float));
    g_calls += (uint64_t)count;
    return true;
}

struct MoeDevBuffers {
    uint8_t *up = nullptr, *down = nullptr;
    float *x = nullptr, *hidden = nullptr, *acc = nullptr;
    size_t upcap = 0, downcap = 0, xcap = 0, hcap = 0, acap = 0;
};
MoeDevBuffers gm;

// Persistent routed-expert slice cache on GPU 0. Key: (tensor base, L, FF, expert, is_up).
// Fits alongside the dense cache (~5.1 GiB) under the 23.98 GiB VRAM of one RX 7900 XTX.
constexpr size_t kExpertCacheBudget = 16ull << 30; // 16 GiB (+ ~5.1 GiB dense cache fits 23.98 GiB GPU 0)
using ExpertKey = std::tuple<const void*, int64_t, int64_t, int, bool>;
std::map<ExpertKey, uint8_t*> g_expert_cache;

struct ExpertSlab { uint8_t* d = nullptr; size_t bytes = 0, used = 0; };
std::vector<ExpertSlab> g_expert_slabs;
size_t g_slab_allocated = 0;
constexpr size_t kExpertSlabBytes = 128ull << 20;
uint8_t* g_expert_pinned = nullptr;
size_t g_pinned_cap = 0;

bool ensure_pinned(size_t bytes) {
    if (bytes <= g_pinned_cap) return true;
    if (g_expert_pinned) { (void)hipHostFree(g_expert_pinned); g_expert_pinned = nullptr; g_pinned_cap = 0; }
    if (hipHostMalloc((void**)&g_expert_pinned, bytes, hipHostMallocDefault) != hipSuccess) {
        g_expert_pinned = nullptr;
        return false;
    }
    g_pinned_cap = bytes;
    return true;
}

uint8_t* cached_expert_slice(const uint8_t* base, int64_t L, int64_t FF, int e, bool is_up,
                             size_t bytes, const uint8_t* src) {
    const ExpertKey key{base, L, FF, e, is_up};
    auto it = g_expert_cache.find(key);
    if (it != g_expert_cache.end()) { ++g_exp_hits; return it->second; }
    ++g_exp_misses;
    if (g_exp_bytes + bytes > kExpertCacheBudget) return nullptr;
    uint8_t* d = nullptr;
    if (hipMalloc((void**)&d, bytes) != hipSuccess) return nullptr;
    if (hipMemcpy(d, src, bytes, hipMemcpyHostToDevice) != hipSuccess) { (void)hipFree(d); return nullptr; }
    g_expert_cache.emplace(key, d);
    g_exp_bytes += bytes;
    return d;
}

template <typename T>
bool grow(T*& p, size_t& cap, size_t need, size_t elem_size) {
    if (need <= cap) return true;
    if (p) { (void)hipFree(p); p = nullptr; cap = 0; }
    if (hipMalloc((void**)&p, need * elem_size) != hipSuccess) { p = nullptr; return false; }
    cap = need;
    return true;
}

bool hip_moe_experts(const uint8_t* up, const uint8_t* down, const float* latent, int64_t L, int64_t FF,
                     const int* ids, const float* weights, int K, float* acc) {
    if (!up || !down || !latent || !ids || !weights || !acc || L <= 0 || FF <= 0 || K <= 0 || L % 32 || FF % 32)
        return false;
    ++g_moe_calls;
    auto tm0 = ProfClock::now();
    const size_t up_slice = (size_t)FF * (size_t)(L / 32) * 17;
    const size_t down_slice = (size_t)L * (size_t)(FF / 32) * 17;
    if (!grow(gm.up, gm.upcap, up_slice, 1) || !grow(gm.down, gm.downcap, down_slice, 1) ||
        !grow(gm.x, gm.xcap, (size_t)L, sizeof(float)) || !grow(gm.hidden, gm.hcap, (size_t)FF, sizeof(float)) ||
        !grow(gm.acc, gm.acap, (size_t)L, sizeof(float))) {
        std::fprintf(stderr, "[nemochonk hip] fused MoE allocation failed; falling back to CPU path\n");
        g_moe_experts_accel = nullptr;
        return false;
    }
    if (hipMemcpy(gm.x, latent, (size_t)L * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    if (hipMemset(gm.acc, 0, (size_t)L * sizeof(float)) != hipSuccess) return false;
    struct Missing { ExpertKey key; const uint8_t* src; size_t bytes; int k; bool is_up; };
    std::vector<const uint8_t*> udev((size_t)K, nullptr), ddev((size_t)K, nullptr);
    std::vector<Missing> missing;
    for (int k = 0; k < K; ++k) {
        const size_t ue = (size_t)ids[k];
        const ExpertKey uk{up, L, FF, ids[k], true}, dk{down, L, FF, ids[k], false};
        auto iu = g_expert_cache.find(uk), id = g_expert_cache.find(dk);
        if (iu != g_expert_cache.end()) { udev[(size_t)k] = iu->second; ++g_exp_hits; }
        else { ++g_exp_misses; missing.push_back({uk, up + ue * up_slice, up_slice, k, true}); }
        if (id != g_expert_cache.end()) { ddev[(size_t)k] = id->second; ++g_exp_hits; }
        else { ++g_exp_misses; missing.push_back({dk, down + ue * down_slice, down_slice, k, false}); }
    }
    if (!missing.empty()) {
        size_t total = 0;
        for (const auto& m : missing) total += m.bytes;
        bool need_new = g_expert_slabs.empty() || (g_expert_slabs.back().bytes - g_expert_slabs.back().used) < total;
        if (need_new) {
            const size_t slab_bytes = std::max(kExpertSlabBytes, total);
            if (g_slab_allocated + slab_bytes <= kExpertCacheBudget) {
                ExpertSlab s;
                if (hipMalloc((void**)&s.d, slab_bytes) == hipSuccess) {
                    s.bytes = slab_bytes; s.used = 0;
                    g_expert_slabs.push_back(s);
                    g_slab_allocated += slab_bytes;
                    need_new = false;
                }
            }
        }
        ExpertSlab* slab = g_expert_slabs.empty() ? nullptr : &g_expert_slabs.back();
        const bool fits = !need_new && slab && (slab->bytes - slab->used) >= total;
        if (fits && g_slab_allocated <= kExpertCacheBudget && ensure_pinned(total)) {
            size_t off = 0;
            for (const auto& m : missing) {
                std::memcpy(g_expert_pinned + off, m.src, m.bytes);
                uint8_t* dst = slab->d + slab->used + off;
                g_expert_cache.emplace(m.key, dst);
                if (m.is_up) udev[(size_t)m.k] = dst; else ddev[(size_t)m.k] = dst;
                off += m.bytes;
            }
            if (hipMemcpyAsync(slab->d + slab->used, g_expert_pinned, total, hipMemcpyHostToDevice, 0) != hipSuccess)
                return false;
            slab->used += total;
            g_exp_bytes += total;
        }
    }
    for (int k = 0; k < K; ++k) {
        const size_t ue = (size_t)ids[k];
        const uint8_t* u = udev[(size_t)k];
        const uint8_t* d = ddev[(size_t)k];
        if (!u) {
            if (hipMemcpy(gm.up, up + ue * up_slice, up_slice, hipMemcpyHostToDevice) != hipSuccess) return false;
            u = gm.up;
        }
        if (!d) {
            if (hipMemcpy(gm.down, down + ue * down_slice, down_slice, hipMemcpyHostToDevice) != hipSuccess) return false;
            d = gm.down;
        }
        const dim3 bu((unsigned)(((uint64_t)FF + kWaves - 1) / kWaves));
        const dim3 bd((unsigned)(((uint64_t)L + kWaves - 1) / kWaves));
        hipLaunchKernelGGL(expert_up_relu_kernel, bu, dim3(kThreads), 0, 0, u, gm.x, gm.hidden, FF, L);
        hipLaunchKernelGGL(expert_down_acc_kernel, bd, dim3(kThreads), 0, 0, d, gm.hidden, gm.acc,
                           L, FF, weights[k]);
    }
    if (hipGetLastError() != hipSuccess) return false;
    if (hipMemcpy(acc, gm.acc, (size_t)L * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
    g_t_moe += sec_since(tm0);
    return true;
}

} // namespace

bool enable_hip_matvec(std::string& err) {
    int count = 0;
    hipError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess || count <= 0) {
        err = std::string("HIP unavailable: ") + hipGetErrorString(e);
        return false;
    }
    e = hipSetDevice(0);
    if (e != hipSuccess) { err = std::string("hipSetDevice failed: ") + hipGetErrorString(e); return false; }
    g_matvec_accel = &hip_matvec;
    g_matvec_batch_accel = &hip_matvec_batch;
    g_moe_experts_accel = &hip_moe_experts;
    return true;
}

} // namespace strata::nemochonk
