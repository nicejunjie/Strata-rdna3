// src/nemochonk/hip_matvec.cpp - first HIP accelerator: quantized matrix-vector kernels
// for F32, F16, Q8_0 and MXFP4. One 64-lane wavefront per output row, four rows per block.
// Weights are copied per call from the mmapped GGUF slice (prototype: no persistent VRAM cache).
#include "strata/nemochonk/hip_backend.hpp"
#include "strata/nemochonk/accel.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct DevBuffers {
    uint8_t* w = nullptr;
    float* x = nullptr;
    float* y = nullptr;
    size_t wcap = 0, xcap = 0, ycap = 0;
};
DevBuffers g;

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
    const size_t wbytes = (size_t)(rows * row_bytes);
    const uint8_t* wsrc = W + (size_t)(first_row * row_bytes);
    const uint8_t* dweights = nullptr;
    const bool cacheable = (type != 39 && first_row == 0);
    if (cacheable) {
        if (CachedMatrix* hit = find_cached(W, type, n, rows)) {
            dweights = hit->d;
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
        dweights = g.w;
    } else if (!ensure_bufs(0, (size_t)n, (size_t)rows)) {
        std::fprintf(stderr, "[nemochonk hip] device activation allocation failed; falling back to CPU\n");
        g_matvec_accel = nullptr;
        return false;
    }
    if (hipMemcpy(g.x, x, (size_t)n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return false;
    const dim3 blocks((unsigned)((rows + kWaves - 1) / kWaves));
    switch (type) {
    case 0: hipLaunchKernelGGL(matvec_kernel<0>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 1: hipLaunchKernelGGL(matvec_kernel<1>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 8: hipLaunchKernelGGL(matvec_kernel<8>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    case 39: hipLaunchKernelGGL(matvec_kernel<39>, blocks, dim3(kThreads), 0, 0, dweights, g.x, g.y, (int64_t)rows, (int64_t)n); break;
    }
    if (hipGetLastError() != hipSuccess) return false;
    if (hipMemcpy(y, g.y, (size_t)rows * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return false;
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
    return true;
}

} // namespace strata::nemochonk
