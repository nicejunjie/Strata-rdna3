// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#include "strata/kernels/dp4a.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // 10 for Flash-Next: the combine kernels below are written for exactly this many ranks (<= 16: the hit mask is an int)
static_assert(KU >= 1 && KU <= 16, "native_moe: top-k must be 1..16");
std::atomic<bool> enabled{false};
// GATED (S26 STRATA_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before
template<bool ZADD = false, bool GATED = false>
__global__ void combine(const float* __restrict__ parts, const float* __restrict__ weights,
                        const float* __restrict__ shared, float* __restrict__ output,
                        int64_t n_embd, int k, const float* __restrict__ sg = nullptr) { STRATA_KACQ();
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    // ZADD: a part is 0.0f + hit (the zeroed row plus moe_hit_add of the verify window), rounded as that add
    float p0 = parts[col];
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum = fmaf(p, weights[expert], sum);   // as combine_k10_vec4: never left to contraction
    }
    if constexpr (GATED) {
        // contraction off in this block only: the product is rounded on its own (scale_rows' store), then added
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        const float sh = shared[col] * g;
        sum += sh;
    } else {
        if (shared) sum += shared[col];
    }
    output[col] = sum;
}
#if __has_include("strata/core/geometry_selected.hpp")
constexpr int CK10_T = 64;
#else
constexpr int CK10_T = 128;
#endif
__global__ void combine_k10_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                                 const float4* __restrict__ shared4, float4* __restrict__ output4,
                                 int64_t n4) { STRATA_KACQ();
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
#if __has_include("strata/core/geometry_selected.hpp")   // [maintainers 12-31] loads first (Qwen4 builds); the Flash-Next build keeps the kernel as it was
    float w[KU];
#pragma unroll
    for (int expert = 0; expert < KU; ++expert) w[expert] = __ldg(weights + expert);
    float4 p[KU];
#pragma unroll
    for (int expert = 0; expert < KU; ++expert) p[expert] = parts4[int64_t(expert) * n4 + c4];
    const float4 sh = shared4[c4];
    float4 sum = make_float4(p[0].x * w[0], p[0].y * w[0], p[0].z * w[0], p[0].w * w[0]);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p[expert].x, w[expert], sum.x);
        sum.y = fmaf(p[expert].y, w[expert], sum.y);
        sum.z = fmaf(p[expert].z, w[expert], sum.z);
        sum.w = fmaf(p[expert].w, w[expert], sum.w);
    }
#else
    const float w0 = __ldg(weights + 0);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
#endif
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
// STRATA_COMBINE_CPU: combine_k10_vec4 with each part read where the window left it (see native_moe_combine_multi_cpu)
template <bool GATED>
__global__ void combine_cpu_k10_vec4(const volatile float4* cpu4, const float4* __restrict__ hit4,
                                     const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                                     const float* __restrict__ weights, const float4* __restrict__ shared4,
                                     const float* __restrict__ sg, float4* __restrict__ output4, int64_t n4,
                                     const volatile uint32_t* flag, uint32_t value) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit[10];
    if (flag != nullptr && threadIdx.x == 0) {   // STRATA_WAIT_FUSE: the CPU-share wait in every block
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    if (threadIdx.x < 10) {
        const int row = (int) tk * 10 + (int) threadIdx.x, c = *count;
        int h = 0;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit[threadIdx.x] = h;
    }
    __syncthreads();
    if (flag != nullptr) __threadfence_system();   // every wave's acquire: no stale line of the reused mapped rows
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    float4 p[10];
#pragma unroll
    for (int e = 0; e < 10; ++e) {
        const int64_t o = (tk * 10 + e) * n4 + c4;
        if (hit[e]) {
            const float4 h = hit4[o];
            p[e] = make_float4(0.0f + h.x, 0.0f + h.y, 0.0f + h.z, 0.0f + h.w);
        } else {
            p[e] = const_cast<const float4*>(cpu4)[o];
        }
    }
    weights += tk * 10;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(p[0].x * w0, p[0].y * w0, p[0].z * w0, p[0].w * w0);
#pragma unroll
    for (int e = 1; e < 10; ++e) {
        const float w = __ldg(weights + e);
        sum.x = fmaf(p[e].x, w, sum.x);
        sum.y = fmaf(p[e].y, w, sum.y);
        sum.z = fmaf(p[e].z, w, sum.z);
        sum.w = fmaf(p[e].w, w, sum.w);
    }
    float4 sh = shared4[tk * n4 + c4];
    if constexpr (GATED) {
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sh.x *= g; sh.y *= g; sh.z *= g; sh.w *= g;
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    } else {
        sum.x += sh.x; sum.y += sh.y; sum.z += sh.z; sum.w += sh.w;
    }
    output4[tk * n4 + c4] = sum;
}
__global__ void combine_k10_vec4_hits(const float4* __restrict__ parts4, const float4* __restrict__ hits4,
                                      const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                                      const float* __restrict__ weights, const float4* __restrict__ shared4,
                                      float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    if (threadIdx.x == 0) hit_mask = 0;
    __syncthreads();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / KU == (int) tk) atomicOr(&hit_mask, 1 << (r % KU));
    }
    __syncthreads();
    const int mask = hit_mask;
    parts4 += tk * KU * n4;
    hits4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    float4 p0 = parts4[c4];
    if (mask & 1) { const float4 hh = hits4[c4]; p0.x += hh.x; p0.y += hh.y; p0.z += hh.z; p0.w += hh.w; }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if ((mask >> expert) & 1) { const float4 hh = hits4[int64_t(expert) * n4 + c4]; p.x += hh.x; p.y += hh.y; p.z += hh.z; p.w += hh.w; }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
// TENSOR PARALLEL by id (STRATA_TP_NOMEMSET=1, verify.cpp post()): this card's experts wrote their rows of `parts` - the
// entries listed in dst[0, *count) (entry index = token * k + expert) - and the other card's rows were never written
// this layer.  Bitwise what the memset of `parts` to zero followed by combine<ZADD, GATED> / combine_k10_vec4 computes:
// an unlisted row is read as 0.0f and goes through the same arithmetic.
__device__ __forceinline__ int rows_mask(const int32_t* __restrict__ dst, const int32_t* __restrict__ count, int k, int tk, int* s_mask) {
    if (threadIdx.x == 0) *s_mask = 0;
    __syncthreads();
    const int nh = *count;
    for (int h = threadIdx.x; h < nh; h += blockDim.x) {
        const int r = dst[h];
        if (r / k == tk) atomicOr(s_mask, 1 << (r % k));
    }
    __syncthreads();
    return *s_mask;
}
template<bool ZADD, bool GATED>
__global__ void combine_rows(const float* __restrict__ parts, const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                             const float* __restrict__ weights, const float* __restrict__ shared, float* __restrict__ output,
                             int64_t n_embd, int k, const float* __restrict__ sg) {
    __shared__ int s_mask;
    const int64_t tk = blockIdx.y;
    const int mask = rows_mask(dst, count, k, (int) tk, &s_mask);
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float p0 = (mask & 1) ? parts[col] : 0.0f;
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = ((mask >> expert) & 1) ? parts[int64_t(expert) * n_embd + col] : 0.0f;
        if (ZADD) p = 0.0f + p;
        sum = fmaf(p, weights[expert], sum);   // as combine_k10_vec4: never left to contraction
    }
    if constexpr (GATED) {
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        const float sh = shared[col] * g;
        sum += sh;
    } else {
        if (shared) sum += shared[col];
    }
    output[col] = sum;
}
__global__ void combine_k10_vec4_rows(const float4* __restrict__ parts4, const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                                      const float* __restrict__ weights, const float4* __restrict__ shared4,
                                      float4* __restrict__ output4, int64_t n4) {
    __shared__ int s_mask;
    const int64_t tk = blockIdx.y;
    const int mask = rows_mask(dst, count, 10, (int) tk, &s_mask);
    parts4 += tk * 10 * n4;
    weights += tk * 10;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float w0 = __ldg(weights + 0);
    const float4 p0 = (mask & 1) ? parts4[c4] : zero;
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < 10; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = ((mask >> expert) & 1) ? parts4[int64_t(expert) * n4 + c4] : zero;
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}
bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    if (k == KU && shared != nullptr && (n_embd & 3) == 0 &&
        (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {
        const int64_t n4 = n_embd >> 2;
        combine_k10_vec4<<<unsigned((n4 + CK10_T - 1) / CK10_T), CK10_T, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
            reinterpret_cast<float4*>(output), n4);
    } else {
        combine<<<unsigned((n_embd + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            parts, weights, shared, output, n_embd, int(k));
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return k == KU && shared != nullptr && n_tok >= 1 && n_tok <= 8 && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) || ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k = 10, aligned spans, 1..8 tokens");
    const int64_t n4 = n_embd >> 2;
    combine_k10_vec4_hits<<<dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(parts), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    if (k == KU && shared != nullptr && (n_embd & 3) == 0 &&
        (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {
        const int64_t n4 = n_embd >> 2;
        combine_k10_vec4<<<dim3(unsigned((n4 + CK10_T - 1) / CK10_T), (unsigned) n_tok), CK10_T, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
            reinterpret_cast<float4*>(output), n4);
    } else {
        combine<<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
            parts, weights, shared, output, n_embd, int(k));
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_rows(const float* parts, const int32_t* dst, const int32_t* count, const float* weights,
                                   const float* shared, const float* shared_gate, float* output, int64_t n_embd, int64_t k,
                                   int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !dst || !count || (shared_gate && !shared))
        throw std::invalid_argument("native MoE combine (rows) requires a stream, width, 1..15 experts, tokens, the rows");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (shared_gate) {   // native_moe_combine_multi_hits_gated's arithmetic
        combine_rows<true, true><<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, st>>>(
            parts, dst, count, weights, shared, output, n_embd, int(k), shared_gate);
    } else if (k == 10 && shared != nullptr && (n_embd & 3) == 0 &&
               (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) {   // native_moe_combine_multi's vec4 case
        const int64_t n4 = n_embd >> 2;
        combine_k10_vec4_rows<<<dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), 128, 0, st>>>(
            reinterpret_cast<const float4*>(parts), dst, count, weights, reinterpret_cast<const float4*>(shared),
            reinterpret_cast<float4*>(output), n4);
    } else {   // ... and its scalar case
        combine_rows<false, false><<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, st>>>(
            parts, dst, count, weights, shared, output, n_embd, int(k), nullptr);
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    combine<true, true><<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hits, weights, shared, output, n_embd, int(k), shared_gate);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens");
    combine<true><<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        hits, weights, shared, output, n_embd, int(k));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi_cpu(const float* cpu, const float* hit, const int32_t* hit_rows, const int32_t* count,
                                  const float* weights, const float* shared, const float* shared_gate, float* output,
                                  int64_t n_embd, int n_tok, void* stream, const uint32_t* wait_flag, uint32_t wait_value) {
    if (!stream || n_embd <= 0 || (n_embd & 3) != 0 || n_tok < 1 || !shared ||
        (((uintptr_t) cpu | (uintptr_t) hit | (uintptr_t) shared | (uintptr_t) output) & 15u) != 0)
        throw std::invalid_argument("native MoE combine (cpu) requires a stream, aligned rows of a width of 4s, tokens");
    const int64_t n4 = n_embd >> 2;
    const dim3 grid(unsigned((n4 + 63) / 64), (unsigned) n_tok);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (shared_gate)
        combine_cpu_k10_vec4<true><<<grid, 64, 0, st>>>(reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit),
            hit_rows, count, weights, reinterpret_cast<const float4*>(shared), shared_gate, reinterpret_cast<float4*>(output), n4, wait_flag, wait_value);
    else
        combine_cpu_k10_vec4<false><<<grid, 64, 0, st>>>(reinterpret_cast<const volatile float4*>(cpu), reinterpret_cast<const float4*>(hit),
            hit_rows, count, weights, reinterpret_cast<const float4*>(shared), nullptr, reinterpret_cast<float4*>(output), n4, wait_flag, wait_value);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#if __has_include("strata/core/geometry_selected.hpp")
}  // namespace strata::kernels
#include "strata/kernels/tp_tail.cuh"
namespace strata::kernels {
namespace {
// [claude] q4tp2: combine<ZADD, GATED> and combine_k10_vec4 with the TP exchange of the output fused (tp_tail.cuh) - the
// arithmetic copied expression for expression; every output also goes to the same index of the peer's inbox
template<bool ZADD, bool GATED>
__global__ void combine_xchg(const float* __restrict__ parts, const float* __restrict__ weights,
                             const float* __restrict__ shared, float* __restrict__ output,
                             int64_t n_embd, int k, const float* __restrict__ sg, TpXArgs tx) {
    float* const out0 = output;
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < n_embd) {
        float p0 = parts[col];
        if (ZADD) p0 = 0.0f + p0;
        float sum = p0 * weights[0];
        for (int expert = 1; expert < k; ++expert) {
            float p = parts[int64_t(expert) * n_embd + col];
            if (ZADD) p = 0.0f + p;
            sum = fmaf(p, weights[expert], sum);   // as combine_k10_vec4: never left to contraction
        }
        if constexpr (GATED) {
#pragma clang fp contract(off)
            const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
            const float sh = shared[col] * g;
            sum += sh;
        } else {
            if (shared) sum += shared[col];
        }
        output[col] = sum;
        tx.peer_inbox[tk * n_embd + col] = sum;
    }
    tp_fused_tail(out0, (int64_t) gridDim.y * n_embd, tx);
}
__global__ void combine_k10_vec4_xchg(const float4* __restrict__ parts4, const float* __restrict__ weights,
                                      const float4* __restrict__ shared4, float4* __restrict__ output4,
                                      int64_t n4, TpXArgs tx) {
    float* const out0 = (float*) output4;
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 < n4) {
        const float w0 = __ldg(weights + 0);
        const float4 p0 = parts4[c4];
        float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
        for (int expert = 1; expert < KU; ++expert) {
            const float w = __ldg(weights + expert);
            const float4 p = parts4[int64_t(expert) * n4 + c4];
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
        const float4 sh = shared4[c4];
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
        output4[c4] = sum;
        reinterpret_cast<float4*>(tx.peer_inbox)[tk * n4 + c4] = sum;
    }
    tp_fused_tail(out0, (int64_t) gridDim.y * n4 * 4, tx);
}
template<bool ZADD, bool GATED>
__global__ void combine_rows_xchg(const float* __restrict__ parts, const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                                  const float* __restrict__ weights, const float* __restrict__ shared, float* __restrict__ output,
                                  int64_t n_embd, int k, const float* __restrict__ sg, TpXArgs tx) { STRATA_KACQ();
    float* const out0 = output;
    __shared__ int s_mask;
    const int64_t tk = blockIdx.y;
    const int mask = rows_mask(dst, count, k, (int) tk, &s_mask);
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float mine = 0.0f;
    if (col < n_embd) {
        float p0 = (mask & 1) ? parts[col] : 0.0f;
        if (ZADD) p0 = 0.0f + p0;
        float sum = p0 * weights[0];
        for (int expert = 1; expert < k; ++expert) {
            float p = ((mask >> expert) & 1) ? parts[int64_t(expert) * n_embd + col] : 0.0f;
            if (ZADD) p = 0.0f + p;
            sum = fmaf(p, weights[expert], sum);   // as combine_k10_vec4: never left to contraction
        }
        if constexpr (GATED) {
#pragma clang fp contract(off)
            const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
            const float sh = shared[col] * g;
            sum += sh;
        } else {
            if (shared) sum += shared[col];
        }
        tx.peer_inbox[tk * n_embd + col] = sum;
        if (tx.mode == 1) output[col] = sum;   // [claude 12-24] the next kernel receives (gr_receive_attach)
        mine = sum;
    }
    tp_fused_wait_all(tx);
    if (tx.mode == 1) return;
    tp_race_delay(tx.epoch_d, tx.rank);
    if (col < n_embd) output[col] = tp_add(mine, tx.my_inbox[tk * n_embd + col], tx.rank);
    if (tx.trace && blockIdx.x == 0 && blockIdx.y == 0) { __syncthreads(); if (threadIdx.x == 0) tx.trace[tx.k * 4 + 3] = tp_now_ns(); }
    (void) out0;
}
}  // namespace
int native_moe_combine_rows_xchg(const float* parts, const int32_t* dst, const int32_t* count, const float* weights,
                                 const float* shared, const float* shared_gate, float* output, int64_t n_embd, int64_t k,
                                 int n_tok, const TpXArgs& tx, void* stream, bool count_only, bool zadd) {
    if (n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !dst || !count || (shared_gate && !shared) || (n_embd & 3) != 0 ||
        ((uintptr_t) output & 15u) != 0)
        throw std::invalid_argument("native MoE combine (rows, TP exchange) requires a width of 4s, 1..15 experts, tokens, the rows");
    // native_moe_combine_multi_rows' vec4 case (k = 10 with a shared row) has no fused twin: the caller exchanges apart
    if (!shared_gate && k == 10 && shared != nullptr && (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0) return -1;
    const dim3 grid(unsigned((n_embd + 255) / 256), (unsigned) n_tok);
    if (count_only) return (int) (grid.x * grid.y);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (shared_gate && !zadd) combine_rows_xchg<false, true><<<grid, 256, 0, st>>>(parts, dst, count, weights, shared, output, n_embd, int(k), shared_gate, tx);
    else if (shared_gate) combine_rows_xchg<true, true><<<grid, 256, 0, st>>>(parts, dst, count, weights, shared, output, n_embd, int(k), shared_gate, tx);
    else combine_rows_xchg<false, false><<<grid, 256, 0, st>>>(parts, dst, count, weights, shared, output, n_embd, int(k), nullptr, tx);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return (int) (grid.x * grid.y);
}
int native_moe_combine_xchg(const float* parts, const float* weights, const float* shared, const float* shared_gate,
                            float* output, int64_t n_embd, int64_t k, int n_tok, const TpXArgs& tx, void* stream, bool count_only) {
    if (n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || (n_embd & 3) != 0 || ((uintptr_t) output & 15u) != 0 ||
        (shared_gate && !shared))
        throw std::invalid_argument("native MoE combine (TP exchange) requires a width of 4s, 1..15 experts, tokens");
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool vec4 = !shared_gate && k == KU && shared != nullptr &&
                      (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
    const dim3 grid = vec4 ? dim3(unsigned(((n_embd >> 2) + 127) / 128), (unsigned) n_tok) : dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok);
    if (count_only) return (int) (grid.x * grid.y);
    if (shared_gate)   // native_moe_combine_multi_hits_gated
        combine_xchg<true, true><<<grid, 256, 0, st>>>(parts, weights, shared, output, n_embd, int(k), shared_gate, tx);
    else if (vec4)     // native_moe_combine_multi's vec4 case
        combine_k10_vec4_xchg<<<grid, 128, 0, st>>>(reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                                                    reinterpret_cast<float4*>(output), n_embd >> 2, tx);
    else               // ... and its scalar case
        combine_xchg<false, false><<<grid, 256, 0, st>>>(parts, weights, shared, output, n_embd, int(k), nullptr, tx);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return (int) (grid.x * grid.y);
}
#endif
}
