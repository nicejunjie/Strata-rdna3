// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/kacq.cuh"   // [claude] q4aql: STRATA_KACQ (in-kernel acquire, selected geometries)
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/native_rope.hpp"   // [claude] q4dec4: Q4NormRopeGroup (q4_nr_append)
#endif
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
__device__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt, const int32_t* __restrict__ key_page = nullptr) {
    __shared__ float values[D];
    __shared__ float partials[32];
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(std::size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (std::size_t) step_idx * D;
            const int slot = pos % R;
            float incoming = 0.0f;
            if (d < D) {
                // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < R - 1) tail[slot * D + d] = incoming;
            }
            if (pos == 0 || slot == R - 1) {
                float mean = 0.0f;
                if (d < D) {
                    // The spare's four gather indices all name cell zero. Completed blocks
                    // use chronological slices; each graph ADD materializes an F32 sum.
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < R; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
                }
                float square_sum = 0.0f;
                if (d < D) square_sum += mean * mean;
                square_sum = warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
                square_sum = warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / D + epsilon);
                if (d < D) values[d] = scale * mean * gamma[d];
                __syncthreads();
                if (d < D) {
                    const int b = pos / R;
                    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
                    float y = values[d];
                    if (d < ROT) {
                        const int pair = d % (ROT / 2);
                        // The spare (pos == 0) keeps its zero angle; under YaRN the mscale magnitude still rides in
                        // through cos(0) - which is exactly what the queries are scaled by, so the top-k is unmoved.
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const float theta_extrap = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
                        }
                        const float a = values[pair], z = values[pair + ROT / 2];
                        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
                    }
                    // (cell 0 completes nothing: the spare only.  A block without a run goes to the sink run, which streams share: it is always
                    // past the stream's declared maximum - before a window every live stream holds the cells of its rows up to that maximum
                    // (generate.cpp kvp_grow) - so only rows past the reply's end could read it)
                    if (key_page != nullptr) {
                        if (pos == 0) dead[d] = y;
                        else pooled[std::size_t(key_page[b]) * D + d] = y;
                    } else {
                    pooled[std::size_t(b) * D + d] = y;
                    if (pos == 0) dead[d] = y;
                    else pooled[std::size_t(b + 1) * D + d] = dead[d];
                    }
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}
template <bool TAB>
__global__ void append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps,
                        int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead,
                        float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                        int max_cells, float theta_scale, float freq_scale, float corr_low,
                        float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt, const int32_t* __restrict__ key_page = nullptr) {
    append_body<TAB>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, key_page);
}
// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body
template <bool TAB>
__global__ void append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        for (int j = threadIdx.x; j < (R - 1) * D; j += blockDim.x) tail[j] = L.tail_src[i][j];
        __syncthreads();
    }
    append_body<TAB>(raw0 + (long long) i * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt
#if __has_include("strata/core/geometry_selected.hpp")
                     , L.key_page[i]
#endif
                     );
}
// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        // The same rotation the single append applies, rope_scaling.hpp's helper shared: under none this is
        // today's cosf/sinf; under linear/YaRN the pooled keys move with the cache's K, and the spare's zero
        // angle carries the mscale magnitude through cos(0) exactly as the single append's does.
        float c, s;
        if (!(TAB && rope_tab_cs(rt, zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
            const float theta_extrap = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__device__ __forceinline__ float norm_scale(float mean, float* partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    __syncthreads();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
#if __has_include("strata/core/geometry_selected.hpp")
// [claude 12-27] QsaIndexerBuffers::key_page in the prompt path's batched append
#define STRATA_KP_ARG , const int32_t* __restrict__ key_page
#define STRATA_KP_PASS , b.key_page
#define STRATA_KP_ON (key_page != nullptr)
#define STRATA_KP_ROW(b) (key_page != nullptr ? (int64_t) key_page[b] : (b))
#else
#define STRATA_KP_ARG
#define STRATA_KP_PASS
#define STRATA_KP_ON false
#define STRATA_KP_ROW(b) (b)
#endif
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
template <bool TAB>
__global__ void append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                             const int32_t* __restrict__ mtab, RopeTab rt STRATA_KP_ARG) {
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        const float incoming = __half2float(__float2half_rn(raw[d]));
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const float y = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                 mtab, true, rt);
    if (!STRATA_KP_ON) pooled[d] = y;   // (the pool's key arena holds completed blocks only)
    dead[d] = y;
}
template <bool TAB>
__global__ void append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt STRATA_KP_ARG) {
    const int64_t b = first_block + blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float values[D];
    __shared__ float partials[32];
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0 ? __half2float(__float2half_rn(raw[(cell - p0) * D + d])) : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
        mean = __fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = rsqrtf(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    __syncthreads();
    if (d >= D) return;
    const int rope_pos = pos_base + R * (int) b;
    pooled[std::size_t(STRATA_KP_ROW(b)) * D + d] = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                                  ext_factor, mscale, mtab, false, rt);
    if (b == last_block) {
        if (!STRATA_KP_ON) pooled[std::size_t(b + 1) * D + d] = dead[d];
        if (d == 0) *block_pos = rope_pos;
    }
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__global__ void append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] = __half2float(__float2half_rn(raw[(cell - p0) * D + d]));
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,std::size_t(max_cells/R+1)*D*4},{b.block_pos,4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
#if __has_include("strata/core/geometry_selected.hpp")
    const int32_t* const key_page = b.key_page;
#else
    const int32_t* const key_page = nullptr;
#endif
    const RopeTab rt = rope_table_for(scaling);
    if (rt.cos != nullptr)
        append<true><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,key_page);
    else
        append<false><<<1,THREADS,0,static_cast<cudaStream_t>(stream)>>>(raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt,key_page);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],std::size_t(max_cells/R+1)*D*4},{layers.block_pos[i],4}};
        for (const auto& span : spans) validate(span);
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rt.cos != nullptr)
        append_layers<true><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    else
        append_layers<false><<<n_layers, THREADS, 0, st>>>(raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || p0 < 0 || p0 + n > max_cells ||
        max_cells > INT32_MAX || pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (batch): bad geometry, positions, parameters or scaling");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
    if (p0 == 0) {
        if (rt.cos != nullptr)
            append_first<true><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                      fsf, cl, ch, ef, ms, mtab, rt STRATA_KP_PASS);
        else
            append_first<false><<<1, THREADS, 0, st>>>(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                       fsf, cl, ch, ef, ms, mtab, rt STRATA_KP_PASS);
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    if (hi >= first && rt.cos != nullptr)
        append_blocks<true><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt STRATA_KP_PASS);
    else if (hi >= first)
        append_blocks<false><<<(unsigned) (hi - first + 1), THREADS, 0, st>>>(raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt STRATA_KP_PASS);
    append_tail<<<R - 1, D, 0, st>>>(raw, n, p0, b.tail);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4fuse-20261206 (not compiled into the Flash-Next shape): a QSA layer's window appends in ONE launch - the
// int8 K/V cells (kv_append_q8_steps: kv_append_q8_kernel<true>), the indexer tail's snapshot (copy_from_mapped) and the
// indexer keys (native_qsa_indexer_append_steps: append<TAB>).  They touch disjoint memory except the tail, which the
// snapshot reads before the append writes it: block 0 copies the tail, __syncthreads, then runs append's body exactly;
// blocks 1.. are the K/V kernel's blocks (64 of the 256 threads, the rest idle through its barrier), its code verbatim.
namespace {
__device__ __forceinline__ void q4f_kv_q8_body(int bx, int by, int bz, int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                               uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                               const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                               const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                               int head_dim, int page_size, const KvHostPools& host, int step_stride,
                                               int cur_stride) {
    __shared__ float warp_max[2];
    const int t = threadIdx.x;
    const bool act = t < KV_Q8_GROUP;
    const int j = bz >> 1;
    step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = bx, g = by;
    const bool is_v = (bz & 1) == 1;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = act ? (is_v ? vcur : kcur)[h * head_dim + g * KV_Q8_GROUP + t] : 0.0f;
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if (act && (t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    if (!act) return;
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_q : k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_q != nullptr) {
#if __has_include("strata/core/geometry_selected.hpp")
        const long long row = ((pos / page_size) * host.head_step * kv_heads + h) * page_size + (pos % page_size);
#else
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
#endif
        (is_v ? host.v_q : host.k_q)[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}
template <bool TAB>
__global__ void __launch_bounds__(THREADS) q4f_qsa_append_kernel(Q4QsaAppendArgs a, float theta_scale, float freq_scale,
                                                                float corr_low, float corr_high, float ext_factor, float mscale,
                                                                const int32_t* __restrict__ mtab, RopeTab rt) { STRATA_KACQ();
    if (blockIdx.x == 0) {
        if (a.snap != nullptr) {
            const volatile float4* src = (const volatile float4*) a.ib.tail;
            for (int i = (int) threadIdx.x; i < a.snap_n / 4; i += THREADS) {
                const float4 v = const_cast<const float4*>(src)[i];
                reinterpret_cast<float4*>(a.snap)[i] = v;
            }
            __syncthreads();
        }
        append_body<TAB>(a.raw, a.pos_dev, a.pos_stride, a.n_steps, 0, a.gamma, a.eps, a.ib.tail, a.ib.dead, a.ib.pooled,
                         a.ib.block_pos, a.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, a.ib.key_page);
        return;
    }
    const int b = (int) blockIdx.x - 1, hk = a.kv_heads, gr = a.head_dim / KV_Q8_GROUP;
    q4f_kv_q8_body(b % hk, (b / hk) % gr, b / (hk * gr), a.k_q, a.v_q, a.k_scale, a.v_scale, a.page_table, a.kv_step,
                   a.kcur, a.vcur, hk, a.head_dim, a.page_size, a.host, a.kv_step_stride, a.cur_stride);
}
// [claude] q4dec4: q4f_norm_rope_kernel (native_rope.cu) and q4f_qsa_append_kernel in ONE launch.  Blocks [0, nr_rows):
// the norm + RoPE rows (q4f_norm_rope_kernel's body line for line, its early returns made guards so the block can go on);
// a key row's block (group 0 = the keys, out == a.kcur) then runs q4f_kv_q8_body for its own row's K cells, every group
// of the head in turn (the append kernel's K blocks: the same body on the same kcur values, read back after the block's
// barrier).  Block nr_rows: the snapshot + indexer append (append block 0); the rest: the V blocks.  Bitwise the two
// launches: the K cells read what the norm + RoPE wrote, the V cells and the indexer never touch what it writes.
struct Q4NrapArgs {
    Q4NormRopeGroup g[3];
    float epsilon, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    int n_rot, nr_rows;
    const int32_t* mtab;
};
__device__ __forceinline__ float q4nrap_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
__global__ void __launch_bounds__(THREADS) q4f_nr_append_kernel(const Q4NrapArgs r, Q4QsaAppendArgs a, float theta_scale,
                                                                 float freq_scale, float corr_low, float corr_high,
                                                                 float ext_factor, float mscale, const int32_t* __restrict__ mtab) { STRATA_KACQ();
    static_assert(THREADS == 256, "q4f_norm_rope_kernel's 256 threads");
    if ((int) blockIdx.x < r.nr_rows) {
        int row = (int) blockIdx.x, gi = 0;
        while (gi < 2 && row >= r.g[gi].rows) { row -= r.g[gi].rows; ++gi; }
        const Q4NormRopeGroup& g = r.g[gi];
        const int n_cols = g.cols;
        const int tid = threadIdx.x;
        const float* input = g.x + (size_t) row * g.in_stride;
        float partial = 0.0f;
        for (size_t col = tid; col < size_t(n_cols); col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        __shared__ float sums[32];
        __shared__ float yv[256];
        partial = q4nrap_warp_sum(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        __syncthreads();
        partial = lane < 256 / 32 ? sums[lane] : 0.0f;
        partial = q4nrap_warp_sum(partial);
        const float mean = partial / n_cols;
        const float scale = rsqrtf(mean + r.epsilon);
        for (size_t col = tid; col < size_t(n_cols); col += 256)
            yv[col] = scale * input[col] * g.gamma[col];
        __syncthreads();
        const int pair = tid;
        if (!(pair >= 128 || pair >= n_cols / 2)) {
            float* out = g.out + (size_t) row * n_cols;
            if (pair >= r.n_rot / 2) {
                out[2 * pair] = yv[2 * pair];
                out[2 * pair + 1] = yv[2 * pair + 1];
            } else {
                float c, s;
                const float theta_extrap = mrope_pos(r.mtab, g.pos[row], pair) * powf(r.theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, r.freq_scale, r.corr_low, r.corr_high, r.ext_factor, r.mscale, pair, c, s);
                const float av = yv[pair], bv = yv[pair + r.n_rot / 2];
                out[pair] = av * c - bv * s;
                out[pair + r.n_rot / 2] = av * s + bv * c;
            }
        }
        if (gi != 0) return;
        __threadfence();   // release the row's kcur stores
        __syncthreads();
        __threadfence();   // acquire: no stale L0 line of the row (the norm read it before RoPE rewrote it in place)
        const int hk = a.kv_heads, gr = a.head_dim / KV_Q8_GROUP;
        const int j = row / hk, h = row % hk;   // the keys' rows: [step][kv head]
        for (int q = 0; q < gr; ++q) {
            q4f_kv_q8_body(h, q, 2 * j, a.k_q, a.v_q, a.k_scale, a.v_scale, a.page_table, a.kv_step, a.kcur, a.vcur, hk,
                           a.head_dim, a.page_size, a.host, a.kv_step_stride, a.cur_stride);
            __syncthreads();   // q4f_kv_q8_body's warp_max scratch, before the next group reuses it
        }
        return;
    }
    const int bx = (int) blockIdx.x - r.nr_rows;
    if (bx == 0) {
        if (a.snap != nullptr) {
            const volatile float4* src = (const volatile float4*) a.ib.tail;
            for (int i = (int) threadIdx.x; i < a.snap_n / 4; i += THREADS) {
                const float4 v = const_cast<const float4*>(src)[i];
                reinterpret_cast<float4*>(a.snap)[i] = v;
            }
            __syncthreads();
        }
        append_body<false>(a.raw, a.pos_dev, a.pos_stride, a.n_steps, 0, a.gamma, a.eps, a.ib.tail, a.ib.dead, a.ib.pooled,
                           a.ib.block_pos, a.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab,
                           RopeTab{}, a.ib.key_page);
        return;
    }
    // the V blocks: q4f_qsa_append_kernel's block b with b / (hk * gr) = 2 j + 1
    const int vb = bx - 1, hk = a.kv_heads, gr = a.head_dim / KV_Q8_GROUP;
    const int b_h = vb % hk, b_g = (vb / hk) % gr, j = vb / (hk * gr);
    q4f_kv_q8_body(b_h, b_g, 2 * j + 1, a.k_q, a.v_q, a.k_scale, a.v_scale, a.page_table, a.kv_step, a.kcur, a.vcur, hk,
                   a.head_dim, a.page_size, a.host, a.kv_step_stride, a.cur_stride);
}
}  // namespace

bool q4_nr_append(const Q4NormRopeGroup* g3, int n_rot, float epsilon, const Q4QsaAppendArgs& a, const QsaShapes& s,
                  const RopeScaling& scaling, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_NRAP"); return v == nullptr || v[0] != '0'; }();
    if (!on || g3 == nullptr || a.raw == nullptr || !stream) return false;
    if (n_rot != 64 || !std::isfinite(epsilon) || epsilon < 0.0f || rope_table_for(scaling).cos != nullptr) return false;
    // the keys first, in place over a.kcur, one row per (step, kv head), head_dim columns
    if (g3[0].out != a.kcur || g3[0].x != a.kcur || g3[0].cols != a.head_dim || g3[0].rows != a.n_steps * a.kv_heads ||
        a.cur_stride != a.kv_heads * a.head_dim || a.head_dim % KV_Q8_GROUP != 0 || a.head_dim > 256)
        return false;
    // q4_qsa_append's checks (and its spans) - the same arguments
    if (a.n_steps < 1 || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || a.max_cells < 1 || !std::isfinite(a.eps) ||
        a.eps <= 0.0f || rope_scaling_invalid(scaling) != nullptr || s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 ||
        s.page_size <= 0 || a.kv_heads != (int) s.n_head_kv || a.head_dim != (int) s.head_dim || a.page_size != (int) s.page_size ||
        !a.k_q || !a.v_q || !a.k_scale || !a.v_scale || !a.page_table || !a.kv_step ||
        (a.snap != nullptr && (a.snap_n % 4 != 0 || ((uintptr_t) a.snap & 15) || ((uintptr_t) a.ib.tail & 15))))
        return false;
    Q4NrapArgs r{};
    int rows = 0;
    for (int i = 0; i < 3; ++i) {
        const Q4NormRopeGroup& g = g3[i];
        if (!g.x || !g.gamma || !g.out || !g.pos || g.rows < 1 || (g.cols != 128 && g.cols != 256) || g.in_stride < g.cols) return false;
        r.g[i] = g;
        rows += g.rows;
    }
    const unsigned vblocks = (unsigned) (a.kv_heads * (a.head_dim / KV_Q8_GROUP) * a.n_steps);
    if (rows + 1 + (long long) vblocks > 65535) return false;
    const std::size_t pos_span = (a.n_steps == 1 || a.pos_stride <= 0) ? 4 : (std::size_t(a.n_steps - 1) * a.pos_stride + 1) * 4;
    const Span spans[] = {{a.raw,std::size_t(a.n_steps)*D*4},{a.pos_dev,pos_span},{a.gamma,D*4},{a.ib.tail,(R-1)*D*4},
        {a.ib.dead,D*4},{a.ib.pooled,std::size_t(a.max_cells/R+1)*D*4},{a.ib.block_pos,4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    r.epsilon = epsilon;
    r.theta_scale = powf((float) scaling.freq_base, -2.0f / n_rot);
    const RopeKernelArgs k = scaling.kernel_args(n_rot);
    r.freq_scale = k.freq_scale; r.corr_low = k.corr_low; r.corr_high = k.corr_high; r.ext_factor = k.ext_factor;
    r.mscale = k.attn_factor; r.n_rot = n_rot; r.nr_rows = rows; r.mtab = mrope_table();
    // q4_qsa_append's own rope constants (ROT; the same as above at n_rot 64)
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs ka = scaling.kernel_args(ROT);
    q4f_nr_append_kernel<<<(unsigned) rows + 1u + vblocks, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        r, a, theta_scale, ka.freq_scale, ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, mrope_table());
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
}
// [claude ms-20261214] G5 item 5: q4_nr_append over a batch window's rows, each run of rows (a slot) appending to its own
// session's K/V and indexer (q4_nr_append_slots).  The norm + RoPE rows as q4f_nr_append_kernel; a key row's block appends
// its row's K cells to its slot's state; blocks [nr_rows, nr_rows + n): slot s's snapshot + indexer append (append
// block 0 of q4_nr_append for that slot's steps); the rest: the V blocks, each to its row's slot.  The slots' states are
// disjoint, so each slot's cells are what q4_nr_append on that slot's rows alone writes: bitwise the per-row launches.
struct Q4NrapSlots {
    int n = 0;
    int first[kQ4SlotsMax + 1] = {};   // slot s's rows (steps) [first[s], first[s + 1])
    Q4QsaAppendArgs a[kQ4SlotsMax];    // slot s's arguments, its kv_step / kcur / vcur / raw / pos_dev at its first row
    int rope0[kQ4SlotsMax] = {};       // [claude 12-22] slot s's cell 0 in the position table: each slot its own (an image request's positions are its own)
};
namespace {
__device__ __forceinline__ int q4nrs_slot(const Q4NrapSlots& sl, int j) {
    int s = 0;
    while (s + 1 < sl.n && j >= sl.first[s + 1]) ++s;
    return s;
}
__global__ void __launch_bounds__(THREADS) q4f_nr_append_slots_kernel(const Q4NrapArgs r, const Q4NrapSlots sl, float theta_scale,
                                                                       float freq_scale, float corr_low, float corr_high,
                                                                       float ext_factor, float mscale, const int32_t* __restrict__ mtab) { STRATA_KACQ();
    if ((int) blockIdx.x < r.nr_rows) {
        int row = (int) blockIdx.x, gi = 0;
        while (gi < 2 && row >= r.g[gi].rows) { row -= r.g[gi].rows; ++gi; }
        const Q4NormRopeGroup& g = r.g[gi];
        const int n_cols = g.cols;
        const int tid = threadIdx.x;
        const float* input = g.x + (size_t) row * g.in_stride;
        float partial = 0.0f;
        for (size_t col = tid; col < size_t(n_cols); col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        __shared__ float sums[32];
        __shared__ float yv[256];
        partial = q4nrap_warp_sum(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        __syncthreads();
        partial = lane < 256 / 32 ? sums[lane] : 0.0f;
        partial = q4nrap_warp_sum(partial);
        const float mean = partial / n_cols;
        const float scale = rsqrtf(mean + r.epsilon);
        for (size_t col = tid; col < size_t(n_cols); col += 256)
            yv[col] = scale * input[col] * g.gamma[col];
        __syncthreads();
        const int pair = tid;
        if (!(pair >= 128 || pair >= n_cols / 2)) {
            float* out = g.out + (size_t) row * n_cols;
            if (pair >= r.n_rot / 2) {
                out[2 * pair] = yv[2 * pair];
                out[2 * pair + 1] = yv[2 * pair + 1];
            } else {
                float c, s;
                const float theta_extrap = mrope_pos(r.mtab, g.pos[row], pair) * powf(r.theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, r.freq_scale, r.corr_low, r.corr_high, r.ext_factor, r.mscale, pair, c, s);
                const float av = yv[pair], bv = yv[pair + r.n_rot / 2];
                out[pair] = av * c - bv * s;
                out[pair + r.n_rot / 2] = av * s + bv * c;
            }
        }
        if (gi != 0) return;
        __threadfence();
        __syncthreads();
        __threadfence();
        const int hk = sl.a[0].kv_heads, gr = sl.a[0].head_dim / KV_Q8_GROUP;
        const int j = row / hk, h = row % hk;
        const int si = q4nrs_slot(sl, j);
        const Q4QsaAppendArgs& a = sl.a[si];
        const int jj = j - sl.first[si];
        for (int q = 0; q < gr; ++q) {
            q4f_kv_q8_body(h, q, 2 * jj, a.k_q, a.v_q, a.k_scale, a.v_scale, a.page_table, a.kv_step, a.kcur, a.vcur, hk,
                           a.head_dim, a.page_size, a.host, a.kv_step_stride, a.cur_stride);
            __syncthreads();
        }
        return;
    }
    const int bx = (int) blockIdx.x - r.nr_rows;
    if (bx < sl.n) {
        const Q4QsaAppendArgs& a = sl.a[bx];
        if (a.snap != nullptr) {
            const volatile float4* src = (const volatile float4*) a.ib.tail;
            for (int i = (int) threadIdx.x; i < a.snap_n / 4; i += THREADS) {
                const float4 v = const_cast<const float4*>(src)[i];
                reinterpret_cast<float4*>(a.snap)[i] = v;
            }
            __syncthreads();
        }
        append_body<false>(a.raw, a.pos_dev, a.pos_stride, a.n_steps, 0, a.gamma, a.eps, a.ib.tail, a.ib.dead, a.ib.pooled,
                           a.ib.block_pos, a.max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                           mtab == nullptr ? mtab : mtab + (size_t) sl.rope0[bx] * 3, RopeTab{}, a.ib.key_page);
        return;
    }
    const int vb = bx - sl.n, hk = sl.a[0].kv_heads, gr = sl.a[0].head_dim / KV_Q8_GROUP;
    const int b_h = vb % hk, b_g = (vb / hk) % gr, j = vb / (hk * gr);
    const int si = q4nrs_slot(sl, j);
    const Q4QsaAppendArgs& a = sl.a[si];
    q4f_kv_q8_body(b_h, b_g, 2 * (j - sl.first[si]) + 1, a.k_q, a.v_q, a.k_scale, a.v_scale, a.page_table, a.kv_step, a.kcur,
                   a.vcur, hk, a.head_dim, a.page_size, a.host, a.kv_step_stride, a.cur_stride);
}
}  // namespace

bool q4_nr_append_slots(const Q4NormRopeGroup* g3, int n_rot, float epsilon, const Q4QsaAppendArgs* as, const int* first,
                        int n_slots, const QsaShapes& s, const RopeScaling& scaling, void* stream, const int64_t* rope0) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_NRAP_SLOTS"); return v == nullptr || v[0] != '0'; }();
    if (!on || g3 == nullptr || as == nullptr || first == nullptr || n_slots < 1 || n_slots > kQ4SlotsMax || !stream) return false;
    if (n_rot != 64 || !std::isfinite(epsilon) || epsilon < 0.0f || rope_table_for(scaling).cos != nullptr) return false;
    const int n_steps = first[n_slots] - first[0];
    if (first[0] != 0 || g3[0].x != as[0].kcur || g3[0].out != as[0].kcur || g3[0].cols != (int) s.head_dim ||
        g3[0].rows != n_steps * (int) s.n_head_kv)
        return false;
    Q4NrapSlots sl;
    sl.n = n_slots;
    for (int i = 0; i <= n_slots; ++i) sl.first[i] = first[i];
    for (int i = 0; i < n_slots; ++i) {
        const Q4QsaAppendArgs& a = as[i];
        // q4_nr_append's checks, per slot
        if (a.raw == nullptr || first[i + 1] - first[i] != a.n_steps || a.n_steps < 1 || s.idx_dim != D || s.idx_block != R ||
            s.n_rot != ROT || a.max_cells < 1 || !std::isfinite(a.eps) || a.eps <= 0.0f || rope_scaling_invalid(scaling) != nullptr ||
            s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0 || a.kv_heads != (int) s.n_head_kv ||
            a.head_dim != (int) s.head_dim || a.page_size != (int) s.page_size || a.head_dim > 256 ||
            a.cur_stride != a.kv_heads * a.head_dim || !a.k_q || !a.v_q || !a.k_scale || !a.v_scale || !a.page_table || !a.kv_step ||
            a.kcur != as[0].kcur + (size_t) first[i] * a.cur_stride ||
            (a.snap != nullptr && (a.snap_n % 4 != 0 || ((uintptr_t) a.snap & 15) || ((uintptr_t) a.ib.tail & 15))))
            return false;
        const std::size_t pos_span = (a.n_steps == 1 || a.pos_stride <= 0) ? 4 : (std::size_t(a.n_steps - 1) * a.pos_stride + 1) * 4;
        const Span spans[] = {{a.raw,std::size_t(a.n_steps)*D*4},{a.pos_dev,pos_span},{a.gamma,D*4},{a.ib.tail,(R-1)*D*4},
            {a.ib.dead,D*4},{a.ib.pooled,std::size_t(a.max_cells/R+1)*D*4},{a.ib.block_pos,4}};
        for (const auto& span : spans) validate(span);
        for (int x = 0; x < 7; ++x) for (int y = x + 1; y < 7; ++y)
            if (overlaps(spans[x], spans[y])) throw std::invalid_argument("native QSA indexer buffers overlap");
        sl.a[i] = a;
        sl.rope0[i] = rope0 != nullptr ? (int) rope0[i] : 0;
    }
    Q4NrapArgs r{};
    int rows = 0;
    for (int i = 0; i < 3; ++i) {
        const Q4NormRopeGroup& g = g3[i];
        if (!g.x || !g.gamma || !g.out || !g.pos || g.rows < 1 || (g.cols != 128 && g.cols != 256) || g.in_stride < g.cols) return false;
        r.g[i] = g;
        rows += g.rows;
    }
    const unsigned vblocks = (unsigned) (as[0].kv_heads * (as[0].head_dim / KV_Q8_GROUP) * n_steps);
    if (rows + n_slots + (long long) vblocks > 65535) return false;
    r.epsilon = epsilon;
    r.theta_scale = powf((float) scaling.freq_base, -2.0f / n_rot);
    const RopeKernelArgs k = scaling.kernel_args(n_rot);
    r.freq_scale = k.freq_scale; r.corr_low = k.corr_low; r.corr_high = k.corr_high; r.ext_factor = k.ext_factor;
    r.mscale = k.attn_factor; r.n_rot = n_rot; r.nr_rows = rows; r.mtab = mrope_table();
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs ka = scaling.kernel_args(ROT);
    q4f_nr_append_slots_kernel<<<(unsigned) rows + (unsigned) n_slots + vblocks, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        r, sl, theta_scale, ka.freq_scale, ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor, mrope_table());
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
}
namespace {
}  // namespace

bool q4_qsa_append(const Q4QsaAppendArgs& a, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4_APPEND"); return v == nullptr || v[0] != '0'; }();
    if (!on) return false;
    if (a.raw == nullptr) return true;   // the query form
    if (!stream || a.n_steps < 1 || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || a.max_cells < 1 ||
        !std::isfinite(a.eps) || a.eps <= 0.0f || rope_scaling_invalid(scaling) != nullptr || s.head_dim % KV_Q8_GROUP != 0 ||
        s.n_head_kv <= 0 || s.page_size <= 0 || a.kv_heads != (int) s.n_head_kv || a.head_dim != (int) s.head_dim ||
        a.page_size != (int) s.page_size || !a.k_q || !a.v_q || !a.k_scale || !a.v_scale || !a.page_table || !a.kv_step || (a.snap != nullptr && (a.snap_n % 4 != 0 || ((uintptr_t) a.snap & 15) || ((uintptr_t) a.ib.tail & 15))))
        return false;
    const std::size_t pos_span = (a.n_steps == 1 || a.pos_stride <= 0) ? 4 : (std::size_t(a.n_steps - 1) * a.pos_stride + 1) * 4;
    const Span spans[] = {{a.raw,std::size_t(a.n_steps)*D*4},{a.pos_dev,pos_span},{a.gamma,D*4},{a.ib.tail,(R-1)*D*4},
        {a.ib.dead,D*4},{a.ib.pooled,std::size_t(a.max_cells/R+1)*D*4},{a.ib.block_pos,4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const unsigned blocks = 1u + (unsigned) (a.kv_heads * (a.head_dim / KV_Q8_GROUP) * 2 * a.n_steps);
    if (rt.cos != nullptr)
        q4f_qsa_append_kernel<true><<<blocks, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(a, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        q4f_qsa_append_kernel<false><<<blocks, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(a, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return true;
}
#endif
} // namespace strata::kernels
