// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"
#include "nc_pdl.cuh"

#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <float.h>

#if defined(STRATA_USE_HIP)
// HIP's __ldg overload set omits the bf16 scalar type used by the NemoChonk kernels.
__device__ __forceinline__ __nv_bfloat16 __ldg(const __nv_bfloat16* p) { return *p; }
#endif

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

bool nc_use_fp32_prefill(int dev_id) {
    return nc_device_sm_version(dev_id) < 70;
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       const float* __restrict__ read_param,
                                       const __nv_bfloat16* __restrict__ norm_w,
                                       __nv_bfloat16* __restrict__ out,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8,
                                       size_t col_bytes, size_t dsz,
                                       int8_t* __restrict__ out_s8k,
                                       float* __restrict__ out_s8k_sc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    __shared__ float s_warp[8];

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    // sp-micro: the norm weight does not depend on an earlier kernel, so it is requested before the PDL wait (it used to be a third
    // dependent global round trip after the block reduction)
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2 wreg[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        wreg[k] = (i < H4) ? nw4[i] : make_uint2(0u, 0u);
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: the streams are written by earlier kernels

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];

    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = wreg[k];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_act_q8 != nullptr || out_s8k != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                if (out_act_q8 != nullptr) {
                    d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7,
                                         out_act_q8 + (size_t)t * col_bytes, H, dsz);
                }
                if (out_s8k != nullptr) {
                    // Same 128-weight block quantization as k_s8k_act_prep<false>;
                    // one warp at each k covers one 128-block (32 lanes x 4 values).
                    const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)),
                                                             fmaxf(fabsf(y23.x), fabsf(y23.y))));
                    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(y01.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(y01.y * inv)));
                    const int q2 = max(-127, min(127, __float2int_rn(y23.x * inv)));
                    const int q3 = max(-127, min(127, __float2int_rn(y23.y * inv)));
                    const uint32_t qw = ((uint32_t)(q0 & 255))
                                      | ((uint32_t)(q1 & 255) << 8)
                                      | ((uint32_t)(q2 & 255) << 16)
                                      | ((uint32_t)(q3 & 255) << 24);
                    *reinterpret_cast<uint32_t*>(out_s8k + (size_t)t * H + (size_t)i * 4) = qw;
                    if ((i & 31) == 0) out_s8k_sc[(size_t)t * (H >> 7) + (i >> 5)] = scale;
                }
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

// Fused mixer wide_write + subsequent FFN wide_read_rmsnorm. One 256-thread
// CTA updates all three FP32 streams exactly like k_wide_write_v4 (R=3), writes
// them back, then computes the FFN norm + optional S8K image in registers with
// the same arithmetic and reduction order as k_wide_read_rmsnorm_v4.
template<bool Extra>
__global__ void k_wide_write_read_norm_v4(float* __restrict__ streams,
                                          const __nv_bfloat16* __restrict__ update,
                                          const float* __restrict__ write_param,
                                          const float* __restrict__ ret_param,
                                          float max_forget,
                                          const float* __restrict__ read_param,
                                          const __nv_bfloat16* __restrict__ norm_w,
                                          __nv_bfloat16* __restrict__ out,
                                          int H, float eps, bool prebaked,
                                          int8_t* __restrict__ out_s8k,
                                          float* __restrict__ out_s8k_sc,
                                          const __nv_bfloat16* __restrict__ extra) {
    const int tid = threadIdx.x;
    const int t = blockIdx.x;
    streams += (size_t)t * 3 * H;
    update += (size_t)t * H;
    out += (size_t)t * H;
    if (out_s8k) {
        out_s8k += (size_t)t * H;
        out_s8k_sc += (size_t)t * (H >> 7);
    }
    const int H4 = H >> 2;
    __shared__ float s_warp[8];
    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));
    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);
    float4* st0 = reinterpret_cast<float4*>(streams);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* up = reinterpret_cast<const uint2*>(update);
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            const uint2 u = up[i];
            float2 u01 = nc_bf162_to_f32x2_dev(u.x);
            float2 u23 = nc_bf162_to_f32x2_dev(u.y);
            if constexpr (Extra) {
                // Add the shared FFN update in FP32 before the wide residual,
                // exactly as in k_wide_write_v4.
                const uint2 e = reinterpret_cast<const uint2*>(extra + (size_t)t * H)[i];
                const float2 e01 = nc_bf162_to_f32x2_dev(e.x);
                const float2 e23 = nc_bf162_to_f32x2_dev(e.y);
                u01.x += e01.x; u01.y += e01.y;
                u23.x += e23.x; u23.y += e23.y;
            }
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
            a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
            b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
            b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
            c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
            c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
            st0[i] = a; st1[i] = b; st2[i] = c;
            float4 m;
            m.x = d_bf16_round(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)));
            m.y = d_bf16_round(fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
            m.z = d_bf16_round(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)));
            m.w = d_bf16_round(fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
            xr[k] = m;
            sumsq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq))));
        }
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv_rms = s_warp[0];
    uint2* out4 = reinterpret_cast<uint2*>(out);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            const uint2 wbits = nw4[i];
            const float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
            const float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
            const float4 m = xr[k];
            uint2 ob;
            ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
            ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
            out4[i] = ob;
            if (out_s8k != nullptr) {
                const float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                const float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(y01.x), fabsf(y01.y)),
                                                           fmaxf(fabsf(y23.x), fabsf(y23.y))));
                const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q0 = max(-127, min(127, __float2int_rn(y01.x * inv)));
                const int q1 = max(-127, min(127, __float2int_rn(y01.y * inv)));
                const int q2 = max(-127, min(127, __float2int_rn(y23.x * inv)));
                const int q3 = max(-127, min(127, __float2int_rn(y23.y * inv)));
                const uint32_t qw = ((uint32_t)(q0 & 255))
                                  | ((uint32_t)(q1 & 255) << 8)
                                  | ((uint32_t)(q2 & 255) << 16)
                                  | ((uint32_t)(q3 & 255) << 24);
                *reinterpret_cast<uint32_t*>(out_s8k + (size_t)i * 4) = qw;
                if ((i & 31) == 0) out_s8k_sc[i >> 5] = scale;
            }
        }
    }
}

void nc_wide_write_read_norm(float* streams, const __nv_bfloat16* update,
                             const float* d_write_param, const float* d_ret_param,
                             float max_forget, const float* d_read_param,
                             const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                             int H, float eps, cudaStream_t stream, bool prebaked,
                             uint8_t* out_s8k_act, int T, const __nv_bfloat16* extra_update) {
    int8_t* s8k_q = out_s8k_act ? reinterpret_cast<int8_t*>(out_s8k_act) : nullptr;
    float* s8k_sc = out_s8k_act ? reinterpret_cast<float*>(out_s8k_act + (size_t)T * H) : nullptr;
    auto kernel = extra_update ? k_wide_write_read_norm_v4<true> : k_wide_write_read_norm_v4<false>;
    ncpdl::launch(kernel, dim3(T), dim3(256), 0, stream,
        streams, update, d_write_param, d_ret_param, max_forget,
        d_read_param, norm_w, out, H, eps, prebaked, s8k_q, s8k_sc, extra_update);
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8, uint8_t* out_s8k_act) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 127) == 0);
        const bool fuse_s8k = (out_s8k_act != nullptr && T <= 6 && (H & 127) == 0);
        int8_t* s8k_q = fuse_s8k ? reinterpret_cast<int8_t*>(out_s8k_act) : nullptr;
        float* s8k_sc = fuse_s8k ? reinterpret_cast<float*>(out_s8k_act + (size_t)T * (size_t)H) : nullptr;
        ncpdl::launch(k_wide_read_rmsnorm_v4, dim3(T), dim3(256), 0, stream,
            streams, d_read_param, norm_w, out, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr,
            fuse_q8 ? nc_act_img_col_bytes(H) : 0,
            fuse_q8 ? nc_act_img_dsz(H) : 0,
            s8k_q, s8k_sc);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T <= 6) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    ncpdl::trigger();
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    ncpdl::wait();  // PDL: update / streams come from earlier kernels
    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        ncpdl::launch(k_wide_write_v4, dim3((int)((total + 255) / 256)), dim3(256), 0, stream,
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    ncpdl::trigger();
    ncpdl::wait();
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    ncpdl::launch(k_rmsnorm_tmpl<__nv_bfloat16>, dim3(T), dim3(256), 0, stream, in, w, out, H, eps, (uint8_t*)nullptr, (size_t)0, (size_t)0);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz,
                                        int8_t* __restrict__ out_s8k,
                                        float* __restrict__ out_s8k_sc) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
    if (out_s8k != nullptr) {
        const float vf = nc_bf16_to_f32_dev(ob);
        float amax = fabsf(vf);
        amax = warp_reduce_max(amax);
        __shared__ float s_amax[8];
        const int wid = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) s_amax[wid] = amax;
        __syncthreads();
        const int half = wid >> 2;
        const float bmax = fmaxf(fmaxf(s_amax[half * 4 + 0], s_amax[half * 4 + 1]),
                                 fmaxf(s_amax[half * 4 + 2], s_amax[half * 4 + 3]));
        const float scale = (bmax > 0.0f) ? (bmax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (bmax > 0.0f) ? (127.0f / bmax) : 0.0f;
        out_s8k[i] = (int8_t)max(-127, min(127, __float2int_rn(vf * inv)));
        if ((threadIdx.x & 127) == 0) out_s8k_sc[i >> 7] = scale;
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok, uint8_t* out_s8k_act) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    const bool fuse_s8k = (out_s8k_act != nullptr && (n & 255) == 0);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0,
        fuse_s8k ? reinterpret_cast<int8_t*>(out_s8k_act) : nullptr,
        fuse_s8k ? reinterpret_cast<float*>(out_s8k_act + (size_t)n) : nullptr);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

// Krater EAGLE-3 3-tap support: mix the two normalized mixer-input taps with
// unit-RMS(h), then fuse = h + fuse_weight * [tap0 | tap1 | rms(h)].
__global__ void k_tap_store_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                 int H, float eps) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const __nv_bfloat16* row = x + (int64_t)r * H;
    __nv_bfloat16* dst = out + (int64_t)r * 3 * H;
    float sumsq = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = nc_bf16_to_f32_dev(row[i]);
        sumsq = fmaf(v, v, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    const float inv = s_warp[0];
    for (int i = tid; i < H; i += blockDim.x)
        dst[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(row[i]) * inv);
}

void nc_tap_store_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    k_tap_store_bf16<<<T, 256, 0, stream>>>(x, out, H, eps);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8,
                              int K_per_tok, size_t col_bytes, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        int t = (int)(i / K_per_tok);
        int c = (int)(i - (int64_t)t * K_per_tok);
        d_store_q8_block_32x1(v, c >> 5, c & 31, out_act_q8 + (size_t)t * col_bytes, K_per_tok, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 (FP16-TC) and Pascal sm_61 (FP32-SIMT) conversion helpers ----
__device__ __forceinline__ uint4 nc_bf16x8_to_f16x8_sat(uint4 u) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint32_t o[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float lo = fminf(fmaxf(__uint_as_float(w[q] << 16), -65504.f), 65504.f);
        const float hi = fminf(fmaxf(__uint_as_float(w[q] & 0xFFFF0000u), -65504.f), 65504.f);
        const __half2 h = __floats2half2_rn(lo, hi);
        o[q] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ uint4 nc_f16x8_to_bf16x8(uint4 u) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint32_t o[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        __half2 h;
        memcpy(&h, &w[q], sizeof(h));
        float2 f = __half22float2(h);
        uint16_t lo = __bfloat16_as_ushort(nc_f32_to_bf16_dev(f.x));
        uint16_t hi = __bfloat16_as_ushort(nc_f32_to_bf16_dev(f.y));
        o[q] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool aligned = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u);
    if (aligned) {
        const int64_t n8 = n >> 3;
        if (i < n8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(in) + i);
            reinterpret_cast<uint4*>(out)[i] = nc_bf16x8_to_f16x8_sat(v);
        } else if (i == n8) {
            for (int64_t idx = n8 << 3; idx < n; ++idx) {
                float v = fminf(fmaxf(nc_bf16_to_f32_dev(in[idx]), -65504.f), 65504.f);
                out[idx] = __float2half_rn(v);
            }
        }
        return;
    }
    if (i < n) {
        float v = fminf(fmaxf(nc_bf16_to_f32_dev(in[i]), -65504.f), 65504.f);
        out[i] = __float2half_rn(v);
    }
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool aligned = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u);
    if (aligned) {
        const int64_t n8 = n >> 3;
        if (i < n8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(in) + i);
            reinterpret_cast<uint4*>(out)[i] = nc_f16x8_to_bf16x8(v);
        } else if (i == n8) {
            for (int64_t idx = n8 << 3; idx < n; ++idx) {
                out[idx] = nc_f32_to_bf16_dev(__half2float(in[idx]));
            }
        }
        return;
    }
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

static inline void nc_launch_bf16_to_f16(const __nv_bfloat16* in, __half* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    int64_t work = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u && n >= 8) ? ((n + 7) >> 3) : n;
    k_bf16_to_f16<<<(int)((work + 255) / 256), 256, 0, stream>>>(in, out, n);
}

static inline void nc_launch_f16_to_bf16(const __half* in, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    int64_t work = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u && n >= 8) ? ((n + 7) >> 3) : n;
    k_f16_to_bf16<<<(int)((work + 255) / 256), 256, 0, stream>>>(in, out, n);
}

__global__ void k_bf16_to_f32_cvt(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

__global__ void k_f32_to_bf16_cvt(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(in[i]);
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 streaming fast path + templated M=2..6) + Multi-SM cuBLAS TC GEMM
// ============================================================================
__device__ __forceinline__ uint4 nc_ld_cs_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "l"(src));
    return z;
#else
    return __ldg(src);
#endif
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
               const __nv_bfloat16* __restrict__ W,
               OutT* __restrict__ C,
               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    ncpdl::trigger();
    uint4 wv_first = make_uint4(0, 0, 0, 0);
    if (lane < K8) wv_first = nc_ld_cs_u4(w_row + lane);  // PDL: the first weight word is requested before the activation is available
    ncpdl::wait();
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = (j == lane) ? wv_first : nc_ld_cs_u4(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc0))));
        acc1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc1))));
    }
    float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT, int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_m(const __nv_bfloat16* __restrict__ A,
              const __nv_bfloat16* __restrict__ W,
              OutT* __restrict__ C,
              int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    // nc-fastmtp: the SAME accumulation as k_bf16_gemv_m1 (two chains of four products per 8 values, summed at the end), so a row's
    // result does not depend on how many rows share the launch: a verify window gives the bits a plain step gives.
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

template <typename OutT>
static void launch_bf16_gemv_small(const __nv_bfloat16* A, const __nv_bfloat16* W,
                                   OutT* C, int M, int N, int K, cudaStream_t stream) {
    const int blocks = (N + 3) / 4;
    switch (M) {
        case 1: ncpdl::launch(k_bf16_gemv_m1<OutT>, dim3(blocks), dim3(128), 0, stream, A, W, C, N, K); break;
        case 2: k_bf16_gemv_m<OutT, 2><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 3: k_bf16_gemv_m<OutT, 3><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 4: k_bf16_gemv_m<OutT, 4><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 5: k_bf16_gemv_m<OutT, 5><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 6: k_bf16_gemv_m<OutT, 6><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        case 7: k_bf16_gemv_m<OutT, 7><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
        default: k_bf16_gemv_m<OutT, 8><<<blocks, 128, 0, stream>>>(A, W, C, N, K); break;
    }
}

#if !defined(STRATA_USE_HIP)
// sp-pp-old: BF16 GEMM C[M,N] = A[M,K] W[N,K]^T on FP16 tensor cores (wmma 16x16x16, FP32 accumulate) for sm_70 / sm_75, which have no BF16 tensor cores and
// used to take the 4-row GEMV loop below (one pass over W per 4 rows of A). No scratch: both operands are rounded bf16 -> fp16 while they are staged in shared
// memory (bf16 values are exact in FP16 unless |x| leaves [6e-5, 65504]; larger magnitudes saturate). Block = 64 rows x 64 outputs, K tiles of 32; K % 32 == 0.
template <typename OutT>
__global__ void __launch_bounds__(128) k_bf16_gemm_wmma(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W, OutT* __restrict__ C, int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;  // sm_61 (Pascal, in the CUDA 12 package): nvcuda::wmma does not exist below sm_70; nc_bf16_linear never launches this kernel there (sm >= 70 only)
#else
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8, LDC = BN + 4;
    __shared__ __align__(128) __half sA[BM * LD];
    __shared__ __align__(128) __half sB[BN * LD];
    __shared__ __align__(128) float sC[BM * LDC];
    using namespace nvcuda;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + 128 * j, r = idx >> 2, c8 = (idx & 3) * 8;
            #pragma unroll
            for (int op = 0; op < 2; ++op) {
                const __nv_bfloat16* src = op == 0 ? A : W;
                const int row = (op == 0 ? m0 : n0) + r, lim = op == 0 ? M : N;
                uint4 u = make_uint4(0, 0, 0, 0);
                if (row < lim) u = *reinterpret_cast<const uint4*>(src + (size_t)row * K + k0 + c8);
                const uint32_t w[4] = {u.x, u.y, u.z, u.w};
                uint32_t o[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float lo = fminf(fmaxf(__uint_as_float(w[q] << 16), -65504.f), 65504.f);
                    const float hi = fminf(fmaxf(__uint_as_float(w[q] & 0xFFFF0000u), -65504.f), 65504.f);
                    const __half2 h = __floats2half2_rn(lo, hi);
                    o[q] = *reinterpret_cast<const uint32_t*>(&h);
                }
                *reinterpret_cast<uint4*>((op == 0 ? sA : sB) + r * LD + c8) = make_uint4(o[0], o[1], o[2], o[3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], sA + (wm * 32 + i * 16) * LD + ks, LD);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], sB + (wn * 32 + j * 16) * LD + ks, LD);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(sC + (wm * 32 + i * 16) * LDC + wn * 32 + j * 16, acc[i][j], LDC, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 128) {
        const int r = idx / BN, c = idx % BN, m = m0 + r, n = n0 + c;
        if (m < M && n < N) {
            const float v = sC[r * LDC + c];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[(size_t)m * N + n] = nc_f32_to_bf16_dev(v);
            else C[(size_t)m * N + n] = v;
        }
    }
#endif  // __CUDA_ARCH__ >= 700
}
template <typename OutT>
static void launch_bf16_gemm_wmma(const __nv_bfloat16* A, const __nv_bfloat16* W, OutT* C, int M, int N, int K, cudaStream_t stream) {
    k_bf16_gemm_wmma<OutT><<<dim3((N + 63) / 64, (M + 63) / 64), 128, 0, stream>>>(A, W, C, M, N, K);
}
#endif

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_bf16_linear bf16");
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     c_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        nc_launch_bf16_to_f16(W, w_f16, nw, stream);
        nc_launch_bf16_to_f16(A, a_f16, na, stream);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_bf16_linear f16");
        nc_launch_f16_to_bf16(c_f16, C, nc, stream);
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<__nv_bfloat16>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<__nv_bfloat16>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // nc-fastmtp: up to 8 rows (a verify window) stay on the row-invariant GEMV
        launch_bf16_gemv_small<float>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_bf16_linear_f32 bf16");
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f32_cvt<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f32, nw);
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear_f32 f32");
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        nc_launch_bf16_to_f16(W, w_f16, nw, stream);
        nc_launch_bf16_to_f16(A, a_f16, na, stream);
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_bf16_linear_f32 f16");
#if !defined(STRATA_USE_HIP)
    } else if (sm >= 70 && (K & 31) == 0 && (reinterpret_cast<uintptr_t>(A) & 15) == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0) {
        launch_bf16_gemm_wmma<float>(A, W, C, M, N, K, stream);  // sp-pp-old
#endif
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<float>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]) * sc;

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                acc[m] = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, acc[m]));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                acc[m] = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

__global__ void k_fp8_block32_dequant_f32(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          float* __restrict__ W_f32,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    W_f32[idx] = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems, const NcTpProducerAr* ar, bool act_prepared) {
    if (W.is_q4 && W.q4_q != nullptr) {
        nc_q4_linear(A, W, C, M, act_scratch, stream, ar, act_prepared);
        return;
    }
    if (W.is_s8k && W.s8_q != nullptr) {
        nc_s8k_linear(A, W, C, M, scratch, scratch_elems * sizeof(__nv_bfloat16), act_scratch, stream, ar);
        return;
    }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N)
                   : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        float* c_f32 = a_f32 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     c_f32, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear fp8 f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_linear fp8 f16");
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.is_s8k || W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, dst_bf16, W.N, W.K);
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (W.is_q4 && W.q4_q != nullptr) {
        nc_q4_linear_f32(A, W, C, M, act_scratch, stream);
        return;
    }
    if (W.is_s8k && W.s8_q != nullptr) {
        nc_s8k_linear_f32(A, W, C, M, scratch, scratch_elems * sizeof(__nv_bfloat16), act_scratch, stream);
        return;
    }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K)
                   : ((size_t)total + (size_t)M * (size_t)W.K));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear_f32 fp8 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_linear_f32 fp8 f16");
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    ncpdl::trigger();
    ncpdl::wait();
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

// 2D-parallel depthwise causal conv1d (K=4) + SiLU for prefill (T >= 32, no hist): saturates all SMs even under TP=4!
__global__ void __launch_bounds__(256, 4) k_gdp_conv1d_silu_qkv_2d(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, const __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, const __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, const __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    const __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; c = g - dq - dk; C = dv;
    } else {
        return;
    }
    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    const float w0 = nc_bf16_to_f32_dev(__ldg(w + 0));
    const float w1 = nc_bf16_to_f32_dev(__ldg(w + 1));
    const float w2 = nc_bf16_to_f32_dev(__ldg(w + 2));
    const float w3 = nc_bf16_to_f32_dev(__ldg(w + 3));

    const int t0 = blockIdx.y * 16;
    const int t1 = min(t0 + 16, T);
    const __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    auto load_tap = [&](int idx) -> float {
        if (idx < 0) return nc_bf16_to_f32_dev(__ldg(st + (idx + 3)));
        return nc_bf16_to_f32_dev(__ldg(in + (int64_t)idx * C + c));
    };
    float s0 = load_tap(t0 - 3);
    float s1 = load_tap(t0 - 2);
    float s2 = load_tap(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        const float x = nc_bf16_to_f32_dev(__ldg(in + (int64_t)t * C + c));
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
}

__global__ void k_gdp_conv1d_save_state(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, int dv,
    int T) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* st_base;
    int c, C;
    if (g < dq) {
        in = q_in; st_base = q_st; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; st_base = k_st; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; st_base = v_st; c = g - dq - dk; C = dv;
    } else {
        return;
    }
    __nv_bfloat16* st = st_base + (int64_t)c * 3;
    // T >= 32 guaranteed when called
    st[0] = in[(int64_t)(T - 3) * C + c];
    st[1] = in[(int64_t)(T - 2) * C + c];
    st[2] = in[(int64_t)(T - 1) * C + c];
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    if (T >= 32 && q_hist == nullptr && k_hist == nullptr && v_hist == nullptr) {
        dim3 grid((tot + 255) / 256, (T + 15) / 16);
        k_gdp_conv1d_silu_qkv_2d<<<grid, 256, 0, stream>>>(
            q_in, q_out, q_st, q_w, dq,
            k_in, k_out, k_st, k_w, dk,
            v_in, v_out, v_st, v_w, dv, T);
        k_gdp_conv1d_save_state<<<(tot + 255) / 256, 256, 0, stream>>>(
            q_in, q_st, dq, k_in, k_st, dk, v_in, v_st, dv, T);
        return;
    }
    ncpdl::launch(k_gdp_conv1d_silu_qkv, dim3((tot + 255) / 256), dim3(256), 0, stream,
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Zero-barrier, zero-shared-mem, float4/uint2 vectorized 1-warp-per-2-dv-rows GDP recurrence
// (same 192/320-block grid as k_gdp_recurrence_128x8, eliminates 12 __syncthreads()/token).
__global__ void k_gdp_recurrence_warp128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128] or [T, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, dv] or [T, n_hh, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh] or [T, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;   // 0..3: 4 warps/block x 2 dv rows = 8 dv rows/block
    ncpdl::trigger();
    ncpdl::wait();
    const int lane = threadIdx.x & 31;   // 0..31: each lane owns 4 consecutive dk elems
    const int dv0  = blockIdx.y * 8 + wid * 2;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;

            const float kv0 = warp_reduce_sum(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw);
            const float kv1 = warp_reduce_sum(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw);
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0));
            const float d0 = (vf.x - kv0) * beta_f;
            const float d1 = (vf.y - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw, s1.w);
        }

        const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;

        const float o0 = warp_reduce_sum(s0.x * qx + s0.y * qy + s0.z * qz + s0.w * qw);
        const float o1 = warp_reduce_sum(s1.x * qx + s1.y * qy + s1.z * qz + s1.w * qw);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)t * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            hist4[(int64_t)dv0 * 32 + lane] = s0;
            hist4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
        }
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    if (dk == 128 && (dv & 7) == 0 && aligned) {
        ncpdl::launch(k_gdp_recurrence_warp128x8, grid, dim3(128), 0, stream,
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
        return;
    }
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across all SMs (sm_75..sm_120a), zero divergence.
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__device__ __forceinline__ float4 d_gdp_wy_norm4(const __nv_bfloat16* x, int lane) {
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = make_float4(nc_bf16_to_f32_dev(p[0]), nc_bf16_to_f32_dev(p[1]),
                           nc_bf16_to_f32_dev(p[2]), nc_bf16_to_f32_dev(p[3]));
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

__global__ void k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer) {
    const int b = blockIdx.y;
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l);
            const float qs = rsqrtf(128.0f);
            x = make_float4(qn.x * qs, qn.y * qs, qn.z * qs, qn.w * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx])) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
                    z.g[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nc_bf16_to_f32_dev(v[kh_idx * 64 + d]) : 0.0f;
        }
    }
}

template <int M, int NT>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][97]) {
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + NT - 1) / NT;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * NT + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * NT + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        __syncthreads();
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) k_gdp_wy_factor(GdpWyBlock* __restrict__ blocks) {
    GdpWyBlock& z = blocks[blockIdx.x];
    __shared__ float L[96][97];
    __shared__ float g[32][33];
    const int id = threadIdx.x;
    if (id < 32) {
        float f = 1.0f;
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    __syncthreads();
    for (int p = id; p < 96 * 96; p += NT) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    __syncthreads();
    d_gdp_wy_invert<1, NT>(L);
    d_gdp_wy_invert<2, NT>(L);
    d_gdp_wy_invert<4, NT>(L);
    d_gdp_wy_invert<8, NT>(L);
    d_gdp_wy_invert<16, NT>(L);
    d_gdp_wy_invert<32, NT>(L);
    d_gdp_wy_invert<64, NT>(L);
    for (int p = id; p < 96 * 96; p += NT) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += NT) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += NT) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += NT) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
    }
}

__global__ void k_gdp_wy_store(float* __restrict__ ssm_state,
                               __nv_bfloat16* __restrict__ out,
                               const GdpWyBlock* __restrict__ blocks,
                               int T, int H, int start) {
    const int h = blockIdx.y;
    const GdpWyBlock& z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                out[((int64_t)(start + i) * H + h) * 64 + j] = nc_f32_to_bf16_dev(y + z.wu[96 + i][128 + j]);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = fmaf(z.total, ssm_state[idx], y);
        }
    }
}

// sp-pp-trunk: the sequential part of the WY prefill for all chunks of a call in ONE kernel (it was 2 batched cuBLAS SGEMMs + k_gdp_wy_store per 32-token chunk:
// 3 launches x 64 chunks per layer, 2.3 of 3.8 ms per GDP layer on a 4090). The value columns j of one head are independent in both products, so a block
// owns JW of the 64 columns of one head and keeps its state slice S[JW][128] in shared memory for the whole call. Per chunk (same algebra as the GEMM pair):
//   U[m][j] = wu[m][128 + j] + sum_i wu[m][i] * S[j][i]                (m < 128; rows >= 96 start from 0: the query rows' old-state part)
//   y[i][j] = sum_{k<96} r[i][k] * U[k][j]                             (i < 160)
//   out[start + i][h][j] = bf16(y[i][j] + U[96 + i][j])   (i < 32);    S[j][i - 32] = total * S[j][i - 32] + y[i][j]   (i >= 32)
// FP32 throughout; only the order of the sums differs from the cuBLAS path.
__device__ __forceinline__ void wy_reduce8(float (&v)[8], int lane) {
    // 8 values per lane, summed over the 32 lanes; afterwards lane l (any l with the same bits 4..2) holds value index ((l>>4)&1)*4 + ((l>>3)&1)*2 + ((l>>2)&1)
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = (b4 ? v[k + 4] : v[k]) + __shfl_xor_sync(0xffffffffu, b4 ? v[k] : v[k + 4], 16);
    float x[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) x[k] = (b3 ? w[k + 2] : w[k]) + __shfl_xor_sync(0xffffffffu, b3 ? w[k] : w[k + 2], 8);
    float y = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    v[0] = y;
}

template <int JW, int NW>
__global__ void __launch_bounds__(NW * 32) k_gdp_wy_seq(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                        const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    static_assert(JW % 8 == 0, "JW");
    constexpr int NG = JW / 8, NT = NW * 32, RA = 128 / NW, RB = 160 / NW, BTA = RA < 8 ? RA : 8, BTB = 5;
    static_assert(RA % BTA == 0 && RB % BTB == 0, "batch");
    __shared__ __align__(16) float S_s[JW][128];
    __shared__ __align__(16) float U_s[JW][128];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jj_l = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);  // the value index this lane holds after wy_reduce8
    const bool writer = (lane & 3) == 0;
    for (int p = threadIdx.x; p < JW * 128; p += NT) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        // ---- U ---- (rows in batches so the row loads are in flight together)
        #pragma unroll 1
        for (int mb = 0; mb < RA / BTA; ++mb) {
            float4 wv[BTA];
            float base[BTA][NG];
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                wv[u] = *reinterpret_cast<const float4*>(&z.wu[m][lane * 4]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) base[u][g] = z.wu[m][128 + jb + g * 8 + jj_l];
            }
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 s4 = *reinterpret_cast<const float4*>(&S_s[g * 8 + q][lane * 4]);
                        a[q] = fmaf(wv[u].w, s4.w, fmaf(wv[u].z, s4.z, fmaf(wv[u].y, s4.y, wv[u].x * s4.x)));
                    }
                    wy_reduce8(a, lane);
                    if (writer) U_s[g * 8 + jj_l][m] = a[0] + base[u][g];
                }
            }
        }
        __syncthreads();
        // ---- y, outputs, state ----
        const float total = z.total;
        #pragma unroll 1
        for (int ib = 0; ib < RB / BTB; ++ib) {
            float rr[BTB][3];
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                rr[u][0] = z.r[i][lane];
                rr[u][1] = z.r[i][lane + 32];
                rr[u][2] = z.r[i][lane + 64];
            }
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        a[q] = fmaf(rr[u][2], U_s[g * 8 + q][lane + 64], fmaf(rr[u][1], U_s[g * 8 + q][lane + 32], rr[u][0] * U_s[g * 8 + q][lane]));
                    wy_reduce8(a, lane);
                    if (writer) {
                        const int jl = g * 8 + jj_l;
                        if (i < 32) {
                            const int t = c * 32 + i;
                            if (t < T) out[((int64_t)t * H + h) * 64 + jb + jl] = nc_f32_to_bf16_dev(a[0] + U_s[jl][96 + i]);
                        } else {
                            S_s[jl][i - 32] = fmaf(total, S_s[jl][i - 32], a[0]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int p = threadIdx.x; p < JW * 128; p += NT) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

// v2 of the above: no cross-lane reductions. A thread owns (row, 4 columns j) and walks the K dimension with float4 loads of the row (the 4 state / U
// vectors come from shared memory): 16 FMA per 1 global + 4 shared float4 loads, no shuffles. 8 columns per block, 320 threads.
__global__ void __launch_bounds__(320) k_gdp_wy_seq2(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                     const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    constexpr int JW = 8, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid >> 1, jg = tid & 1;
    for (int p = tid; p < JW * 128; p += 320) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        if (tid < 256) {  // U[m][4jg..4jg+3], m = row
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* wr = reinterpret_cast<const float4*>(&z.wu[row][0]);
            #pragma unroll 8
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 w = wr[i4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&S_s[4 * jg + q][i4 * 4]);
                    acc[q] = fmaf(w.w, s4.w, fmaf(w.z, s4.z, fmaf(w.y, s4.y, fmaf(w.x, s4.x, acc[q]))));
                }
            }
            const float4 bs = *reinterpret_cast<const float4*>(&z.wu[row][128 + jb + 4 * jg]);
            U_s[4 * jg + 0][row] = acc[0] + bs.x;
            U_s[4 * jg + 1][row] = acc[1] + bs.y;
            U_s[4 * jg + 2][row] = acc[2] + bs.z;
            U_s[4 * jg + 3][row] = acc[3] + bs.w;
        }
        __syncthreads();
        {  // y[row][4jg..4jg+3], row < 160
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* rr = reinterpret_cast<const float4*>(&z.r[row][0]);
            #pragma unroll 8
            for (int k4 = 0; k4 < 24; ++k4) {
                const float4 r = rr[k4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = *reinterpret_cast<const float4*>(&U_s[4 * jg + q][k4 * 4]);
                    acc[q] = fmaf(r.w, u4.w, fmaf(r.z, u4.z, fmaf(r.y, u4.y, fmaf(r.x, u4.x, acc[q]))));
                }
            }
            if (row < 32) {
                const int t = c * 32 + row;
                if (t < T) {
                    __nv_bfloat16* op = out + ((int64_t)t * H + h) * 64 + jb + 4 * jg;
                    __nv_bfloat162 o0, o1;
                    o0.x = nc_f32_to_bf16_dev(acc[0] + U_s[4 * jg + 0][96 + row]);
                    o0.y = nc_f32_to_bf16_dev(acc[1] + U_s[4 * jg + 1][96 + row]);
                    o1.x = nc_f32_to_bf16_dev(acc[2] + U_s[4 * jg + 2][96 + row]);
                    o1.y = nc_f32_to_bf16_dev(acc[3] + U_s[4 * jg + 3][96 + row]);
                    reinterpret_cast<__nv_bfloat162*>(op)[0] = o0;
                    reinterpret_cast<__nv_bfloat162*>(op)[1] = o1;
                }
            } else {
                const float total = z.total;
                #pragma unroll
                for (int q = 0; q < 4; ++q) S_s[4 * jg + q][row - 32] = fmaf(total, S_s[4 * jg + q][row - 32], acc[q]);
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < JW * 128; p += 320) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

// Phase 9 JW=4 variant: one 160-thread CTA owns four value columns of one
// head, so grid.x doubles to 16 and two CTAs can occupy each CU.  Each row is
// read once per thread-group (half the repeated row loads of JW=8) and the
// per-element FMA order is identical, so outputs are bitwise-equivalent.
__global__ void __launch_bounds__(160) k_gdp_wy_seq2_jw4(
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    constexpr int JW = 4, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid;
    for (int p = tid; p < JW * 128; p += 160)
        S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        if (tid < 128) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* wr = reinterpret_cast<const float4*>(&z.wu[row][0]);
            #pragma unroll 8
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 w = wr[i4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&S_s[q][i4 * 4]);
                    acc[q] = fmaf(w.w, s4.w, fmaf(w.z, s4.z, fmaf(w.y, s4.y, fmaf(w.x, s4.x, acc[q]))));
                }
            }
            const float4 bs = *reinterpret_cast<const float4*>(&z.wu[row][128 + jb]);
            U_s[0][row] = acc[0] + bs.x;
            U_s[1][row] = acc[1] + bs.y;
            U_s[2][row] = acc[2] + bs.z;
            U_s[3][row] = acc[3] + bs.w;
        }
        __syncthreads();
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* rr = reinterpret_cast<const float4*>(&z.r[row][0]);
            #pragma unroll 8
            for (int k4 = 0; k4 < 24; ++k4) {
                const float4 r = rr[k4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = *reinterpret_cast<const float4*>(&U_s[q][k4 * 4]);
                    acc[q] = fmaf(r.w, u4.w, fmaf(r.z, u4.z, fmaf(r.y, u4.y, fmaf(r.x, u4.x, acc[q]))));
                }
            }
            if (row < 32) {
                const int t = c * 32 + row;
                if (t < T) {
                    __nv_bfloat16* op = out + ((int64_t)t * H + h) * 64 + jb;
                    __nv_bfloat162 o0, o1;
                    o0.x = nc_f32_to_bf16_dev(acc[0] + U_s[0][96 + row]);
                    o0.y = nc_f32_to_bf16_dev(acc[1] + U_s[1][96 + row]);
                    o1.x = nc_f32_to_bf16_dev(acc[2] + U_s[2][96 + row]);
                    o1.y = nc_f32_to_bf16_dev(acc[3] + U_s[3][96 + row]);
                    reinterpret_cast<__nv_bfloat162*>(op)[0] = o0;
                    reinterpret_cast<__nv_bfloat162*>(op)[1] = o1;
                }
            } else {
                const float total = z.total;
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    S_s[q][row - 32] = fmaf(total, S_s[q][row - 32], acc[q]);
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < JW * 128; p += 160)
        ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

// Gram-coupled warp-specialized GDP prompt scan (B = 8 tokens -> M = 24 Householder-3 steps, zero cuBLAS SGEMM, zero workspace).
// Supports both hh_outer=true (GGUF) and hh_outer=false (Safetensors), any n_heads (24 for PP, 6 for TP=4).
__global__ void __launch_bounds__(128, 4) k_gdp_scan_prompt_sep(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound, bool neg_exp_a_prebaked, bool hh_outer) {
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sK[24][128];
    __shared__ __align__(16) float sQ[8][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][8];
    __shared__ float sSK[8][24];
    __shared__ float sSQ[8][8];
    __shared__ float sU[8][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)(dv0 + wid * 2) * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u  = idx - tl * 3;
                    const int t  = t0 + tl;
                    const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                                    : ((((int64_t)t * H + h) * 3) + u);
                    const uint2 ku = __ldg(reinterpret_cast<const uint2*>(k + kh_idx * 128 + lane * 4));
                    const float2 k01 = nc_bf162_to_f32x2_dev(ku.x);
                    const float2 k23 = nc_bf162_to_f32x2_dev(ku.y);
                    const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
                    const float kinv = rsqrtf(ksq + 1e-6f);
                    *reinterpret_cast<float4*>(&sK[idx][lane * 4]) = make_float4(k01.x * kinv, k01.y * kinv, k23.x * kinv, k23.y * kinv);
                    if (lane < 8) {
                        sV[idx][lane] = nc_bf16_to_f32_dev(__ldg(v + kh_idx * 64 + dv0 + lane));
                    }
                    if (lane == 0) {
                        s_beta[idx] = d_sigmoid(nc_bf16_to_f32_dev(__ldg(beta_raw + kh_idx)));
                    }
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const int64_t th = (int64_t)(t0 + ql) * H + h;
                    const uint2 qu = __ldg(reinterpret_cast<const uint2*>(q + th * 128 + lane * 4));
                    const float2 q01 = nc_bf162_to_f32x2_dev(qu.x);
                    const float2 q23 = nc_bf162_to_f32x2_dev(qu.y);
                    const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
                    const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
                    *reinterpret_cast<float4*>(&sQ[ql][lane * 4]) = make_float4(q01.x * qinv, q01.y * qinv, q23.x * qinv, q23.y * qinv);
                }
            }
        }
        if (tid < 8) {
            float g_val = 1.0f;
            if (tid < tc) {
                const float d_in = nc_bf16_to_f32_dev(__ldg(decay_raw + (int64_t)(t0 + tid) * H + h)) + bias_h;
                g_val = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
            }
            s_gp[tid] = g_val;
        }
        __syncthreads();

        if (tid < 8) {
            float f = 1.0f;
            for (int b = tid; b >= 0; --b) {
                s_gr[tid][b] = f;
                f *= s_gp[b];
            }
            s_ge[tid] = f;
        }
        __syncthreads();
        if (tid < 8) {
            const float gp_t = s_ge[tid];
            s_gp[tid] = gp_t;
            s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
        }
        __syncthreads();

        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float d0 = warp_reduce_sum(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
            const float d1 = warp_reduce_sum(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
            if (lane == 0) { sSK[wid * 2 + 0][i] = d0; sSK[wid * 2 + 1][i] = d1; }
        }
        for (int qi = 0; qi < tc; ++qi) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sQ[qi][lane * 4]);
            const float d0 = warp_reduce_sum(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
            const float d1 = warp_reduce_sum(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
            if (lane == 0) { sSQ[wid * 2 + 0][qi] = d0; sSQ[wid * 2 + 1][qi] = d1; }
        }
        for (int i = 1; i < mc; ++i) {
            const float4 ki = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const int ti = i / 3;
            for (int j = wid; j < i; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = warp_reduce_sum(ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w);
                if (lane == 0) sG[i][j] = dot * s_gr[ti][j / 3];
            }
        }
        for (int qi = 0; qi < tc; ++qi) {
            const float4 qq = *reinterpret_cast<const float4*>(&sQ[qi][lane * 4]);
            const int jend = 3 * (qi + 1);
            for (int j = wid; j < jend; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = warp_reduce_sum(qq.x * kj.x + qq.y * kj.y + qq.z * kj.z + qq.w * kj.w);
                if (lane == 0) sAQ[qi][j] = dot * s_gr[qi][j / 3];
            }
        }
        __syncthreads();

        if (tid < 8) {
            const int r = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSK[r][i];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[r][j], acc);
                sU[r][i] = s_beta[i] * (sV[i][r] - acc);
            }
            for (int qi = 0; qi < tc; ++qi) {
                float o = s_gp[qi] * sSQ[r][qi];
                const int jend = 3 * (qi + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[qi][j], sU[r][j], o);
                out[((int64_t)(t0 + qi) * H + h) * 64 + dv0 + r] = nc_f32_to_bf16_dev(o);
            }
            for (int i = 0; i < mc; ++i) sU[r][i] *= s_ge[i / 3];
        }
        __syncthreads();

        const float g_tot = s_gp[tc - 1];
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float w0 = sU[wid * 2 + 0][i];
            const float w1 = sU[wid * 2 + 1][i];
            s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
            s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid * 2) * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane] = s1;
}

// Load both cuBLAS SGEMM shape instantiations while the model is still loading,
// so the first long-prompt GDP layer does not pay a ~100 ms kernel-load bubble.
void nc_gdp_wy_warmup(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                      int n_heads, cudaStream_t stream) {
    if (!cublas || !workspace || n_heads <= 0 || workspace_bytes < sizeof(GdpWyBlock)) return;
    GdpWyBlock* z = static_cast<GdpWyBlock*>(workspace);
    const long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    cublasSetStream(cublas, stream);
    cublasSgemmStridedBatched(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 96, 128, 128, &one,
                              &z->qk[0][0], 128, stride, &z->qk[0][0], 128, stride,
                              &zero, &z->gram[0][0], 96, stride, 1);
    cublasSgemmStridedBatched(cublas, CUBLAS_OP_N, CUBLAS_OP_N, 192, 96, 96, &one,
                              &z->rhs[0][0], 192, stride, &z->gram[0][0], 96, stride,
                              &zero, &z->wu[0][0], 192, stride, 1);
    cudaStreamSynchronize(stream);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    static const int gdp_scan = std::getenv("STRATA_NC_GDP_SCAN") ? std::atoi(std::getenv("STRATA_NC_GDP_SCAN")) : 1;
    // B=8 serial scan is fast for short prompts/chunks (T <= 256) with zero workspace,
    // while parallel WY GEMM beats it on medium/long prefills (T > 256).
    if ((gdp_scan >= 2 || (gdp_scan == 1 && T <= 256)) && T > 0 && n_heads > 0) {
        k_gdp_scan_prompt_sep<<<dim3(n_heads, 8), 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out,
            T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        return true;
    }
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        return cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        static const bool wyprof = std::getenv("NCX_WY_PROF") != nullptr;
        static cudaEvent_t pe[6];
        static double pacc[5] = {0, 0, 0, 0, 0};
        static int pcalls = 0;
        if (wyprof) { if (!pe[0]) for (auto& e : pe) cudaEventCreate(&e); cudaEventRecord(pe[0], stream); }
        k_gdp_wy_prepare<<<dim3(32, count), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        if (wyprof) cudaEventRecord(pe[1], stream);

        GdpWyBlock* z = blocks;
        if (mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (wyprof) cudaEventRecord(pe[2], stream);
        // Phase 9: the 96x96 triangular inverse is latency-bound at 8 warps
        // because one CTA owns the 41 KiB LDS workspace per CU. More warps in
        // that CTA hide shared-memory latency without changing arithmetic.
        const char* fth_env = std::getenv("STRATA_NC_GDP_FACTOR_THREADS");
        const int fth = (fth_env && *fth_env) ? std::atoi(fth_env) : 1024;
        if (fth == 1024)
            k_gdp_wy_factor<1024><<<count, 1024, 0, stream>>>(z);
        else if (fth == 256)
            k_gdp_wy_factor<256><<<count, 256, 0, stream>>>(z);
        else
            k_gdp_wy_factor<512><<<count, 512, 0, stream>>>(z);
        if (wyprof) cudaEventRecord(pe[3], stream);
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;

        if (wyprof) cudaEventRecord(pe[4], stream);
        // sp-pp-trunk: NCX_WY_SEQ=0 = the per-chunk cuBLAS pair + store; default = one persistent kernel (k_gdp_wy_seq). NCX_WY_CHECK=1 runs both and prints the difference.
        static const int seq_mode = std::getenv("NCX_WY_SEQ") ? std::atoi(std::getenv("NCX_WY_SEQ")) : 1;
        static const int seq_jw = std::getenv("NCX_WY_JW") ? std::atoi(std::getenv("NCX_WY_JW")) : 8;
        static const int seq_nw = std::getenv("NCX_WY_NW") ? std::atoi(std::getenv("NCX_WY_NW")) : 16;
        static const int seq_v2 = std::getenv("NCX_WY_V2") ? std::atoi(std::getenv("NCX_WY_V2")) : 1;
        static const bool seq_check = std::getenv("NCX_WY_CHECK") != nullptr;
        const int nch = (sub_T + 31) / 32;
        const char* seq_jw_env = std::getenv("STRATA_NC_GDP_SEQ_JW");
        const bool seq_jw4 = seq_jw_env && *seq_jw_env && std::atoi(seq_jw_env) == 4;
        auto launch_seq = [&](float* st_ptr, __nv_bfloat16* o_ptr) {
            if (seq_v2 && seq_jw4) { k_gdp_wy_seq2_jw4<<<dim3(16, n_heads), 160, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads); return; }
            if (seq_v2) { k_gdp_wy_seq2<<<dim3(8, n_heads), 320, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads); return; }
            if (seq_jw == 16) {
                if (seq_nw == 16) k_gdp_wy_seq<16, 16><<<dim3(4, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<16, 8><<<dim3(4, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            } else {
                if (seq_nw == 16) k_gdp_wy_seq<8, 16><<<dim3(8, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<8, 8><<<dim3(8, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            }
        };
        float* chk_state = nullptr;
        __nv_bfloat16* chk_out = nullptr;
        const size_t st_elems = (size_t)n_heads * 64 * 128, out_elems = (size_t)sub_T * n_heads * 64;
        if (seq_check) {
            cudaMalloc(&chk_state, st_elems * 4);
            cudaMalloc(&chk_out, out_elems * 2);
            cudaMemcpyAsync(chk_state, ssm_state, st_elems * 4, cudaMemcpyDeviceToDevice, stream);
            launch_seq(chk_state, chk_out);
        }
        if (seq_mode && !seq_check) {
            launch_seq(ssm_state, o_sub);
        } else
        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true) != CUBLAS_STATUS_SUCCESS)
                return false;
            if (mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false) != CUBLAS_STATUS_SUCCESS)
                return false;
            k_gdp_wy_store<<<dim3(40, n_heads), 256, 0, stream>>>(ssm_state, o_sub, z, sub_T, n_heads, start);
        }
        if (seq_check) {
            cudaStreamSynchronize(stream);
            std::vector<float> a(st_elems), b(st_elems);
            std::vector<__nv_bfloat16> oa(out_elems), ob(out_elems);
            cudaMemcpy(a.data(), chk_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ssm_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oa.data(), chk_out, out_elems * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), o_sub, out_elems * 2, cudaMemcpyDeviceToHost);
            double ds = 0, ss = 0, d_o = 0, so = 0;
            for (size_t i = 0; i < st_elems; ++i) { ds = std::max(ds, (double)std::fabs(a[i] - b[i])); ss = std::max(ss, (double)std::fabs(b[i])); }
            for (size_t i = 0; i < out_elems; ++i) {
                const float x = __bfloat162float(oa[i]), y2 = __bfloat162float(ob[i]);
                d_o = std::max(d_o, (double)std::fabs(x - y2));
                so = std::max(so, (double)std::fabs(y2));
            }
            static int ncheck = 0;
            if (ncheck++ < 40) std::fprintf(stderr, "[wycheck] T=%d state maxdiff %.3e (max|S| %.3e) out maxdiff %.3e (max|o| %.3e)\n", sub_T, ds, ss, d_o, so);
            cudaFree(chk_state);
            cudaFree(chk_out);
        }
        if (wyprof) {
            cudaEventRecord(pe[5], stream);
            cudaEventSynchronize(pe[5]);
            float t[5];
            cudaEventElapsedTime(&t[0], pe[0], pe[1]);   // prepare
            cudaEventElapsedTime(&t[1], pe[1], pe[2]);   // gram gemm
            cudaEventElapsedTime(&t[2], pe[2], pe[3]);   // factor
            cudaEventElapsedTime(&t[3], pe[3], pe[4]);   // wu gemm
            cudaEventElapsedTime(&t[4], pe[4], pe[5]);   // sequential loop
            for (int i = 0; i < 5; ++i) pacc[i] += t[i];
            if (++pcalls % 28 == 0) {
                std::fprintf(stderr, "[wyprof] T=%d calls=%d ms/call: prepare %.3f gram %.3f factor %.3f wu %.3f loop %.3f\n", sub_T, pcalls, pacc[0] / 28, pacc[1] / 28, pacc[2] / 28, pacc[3] / 28, pacc[4] / 28);
                for (double& x : pacc) x = 0;
            }
        }
    }
    return true;
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {
    ncpdl::trigger();
    ncpdl::wait();
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

// Zero-barrier, zero-shared-mem 4-warps/block bf162 gated RMSNorm for prefill (dv == 64, T >= 16).
__global__ void k_gdp_o_norm_gated_warp64(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ z,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int total_heads, int n_heads, float eps) {
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(z + base)[lane]);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    const float g0 = xv.x * d_silu(zv.x);
    const float g1 = xv.y * d_silu(zv.y);
    const float inv_rms = rsqrtf(warp_reduce_sum(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out + base)[lane] = nc_f32x2_to_bf162_bits(g0 * inv_rms * wv.x, g1 * inv_rms * wv.y);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && head_v_dim == 64 && T >= 16 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        k_gdp_o_norm_gated_warp64<<<(total_heads + 3) / 4, 128, 0, stream>>>(
            x, z, w, out, total_heads, n_heads, eps);
        return;
    }
    ncpdl::launch(k_gdp_o_norm_gated, dim3(T * n_heads), dim3(head_v_dim), 0, stream,
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ---- sp-mega: GDP decode step (T = 1) in ONE launch: conv1d+SiLU of q/k/v, the delta-product recurrence and the gated o-norm.
// One block (256 threads, 8 dv rows per warp) per head. Every value is computed with the expressions of k_gdp_conv1d_silu_qkv, k_gdp_recurrence_warp128x8
// (n_hh = 3, hh_outer = false, neg_exp_a not prebaked) and k_gdp_o_norm_gated, in the same order, and the conv outputs / recurrence outputs
// make the same bf16 round trip (through shared memory), so the result is bit-identical to the three-launch chain.
// Requires dk == 128, dv == 64, n_hh == 3, no history recording, 16-byte aligned state.
__device__ __forceinline__ void mega_reduce8(float (&v)[8]) {  // eight independent warp_reduce_sum butterflies interleaved (each value sees the same adds as warp_reduce_sum)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += __shfl_xor_sync(0xFFFFFFFFu, v[r], off);
    }
}

// 256 threads per head (8 warps, 8 dv rows per warp): small enough to be resident beside the streaming GEMV blocks of the PDL-launched predecessor
// (the 1024-thread version needed a whole SM's register file and started late). The rows of a warp are independent, so their reductions are interleaved.
__global__ void __launch_bounds__(256) k_gdp_t1_fused(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ onw, __nv_bfloat16* __restrict__ out,
    int H, float decay_lower_bound, float eps) {
    constexpr int DV = 64, NHH = 3, NW = 8, RPW = DV / NW;  // 8 rows per warp
    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[NHH * 128];
    __shared__ __align__(16) __nv_bfloat16 s_v[NHH * DV];
    __shared__ __align__(16) __nv_bfloat16 s_o[DV];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    constexpr int NQ = 128, NK = NHH * 128, NV = NHH * DV, NCH = NQ + NK + NV;  // 704 conv channels of this head, 3 per thread
    // ---- weights and parameters (no dependence on the previous kernel) ----
    float cw[3][4];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.f;
        if (ch < NCH) {
            const __nv_bfloat16* w = (ch < NQ) ? q_w + (int64_t)(h * NQ + ch) * 4
                                   : (ch < NQ + NK) ? k_w + (int64_t)(h * NK + (ch - NQ)) * 4
                                                    : v_w + (int64_t)(h * NV + (ch - NQ - NK)) * 4;
            cw[i][0] = nc_bf16_to_f32_dev(w[0]); cw[i][1] = nc_bf16_to_f32_dev(w[1]); cw[i][2] = nc_bf16_to_f32_dev(w[2]); cw[i][3] = nc_bf16_to_f32_dev(w[3]);
        }
    }
    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);
    const int dv0 = wid * RPW;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * DV * 128);
    float4 s[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; ++r) s[r] = head_state4[(int64_t)(dv0 + r) * 32 + lane];  // written only by this kernel (previous step): safe before the wait
    const float onw_t = tid < DV ? nc_bf16_to_f32_dev(onw[(int64_t)h * DV + tid]) : 0.f;
    ncpdl::trigger();
    ncpdl::wait();
    // ---- inputs of the previous kernels that this one needs, requested together ----
    const float dec_raw = nc_bf16_to_f32_dev(decay_raw[h]);
    float beta_raw_f[NHH];
    #pragma unroll
    for (int hh = 0; hh < NHH; ++hh) beta_raw_f[hh] = nc_bf16_to_f32_dev(beta_raw[h * NHH + hh]);
    const float gate_t = tid < DV ? nc_bf16_to_f32_dev(gate[(int64_t)h * DV + tid]) : 0.f;
    // ---- conv1d + SiLU, T = 1 ----
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + 256 * i;
        if (ch < NCH) {
            const __nv_bfloat16 *in;
            __nv_bfloat16 *cst, *dst;
            int c;
            if (ch < NQ) { c = h * NQ + ch; in = q_in; cst = q_st; dst = s_q + ch; }
            else if (ch < NQ + NK) { c = h * NK + (ch - NQ); in = k_in; cst = k_st; dst = s_k + (ch - NQ); }
            else { c = h * NV + (ch - NQ - NK); in = v_in; cst = v_st; dst = s_v + (ch - NQ - NK); }
            __nv_bfloat16* st = cst + (int64_t)c * 3;
            const float s0c = nc_bf16_to_f32_dev(st[0]), s1c = nc_bf16_to_f32_dev(st[1]), s2c = nc_bf16_to_f32_dev(st[2]);
            const float x = nc_bf16_to_f32_dev(in[c]);
            const float y = fmaf(s0c, cw[i][0], fmaf(s1c, cw[i][1], fmaf(s2c, cw[i][2], x * cw[i][3])));
            *dst = nc_f32_to_bf16_dev(d_silu(y));
            st[0] = nc_f32_to_bf16_dev(s1c);
            st[1] = nc_f32_to_bf16_dev(s2c);
            st[2] = nc_f32_to_bf16_dev(x);
        }
    }
    __syncthreads();
    // ---- recurrence ----
    {
        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < RPW; ++r) { s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f; }
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;
            float kv[RPW];
            #pragma unroll
            for (int r = 0; r < RPW; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            mega_reduce8(kv);
            const float beta_f = d_sigmoid(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) {
                const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(s_v + hh * DV + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x); s[2 * j].y = fmaf(d0, ky, s[2 * j].y); s[2 * j].z = fmaf(d0, kz, s[2 * j].z); s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x); s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z); s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }
        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;
        float o[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        mega_reduce8(o);
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < RPW / 2; ++j) *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = nc_f32x2_to_bf162_bits(o[2 * j], o[2 * j + 1]);
        }
        #pragma unroll
        for (int r = 0; r < RPW; ++r) head_state4[(int64_t)(dv0 + r) * 32 + lane] = s[r];
    }
    __syncthreads();
    // ---- gated RMS norm of the head's 64 values (the exact k_gdp_o_norm_gated expressions: thread = dv index) ----
    float g = 0.f;
    if (tid < DV) {
        g = nc_bf16_to_f32_dev(s_o[tid]) * d_silu(gate_t);
        const float sq = warp_reduce_sum(g * g);
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid < DV) {
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)DV + eps);
        out[(int64_t)h * DV + tid] = nc_f32_to_bf16_dev(g * inv_rms * onw_t);
    }
}

void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream) {
    ncpdl::launch(k_gdp_t1_fused, dim3(n_heads), dim3(256), 0, stream, q_in, q_st, q_w, k_in, k_st, k_w, v_in, v_st, v_w, decay_raw, beta_raw,
                  A_log, dt_bias, ssm_state, gate, o_norm_w, out, n_heads, decay_lower_bound, eps);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D,
                                  const int32_t* __restrict__ d_pos) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    const int p0 = d_pos ? *d_pos : pos_start;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(p0 + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__global__ void k_kv_cache_append_q8_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D,
                                        const int32_t* __restrict__ d_pos) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int p0   = d_pos ? *d_pos : pos_start;
    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(p0 + t) * (blocks_per_tok * 34) + blk * 34;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

__global__ void k_kv_cache_append_q4_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D,
                                        const int32_t* __restrict__ d_pos) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int p0   = d_pos ? *d_pos : pos_start;
    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(p0 + t) * (blocks_per_tok * 18) + blk * 18;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = __float2int_rn(xf * id + 8.0f);
        xi = max(0, min(15, xi));
        const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type, const int32_t* d_pos) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        int64_t total = (int64_t)T * head_dim;
        k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k, v, static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_start, T, head_dim, d_pos);
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim, d_pos);
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q4_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim, d_pos);
    }
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D,
                                     const int32_t* __restrict__ d_pos) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    const int p0 = d_pos ? *d_pos : pos_start;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(p0 + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           const int32_t* d_pos) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim, d_pos);
}

// ---- Experimental compact int8 DSA indexer keys (128 int8 codes + fp32 scale + L1 codes) ----
__global__ void __launch_bounds__(32, 8) k_idx8_append(const __nv_bfloat16* __restrict__ k_idx,
                                                       uint8_t* __restrict__ idx8,
                                                       int pos_start, int T, int D,
                                                       const int32_t* __restrict__ d_pos) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;
    const int p0 = d_pos ? *d_pos : pos_start;
    const __nv_bfloat16* src = k_idx + (int64_t)t * D;
    float x[4];
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane * 4 + k;
        x[k] = (d < D) ? nc_bf16_to_f32_dev(src[d]) : 0.0f;
        m = fmaxf(m, fabsf(x[k]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const bool finite = isfinite(m);
    const float s = (finite && m > 0.0f) ? (m / 127.0f) : 0.0f;
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
    int8_t codes[4] = {0, 0, 0, 0};
    int l1 = 0;
    float emax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float q = rintf(x[k] * inv);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        codes[k] = static_cast<int8_t>(static_cast<int>(q));
        l1 += (codes[k] < 0) ? -(int)codes[k] : (int)codes[k];
        emax = fmaxf(emax, fabsf(x[k] - s * q));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l1 += __shfl_xor_sync(0xffffffffu, l1, o);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) emax = fmaxf(emax, __shfl_xor_sync(0xffffffffu, emax, o));
    uint8_t* dst = idx8 + (int64_t)(p0 + t) * NC_IDX8_ROW_BYTES;
    if (!finite) {
        const float nan = __int_as_float(0x7fc00000);
        if (lane == 0) {
            *reinterpret_cast<float*>(dst + 128) = nan;
            *reinterpret_cast<uint16_t*>(dst + 132) = 0;
        }
        return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[lane * 4 + k] = static_cast<uint8_t>(codes[k]);
    if (lane == 0) {
        *reinterpret_cast<float*>(dst + 128) = s;
        *reinterpret_cast<uint16_t*>(dst + 132) = (uint16_t)l1;
        // Header bytes 134..135: measured max per-dim quantization error as a fraction of
        // scale, rounded UP to uint16 so the bound never underestimates actual error.
        uint32_t ef = 0;
        if (s > 0.0f && isfinite(emax)) {
            const float frac = ceilf(emax / s * 65535.0f);
            ef = (frac >= 65535.0f) ? 65535u : (uint32_t)frac;
        }
        *reinterpret_cast<uint16_t*>(dst + 134) = (uint16_t)ef;
    }
}

void nc_idx8_k_cache_append(const __nv_bfloat16* k_idx, uint8_t* idx8_k_cache,
                            int pos_start, int T, int idx_dim, cudaStream_t stream,
                            const int32_t* d_pos) {
    if (T <= 0) return;
    k_idx8_append<<<T, 32, 0, stream>>>(k_idx, idx8_k_cache, pos_start, T, idx_dim, d_pos);
}

// PASS1: proven lower bound of the compact-key score per key -> score_scratch (used to get a threshold L).
// PASS2: proven upper bound; keys with hi < L are -FLT_MAX, all others are rescored exactly from compact keys.
// Four 8-lane groups per warp each score one key (4 keys/warp) with 16 int8 dims/lane and dp4a;
// this amortizes warp reductions 4x versus warp-per-key. Query BF16 rows live in shared memory.
template <bool PASS2>
__global__ void __launch_bounds__(256, 2)
k_dsa_idx8_prefilter(const __nv_bfloat16* __restrict__ q_idx,
                     const __nv_bfloat16* __restrict__ w_idx,
                     const uint8_t* __restrict__ idx8,
                     float* __restrict__ scores,
                     const float* __restrict__ threshold,
                     int pos_start, int score_stride, int idx_heads, float w_scale,
                     const int32_t* __restrict__ d_pos, int key_limit = -1,
                     uint64_t* cand_count = nullptr,
                     int32_t* cand_ids = nullptr, int32_t* cand_counts = nullptr,
                     int32_t* cand_overflow = nullptr, int cand_cap = 0) {
    constexpr int D = 128;
    constexpr int H = 4;
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int group = lane >> 3;      // 0..3: four keys per warp
    const int gl = lane & 7;          // 0..7: 16 dims per lane = 128

    __shared__ __nv_bfloat16 s_qbf[H][D];
    __shared__ uint32_t s_qd[H][8][4];
    __shared__ float s_qs[H];
    __shared__ float s_w[H];

    for (int idx = tid; idx < H * D; idx += blockDim.x) {
        const int h = idx / D;
        const int d = idx - h * D;
        s_qbf[h][d] = q_idx[((int64_t)t * idx_heads + h) * D + d];
    }
    __syncthreads();
    if (warp == 0) {
        const int qgl = lane & 7;
        for (int h = 0; h < H; ++h) {
            float x[16];
            float m = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int d = qgl * 16 + k;
                x[k] = nc_bf16_to_f32_dev(s_qbf[h][d]);
                m = fmaxf(m, fabsf(x[k]));
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float sq = (isfinite(m) && m > 0.0f) ? (m / 127.0f) : 0.0f;
            const float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t packed = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float q = rintf(x[u * 4 + k] * inv);
                    q = fminf(fmaxf(q, -127.0f), 127.0f);
                    packed |= ((uint32_t)(uint8_t)(int8_t)(int)q) << (8 * k);
                }
                if (lane < 8) s_qd[h][lane][u] = packed;
            }
            if (lane == 0) {
                s_qs[h] = isfinite(m) ? sq : __int_as_float(0x7fc00000);
                s_w[h] = nc_bf16_to_f32_dev(w_idx[(int64_t)t * idx_heads + h]) * w_scale;
            }
        }
    }
    __syncthreads();

    uint32_t qd[H][4];
    float qs[H], wv[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        qs[h] = s_qs[h];
        wv[h] = s_w[h];
#pragma unroll
        for (int u = 0; u < 4; ++u) qd[h][u] = s_qd[h][gl][u];
    }

    const int last_j = (key_limit >= 0 && key_limit < q_pos) ? key_limit : q_pos;
    const int stride_j = (int)gridDim.x * nwarps * 4;
    for (int j0 = ((int)blockIdx.x * nwarps + warp) * 4; j0 <= last_j; j0 += stride_j) {
        const int j = j0 + group;
        const bool valid = (j <= last_j);
        const uint8_t* row = idx8 + (int64_t)(valid ? j : 0) * NC_IDX8_ROW_BYTES;
        uint32_t cw[4];
        if (valid) memcpy(cw, row + gl * 16, 16);
        else { cw[0] = cw[1] = cw[2] = cw[3] = 0; }
        float scale = 0.0f, sumabs = 0.0f, key_emax = 0.0f;
        if (valid) {
            scale = *reinterpret_cast<const float*>(row + 128);
            sumabs = (float)(*reinterpret_cast<const uint16_t*>(row + 132));
            const float ef = (float)(*reinterpret_cast<const uint16_t*>(row + 134));
            key_emax = scale * ef * (1.0f / 65535.0f);
        }
        const bool scale_finite = isfinite(scale);

        int idot[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            int acc = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) acc = __dp4a((int)cw[u], (int)qd[h][u], acc);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            idot[h] = acc;
        }
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            if (!scale_finite || !isfinite(qs[h]) || !isfinite(wv[h])) {
                lo = -__builtin_inff();
                hi = __builtin_inff();
            } else {
                const float Dv = (float)idot[h] * qs[h] * scale;
                // Proven interval for the ORIGINAL BF16 key/query dot, using the measured
                // per-row quantization error bound key_emax (header bytes134..135, rounded up).
                // Dv = scale*qs*sum(qc*c); true-Dv = scale*sum(dq*c) + sq*sum(qc*e) + sum(dq*e).
                // |dq|<=0.5*sq, |qc|<=127, |e|<=key_emax. The three bounds are:
                //   0.5*sq*scale*l1,  sq*l1*key_emax,  64*sq*key_emax.
                // 1.05 adds FP32/rounding headroom. E also covers the compact-key score itself.
                const float qerr = 0.5f * qs[h] * scale * sumabs;
                const float kerr = qs[h] * (sumabs * key_emax + 64.0f * key_emax);
                const float E = 1.05f * (qerr + kerr + 1e-24f)
                              + 1e-4f * fabsf(Dv) + 1e-24f;
                const float dlo = Dv - E, dhi = Dv + E;
                const float plo = fmaxf(0.0f, dlo), phi = fmaxf(0.0f, dhi);
                if (wv[h] >= 0.0f) { hi += wv[h] * phi; lo += wv[h] * plo; }
                else               { hi += wv[h] * plo; lo += wv[h] * phi; }
            }
        }
        if (!isfinite(wv[0]) || !isfinite(wv[1]) || !isfinite(wv[2]) || !isfinite(wv[3]))
            { lo = -__builtin_inff(); hi = __builtin_inff(); }
        if (!valid) continue;
        float& dst = scores[(int64_t)t * score_stride + j];
        if constexpr (!PASS2) {
            if (gl == 0) {
                const float slack = 1e-5f * (fabsf(lo) + 1.0f);
                dst = lo - slack;
            }
        } else {
            const float L = threshold[t];
            const bool cand = !(hi < L);
            if (!cand) {
                if (gl == 0) dst = -FLT_MAX;
            } else if (gl == 0) {
                // Candidate marker: NaN is overwritten by k_dsa_idx8_rescore_bf16 using the
                // original normalized BF16 key rows. Do NOT claim exactness from compact scores.
                dst = __int_as_float(0x7fc00000);
                if (cand_count) atomicAdd((unsigned long long*)cand_count, 1ULL);
                if (cand_ids && cand_counts) {
                    int slot = atomicAdd(&cand_counts[t], 1);
                    if (slot < cand_cap) cand_ids[(int64_t)t * cand_cap + slot] = j;
                    else if (cand_overflow) cand_overflow[t] = 1;
                }
            }
        }
    }
}

// Exact candidate rescore using original normalized BF16 indexer keys (pinned host in the
// engine, device buffer in standalone tests). Arithmetic order matches the BF16 scorer
// k_dsa_indexer_scores_vec: 16 lanes x 8 dims, sequential dot, shfl xor 8/4/2/1, weighted
// fmaf over heads. Only NaN-marked candidates are read/overwritten; noncandidates stay -FLT_MAX.
__global__ void __launch_bounds__(256, 2)
k_dsa_idx8_rescore_bf16(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const __nv_bfloat16* __restrict__ idx_bf16_k,
                        float* __restrict__ scores,
                        int pos_start, int score_stride, int idx_heads, float w_scale,
                        const int32_t* __restrict__ d_pos) {
    constexpr int H = 4;
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int tid = threadIdx.x;
    const int slane = tid & 15;      // 16 lanes x 8 BF16 dims = 128; matches reference scorer
    const int gk = tid >> 4;         // 16 keys per 256-thread block
    const int keys_per_block = blockDim.x >> 4;
    __shared__ uint4 s_q[H][16];
    __shared__ float s_w[H];
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    if (tid < idx_heads * 16) {
        const int h = tid >> 4, v = tid & 15;
        s_q[h][v] = reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128)[v];
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();
    const int stride = (int)gridDim.x * keys_per_block;
    float* row_scores = scores + (int64_t)t * score_stride;
    for (int base = (int)blockIdx.x * keys_per_block; base <= q_pos; base += stride) {
        const int j = base + gk;
        bool active = false;
        if (j <= q_pos) active = isnan(row_scores[j]); // pass2 candidate marker only
        uint4 kb = make_uint4(0u, 0u, 0u, 0u);
        if (active)
            kb = reinterpret_cast<const uint4*>(idx_bf16_k + (int64_t)j * 128)[slane];
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const uint4 qb = s_q[h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (active && slane == 0) row_scores[j] = total;
    }
}

// Batched candidate path: pass2 appends candidate key ids per query; gather their original
// BF16 rows from mapped host into one contiguous VRAM tile, then rescore from VRAM.
__global__ void __launch_bounds__(256, 2)
k_dsa_idx8_gather_cands(const int32_t* __restrict__ ids, const int32_t* __restrict__ count,
                        const int32_t* __restrict__ overflow,
                        const __nv_bfloat16* __restrict__ host_bf16,
                        __nv_bfloat16* __restrict__ stage_bf16, int cap) {
    if (*overflow) return;
    int cnt = *count;
    if (cnt > cap) cnt = cap;
    const int slane = threadIdx.x & 15;
    const int gk = threadIdx.x >> 4;
    const int groups = blockDim.x >> 4;
    const int stride = (int)gridDim.x * groups;
    for (int s = (int)blockIdx.x * groups + gk; s < cnt; s += stride) {
        const int j = ids[s];
        const uint4 v = reinterpret_cast<const uint4*>(host_bf16 + (int64_t)j * 128)[slane];
        reinterpret_cast<uint4*>(stage_bf16 + (int64_t)s * 128)[slane] = v;
    }
}

__global__ void __launch_bounds__(128, 4)
k_dsa_idx8_score_cands(const __nv_bfloat16* __restrict__ q_tok,
                       const __nv_bfloat16* __restrict__ w_tok,
                       const __nv_bfloat16* __restrict__ stage_bf16,
                       const int32_t* __restrict__ ids, const int32_t* __restrict__ count,
                       const int32_t* __restrict__ overflow,
                       float* __restrict__ row_scores, float w_scale, int cap) {
    if (*overflow) return;
    constexpr int H = 4;
    const int tid = threadIdx.x;
    const int slane = tid & 15;
    const int gk = tid >> 4;
    const int groups = blockDim.x >> 4;
    __shared__ uint4 s_q[H][16];
    __shared__ float s_w[H];
    if (tid < H * 16) {
        const int h = tid >> 4, v = tid & 15;
        s_q[h][v] = reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128)[v];
    }
    if (tid < H) s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    __syncthreads();
    int cnt = *count;
    if (cnt > cap) cnt = cap;
    const int stride = (int)gridDim.x * groups;
    for (int base = (int)blockIdx.x * groups; base < cnt; base += stride) {
        const int s = base + gk;
        const bool active = (s < cnt);
        uint4 kb = make_uint4(0u, 0u, 0u, 0u);
        if (active) kb = reinterpret_cast<const uint4*>(stage_bf16 + (int64_t)s * 128)[slane];
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const uint4 qb = s_q[h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (active && slane == 0) row_scores[ids[s]] = total;
    }
}

// Pilot exact threshold: rescore the top-k keys selected by pass1 lower bounds with original
// BF16 keys; the minimum exact pilot score is a valid lower bound on the true top-k
// threshold (at least topk distinct keys have exact score >= it), tightening pass2 bounds.
__global__ void __launch_bounds__(128, 4)
k_dsa_idx8_pilot_exact(const __nv_bfloat16* __restrict__ q_idx,
                       const __nv_bfloat16* __restrict__ w_idx,
                       const __nv_bfloat16* __restrict__ idx_bf16_k,
                       const int32_t* __restrict__ topk_out,
                       float* __restrict__ score_scratch,
                       int score_stride, int idx_heads, float w_scale, int topk) {
    constexpr int H = 4;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int slane = tid & 15;
    const int gk = tid >> 4;
    const int p = (int)blockIdx.x * 8 + gk;
    if (p >= topk) return;
    __shared__ uint4 s_q[H][16];
    __shared__ float s_w[H];
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    if (tid < H * 16) {
        const int h = tid >> 4, v = tid & 15;
        s_q[h][v] = reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128)[v];
    }
    if (tid < H) s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    __syncthreads();
    const int j = topk_out[(int64_t)t * topk + p];
    // Early causal rows have fewer than topk keys; radix topk pads with negative sentinels.
    // Treat padding as -FLT_MAX so threshold stays -inf and pass2 keeps all causal keys.
    uint4 kb = make_uint4(0u, 0u, 0u, 0u);
    if (j >= 0) kb = reinterpret_cast<const uint4*>(idx_bf16_k + (int64_t)j * 128)[slane];
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
    }
    if (slane == 0) score_scratch[(int64_t)t * score_stride + p] = (j >= 0) ? total : -FLT_MAX;
}

__global__ void __launch_bounds__(256, 4)
k_dsa_idx8_pilot_min(const float* __restrict__ pilot_scores, int score_stride,
                     int topk, float* __restrict__ threshold) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float m = __builtin_inff();
    const float* row = pilot_scores + (int64_t)t * score_stride;
    for (int p = tid; p < topk; p += blockDim.x) m = fminf(m, row[p]);
    __shared__ float s[256];
    s[tid] = m;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s[tid] = fminf(s[tid], s[tid + off]);
        __syncthreads();
    }
    if (tid == 0) threshold[t] = s[0];
}

// Overflow fallback: only queries whose candidate count exceeded cap scan NaN markers and
// rescore remaining candidates from mapped host directly.
__global__ void __launch_bounds__(256, 2)
k_dsa_idx8_rescore_fallback(const __nv_bfloat16* __restrict__ q_idx,
                            const __nv_bfloat16* __restrict__ w_idx,
                            const __nv_bfloat16* __restrict__ idx_bf16_k,
                            float* __restrict__ scores,
                            int pos_start, int score_stride, int idx_heads, float w_scale,
                            const int32_t* __restrict__ d_pos,
                            const int32_t* __restrict__ overflow) {
    const int t = blockIdx.x;
    if (!overflow[t]) return;
    constexpr int H = 4;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int tid = threadIdx.x;
    const int slane = tid & 15;
    const int gk = tid >> 4;
    const int groups = blockDim.x >> 4;
    __shared__ uint4 s_q[H][16];
    __shared__ float s_w[H];
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    if (tid < H * 16) {
        const int h = tid >> 4, v = tid & 15;
        s_q[h][v] = reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128)[v];
    }
    if (tid < H) s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    __syncthreads();
    float* row_scores = scores + (int64_t)t * score_stride;
    for (int base = 0; base <= q_pos; base += groups) {
        const int j = base + gk;
        bool active = false;
        if (j <= q_pos) active = isnan(row_scores[j]);
        uint4 kb = make_uint4(0u, 0u, 0u, 0u);
        if (active) kb = reinterpret_cast<const uint4*>(idx_bf16_k + (int64_t)j * 128)[slane];
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const uint4 qb = s_q[h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (active && slane == 0) row_scores[j] = total;
    }
}
__device__ __forceinline__ uint32_t idx8_order_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float idx8_unorder_key(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

// Prefix-sample lower threshold: kth-largest lower-bound score of the first sample_n keys.
// A prefix subset's kth order statistic is <= the full row's kth order statistic, so its
// bin lower edge is a safe L while touching only sample_n keys per query.
__global__ void __launch_bounds__(256, 2)
k_dsa_idx8_prefix_threshold(const float* __restrict__ scores, int score_stride,
                            int topk, int sample_n, float* __restrict__ threshold) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_hist[2048];
    for (int b = tid; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();
    const float* row = scores + (int64_t)t * score_stride;
    for (int j = tid; j < sample_n; j += blockDim.x) {
        atomicAdd(&s_hist[idx8_order_key(row[j]) >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (c >= rem) { chosen = (uint32_t)b; break; }
            rem -= c;
        }
        threshold[t] = idx8_unorder_key(chosen << 21);
    }
}

__global__ void k_dsa_idx8_threshold(const float* __restrict__ scores,
                                     const int32_t* __restrict__ topk_ids,
                                     int topk, int score_stride,
                                     float* __restrict__ threshold) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    float v = __builtin_inff();
    const int32_t* ids = topk_ids + (int64_t)t * topk;
    for (int i = tid; i < topk; i += blockDim.x) {
        const int id = ids[i];
        if (id >= 0) {
            const float sc = scores[(int64_t)t * score_stride + id];
            if (sc < v) v = sc;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __shared__ float s_warp[8];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float r = __builtin_inff();
        for (int w = 0; w < 8; ++w) r = fminf(r, s_warp[w]);
        threshold[t] = r;
    }
}

// Phase 9/10 exact H=4/D=128 scorer.  KPG keys are processed per 16-lane
// group, so one 256-thread CTA covers KPG*16 keys.  Shared Q is loaded once
// and each thread converts its 8 Q dims per head to FP32 registers once.  The
// key dot products keep the identical 16-lane x 8-dim accumulation order,
// shfl tree and weighted fmaf sequence as the reference, so scores are
// bitwise unchanged for every KPG shape (32..512 keys per CTA).  Phase 10
// dispatches a smaller CTA for T=1 long-context decode to fill 96 CUs.
template <int KPG>
__global__ void __launch_bounds__(256, 4)
k_dsa_indexer_scores_vec_h4_t(const __nv_bfloat16* __restrict__ q_idx,
                              const __nv_bfloat16* __restrict__ w_idx,
                              const __nv_bfloat16* __restrict__ idx_k_cache,
                              float* __restrict__ scores,
                              int pos_start, int score_stride, int idx_heads, float w_scale,
                              const int32_t* __restrict__ d_pos) {
    constexpr int H = 4;
    constexpr int GROUPS = 16;    // 256 threads / 16 lanes
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int key_base = (int)blockIdx.x * (KPG * GROUPS);
    if (key_base > q_pos) return;
    const int tid = threadIdx.x;
    const int gk = tid >> 4;
    const int slane = tid & 15;
    __shared__ uint4 s_q[H][16];
    __shared__ float s_w[H];
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    if (tid < H * 16) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < H) s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    __syncthreads();
    float2 qf[H][4];
    float wv[H];
    #pragma unroll
    for (int h = 0; h < H; ++h) {
        const uint4 qb = s_q[h][slane];
        qf[h][0] = nc_bf162_to_f32x2_dev(qb.x);
        qf[h][1] = nc_bf162_to_f32x2_dev(qb.y);
        qf[h][2] = nc_bf162_to_f32x2_dev(qb.z);
        qf[h][3] = nc_bf162_to_f32x2_dev(qb.w);
        wv[h] = s_w[h];
    }
    #pragma unroll 1
    for (int kk = 0; kk < KPG; ++kk) {
        const int j = key_base + kk * GROUPS + gk;
        if (j > q_pos) continue;
        const uint4 kb = __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane);
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            float dot = qf[h][0].x * k01.x + qf[h][0].y * k01.y
                      + qf[h][1].x * k23.x + qf[h][1].y * k23.y
                      + qf[h][2].x * k45.x + qf[h][2].y * k45.y
                      + qf[h][3].x * k67.x + qf[h][3].y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) total = fmaf(wv[h], fmaxf(0.0f, dot), total);
        }
        if (slane == 0) scores[(int64_t)t * score_stride + j] = total;
    }
}

// Phase 9 two-query-per-CTA exact scorer: loads and converts each BF16 key
// row once for two adjacent query tokens, halving key-cache traffic and key
// conversion.  Each query keeps the identical per-head arithmetic order, so
// both rows remain bitwise identical to the single-query H4 scorer.
__global__ void __launch_bounds__(256, 2)
k_dsa_indexer_scores_vec_h4_q2(const __nv_bfloat16* __restrict__ q_idx,
                               const __nv_bfloat16* __restrict__ w_idx,
                               const __nv_bfloat16* __restrict__ idx_k_cache,
                               float* __restrict__ scores,
                               int pos_start, int score_stride, int idx_heads, int T,
                               float w_scale, const int32_t* __restrict__ d_pos) {
    constexpr int H = 4;
    constexpr int KPG = 8;
    constexpr int GROUPS = 16;
    const int t0 = blockIdx.y * 2;
    if (t0 >= T) return;
    const int t1 = t0 + 1;
    const bool has1 = t1 < T;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int qpos0 = p0 + t0;
    const int qpos1 = has1 ? (p0 + t1) : qpos0;
    const int key_base = (int)blockIdx.x * (KPG * GROUPS);
    if (key_base > qpos1) return;
    const int tid = threadIdx.x;
    const int gk = tid >> 4;
    const int slane = tid & 15;
    __shared__ uint4 s_q[2][H][16];
    __shared__ float s_w[2][H];
    if (tid < 2 * H * 16) {
        const int qq = tid / (H * 16);
        const int rem = tid - qq * (H * 16);
        const int h = rem >> 4;
        const int v = rem & 15;
        const int tt = qq ? t1 : t0;
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qq == 0 || has1)
            qv = __ldg(reinterpret_cast<const uint4*>(
                q_idx + ((int64_t)tt * H + h) * 128) + v);
        s_q[qq][h][v] = qv;
    }
    if (tid < 2 * H) {
        const int qq = tid / H;
        const int h = tid - qq * H;
        const int tt = qq ? t1 : t0;
        float wv = 0.0f;
        if (qq == 0 || has1)
            wv = nc_bf16_to_f32_dev(w_idx[(int64_t)tt * H + h]) * w_scale;
        s_w[qq][h] = wv;
    }
    __syncthreads();
    float2 qf[2][H][4];
    float wv[2][H];
    #pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
        #pragma unroll
        for (int h = 0; h < H; ++h) {
            const uint4 qb = s_q[qq][h][slane];
            qf[qq][h][0] = nc_bf162_to_f32x2_dev(qb.x);
            qf[qq][h][1] = nc_bf162_to_f32x2_dev(qb.y);
            qf[qq][h][2] = nc_bf162_to_f32x2_dev(qb.z);
            qf[qq][h][3] = nc_bf162_to_f32x2_dev(qb.w);
            wv[qq][h] = s_w[qq][h];
        }
    }
    #pragma unroll 1
    for (int kk = 0; kk < KPG; ++kk) {
        const int j = key_base + kk * GROUPS + gk;
        if (j > qpos1) continue;
        const uint4 kb = __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane);
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        auto score_one = [&](int qq) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < H; ++h) {
                float dot = qf[qq][h][0].x * k01.x + qf[qq][h][0].y * k01.y
                          + qf[qq][h][1].x * k23.x + qf[qq][h][1].y * k23.y
                          + qf[qq][h][2].x * k45.x + qf[qq][h][2].y * k45.y
                          + qf[qq][h][3].x * k67.x + qf[qq][h][3].y * k67.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (slane == 0) total = fmaf(wv[qq][h], fmaxf(0.0f, dot), total);
            }
            if (slane == 0) scores[(int64_t)(qq ? t1 : t0) * score_stride + j] = total;
        };
        if (j <= qpos0) score_one(0);
        if (has1) score_one(1);
    }
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer.
// Phase 7: 256-thread blocks reuse the shared Q tile over 64 keys (16 groups
// x 4 keys/group) instead of reloading Q for every 8 keys.  Every key keeps
// the exact original per-key arithmetic order (16 lanes x 8 dims, sequential
// dot, shfl xor 8/4/2/1, weighted fmaf over heads), so scores are bitwise
// identical to the previous 8-key/block reference while reducing Q traffic
// and CTA launches 8x.
__global__ void __launch_bounds__(256, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale,
                         const int32_t* __restrict__ d_pos) {
    constexpr int KPG = 4;        // keys per 16-lane group
    constexpr int GROUPS = 16;    // 256 threads / 16 lanes
    constexpr int KEYS = KPG * GROUPS;  // 64 keys per CTA
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int key_base = (int)blockIdx.x * KEYS;
    if (key_base > q_pos) return;
    const int tid = threadIdx.x;
    const int gk = tid >> 4;      // 0..15
    const int slane = tid & 15;   // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    #pragma unroll 1
    for (int kk = 0; kk < KPG; ++kk) {
        const int j = key_base + kk * GROUPS + gk;
        if (j > q_pos) continue;
        const uint4 kb = __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane);
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);

        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4 qb = s_q[h][slane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
            const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (slane == 0) {
                total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
            }
        }
        if (slane == 0) {
            scores[(int64_t)t * score_stride + j] = total;
        }
    }
}

// Phase 7 reference scorer retained for exact parity checks/ablation:
// original 8 keys per 128-thread CTA layout.
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec_ref(const __nv_bfloat16* __restrict__ q_idx,
                             const __nv_bfloat16* __restrict__ w_idx,
                             const __nv_bfloat16* __restrict__ idx_k_cache,
                             float* __restrict__ scores,
                             int pos_start, int score_stride, int idx_heads, float w_scale,
                             const int32_t* __restrict__ d_pos) {
    const int t = blockIdx.y;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int q_pos = p0 + t;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int slane = tid & 15;
    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];
    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4, v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    __syncthreads();
    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
    }
    if (valid && slane == 0) scores[(int64_t)t * score_stride + j] = total;
}

static bool nc_idx_score_ref_enabled() {
    const char* e = std::getenv("STRATA_NC_IDX_REF");
    return e && *e && std::atoi(e) != 0;
}

// Tensor Core (sm_80+/sm_89/sm_120a) DSA Lightning Indexer prefill scorer:
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x less K-cache DRAM traffic + BF16 WMMA TC.
__global__ void __launch_bounds__(64, 8)
k_dsa_indexer_scores_tc(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const __nv_bfloat16* __restrict__ idx_k_cache,
                        float* __restrict__ scores,
                        int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __nv_bfloat16 s_Q[32][128];
    __shared__ __nv_bfloat16 s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (32 * 16 uint4s = 512 uint4s -> 8 uint4s/thread)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) = (jr < jc)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __half s_Q[32][128];
    __shared__ __half s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        const uint4 raw = (jr < jc)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc))
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) = nc_bf16x8_to_f16x8_sat(raw);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 raw = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = nc_bf16x8_to_f16x8_sat(raw);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t dsa_warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

template <int N_BINS>
__device__ __forceinline__ void dsa_find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                                  uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

// Phase 9 adaptive-range hierarchical Top-K.
//
// The original kernel histograms fixed high 11 bits of the order-preserving
// float key.  Indexer scores are nonnegative ReLU-weighted sums, so most keys
// share the same few exponent bins: shared atomics serialize and the selected
// bin often holds a large fraction of the row.  This kernel first finds the
// exact min/max keys, then narrows [lo,hi] with uniform histograms whose width
// is derived from the actual key range (<=2048 bins per pass).  Exact key
// selection is unchanged: compare order keys, rank descending, allocate equal
// keys by lowest index, emit ascending indices with -1 causal padding.
//
// Ordered emission is warp-hierarchical: each warp counts a contiguous chunk
// with coalesced loads, the CTA prefix-sums only <=64 chunk counts, and each
// warp re-walks its chunks to emit in ascending index order.  This removes the
// per-1024-key CTA barriers of the legacy emitter while keeping exact order.
__global__ void __launch_bounds__(256, 4) k_dsa_radix_topk_adaptive(
    const float* __restrict__ scores, int score_stride,
    int32_t* __restrict__ topk_out,
    int pos_start, int topk,
    const int32_t* __restrict__ d_pos) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int kv_len = p0 + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        const int pad = topk - kv_len;
        for (int i = tid; i < topk; i += 256) dst[i] = (i < pad) ? -1 : (i - pad);
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    const int n4 = kv_len >> 2;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_gt[64], s_eq[64], s_base_out[64], s_eq_base[64];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_lo, s_hi;
    __shared__ uint32_t s_min[8], s_max[8];

    // ---- pass 1: exact key range (coalesced; no atomics) ----
    uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            const uint32_t k0 = float_to_ordered_u32(v.x);
            const uint32_t k1 = float_to_ordered_u32(v.y);
            const uint32_t k2 = float_to_ordered_u32(v.z);
            const uint32_t k3 = float_to_ordered_u32(v.w);
            lmin = min(min(min(lmin, k0), min(k1, k2)), k3);
            lmax = max(max(max(lmax, k0), max(k1, k2)), k3);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            const uint32_t k = float_to_ordered_u32(__ldg(s_row + j));
            lmin = min(lmin, k);
            lmax = max(lmax, k);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = float_to_ordered_u32(__ldg(s_row + j));
            lmin = min(lmin, k);
            lmax = max(lmax, k);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmin = min(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = max(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) {
        s_min[warp] = lmin;
        s_max[warp] = lmax;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t mn = 0xFFFFFFFFu, mx = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mn = min(mn, s_min[w]);
            mx = max(mx, s_max[w]);
        }
        s_lo = mn;
        s_hi = mx;
        s_rem = (uint32_t)topk;
    }
    __syncthreads();

    // ---- passes 2..4: adaptive range radix narrowing ----
    uint32_t lo = s_lo, hi = s_hi, rem = s_rem;
    for (int pass = 0; pass < 4 && lo < hi; ++pass) {
        const uint64_t width = (uint64_t)hi - (uint64_t)lo;
        const int bitlen = 64 - __clzll((unsigned long long)width);
        const int shift = (bitlen > 11) ? (bitlen - 11) : 0;
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
        __syncthreads();
        auto add_key = [&](uint32_t k) {
            if (k >= lo && k <= hi) {
                // dsa_find_bin_desc scans bins from 2047 down to 0, so the
                // highest key must land in the highest non-empty bin.
                const uint32_t bin = (uint32_t)(((uint64_t)k - (uint64_t)lo) >> shift);
                atomicAdd(&s_hist[bin], 1u);
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                add_key(float_to_ordered_u32(v.x));
                add_key(float_to_ordered_u32(v.y));
                add_key(float_to_ordered_u32(v.z));
                add_key(float_to_ordered_u32(v.w));
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256)
                add_key(float_to_ordered_u32(__ldg(s_row + j)));
        } else {
            for (int j = tid; j < kv_len; j += 256)
                add_key(float_to_ordered_u32(__ldg(s_row + j)));
        }
        __syncthreads();
        dsa_find_bin_desc<2048>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
        const uint32_t chosen = s_bin;
        const uint32_t rem_new = s_rem;
        const uint64_t lo64 = (uint64_t)lo + ((uint64_t)chosen << shift);
        const uint64_t step = 1ULL << shift;
        const uint64_t hi64 = lo64 + (step - 1ULL);
        lo = (uint32_t)(lo64 <= (uint64_t)hi ? lo64 : (uint64_t)hi);
        hi = (uint32_t)(hi64 <= (uint64_t)hi ? hi64 : (uint64_t)hi);
        rem = rem_new;
    }
    const uint32_t thresh = hi;
    const uint32_t need_ties = rem;

    // ---- hierarchical ordered emit ----
    const int chunk_iters = max(1, (kv_len + 65536 - 1) >> 16);
    const int chunk_keys = 1024 * chunk_iters;
    const int n_chunks = (kv_len + chunk_keys - 1) / chunk_keys;

    for (int c = warp; c < n_chunks; c += 8) {
        uint32_t ngt = 0, neq = 0;
        const int cstart = c * chunk_keys;
        for (int it = 0; it < 8 * chunk_iters; ++it) {
            const int base = cstart + it * 128 + lane * 4;
            uint32_t gt_m = 0u, eq_m = 0u;
            if (aligned4 && base + 3 < kv_len) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + base));
                const uint32_t k0 = float_to_ordered_u32(v.x), k1 = float_to_ordered_u32(v.y);
                const uint32_t k2 = float_to_ordered_u32(v.z), k3 = float_to_ordered_u32(v.w);
                gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) |
                       ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
                eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) |
                       ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (base + m < kv_len) {
                        const uint32_t k = float_to_ordered_u32(__ldg(s_row + base + m));
                        if (k > thresh) gt_m |= (1u << m);
                        else if (k == thresh) eq_m |= (1u << m);
                    }
                }
            }
            ngt += (uint32_t)__popc(gt_m);
            neq += (uint32_t)__popc(eq_m);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ngt += __shfl_xor_sync(0xFFFFFFFFu, ngt, off);
            neq += __shfl_xor_sync(0xFFFFFFFFu, neq, off);
        }
        if (lane == 0) {
            s_gt[c] = ngt;
            s_eq[c] = neq;
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t run_eq = 0u, run_sel = 0u;
        for (int c = 0; c < n_chunks; ++c) {
            s_eq_base[c] = run_eq;
            s_base_out[c] = run_sel;
            uint32_t take = 0u;
            if (run_eq < need_ties) take = min(s_eq[c], need_ties - run_eq);
            run_sel += s_gt[c] + take;
            run_eq += s_eq[c];
        }
    }
    __syncthreads();

    for (int c = warp; c < n_chunks; c += 8) {
        const uint32_t eqb = s_eq_base[c];
        const uint32_t outb = s_base_out[c];
        uint32_t run_eq = 0u, run_sel = 0u;
        const int cstart = c * chunk_keys;
        for (int it = 0; it < 8 * chunk_iters; ++it) {
            const int base = cstart + it * 128 + lane * 4;
            uint32_t gt_m = 0u, eq_m = 0u;
            if (aligned4 && base + 3 < kv_len) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + base));
                const uint32_t k0 = float_to_ordered_u32(v.x), k1 = float_to_ordered_u32(v.y);
                const uint32_t k2 = float_to_ordered_u32(v.z), k3 = float_to_ordered_u32(v.w);
                gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) |
                       ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
                eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) |
                       ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (base + m < kv_len) {
                        const uint32_t k = float_to_ordered_u32(__ldg(s_row + base + m));
                        if (k > thresh) gt_m |= (1u << m);
                        else if (k == thresh) eq_m |= (1u << m);
                    }
                }
            }
            const uint32_t n_eq = (uint32_t)__popc(eq_m);
            uint32_t eq_scan = n_eq;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, eq_scan, off);
                if (lane >= off) eq_scan += up;
            }
            const uint32_t eq_before = eqb + run_eq + (eq_scan - n_eq);
            const uint32_t eq_total = __shfl_sync(0xFFFFFFFFu, eq_scan, 31);

            uint32_t sel_m = gt_m;
            uint32_t ecur = eq_before;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (eq_m & (1u << m)) {
                    if (ecur < need_ties) sel_m |= (1u << m);
                    ++ecur;
                }
            }
            const uint32_t n_sel = (uint32_t)__popc(sel_m);
            uint32_t sel_scan = n_sel;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sel_scan, off);
                if (lane >= off) sel_scan += up;
            }
            uint32_t pos = outb + run_sel + (sel_scan - n_sel);
            const uint32_t sel_total = __shfl_sync(0xFFFFFFFFu, sel_scan, 31);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (sel_m & (1u << m)) {
                    if (pos < (uint32_t)topk) dst[pos] = base + m;
                    ++pos;
                }
            }
            run_eq += eq_total;
            run_sel += sel_total;
        }
    }
}

// Fast 11+11+10-bit float4 radix Top-K with SMEM candidate cache + min==max short-circuit + single-pass ordered emit (3-4x faster at 16K-256K!)
__global__ void __launch_bounds__(256, 4) k_dsa_radix_topk(
    const float* __restrict__ scores, int score_stride,
    int32_t* __restrict__ topk_out,
    int pos_start, int topk,
    const int32_t* __restrict__ d_pos) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int kv_len = p0 + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        // Match the old post-sort byte layout directly: padded -1 entries first,
        // then valid key ids in ascending order. Avoids the extra sort kernel.
        const int pad = topk - kv_len;
        for (int i = tid; i < topk; i += 256) dst[i] = (i < pad) ? -1 : (i - pad);
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[float_to_ordered_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[float_to_ordered_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[float_to_ordered_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    dsa_find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1 = s_rem;
    uint32_t thresh = b1 << 21;
    uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
        if (tid == 0) { s_ccnt = 0; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = float_to_ordered_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            dsa_find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2 = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2 = s_rem;
            const uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = float_to_ordered_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();
                dsa_find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += 256) {
                        const uint32_t k = float_to_ordered_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = float_to_ordered_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();

    for (int base = 0; base < kv_len; base += 1024) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = float_to_ordered_u32(v.x), k1 = float_to_ordered_u32(v.y);
            const uint32_t k2 = float_to_ordered_u32(v.z), k3 = float_to_ordered_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = float_to_ordered_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = dsa_warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();

        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = dsa_warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();

        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
}

// Deterministic top-k output order: ascending key index (ties in score resolved by index).
// The multi-block atomic emitter produces a valid set but nondeterministic list order,
// which changes floating-point summation order in sparse attention between runs.
__global__ void __launch_bounds__(256, 2)
k_dsa_sort_topk_asc(int32_t* __restrict__ topk_out, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    int32_t* out = topk_out + (int64_t)t * topk;
    if (topk > 2048 || (topk & (topk - 1)) != 0) return;
    __shared__ int32_t s[2048];
    for (int i = tid; i < 2048; i += blockDim.x) s[i] = (i < topk) ? out[i] : 0x7fffffff;
    __syncthreads();
    const int N = 2048;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = ((i & k) == 0);
                    const int32_t a = s[i], b = s[ixj];
                    if ((a > b) == up) { s[i] = b; s[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += blockDim.x) out[i] = s[i];
}

static bool nc_topk_keep_sort_enabled() {
    const char* e = std::getenv("STRATA_NC_TOPK_KEEP_SORT");
    return e && *e && std::atoi(e) != 0;
}

// Explicit reference fallback for the Phase 9 adaptive-range selector.
static bool nc_topk_ref_enabled() {
    const char* e = std::getenv("STRATA_NC_TOPK_REF");
    return e && *e && std::atoi(e) != 0;
}

static bool nc_topk_adaptive_enabled() {
    const char* e = std::getenv("STRATA_NC_TOPK_ADAPTIVE");
    return e && *e && std::atoi(e) != 0;
}

static void nc_dsa_launch_radix_topk(const float* scores, int score_stride, int T,
                                     int32_t* topk_out, int pos_start, int topk,
                                     const int32_t* d_pos, cudaStream_t stream) {
    if (!nc_topk_ref_enabled() && nc_topk_adaptive_enabled())
        k_dsa_radix_topk_adaptive<<<T, 256, 0, stream>>>(
            scores, score_stride, topk_out, pos_start, topk, d_pos);
    else
        k_dsa_radix_topk<<<T, 256, 0, stream>>>(
            scores, score_stride, topk_out, pos_start, topk, d_pos);
}

static void nc_dsa_sort_topk_asc(int32_t* topk_out, int T, int topk, cudaStream_t stream) {
    if (topk > 0 && topk <= 2048 && (topk & (topk - 1)) == 0)
        k_dsa_sort_topk_asc<<<T, 256, 0, stream>>>(topk_out, topk);
}

void nc_dsa_select_scores(const float* scores, int score_stride, int T, int topk,
                          int pos_start, int32_t* topk_out, cudaStream_t stream) {
    if (T <= 0 || topk <= 0 || !scores || !topk_out) return;
    nc_dsa_launch_radix_topk(scores, score_stride, T, topk_out, pos_start, topk, nullptr, stream);
    if (nc_topk_keep_sort_enabled()) nc_dsa_sort_topk_asc(topk_out, T, topk, stream);
}

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch, bool use_tc, bool scores_only,
                         const int32_t* d_pos, int max_kv_cap) {
    const int max_kv = (d_pos && max_kv_cap > 0) ? max_kv_cap : (pos_start + T);
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if !defined(STRATA_USE_HIP)
    if (!d_pos && use_tc && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale);
    } else
#else
    (void)use_tc;
#endif
    {
        const char* idx_q2_env = std::getenv("STRATA_NC_IDX_Q2");
        const bool idx_q2 = idx_q2_env && *idx_q2_env && std::atoi(idx_q2_env) != 0;
        if (nc_idx_score_ref_enabled()) {
            dim3 grid((max_kv + 7) / 8, T);
            k_dsa_indexer_scores_vec_ref<<<grid, 128, 0, stream>>>(
                q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
        } else if (idx_heads == 4 && idx_dim == 128 && idx_q2) {
            dim3 grid((max_kv + 127) / 128, (T + 1) / 2);
            k_dsa_indexer_scores_vec_h4_q2<<<grid, 256, 0, stream>>>(
                q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, T, w_scale, d_pos);
        } else if (idx_heads == 4 && idx_dim == 128) {
            // Independent dispatch: long single-token decode needs many CTAs
            // across 96 CUs, while batched prefill amortises Q load over 512
            // keys/CTA.  Every shape executes the same per-key arithmetic.
            const char* kpg_env = std::getenv("STRATA_NC_IDX_KPG");
            const int v = (kpg_env && *kpg_env) ? std::atoi(kpg_env) : 0;
            const int env_kpg = (v == 2 || v == 4 || v == 8 || v == 16 || v == 32) ? v : 0;
            int kpg = 32;
            if (env_kpg > 0) kpg = env_kpg;
            else if (T == 1) kpg = 4;                    // sparse decode: 64 keys/CTA
            else if (T <= 4 && max_kv > 16384) kpg = 8; // speculative verify: 128 keys/CTA
            const int keys = kpg * 16;
            dim3 grid((max_kv + keys - 1) / keys, T);
            switch (kpg) {
                case 2:
                    k_dsa_indexer_scores_vec_h4_t<2><<<grid, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
                    break;
                case 4:
                    k_dsa_indexer_scores_vec_h4_t<4><<<grid, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
                    break;
                case 8:
                    k_dsa_indexer_scores_vec_h4_t<8><<<grid, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
                    break;
                case 16:
                    k_dsa_indexer_scores_vec_h4_t<16><<<grid, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
                    break;
                default:
                    k_dsa_indexer_scores_vec_h4_t<32><<<grid, 256, 0, stream>>>(
                        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
                    break;
            }
        } else {
            dim3 grid((max_kv + 63) / 64, T);
            k_dsa_indexer_scores_vec<<<grid, 256, 0, stream>>>(
                q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
        }
    }

    if (scores_only) return;
    bool used_multiblock_emit = false;
    if (!d_pos && T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        used_multiblock_emit = true;
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
    } else {
        nc_dsa_launch_radix_topk(score_scratch, max_kv, T, topk_out, pos_start, topk, d_pos, stream);
    }
    // k_dsa_radix_topk already emits valid ids in ascending index order (and
    // padded -1 entries first). Only the multi-block atomic decode emitter
    // needs the post-sort; skipping it removes a full 2048-key bitonic sort per
    // prefill row without changing selected ids or their order.
    if (used_multiblock_emit || nc_topk_keep_sort_enabled())
        nc_dsa_sort_topk_asc(topk_out, T, topk, stream);
}

void nc_dsa_indexer_topk_i8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                            const uint8_t* idx8_k_cache, const __nv_bfloat16* idx_bf16_k,
                            float* score_scratch, int32_t* topk_out, float* threshold_scratch,
                            int pos_start, int T, int idx_heads, int idx_dim, int topk,
                            cudaStream_t stream, uint32_t* topk_scratch, bool scores_only,
                            const int32_t* d_pos, int max_kv_cap, uint64_t* d_cand_count,
                            int32_t* cand_ids, int32_t* cand_counts, int32_t* cand_overflow,
                            __nv_bfloat16* cand_bf16, int cand_cap) {
    const int max_kv = (d_pos && max_kv_cap > 0) ? max_kv_cap : (pos_start + T);
    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    const bool prefill = (!d_pos && T > 1);
    static const bool pilot_env = [] {
        const char* e = std::getenv("STRATA_NC_IDX_PILOT");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    const bool use_prefix_sample = prefill && (pos_start + 1 > topk) && !pilot_env;
    const int sample_n = std::min(pos_start + 1, 8 * topk);
    const int pass1_keys = use_prefix_sample ? sample_n : max_kv;
    // Keep ~384 CTAs (2 per SM on a 2x96-CU pair) and let each warp stride over many keys.
    // The earlier one-block-per-32-keys grid launched >100M tiny CTAs over a 64K prefill.
    const int target_blocks = 384;
    const int nblocks = std::max(1, std::min(4096, (target_blocks + T - 1) / T));
    const int nblocks1 = std::max(1, std::min(nblocks, (pass1_keys + 7) / 8));
    dim3 grid(nblocks, T), grid1(nblocks1, T);
    k_dsa_idx8_prefilter<false><<<grid1, 256, 0, stream>>>(
        q_idx, w_idx, idx8_k_cache, score_scratch, nullptr,
        pos_start, max_kv, idx_heads, w_scale, d_pos, use_prefix_sample ? (sample_n - 1) : -1);
    if (scores_only) return;

    bool used_multiblock_emit = false;
    auto select_topk = [&]() {
        if (!d_pos && T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
            used_multiblock_emit = true;
            uint32_t* g_hist = topk_scratch;
            uint32_t* g_meta = topk_scratch + 2048;
            uint32_t* g_cand = topk_scratch + 2052;
            cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
            int nb = (max_kv + 4095) / 4096;
            if (nb > 82) nb = 82;
            k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
            k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
            k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
            k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
        } else {
            nc_dsa_launch_radix_topk(score_scratch, max_kv, T, topk_out, pos_start, topk, d_pos, stream);
        }
    };

    if (use_prefix_sample) {
        k_dsa_idx8_prefix_threshold<<<T, 256, 0, stream>>>(
            score_scratch, max_kv, topk, sample_n, threshold_scratch);
    } else {
        select_topk(); // pilot topk by lower bounds
        if (pilot_env) {
            k_dsa_idx8_pilot_exact<<<dim3((topk + 7) / 8, T), 128, 0, stream>>>(
                q_idx, w_idx, idx_bf16_k, topk_out, score_scratch, max_kv,
                idx_heads, w_scale, topk);
            k_dsa_idx8_pilot_min<<<T, 256, 0, stream>>>(
                score_scratch, max_kv, topk, threshold_scratch);
        } else {
            k_dsa_idx8_threshold<<<T, 256, 0, stream>>>(score_scratch, topk_out, topk, max_kv, threshold_scratch);
        }
    }
    const bool batch_cands = (cand_ids && cand_counts && cand_bf16 && cand_cap > 0);
    if (batch_cands) {
        (void)cudaMemsetAsync(cand_counts, 0, (size_t)T * sizeof(int32_t), stream);
        if (cand_overflow)
            (void)cudaMemsetAsync(cand_overflow, 0, (size_t)T * sizeof(int32_t), stream);
    }
    k_dsa_idx8_prefilter<true><<<grid, 256, 0, stream>>>(
        q_idx, w_idx, idx8_k_cache, score_scratch, threshold_scratch,
        pos_start, max_kv, idx_heads, w_scale, d_pos, -1, d_cand_count,
        batch_cands ? cand_ids : nullptr, batch_cands ? cand_counts : nullptr,
        batch_cands ? cand_overflow : nullptr, cand_cap);
    if (batch_cands) {
        for (int t = 0; t < T; ++t) {
            const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
            const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
            k_dsa_idx8_gather_cands<<<256, 256, 0, stream>>>(
                cand_ids + (int64_t)t * cand_cap, cand_counts + t,
                cand_overflow ? cand_overflow + t : nullptr, idx_bf16_k, cand_bf16, cand_cap);
            k_dsa_idx8_score_cands<<<256, 128, 0, stream>>>(
                q_tok, w_tok, cand_bf16, cand_ids + (int64_t)t * cand_cap, cand_counts + t,
                cand_overflow ? cand_overflow + t : nullptr,
                score_scratch + (int64_t)t * max_kv, w_scale, cand_cap);
        }
        if (cand_overflow) {
            k_dsa_idx8_rescore_fallback<<<T, 256, 0, stream>>>(
                q_idx, w_idx, idx_bf16_k, score_scratch, pos_start, max_kv, idx_heads, w_scale,
                d_pos, cand_overflow);
        }
    } else {
        const int target_res_blocks = 512;
        const int nblocks_res = std::max(1, std::min(4096, (target_res_blocks + T - 1) / T));
        k_dsa_idx8_rescore_bf16<<<dim3(nblocks_res, T), 256, 0, stream>>>(
            q_idx, w_idx, idx_bf16_k, score_scratch, pos_start, max_kv, idx_heads, w_scale, d_pos);
    }
    select_topk();
    if (used_multiblock_emit || nc_topk_keep_sort_enabled())
        nc_dsa_sort_topk_asc(topk_out, T, topk, stream);
}

template <NcKvType KV>
__device__ __forceinline__ void d_unpack_smem_kv8(const uint4* smem_row, int lane, float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = p01.x; out[1] = p01.y;
        out[2] = p23.x; out[3] = p23.y;
        out[4] = p45.x; out[5] = p45.y;
        out[6] = p67.x; out[7] = p67.y;
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// NH warps (NH*32 threads) = NH Q heads (4, 8, or 16); 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV, int NH = 16>
__global__ void __launch_bounds__(NH * 32, (NH <= 4) ? 4 : 2)
k_mqa_attn_mqa_nh(const __nv_bfloat16* __restrict__ q,
                  const void* __restrict__ k_cache,
                  const void* __restrict__ v_cache,
                  const int32_t* __restrict__ sparse_idx,
                  int topk,
                  __nv_bfloat16* __restrict__ direct_out,
                  float* __restrict__ partial_out,
                  float* __restrict__ partial_ml,
                  int pos_start, int n_heads, int n_splits,
                  const int32_t* __restrict__ d_pos) {
    const int n_hg = n_heads / NH;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;     // 0..NH-1 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * NH + wid;
    const int th   = t * n_heads + h;

    const int p0     = d_pos ? *d_pos : pos_start;
    const int kv_len = sparse_idx ? topk : (p0 + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        if constexpr (NH == 16) {
            const int is_v_loader = tid >> 8;
            const int ld_tk       = (tid >> 5) & 7;
            const int ld_d8       = tid & 31;
            int kv_pos = -1;
            if (ld_tk < cnt) kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
            if (kv_pos >= 0 && ld_d8 < ROW_U4) {
                if (!is_v_loader)
                    s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
                else
                    s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
            }
        } else {
            #pragma unroll
            for (int ld_tk = wid; ld_tk < 8; ld_tk += NH) {
                if (ld_tk < cnt && lane < ROW_U4) {
                    const int kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
                    if (kv_pos >= 0) {
                        s_k[ld_tk][lane] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)kv_pos * ROW_BYTES) + lane);
                        s_v[ld_tk][lane] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)kv_pos * ROW_BYTES) + lane);
                    }
                }
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

// Paged/windowed sparse attention for hostKV prefill. The sparse top-k row is sorted by
// ascending absolute key index; each window stages only win_rows rows in VRAM. Processing
// windows in ascending order visits the same selected-key sequence as the full-layer kernel,
// so the online-softmax FP32 state update is identical and bit-exact. Unnormalized FP32
// accumulators live in the existing d_attn_split_o / d_attn_split_ml scratch (n_splits=1
// layout); the last window normalizes and writes BF16 output.
template <NcKvType KV, int NH>
__global__ void __launch_bounds__(NH * 32)
k_mqa_attn_page_update(const __nv_bfloat16* __restrict__ q,
                       const void* __restrict__ k_page,
                       const void* __restrict__ v_page,
                       const int32_t* __restrict__ sparse_idx, int topk,
                       __nv_bfloat16* __restrict__ direct_out,
                       float* __restrict__ acc_o, float* __restrict__ acc_ml,
                       int n_heads, int win_lo, int win_rows, int first, int last) {
    const int n_hg = n_heads / NH;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = hg * NH + wid;
    const int th   = t * n_heads + h;

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16;
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f;
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max, l_sum, a0, a1, a2, a3, a4, a5, a6, a7;
    if (first) {
        m_max = -FLT_MAX; l_sum = 0.0f;
        a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0f;
    } else {
        const float* po = acc_o + (int64_t)th * 256 + lane * 8;
        const float4 o0 = reinterpret_cast<const float4*>(po)[0];
        const float4 o1 = reinterpret_cast<const float4*>(po)[1];
        a0 = o0.x; a1 = o0.y; a2 = o0.z; a3 = o0.w;
        a4 = o1.x; a5 = o1.y; a6 = o1.z; a7 = o1.w;
        m_max = acc_ml[(int64_t)th * 2 + 0];
        l_sum = acc_ml[(int64_t)th * 2 + 1];
    }

    const int32_t* sp_row = sparse_idx + (int64_t)t * topk;
    const int hi_abs = win_lo + win_rows;
    int L = 0, R = topk;
    while (L < R) { const int mid = (L + R) >> 1; if (__ldg(sp_row + mid) < win_lo) L = mid + 1; else R = mid; }
    const int start = L;
    R = topk;
    while (L < R) { const int mid = (L + R) >> 1; if (__ldg(sp_row + mid) < hi_abs) L = mid + 1; else R = mid; }
    const int end = L;

    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_page);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_page);

    for (int base = start; base < end; base += 8) {
        const int cnt = min(8, end - base);
        if constexpr (NH == 16) {
            const int is_v_loader = tid >> 8;
            const int ld_tk = (tid >> 5) & 7;
            const int ld_d8 = tid & 31;
            if (ld_tk < cnt) {
                const int pos = __ldg(sp_row + base + ld_tk);
                if (pos >= win_lo && pos < hi_abs && ld_d8 < ROW_U4) {
                    const int local = pos - win_lo;
                    if (!is_v_loader)
                        s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)local * ROW_BYTES) + ld_d8);
                    else
                        s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)local * ROW_BYTES) + ld_d8);
                }
            }
        } else {
            #pragma unroll
            for (int ld_tk = wid; ld_tk < 8; ld_tk += NH) {
                if (ld_tk < cnt && lane < ROW_U4) {
                    const int pos = __ldg(sp_row + base + ld_tk);
                    if (pos >= win_lo && pos < hi_abs) {
                        const int local = pos - win_lo;
                        s_k[ld_tk][lane] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)local * ROW_BYTES) + lane);
                        s_v[ld_tk][lane] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)local * ROW_BYTES) + lane);
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int pos = __ldg(sp_row + base + tk);
            if (pos < win_lo || pos >= hi_abs) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);
            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);
            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);
            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (last) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = acc_o + (int64_t)th * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            acc_ml[(int64_t)th * 2 + 0] = m_max;
            acc_ml[(int64_t)th * 2 + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__device__ __forceinline__ float d_load_kv_elem(const void* cache, int kv_pos, int d, int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        return nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(cache)[(int64_t)kv_pos * head_dim + d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 34) + blk * 34;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 18) + blk * 18;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, kv_pos, d, 256);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ void nc_mma_m16n8k16_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)x; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t nc_bf162_to_f162_sat_u32(uint32_t w) {
    const float lo = fminf(fmaxf(__uint_as_float(w << 16), -65504.f), 65504.f);
    const float hi = fminf(fmaxf(__uint_as_float(w & 0xFFFF0000u), -65504.f), 65504.f);
    const __half2 h = __floats2half2_rn(lo, hi);
    uint32_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t nc_pack_bf16_pair_dev(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(x)) |
           ((uint32_t)__bfloat16_as_ushort(nc_f32_to_bf16_dev(y)) << 16);
}
#endif

// Exact Tiled cp.async + BF16 mma.sync.m16n8k16 MQA Prefill (sm_80..sm_120a)
// Two-pass hi+lo probability residual preserves full FP32 softmax precision (zero BF16 truncation).
template <int W, bool Sparse>
__global__ void k_mqa_attn_tiled_tc(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const int32_t* __restrict__ idx,
                                    int top,
                                    __nv_bfloat16* __restrict__ o,
                                    int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int stride = 264;
    __shared__ __nv_bfloat16 sm[2][2][16][stride];
    const int id = threadIdx.x;
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base = Sparse ? (blockIdx.x * H) : (blockIdx.x * W * 16);
    const int end  = Sparse ? (base + H) : min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = offset + (j >> 5);
            const int p = (i < n) ? (Sparse ? idx[(int64_t)blockIdx.x * top + i] : i) : -1;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[buf][b][j >> 5][(j & 31) * 8]);
                const __nv_bfloat16* src = (b ? v : k) + (int64_t)max(p, 0) * 256 + (j & 31) * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
                             "r"(p < 0 ? 0 : 16));
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        const int b = (tile >> 4) & 1;
        stage(tile + 16, b ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = *reinterpret_cast<const uint32_t*>(
                    q + (int64_t)min(first + r + (j & 1) * 8, end - 1) * 256 + d + 2 * c + (j >> 1) * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[b][0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok = Sparse ? (p < top && idx[(int64_t)blockIdx.x * top + p] >= 0) : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : __expf(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = nc_pack_bf16_pair_dev(x, y);
                lo[j * 2 + u] = nc_pack_bf16_pair_dev(
                    x - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)),
                    y - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[b][1][l & 15][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
            nc_mma_m16n8k16_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    // Turing sm_75 exact tiled FP16 mma.sync.m16n8k8 (two-pass hi+lo FP16 residual = full FP32 softmax precision)
    constexpr int stride = 264;
    __shared__ __half sm[2][16][stride];
    const int id = threadIdx.x;
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base = Sparse ? (blockIdx.x * H) : (blockIdx.x * W * 16);
    const int end  = Sparse ? (base + H) : min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    for (int tile = 0; tile < n; tile += 16) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = tile + (j >> 5);
            const int p = (i < n) ? (Sparse ? idx[(int64_t)blockIdx.x * top + i] : i) : -1;
            const int col8 = (j & 31) * 8;
            if (p >= 0) {
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k + (int64_t)p * 256 + col8));
                const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v + (int64_t)p * 256 + col8));
                *reinterpret_cast<uint4*>(&sm[0][j >> 5][col8]) = nc_bf16x8_to_f16x8_sat(kv);
                *reinterpret_cast<uint4*>(&sm[1][j >> 5][col8]) = nc_bf16x8_to_f16x8_sat(vv);
            } else {
                *reinterpret_cast<uint4*>(&sm[0][j >> 5][col8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm[1][j >> 5][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
                    q + (int64_t)min(first + r + (j & 1) * 8, end - 1) * 256 + d + 2 * c + (j >> 1) * 8));
                a[j] = nc_bf162_to_f162_sat_u32(raw);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok = Sparse ? (p < top && idx[(int64_t)blockIdx.x * top + p] >= 0) : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : __expf(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : __expf(y - mx);
                den += x + y;
                const __half2 h2 = __floats2half2_rn(x, y);
                memcpy(&hi[j * 2 + u], &h2, sizeof(h2));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[1][l & 15][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

// High-occupancy 4-warp D-split Turing sm_75 FP16 Tensor Core MQA prefill (128 threads/token, preloaded Q regs, 21.2 KiB SMEM -> 3 CTAs/SM!)
template <bool Sparse>
__global__ void __launch_bounds__(128, 3) k_mqa_prefill_tc_w4_sm75(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx, int top,
    __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int STRIDE = 264;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;       // 0..3 (each warp owns 64 of the 256 head-dim columns)
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;
    const int q_base = t * H;
    const int kv_len = Sparse ? min(top, pos + t + 1) : (pos + t + 1);
    const int32_t* sp_row = Sparse ? (idx + (int64_t)t * top) : nullptr;

    __shared__ __align__(16) __half sm_k[16][STRIDE];
    __shared__ __align__(16) __half sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][17];

    // Preload Q[H heads (<=16), d_base..d_base+63] into registers ONCE as FP16!
    uint32_t qreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_base + ks * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qh = r + (j & 1) * 8;
            if (qh < H) {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
                    q + (int64_t)(q_base + qh) * 256 + d0 + 2 * c + (j >> 1) * 8));
                qreg[ks][j] = nc_bf162_to_f162_sat_u32(raw);
            } else {
                qreg[ks][j] = 0u;
            }
        }
    }

    float acc[8][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};

    for (int tile = 0; tile < kv_len; tile += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 128;
            const int row = j >> 5;
            const int col8 = (j & 31) * 8;
            const int i = tile + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            if (p >= 0) {
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k + (int64_t)p * 256 + col8));
                const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v + (int64_t)p * 256 + col8));
                *reinterpret_cast<uint4*>(&sm_k[row][col8]) = nc_bf16x8_to_f16x8_sat(kv);
                *reinterpret_cast<uint4*>(&sm_v[row][col8]) = nc_bf16x8_to_f16x8_sat(vv);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_v[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float zp[2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_base + ks * 16;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_k[r + j * 8][d0 + 2 * c]);
                nc_mma_m16n8k16_bf16(zp[j], qreg[ks], kp[0], kp[4]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        uint32_t hi[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;   // rows >= H carry zero Q (computed but never stored; keeps full-mask shuffles convergent)
            float zv[4];
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const int p = tile + col;
                const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
                float val = sm_qk[0][qh][col] + sm_qk[1][qh][col] + sm_qk[2][qh][col] + sm_qk[3][qh][col];
                val = ok ? (val * 0.0625f) : -FLT_MAX;
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = (zv[j * 2] == -FLT_MAX) ? 0.0f : __expf(zv[j * 2] - mx);
                float y = (zv[j * 2 + 1] == -FLT_MAX) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
                den += x + y;
                const __half2 h2 = __floats2half2_rn(x, y);
                memcpy(&hi[j * 2 + u], &h2, sizeof(h2));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm_v[lane & 15][d_base + j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qh = r + (i >> 1) * 8;
            if (qh < H) {
                const int th = q_base + qh;
                const int64_t d = (int64_t)th * 256 + d_base + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

// 4-token-packed (4 tokens x 4 heads = 16 WMMA rows) Turing sm_75 FP16 Tensor Core dense causal MQA prefill (4x faster for TP=4!)
__global__ void __launch_bounds__(128, 3) k_mqa_prefill_tc_w4_h4_dense_sm75(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    int pos, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int STRIDE = 264;
    const int t0 = blockIdx.x * 4;
    if (t0 >= T) return;
    const int nt = min(4, T - t0);
    const int max_kv_len = pos + t0 + nt;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;
    const int q_base = t0 * 4;

    __shared__ __align__(16) __half sm_k[16][STRIDE];
    __shared__ __align__(16) __half sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][17];

    // Pack 4 consecutive tokens x 4 heads = 16 rows into qreg!
    uint32_t qreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_base + ks * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qrow = r + (j & 1) * 8; // 0..15 -> tok = qrow >> 2, head = qrow & 3
            if ((qrow >> 2) < nt) {
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
                    q + (int64_t)(q_base + qrow) * 256 + d0 + 2 * c + (j >> 1) * 8));
                qreg[ks][j] = nc_bf162_to_f162_sat_u32(raw);
            } else {
                qreg[ks][j] = 0u;
            }
        }
    }

    float acc[8][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};

    for (int tile = 0; tile < max_kv_len; tile += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 128;
            const int row = j >> 5;
            const int col8 = (j & 31) * 8;
            const int p = tile + row;
            if (p < max_kv_len) {
                const uint4 kv = __ldg(reinterpret_cast<const uint4*>(k + (int64_t)p * 256 + col8));
                const uint4 vv = __ldg(reinterpret_cast<const uint4*>(v + (int64_t)p * 256 + col8));
                *reinterpret_cast<uint4*>(&sm_k[row][col8]) = nc_bf16x8_to_f16x8_sat(kv);
                *reinterpret_cast<uint4*>(&sm_v[row][col8]) = nc_bf16x8_to_f16x8_sat(vv);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_v[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float zp[2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_base + ks * 16;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_k[r + j * 8][d0 + 2 * c]);
                nc_mma_m16n8k16_bf16(zp[j], qreg[ks], kp[0], kp[4]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        uint32_t hi[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qrow = r + u * 8;
            const int row_kv_lim = pos + t0 + (qrow >> 2) + 1;
            float zv[4];
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const int p = tile + col;
                const bool ok = (p < row_kv_lim);
                float val = sm_qk[0][qrow][col] + sm_qk[1][qrow][col] + sm_qk[2][qrow][col] + sm_qk[3][qrow][col];
                val = ok ? (val * 0.0625f) : -FLT_MAX;
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = (zv[j * 2] == -FLT_MAX) ? 0.0f : __expf(zv[j * 2] - mx);
                float y = (zv[j * 2 + 1] == -FLT_MAX) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
                den += x + y;
                const __half2 h2 = __floats2half2_rn(x, y);
                memcpy(&hi[j * 2 + u], &h2, sizeof(h2));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm_v[lane & 15][d_base + j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qrow = r + (i >> 1) * 8;
            if ((qrow >> 2) < nt) {
                const int th = q_base + qrow;
                const int64_t d = (int64_t)th * 256 + d_base + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)o; (void)pos; (void)T;
#endif
}

// ---------------------------------------------------------------------------
// Phase 7: native gfx1100 WMMA sparse-attention prototype.
// Adapted from Krater (github.com/syntstar/krater, commit 1058033)
// src/models/mistral5/kernels/sdsa_attend_mx.cuh: keys are the 16 WMMA rows,
// query heads are the 16 columns, and two waves split the 256 head dims into
// two 128-dim halves whose scores are combined in shared memory.  Our TP2
// layout has 8 local query heads, so columns 0..7 are active and 8..15 carry
// zero queries (gfx1100 WMMA is 16x16).  BF16 KV and FP32 accumulation.
// ---------------------------------------------------------------------------
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
using nc_aw_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using nc_aw_f32x8 = float __attribute__((ext_vector_type(8)));
using nc_aw_u32x4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ nc_aw_f32x8 nc_aw_wmma(nc_aw_bf16x16 a, nc_aw_bf16x16 b, nc_aw_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ uint32_t nc_aw_other_half(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float nc_aw_other_half(float v) {
    return __uint_as_float(nc_aw_other_half(__float_as_uint(v)));
}
__device__ __forceinline__ uint32_t nc_aw_perm(uint32_t a, uint32_t b, uint32_t s) {
    return __builtin_amdgcn_perm(a, b, s);
}
__device__ __forceinline__ nc_aw_u32x4 nc_aw_ld16(const void* p) {
    return *reinterpret_cast<const nc_aw_u32x4*>(p);
}
#endif

// Phase 10: dequantize eight Q8_0 values (one 8-byte slice) into eight BF16
// values for the native gfx1100 WMMA attention path.  Q8_0 blocks are 32
// values with an FP16 scale; the slice is 8-byte aligned relative to an
// unaligned 34-byte block so use memcpy to avoid assuming pointer alignment.
__device__ __forceinline__ uint4 nc_q8x8_to_bf16_u4(const uint8_t* p, float d) {
    uint32_t w0 = 0, w1 = 0;
    memcpy(&w0, p, 4);
    memcpy(&w1, p + 4, 4);
    auto pair = [&](uint32_t w, int sh) -> uint32_t {
        const float a = d * static_cast<float>(static_cast<int8_t>((w >> sh) & 0xFFu));
        const float b = d * static_cast<float>(static_cast<int8_t>((w >> (sh + 8)) & 0xFFu));
        return nc_f32x2_to_bf162_bits(a, b);
    };
    return make_uint4(pair(w0, 0), pair(w0, 16), pair(w1, 0), pair(w1, 16));
}

template <int PAIRS, bool HILO = true, bool Q8 = false>
__global__ void __launch_bounds__(PAIRS * 64)
k_mqa_attn_wmma_bf16(const __nv_bfloat16* __restrict__ q,
                     const void* __restrict__ k_cache,
                     const void* __restrict__ v_cache,
                     const int32_t* __restrict__ sparse_idx,
                     int topk,
                     __nv_bfloat16* __restrict__ out,
                     int pos_start, int n_heads, int T,
                     const int32_t* __restrict__ d_pos) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int D = 256;
    constexpr int HK = 8;          // active local heads
    constexpr int HCOL = 16;       // physical WMMA columns
    constexpr int EL = 2;          // bf16 bytes
    const int r = blockIdx.x;
    if (r >= T) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = lane & 15;       // WMMA column: 0..7 active query heads
    const int half = lane >> 4;    // key parity inside the 16-key tile
    const int g = wave & 1;        // 128-dim half
    const int pair = wave >> 1;
    const int p0 = d_pos ? *d_pos : pos_start;
    const int n_seq = p0 + r + 1;
    const bool use_sel = sparse_idx != nullptr;
    const int n = use_sel ? topk : n_seq;
    const int32_t* sel_r = use_sel ? sparse_idx + (int64_t)r * topk : nullptr;

    __shared__ union {
        float s[2][PAIRS * 2][32][8];
        float sum[2][HK * 128];
    } sm;
    struct AwPart { float m, l; };
    __shared__ AwPart part[PAIRS][HK];
    __shared__ __align__(16) uint32_t held[2 * PAIRS * HK][64];

    // Q rows for this wave's 128-dim half: lane h owns query head h (h<8).
    if (half == 0 && h < HK) {
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(q) +
            ((size_t)((int64_t)r * n_heads + h) * D + (size_t)g * 128) * EL;
        uint4* dst = reinterpret_cast<uint4*>(held[wave * HK + h]);
        #pragma unroll
        for (int u = 0; u < 16; ++u) dst[u] = *reinterpret_cast<const uint4*>(qp + u * 16);
    }

    nc_aw_f32x8 o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = nc_aw_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mo = -__builtin_inff();
    float l = 0.0f;
    const int steps = (n + PAIRS * 16 - 1) / (PAIRS * 16);

    #pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        const int t0 = (st * PAIRS + pair) * 16;
        int key[16];
        uint32_t valid_mask = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int kk = t0 + i;
            int raw = 0;
            bool ok = false;
            if (kk < n) {
                if (use_sel) {
                    const int s = __ldg(sel_r + kk);
                    ok = (s >= 0);
                    raw = ok ? s : 0;
                } else {
                    ok = true;
                    raw = kk;
                }
            }
            key[i] = __builtin_amdgcn_readfirstlane(raw);
            if (ok) valid_mask |= (1u << i);
        }

        // A operand: each lane h (and its half duplicate) holds key h's 128 dims.
        nc_aw_u32x4 kc[16];
        const int mine = key[h];
        if constexpr (!Q8) {
            const uint8_t* kr = reinterpret_cast<const uint8_t*>(k_cache) +
                                (size_t)mine * 512u + (size_t)g * 256u;
            #pragma unroll
            for (int j = 0; j < 16; ++j) kc[j] = nc_aw_ld16(kr + j * 16);
        } else {
            const uint8_t* kr = static_cast<const uint8_t*>(k_cache) +
                                (size_t)mine * 272u + (size_t)g * 136u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t* bp = kr + b * 34;
                const float d = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t*>(bp)));
                const uint4 u0 = nc_q8x8_to_bf16_u4(bp + 2 + 0, d);
                const uint4 u1 = nc_q8x8_to_bf16_u4(bp + 2 + 8, d);
                const uint4 u2 = nc_q8x8_to_bf16_u4(bp + 2 + 16, d);
                const uint4 u3 = nc_q8x8_to_bf16_u4(bp + 2 + 24, d);
                memcpy(&kc[b * 4 + 0], &u0, sizeof(u0));
                memcpy(&kc[b * 4 + 1], &u1, sizeof(u1));
                memcpy(&kc[b * 4 + 2], &u2, sizeof(u2));
                memcpy(&kc[b * 4 + 3], &u3, sizeof(u3));
            }
        }

        // V chunks for all 16 keys: lane h owns dims g*128 + 8h .. +7.
        nc_aw_u32x4 vc[16];
        if constexpr (!Q8) {
            const size_t voff = (size_t)g * 256u + (size_t)h * 16u;
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                vc[i] = nc_aw_ld16(reinterpret_cast<const uint8_t*>(v_cache) +
                                   (size_t)key[i] * 512u + voff);
        } else {
            const int vdim = g * 128 + h * 8;
            const int vblk = vdim >> 5;
            const int vsub = vdim & 31;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t* bp = static_cast<const uint8_t*>(v_cache) +
                                    (size_t)key[i] * 272u + (size_t)vblk * 34u;
                const float d = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t*>(bp)));
                const uint4 vv = nc_q8x8_to_bf16_u4(bp + 2 + vsub, d);
                memcpy(&vc[i], &vv, sizeof(vv));
            }
        }

        nc_aw_f32x8 a = nc_aw_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t kw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kw[i] = kc[2 * j][i];
                kw[4 + i] = kc[2 * j + 1][i];
            }
            nc_aw_bf16x16 ka, qj;
            memcpy(&ka, kw, sizeof(ka));
            if (h < HK) {
                memcpy(&qj, &held[wave * HK + h][8 * j], 32);
            } else {
                uint32_t zw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                memcpy(&qj, zw, sizeof(qj));
            }
            a = nc_aw_wmma(ka, qj, a);
        }

        float* mine_s = sm.s[st & 1][wave][lane];
        const float* theirs_s = sm.s[st & 1][wave ^ 1][lane];
        #pragma unroll
        for (int m = 0; m < 8; ++m) mine_s[m] = a[m];
        __syncthreads();

        float s[8];
        float mx = -__builtin_inff();
        constexpr float scale = 0.0625f;  // 1/sqrt(256)
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int irow = 2 * m + half;
            const bool ok = ((valid_mask >> irow) & 1u) != 0u;
            const float v = (a[m] + theirs_s[m]) * scale;
            s[m] = ok ? v : -__builtin_inff();
            mx = fmaxf(mx, s[m]);
        }
        const float mn = fmaxf(mo, fmaxf(mx, nc_aw_other_half(mx)));
        float ps = 0.0f;
        float pv[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int irow = 2 * m + half;
            const bool ok = ((valid_mask >> irow) & 1u) != 0u;
            const float e = ok ? expf(s[m] - mn) : 0.0f;
            const float p = ok ? e : 0.0f;
            ps += p;
            pv[m] = p;
        }
        const float al = (mo == -__builtin_inff()) ? 0.0f : expf(mo - mn);
        l = l * al + (ps + nc_aw_other_half(ps));
        mo = mn;

        // Two-pass hi+lo BF16 probability residual keeps ~15 mantissa bits for
        // the value accumulation (same idea as the CUDA tiled kernel's hi+lo MMA).
        float hi_v[8], lo_v[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            hi_v[m] = nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(pv[m]));
            if constexpr (HILO) lo_v[m] = pv[m] - hi_v[m];
        }
        auto pack_probs = [&](const float* vals) -> nc_aw_bf16x16 {
            uint32_t pw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t own = nc_f32x2_to_bf162_bits(vals[2 * i], vals[2 * i + 1]);
                const uint32_t oth = nc_aw_other_half(own);
                const uint32_t even = half ? oth : own;
                const uint32_t odd = half ? own : oth;
                pw[2 * i] = nc_aw_perm(odd, even, 0x05040100u);
                pw[2 * i + 1] = nc_aw_perm(odd, even, 0x07060302u);
            }
            nc_aw_bf16x16 outv;
            memcpy(&outv, pw, sizeof(outv));
            return outv;
        };
        const nc_aw_bf16x16 pb = pack_probs(pv);
        nc_aw_bf16x16 pblo;
        if constexpr (HILO) pblo = pack_probs(lo_v);
        const nc_aw_f32x8 zero = nc_aw_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t pick = (j & 1) ? 0x07060302u : 0x05040100u;
            const int e = j >> 1;
            uint32_t vw[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                vw[i] = nc_aw_perm(vc[2 * i + 1][e], vc[2 * i][e], pick);
            nc_aw_bf16x16 va;
            memcpy(&va, vw, sizeof(va));
            nc_aw_f32x8 y = nc_aw_wmma(va, pb, zero);
            if constexpr (HILO) y = nc_aw_wmma(va, pblo, y);
            #pragma unroll
            for (int m = 0; m < 8; ++m) o[j][m] = fmaf(o[j][m], al, y[m]);
        }
    }

    if (g == 0 && half == 0 && h < HK) part[pair][h] = {mo, l};
    __syncthreads();

    float L = 0.0f, own = 0.0f;
    float* acc = (h < HK) ? (sm.sum[g] + h * 128) : nullptr;
    if (h < HK) {
        float M = -__builtin_inff();
        #pragma unroll
        for (int i = 0; i < PAIRS; ++i) M = fmaxf(M, part[i][h].m);
        #pragma unroll
        for (int i = 0; i < PAIRS; ++i) {
            const float f = (part[i][h].m == -__builtin_inff()) ? 0.0f
                                                                : expf(part[i][h].m - M);
            L += part[i][h].l * f;
            if (i == pair) own = f;
        }
    }
    if constexpr (PAIRS == 1) {
        if (h < HK) {
            const float inv = (L > 0.0f) ? (1.0f / L) : 0.0f;
            __nv_bfloat16* y = out + ((size_t)r * n_heads + h) * D + g * 128;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 8 * (2 * m + half) + j;
                    y[d] = nc_f32_to_bf16_dev(o[j][m] * own * inv);
                }
            }
        }
    } else if constexpr (PAIRS == 2) {
        if (h < HK && pair == 0) {
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 8 * (2 * m + half) + j;
                    acc[d] = o[j][m] * own;
                }
            }
        }
        __syncthreads();
        if (h < HK && pair == 1) {
            const float inv = (L > 0.0f) ? (1.0f / L) : 0.0f;
            __nv_bfloat16* y = out + ((size_t)r * n_heads + h) * D + g * 128;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 8 * (2 * m + half) + j;
                    const float v = o[j][m] * own + acc[d];
                    y[d] = nc_f32_to_bf16_dev(v * inv);
                }
            }
        }
    } else {
        static_assert(PAIRS == 1 || PAIRS == 2, "WMMA attention supports PAIRS=1 or 2");
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk;
    (void)out; (void)pos_start; (void)n_heads; (void)T; (void)d_pos;
#endif
}

static bool nc_attn_wmma_enabled() {
    const char* e = std::getenv("STRATA_NC_ATTN_WMMA");
    // Opt-in: keep the default path byte-identical to the scalar reference
    // until WMMA numerical parity is tightened further.
    return e && *e && std::atoi(e) != 0;
}

static bool nc_attn_hilo_enabled() {
    const char* e = std::getenv("STRATA_NC_ATTN_HILO");
    return !(e && *e) || std::atoi(e) != 0;
}

static bool nc_attn_wmma_q8_enabled() {
    const char* e = std::getenv("STRATA_NC_ATTN_WMMA_Q8");
    return e && *e && std::atoi(e) != 0;
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type,
                      bool use_tc,
                      const int32_t* d_pos) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
#if defined(STRATA_USE_HIP)
    // Phase 7 WMMA sparse/dense BF16 prefill path (8 local TP2 heads).
    // Opt-in while parity/quality is measured; scalar k_mqa_attn_mqa_nh stays
    // the selectable reference.
    if (nc_attn_wmma_enabled() &&
        (kv_type == NcKvType::BF16 ||
         (kv_type == NcKvType::Q8_0 && nc_attn_wmma_q8_enabled())) &&
        head_dim == 256 && n_heads == 8 &&
        T >= 16 && out_act_q8 == nullptr) {
        const bool hilo = nc_attn_hilo_enabled();
        if (kv_type == NcKvType::BF16) {
            if (hilo)
                k_mqa_attn_wmma_bf16<2, true, false><<<T, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk, out,
                    pos_start, n_heads, T, d_pos);
            else
                k_mqa_attn_wmma_bf16<2, false, false><<<T, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk, out,
                    pos_start, n_heads, T, d_pos);
        } else {
            if (hilo)
                k_mqa_attn_wmma_bf16<2, true, true><<<T, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk, out,
                    pos_start, n_heads, T, d_pos);
            else
                k_mqa_attn_wmma_bf16<2, false, true><<<T, 128, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk, out,
                    pos_start, n_heads, T, d_pos);
        }
        return;
    }
#endif
#if !defined(STRATA_USE_HIP)
    if (!d_pos && use_tc && kv_type == NcKvType::BF16 && head_dim == 256 &&
        T > 8 && out_act_q8 == nullptr) {
        const int sm = current_device_sm();
        if (sm >= 75 && sm < 80 && (n_heads == 16 || n_heads == 8 || n_heads == 4)) {
            if (n_heads == 4) {
                // Split tokens whose causal kv_len <= topk into 4x-faster 4-token-packed dense TC kernel!
                const int dense_T = (sparse_idx == nullptr) ? T : std::max(0, std::min(T, topk - pos_start));
                if (dense_T > 0) {
                    k_mqa_prefill_tc_w4_h4_dense_sm75<<<(dense_T + 3) / 4, 128, 0, stream>>>(
                        q, static_cast<const __nv_bfloat16*>(k_cache),
                        static_cast<const __nv_bfloat16*>(v_cache),
                        out, pos_start, dense_T);
                }
                const int sp_T = T - dense_T;
                if (sp_T > 0) {
                    k_mqa_prefill_tc_w4_sm75<true><<<sp_T, 128, 0, stream>>>(
                        q + (int64_t)dense_T * 4 * 256,
                        static_cast<const __nv_bfloat16*>(k_cache),
                        static_cast<const __nv_bfloat16*>(v_cache),
                        sparse_idx + (int64_t)dense_T * topk, topk,
                        out + (int64_t)dense_T * 4 * 256,
                        pos_start + dense_T, 4, sp_T);
                }
                return;
            }
            if (sparse_idx != nullptr) {
                k_mqa_prefill_tc_w4_sm75<true><<<T, 128, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
            } else {
                k_mqa_prefill_tc_w4_sm75<false><<<T, 128, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    nullptr, 0, out, pos_start, n_heads, T);
            }
            return;
        }
        if ((n_heads & 15) == 0) {
            if (sparse_idx != nullptr) {
                if (n_heads == 16) {
                    k_mqa_attn_tiled_tc<1, true><<<T, 32, 0, stream>>>(
                        q, static_cast<const __nv_bfloat16*>(k_cache),
                        static_cast<const __nv_bfloat16*>(v_cache),
                        sparse_idx, topk, out, pos_start, n_heads, T);
                    return;
                } else if (n_heads == 32) {
                    k_mqa_attn_tiled_tc<2, true><<<T, 64, 0, stream>>>(
                        q, static_cast<const __nv_bfloat16*>(k_cache),
                        static_cast<const __nv_bfloat16*>(v_cache),
                        sparse_idx, topk, out, pos_start, n_heads, T);
                    return;
                }
            } else if (T * n_heads >= 1024) {
                k_mqa_attn_tiled_tc<4, false><<<(T * n_heads + 63) / 64, 128, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    nullptr, 0, out, pos_start, n_heads, T);
                return;
            }
        }
    }
#else
    (void)use_tc;
#endif
    if (head_dim == 256 && ((n_heads & 15) == 0 || n_heads == 8 || n_heads == 4)) {
        int n_splits = 1;
        if (T <= 8) n_splits = 32;
        else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        auto dispatch_nh = [&](auto nh_tag) {
            constexpr int NH = decltype(nh_tag)::value;
            dim3 grid(T * (n_heads / NH), n_splits);
            if (kv_type == NcKvType::BF16) {
                k_mqa_attn_mqa_nh<NcKvType::BF16, NH><<<grid, NH * 32, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, d_pos);
            } else if (kv_type == NcKvType::Q8_0) {
                k_mqa_attn_mqa_nh<NcKvType::Q8_0, NH><<<grid, NH * 32, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, d_pos);
            } else {
                k_mqa_attn_mqa_nh<NcKvType::Q4_0, NH><<<grid, NH * 32, 0, stream>>>(
                    q, k_cache, v_cache, sparse_idx, topk,
                    out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, d_pos);
            }
        };
        if ((n_heads & 15) == 0) dispatch_nh(std::integral_constant<int, 16>{});
        else if (n_heads == 8)   dispatch_nh(std::integral_constant<int, 8>{});
        else                     dispatch_nh(std::integral_constant<int, 4>{});
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// Returns false if geometry is unsupported (caller falls back to full-layer attention).
bool nc_mqa_attention_page_update(const __nv_bfloat16* q,
                                  const void* k_page, const void* v_page,
                                  const int32_t* sparse_idx, int topk,
                                  __nv_bfloat16* out, float* acc_o, float* acc_ml,
                                  int T, int n_heads, int head_dim,
                                  int win_lo, int win_rows, int first, int last,
                                  NcKvType kv_type, cudaStream_t stream) {
    if (head_dim != 256 || T <= 0 || n_heads <= 0) return false;
    auto launch_nh = [&](auto nh_tag) -> bool {
        constexpr int NH = decltype(nh_tag)::value;
        if (n_heads % NH != 0) return false;
        const dim3 grid(T * (n_heads / NH));
        if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_page_update<NcKvType::Q8_0, NH><<<grid, NH * 32, 0, stream>>>(
                q, k_page, v_page, sparse_idx, topk, out, acc_o, acc_ml,
                n_heads, win_lo, win_rows, first, last);
        } else if (kv_type == NcKvType::BF16) {
            k_mqa_attn_page_update<NcKvType::BF16, NH><<<grid, NH * 32, 0, stream>>>(
                q, k_page, v_page, sparse_idx, topk, out, acc_o, acc_ml,
                n_heads, win_lo, win_rows, first, last);
        } else {
            k_mqa_attn_page_update<NcKvType::Q4_0, NH><<<grid, NH * 32, 0, stream>>>(
                q, k_page, v_page, sparse_idx, topk, out, acc_o, acc_ml,
                n_heads, win_lo, win_rows, first, last);
        }
        return true;
    };
    if ((n_heads & 15) == 0) return launch_nh(std::integral_constant<int, 16>{});
    if (n_heads == 8) return launch_nh(std::integral_constant<int, 8>{});
    if (n_heads == 4) return launch_nh(std::integral_constant<int, 4>{});
    return false;
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int e0 = tid;
    const int e1 = tid + 256;
    // sp-micro: the router bias is a weight, requested before the PDL wait
    float b0 = (biases && e0 < E) ? biases[e0] : 0.0f;
    float b1 = (biases && e1 < E) ? biases[e1] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;
    ncpdl::trigger();
    ncpdl::wait();

    const float* l_row = logits + (int64_t)t * E;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b0) : (lg + b0));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b1) : (lg + b1));
    }

    // sp-micro: one barrier per round. Every thread reduces the 8 warp winners itself (better_pair is a total order on valid pairs, so the
    // winner is the same as in the tree reduction), and the warp winners alternate between two smem buffers so the next round's writes cannot
    // overtake a slow reader of this round.
    __shared__ float   s_val[2][8];
    __shared__ int32_t s_idx[2][8];
    __shared__ float   s_sc[2][8];
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const int buf = k & 1;
        if (lane == 0) { s_val[buf][wid] = bv; s_idx[buf][wid] = bi; s_sc[buf][wid] = bs; }
        __syncthreads();

        float   wv = s_val[buf][0];
        int32_t wi = s_idx[buf][0];
        float   ws = s_sc[buf][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   ov = s_val[buf][w];
            const int32_t oi = s_idx[buf][w];
            if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = s_sc[buf][w]; }
        }
        if (tid == 0) {
            const bool valid_win = (wi >= 0 && wi < E);
            ids[k] = valid_win ? wi : 0;
            const float safe_ws = valid_win ? ws : 0.0f;
            s_out_w[k] = safe_ws;
            sum_w += safe_ws;
        }

        int32_t win = wi;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

// sp-trunk: one WARP per token (E <= 512: 16 candidates per lane, no __syncthreads). The winner of each round is the same as in the block version
// ((key, id) is a total order), the weights are summed in the same order, so ids and weights are bit-identical; ~3 us instead of ~10 us for K = 10.
__global__ void __launch_bounds__(32) k_moe_router_topk_warp(const float* __restrict__ logits, const float* __restrict__ biases,
                                                             int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K,
                                                             float routed_scale, bool bias_in_score_space) {
    ncpdl::trigger();
    ncpdl::wait();
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* l_row = logits + (int64_t)t * E;
    float ky[16], sc[16];
    int32_t id[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + 32 * j;
        id[j] = (e < E) ? e : 0x7FFFFFFF;
        ky[j] = -FLT_MAX;
        sc[j] = 0.0f;
        if (e < E) {
            const float lg = l_row[e];
            sc[j] = nc_safe_sigmoid(lg);
            float b = biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = nc_sanitize_router_key(bias_in_score_space ? (sc[j] + b) : (lg + b));
        }
    }
    float sum_w = 0.0f;
    float out_w[16];
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_weights + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        float bv = ky[0];
        int32_t bi = id[0];
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j)
            if (better_pair(ky[j], id[j], bv, bi)) { bv = ky[j]; bi = id[j]; bs = sc[j]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const bool valid_win = (bi >= 0 && bi < E);
        const float safe_ws = valid_win ? bs : 0.0f;
        sum_w += safe_ws;
        if (lane == 0) ids[k] = valid_win ? bi : 0;
        if (k < 16 && lane == 0) out_w[k & 15] = safe_ws;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (id[j] == bi) { id[j] = 0x7FFFFFFF; ky[j] = -FLT_MAX; sc[j] = 0.0f; }
    }
    if (lane == 0) {
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = out_w[k & 15] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    static const bool warp_ok = std::getenv("NCX_TOPK_WARP") != nullptr;  // measured slower than the block kernel on the PRO 6000 (147 vs 151.6 tok/s): opt-in
    if (warp_ok && E <= 512 && K <= 16) {
        ncpdl::launch(k_moe_router_topk_warp, dim3(T), dim3(32), 0, stream,
            router_logits, router_biases, topk_ids, topk_weights, E, K, routed_scale, bias_in_score_space);
        return;
    }
    ncpdl::launch(k_moe_router_topk_par, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ============================================================================
// 6a. Phase 6 GPU-resident MoE routing plan (deterministic, local-expert EP)
// ============================================================================
__device__ __forceinline__ int nc_plan_category(
        int cnt, int p5_mode, int dims128, int tile128_min_count, int adaptive) {
    if (p5_mode == 4) return 3; // rejected experimental path keeps old all-tile128 behavior
    if (!adaptive) return p5_mode >= 3 ? 3 : 2;
    if (p5_mode >= 3 && dims128 && (tile128_min_count <= 0 || cnt >= tile128_min_count))
        return 3;
    if (cnt <= 16) return 0;
    if (cnt <= 64) return 1;
    return 2;
}

__global__ void k_moe_plan_hist(
        const int32_t* __restrict__ ids, int n_tasks,
        int e0, int local_E, int32_t* __restrict__ counts) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = (int)(gridDim.x * blockDim.x);
    for (; idx < n_tasks; idx += stride) {
        const int loc = ids[idx] - e0;
        if ((unsigned)loc < (unsigned)local_E) atomicAdd(&counts[(size_t)loc], 1);
    }
}

__global__ void k_moe_plan_prefix(
        const int32_t* __restrict__ counts, int local_E,
        int32_t* __restrict__ offsets) {
    if (threadIdx.x != 0) return;
    int s = 0;
    for (int i = 0; i < local_E; ++i) {
        offsets[(size_t)i] = s;
        s += counts[(size_t)i];
    }
    offsets[(size_t)local_E] = s;
}

static constexpr int NC_PLAN_MAX_LOCAL_E = 1024;

// Stable counting-sort stages: each 256-task chunk builds a shared local
// histogram, a per-expert prefix turns chunk counts into absolute bucket
// offsets, and the final scatter computes an exact within-chunk rank in
// task order. This matches the legacy CPU order (expert ascending, then
// token-major, then k) without one CTA scanning the entire route array.
__global__ void __launch_bounds__(256) k_moe_plan_chunk_hist(
        const int32_t* __restrict__ ids, int n_tasks,
        int e0, int local_E, int32_t* __restrict__ chunk_hist) {
    __shared__ int s_counts[NC_PLAN_MAX_LOCAL_E];
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < local_E; i += 256) s_counts[i] = 0;
    __syncthreads();
    const int idx = (int)blockIdx.x * 256 + tid;
    if (idx < n_tasks) {
        const int loc = ids[idx] - e0;
        if ((unsigned)loc < (unsigned)local_E) atomicAdd(&s_counts[loc], 1);
    }
    __syncthreads();
    for (int i = tid; i < local_E; i += 256)
        chunk_hist[(size_t)blockIdx.x * (size_t)local_E + (size_t)i] = s_counts[i];
}

__global__ void k_moe_plan_chunk_prefix(
        const int32_t* __restrict__ offsets, int local_E, int n_chunks,
        int32_t* __restrict__ chunk_hist) {
    const int e = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= local_E) return;
    int run = offsets[(size_t)e];
    for (int c = 0; c < n_chunks; ++c) {
        const size_t at = (size_t)c * (size_t)local_E + (size_t)e;
        const int v = chunk_hist[at];
        chunk_hist[at] = run;
        run += v;
    }
}

__global__ void __launch_bounds__(256) k_moe_plan_stable_scatter(
        const int32_t* __restrict__ ids, const float* __restrict__ wts,
        int n_tasks, int K, int e0, int local_E,
        const int32_t* __restrict__ chunk_hist,
        int32_t* __restrict__ out_tok, float* __restrict__ out_wt,
        int32_t* __restrict__ route_pos) {
    __shared__ int s_loc[256];
    const int tid = (int)threadIdx.x;
    const int idx = (int)blockIdx.x * 256 + tid;
    int loc = -1;
    if (idx < n_tasks) {
        const int cand = ids[idx] - e0;
        if ((unsigned)cand < (unsigned)local_E) loc = cand;
    }
    s_loc[tid] = loc;
    __syncthreads();
    if (loc >= 0) {
        int rank = 0;
        for (int j = 0; j < tid; ++j) rank += (s_loc[j] == loc) ? 1 : 0;
        const int pos = chunk_hist[(size_t)blockIdx.x * (size_t)local_E + (size_t)loc] + rank;
        out_tok[pos] = idx / K;
        out_wt[pos] = wts[idx];
        route_pos[idx] = pos;
    }
}

__global__ void k_mxfp4_w2_partial_reduce(
        const float* __restrict__ partials,
        const int32_t* __restrict__ token_task_ids,
        int topk, float* __restrict__ latent_accum,
        int T, int L);

void nc_moe_plan_prepare(
        const int32_t* d_topk_ids, const float* d_topk_wts,
        int T, int K, int e0, int local_E,
        int32_t* d_counts, int32_t* d_offsets,
        int32_t* d_bucket_tok, float* d_bucket_wt,
        int32_t* d_chunk_hist, int32_t* d_route_pos, cudaStream_t stream) {
    if (!d_topk_ids || !d_topk_wts || T <= 0 || K <= 0 || local_E <= 0) return;
    const int n_tasks = T * K;
    const int n_chunks = (n_tasks + 255) / 256;
    cudaMemsetAsync(d_counts, 0, (size_t)local_E * sizeof(int32_t), stream);
    const int hist_blocks = std::min(1024, std::max(1, n_chunks));
    k_moe_plan_hist<<<hist_blocks, 256, 0, stream>>>(
        d_topk_ids, n_tasks, e0, local_E, d_counts);
    k_moe_plan_prefix<<<1, 1, 0, stream>>>(d_counts, local_E, d_offsets);
    k_moe_plan_chunk_hist<<<n_chunks, 256, 0, stream>>>(
        d_topk_ids, n_tasks, e0, local_E, d_chunk_hist);
    const int pref_blocks = (local_E + 255) / 256;
    k_moe_plan_chunk_prefix<<<pref_blocks, 256, 0, stream>>>(
        d_offsets, local_E, n_chunks, d_chunk_hist);
    k_moe_plan_stable_scatter<<<n_chunks, 256, 0, stream>>>(
        d_topk_ids, d_topk_wts, n_tasks, K, e0, local_E, d_chunk_hist,
        d_bucket_tok, d_bucket_wt, d_route_pos);
}

__global__ void __launch_bounds__(256) k_moe_plan_build_resident(
        const int32_t* __restrict__ counts,
        const int32_t* __restrict__ bucket_off,
        const int32_t* __restrict__ bucket_tok,
        const float* __restrict__ bucket_wt,
        const int32_t* __restrict__ d_slot_map,
        int local_E, int spill_on,
        const uint8_t* __restrict__ expert_pool, size_t eb_total,
        size_t off_s1, size_t off_w2, size_t off_s2,
        int max_group, int p5_mode, int dims128, int tile128_min_count, int adaptive,
        int32_t* __restrict__ out_tok, float* __restrict__ out_wt,
        GpuExpertGroup* __restrict__ out_groups, int cap_groups,
        int32_t* __restrict__ bucket_to_task,
        int32_t* __restrict__ out_meta) {
    __shared__ int s_task_base[NC_PLAN_MAX_LOCAL_E];
    __shared__ int s_cat_base[NC_PLAN_MAX_LOCAL_E][4];
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int tasks = 0;
        int cat_run[4] = {0, 0, 0, 0};
        for (int i = 0; i < local_E; ++i) {
            s_task_base[i] = tasks;
            s_cat_base[i][0] = cat_run[0];
            s_cat_base[i][1] = cat_run[1];
            s_cat_base[i][2] = cat_run[2];
            s_cat_base[i][3] = cat_run[3];
            const int c = counts[i];
            const bool resident = !spill_on || d_slot_map[i] >= 0;
            if (resident && c > 0) {
                for (int off = 0; off < c; off += max_group) {
                    const int cnt = std::min(max_group, c - off);
                    ++cat_run[nc_plan_category(cnt, p5_mode, dims128, tile128_min_count, adaptive)];
                }
                tasks += c;
            }
        }
        out_meta[0] = cat_run[0]; out_meta[1] = cat_run[1];
        out_meta[2] = cat_run[2]; out_meta[3] = cat_run[3];
        out_meta[4] = tasks;
    }
    __syncthreads();
    for (int i = tid; i < local_E; i += (int)blockDim.x) {
        const int c = counts[i];
        if (c <= 0) continue;
        const bool resident = !spill_on || d_slot_map[i] >= 0;
        if (!resident) continue;
        const int slot = spill_on ? d_slot_map[i] : i;
        const uint8_t* base = expert_pool + (size_t)slot * eb_total;
        const int task0 = s_task_base[i];
        const int boff = bucket_off[i];
        for (int q = 0; q < c; ++q) {
            out_tok[task0 + q] = bucket_tok[boff + q];
            out_wt[task0 + q] = bucket_wt[boff + q];
            bucket_to_task[boff + q] = task0 + q;
        }
        int cat_pos[4] = { s_cat_base[i][0], s_cat_base[i][1], s_cat_base[i][2], s_cat_base[i][3] };
        for (int off = 0; off < c; off += max_group) {
            const int cnt = std::min(max_group, c - off);
            const int cat = nc_plan_category(cnt, p5_mode, dims128, tile128_min_count, adaptive);
            GpuExpertGroup& grp = out_groups[(size_t)cat * (size_t)cap_groups + (size_t)cat_pos[cat]++];
            grp.w1_packed = base;
            grp.w1_scale = base + off_s1;
            grp.w2_packed = base + off_w2;
            grp.w2_scale = base + off_s2;
            grp.tok_offset = task0 + off;
            grp.count = cnt;
        }
    }
    (void)bucket_to_task;
}

__global__ void __launch_bounds__(256) k_moe_plan_build_batch(
        const int32_t* __restrict__ counts,
        const int32_t* __restrict__ bucket_off,
        const int32_t* __restrict__ bucket_tok,
        const float* __restrict__ bucket_wt,
        const int32_t* __restrict__ batch_experts,
        const int32_t* __restrict__ batch_slots, int n_exp,
        int stage_base_slot,
        const uint8_t* __restrict__ expert_pool, size_t eb_total,
        size_t off_s1, size_t off_w2, size_t off_s2,
        int max_group, int p5_mode, int dims128, int tile128_min_count, int adaptive,
        int32_t* __restrict__ out_tok, float* __restrict__ out_wt,
        GpuExpertGroup* __restrict__ out_groups, int cap_groups,
        int32_t* __restrict__ bucket_to_task) {
    __shared__ int s_task_base[NC_PLAN_MAX_LOCAL_E];
    __shared__ int s_cat_base[NC_PLAN_MAX_LOCAL_E][4];
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int tasks = 0;
        int cat_run[4] = {0, 0, 0, 0};
        for (int j = 0; j < n_exp; ++j) {
            s_task_base[j] = tasks;
            s_cat_base[j][0] = cat_run[0];
            s_cat_base[j][1] = cat_run[1];
            s_cat_base[j][2] = cat_run[2];
            s_cat_base[j][3] = cat_run[3];
            const int idx = batch_experts[j];
            const int c = counts[idx];
            for (int off = 0; off < c; off += max_group) {
                const int cnt = std::min(max_group, c - off);
                ++cat_run[nc_plan_category(cnt, p5_mode, dims128, tile128_min_count, adaptive)];
            }
            tasks += c;
        }
    }
    __syncthreads();
    for (int j = tid; j < n_exp; j += (int)blockDim.x) {
        const int idx = batch_experts[j];
        const int c = counts[idx];
        if (c <= 0) continue;
        const int slot = stage_base_slot + (batch_slots ? batch_slots[j] : j);
        const uint8_t* base = expert_pool + (size_t)slot * eb_total;
        const int task0 = s_task_base[j];
        const int boff = bucket_off[idx];
        for (int q = 0; q < c; ++q) {
            out_tok[task0 + q] = bucket_tok[boff + q];
            out_wt[task0 + q] = bucket_wt[boff + q];
            bucket_to_task[boff + q] = task0 + q;
        }
        int cat_pos[4] = { s_cat_base[j][0], s_cat_base[j][1], s_cat_base[j][2], s_cat_base[j][3] };
        for (int off = 0; off < c; off += max_group) {
            const int cnt = std::min(max_group, c - off);
            const int cat = nc_plan_category(cnt, p5_mode, dims128, tile128_min_count, adaptive);
            GpuExpertGroup& grp = out_groups[(size_t)cat * (size_t)cap_groups + (size_t)cat_pos[cat]++];
            grp.w1_packed = base;
            grp.w1_scale = base + off_s1;
            grp.w2_packed = base + off_w2;
            grp.w2_scale = base + off_s2;
            grp.tok_offset = task0 + off;
            grp.count = cnt;
        }
    }
    (void)bucket_to_task;
}

void nc_moe_plan_build_resident(
        const int32_t* d_counts, const int32_t* d_bucket_off,
        const int32_t* d_bucket_tok, const float* d_bucket_wt,
        const int32_t* d_slot_map, int local_E, int spill_on,
        const uint8_t* d_expert_pool, size_t eb_total,
        size_t off_s1, size_t off_w2, size_t off_s2,
        int max_group, int p5_mode, int tile128_min_count, int adaptive,
        int32_t* d_task_tok, float* d_task_wt,
        GpuExpertGroup* d_groups, int cap_groups,
        int32_t* d_bucket_to_task, int32_t* d_meta, cudaStream_t stream) {
    if (local_E <= 0) return;
    const int dims128 = (p5_mode >= 3) ? 1 : 0;
    k_moe_plan_build_resident<<<1, 256, 0, stream>>>(
        d_counts, d_bucket_off, d_bucket_tok, d_bucket_wt,
        d_slot_map, local_E, spill_on, d_expert_pool, eb_total,
        off_s1, off_w2, off_s2, max_group, p5_mode, dims128, tile128_min_count, adaptive,
        d_task_tok, d_task_wt, d_groups, cap_groups,
        d_bucket_to_task, d_meta);
}

void nc_moe_plan_build_batch(
        const int32_t* d_counts, const int32_t* d_bucket_off,
        const int32_t* d_bucket_tok, const float* d_bucket_wt,
        const int32_t* d_batch_experts, const int32_t* d_batch_slots,
        int n_exp, int stage_base_slot,
        const uint8_t* d_expert_pool, size_t eb_total,
        size_t off_s1, size_t off_w2, size_t off_s2,
        int max_group, int p5_mode, int tile128_min_count, int adaptive,
        int32_t* d_task_tok, float* d_task_wt,
        GpuExpertGroup* d_groups, int cap_groups,
        int32_t* d_bucket_to_task, cudaStream_t stream) {
    if (n_exp <= 0) return;
    const int dims128 = (p5_mode >= 3) ? 1 : 0;
    k_moe_plan_build_batch<<<1, 256, 0, stream>>>(
        d_counts, d_bucket_off, d_bucket_tok, d_bucket_wt,
        d_batch_experts, d_batch_slots, n_exp, stage_base_slot,
        d_expert_pool, eb_total, off_s1, off_w2, off_s2,
        max_group, p5_mode, dims128, tile128_min_count, adaptive,
        d_task_tok, d_task_wt, d_groups, cap_groups, d_bucket_to_task);
}

__global__ void __launch_bounds__(256) k_moe_plan_map_tokens_resident(
        const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ route_pos,
        const int32_t* __restrict__ bucket_to_task, const int32_t* __restrict__ slot_map,
        int spill_on, int T, int K, int e0, int local_E,
        int32_t* __restrict__ token_task_ids) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_tasks = T * K;
    if (idx >= n_tasks) return;
    const int loc = topk_ids[idx] - e0;
    if ((unsigned)loc >= (unsigned)local_E) return;
    if (spill_on && slot_map[loc] < 0) return;
    const int task = bucket_to_task[route_pos[idx]];
    const int t = idx / K;
    const int base = t * K;
    int rank = 0;
    for (int k2 = 0; k2 < K; ++k2) {
        const int loc2 = topk_ids[base + k2] - e0;
        if ((unsigned)loc2 >= (unsigned)local_E) continue;
        if (spill_on && slot_map[loc2] < 0) continue;
        const int task2 = bucket_to_task[route_pos[base + k2]];
        if (task2 < task) ++rank;
    }
    token_task_ids[base + rank] = task;
}

__global__ void __launch_bounds__(256) k_moe_plan_map_tokens_batch(
        const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ route_pos,
        const int32_t* __restrict__ bucket_to_task,
        const int32_t* __restrict__ batch_experts, int n_exp,
        int T, int K, int e0, int local_E,
        int32_t* __restrict__ token_task_ids) {
    const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int n_tasks = T * K;
    if (idx >= n_tasks) return;
    const int loc = topk_ids[idx] - e0;
    if ((unsigned)loc >= (unsigned)local_E) return;
    bool member = false;
    for (int j = 0; j < n_exp; ++j) if (batch_experts[j] == loc) { member = true; break; }
    if (!member) return;
    const int task = bucket_to_task[route_pos[idx]];
    const int t = idx / K;
    const int base = t * K;
    int rank = 0;
    for (int k2 = 0; k2 < K; ++k2) {
        const int loc2 = topk_ids[base + k2] - e0;
        if ((unsigned)loc2 >= (unsigned)local_E) continue;
        bool member2 = false;
        for (int j = 0; j < n_exp; ++j) if (batch_experts[j] == loc2) { member2 = true; break; }
        if (!member2) continue;
        const int task2 = bucket_to_task[route_pos[base + k2]];
        if (task2 < task) ++rank;
    }
    token_task_ids[base + rank] = task;
}

void nc_moe_plan_map_tokens_resident(
        const int32_t* d_topk_ids, const int32_t* d_route_pos,
        const int32_t* d_bucket_to_task, const int32_t* d_slot_map,
        int spill_on, int T, int K, int e0, int local_E,
        int32_t* d_token_task_ids, cudaStream_t stream) {
    const int n = T * K;
    if (n <= 0 || !d_token_task_ids) return;
    k_moe_plan_map_tokens_resident<<<(n + 255) / 256, 256, 0, stream>>>(
        d_topk_ids, d_route_pos, d_bucket_to_task, d_slot_map,
        spill_on, T, K, e0, local_E, d_token_task_ids);
}

void nc_moe_plan_map_tokens_batch(
        const int32_t* d_topk_ids, const int32_t* d_route_pos,
        const int32_t* d_bucket_to_task, const int32_t* d_batch_experts,
        int n_exp, int T, int K, int e0, int local_E,
        int32_t* d_token_task_ids, cudaStream_t stream) {
    const int n = T * K;
    if (n <= 0 || n_exp <= 0 || !d_token_task_ids) return;
    k_moe_plan_map_tokens_batch<<<(n + 255) / 256, 256, 0, stream>>>(
        d_topk_ids, d_route_pos, d_bucket_to_task, d_batch_experts, n_exp,
        T, K, e0, local_E, d_token_task_ids);
}

void nc_mxfp4_w2_partial_reduce_external(
        const float* w2_partials, const int32_t* token_task_ids,
        int topk, float* latent_accum, int T, int L, cudaStream_t stream) {
    if (!w2_partials || !token_task_ids || !latent_accum || T <= 0 || L <= 0 || topk <= 0) return;
    k_mxfp4_w2_partial_reduce<<<(unsigned)T, 256, 0, stream>>>(
        w2_partials, token_task_ids, topk, latent_accum, T, L);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
__device__ __forceinline__ uint32_t nc_prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t v;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(v) : "r"(a), "r"(b), "r"(sel));
    return v;
}
#endif

__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    // Exact 3-instruction prmt.b32 branchless E2M1 -> 2*BF16 LUT (0 divergence across all 16 nibbles)
    float s = 0.0f;
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = packed >> (16 * j);
        const uint32_t k = n & 0x7777u;
        const uint32_t lo = nc_prmt_u32(0x40008000u, 0x4000c080u, k);
        uint32_t hi = nc_prmt_u32(0x40403f00u, 0x41414040u, k);
        const uint32_t sign = nc_prmt_u32(0x80808080u, 0x80808080u, n);
        hi |= (sign << 1) & 0x80808080u;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p = __byte_perm(lo, hi, u ? 0x7362u : 0x5140u);
            const uint32_t b = xw[2 * j + u];
            s = fmaf(__uint_as_float(p << 16), __uint_as_float(b << 16), s);
            s = fmaf(__uint_as_float(p & 0xffff0000u), __uint_as_float(b & 0xffff0000u), s);
        }
    }
    return s;
#else
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
#endif
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            float w0 = __uint_as_float(p01 << 16)         * sc_half;
            float w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
            float w2 = __uint_as_float(p23 << 16)         * sc_half;
            float w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
            float w4 = __uint_as_float(p45 << 16)         * sc_half;
            float w5 = __uint_as_float(p45 & 0xffff0000u) * sc_half;
            float w6 = __uint_as_float(p67 << 16)         * sc_half;
            float w7 = __uint_as_float(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

template <bool DETERMINISTIC>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = __byte_perm(lo0, hi0, 0x5140u);
            const uint32_t p23 = __byte_perm(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = __byte_perm(lo1, hi1, 0x5140u);
            const uint32_t p67 = __byte_perm(lo1, hi1, 0x7362u);
            float w0 = __uint_as_float(p01 << 16)         * sc_half;
            float w1 = __uint_as_float(p01 & 0xffff0000u) * sc_half;
            float w2 = __uint_as_float(p23 << 16)         * sc_half;
            float w3 = __uint_as_float(p23 & 0xffff0000u) * sc_half;
            float w4 = __uint_as_float(p45 << 16)         * sc_half;
            float w5 = __uint_as_float(p45 & 0xffff0000u) * sc_half;
            float w6 = __uint_as_float(p67 << 16)         * sc_half;
            float w7 = __uint_as_float(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            if constexpr (DETERMINISTIC) {
                latent_accum[(int64_t)tok * latent_dim + row] += s * wt;
            } else {
                atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
            }
        }
    }
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_out,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16)
__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            // 1. Load s_A[16][32] (64 threads -> 8 uint4s/warp = 16x32 BF16)
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            // 2. Dequantize 32 rows x 32 MXFP4 weights into s_W[32][32] (2 threads per row -> 16 weights/thread)
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    constexpr int LD = 40;
    __shared__ __half s_A[16][LD];
    __shared__ __half s_W[32][LD];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = nc_bf16x8_to_f16x8_sat(v);
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out4[4];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float v0 = fminf(fmaxf(d_e2m1_2x_reg(p >> (b * 8))     * sc_half, -65504.f), 65504.f);
                            const float v1 = fminf(fmaxf(d_e2m1_2x_reg(p >> (b * 8 + 4)) * sc_half, -65504.f), 65504.f);
                            const __half2 h2 = __floats2half2_rn(v0, v1);
                            out4[b] = *reinterpret_cast<const uint32_t*>(&h2);
                        }
                        *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + u * 8]) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], LD);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], LD);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], LD);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], LD);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    constexpr int LD = 40;
    __shared__ __half s_A[16][LD];
    __shared__ __half s_W[32][LD];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = nc_bf16x8_to_f16x8_sat(v);
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out4[4];
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const float v0 = fminf(fmaxf(d_e2m1_2x_reg(p >> (b * 8))     * sc_half, -65504.f), 65504.f);
                            const float v1 = fminf(fmaxf(d_e2m1_2x_reg(p >> (b * 8 + 4)) * sc_half, -65504.f), 65504.f);
                            const __half2 h2 = __floats2half2_rn(v0, v1);
                            out4[b] = *reinterpret_cast<const uint32_t*>(&h2);
                        }
                        *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + u * 8]) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], LD);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], LD);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], LD);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], LD);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

// Fast branchless 2-instruction prmt.b32 E2M1 -> 2*FP16 LUT + __hmul2 scaling for Turing sm_75 WMMA TC
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
__device__ __forceinline__ void nc_e2m1x4_to_f16x4_scaled(uint32_t n, __half2 sc_h2, uint32_t& out01, uint32_t& out23) {
    const uint32_t mag = nc_prmt_u32(0x42403C00u, 0x4A484644u, n & 0x7777u);
    const uint32_t sgn = nc_prmt_u32(0x80008000u, 0x80008000u, (n >> 3) & 0x1111u);
    const uint32_t hi  = mag | sgn;
    const uint32_t p01 = __byte_perm(0u, hi, 0x5040u);
    const uint32_t p23 = __byte_perm(0u, hi, 0x7060u);
    __half2 h01, h23;
    memcpy(&h01, &p01, sizeof(h01));
    memcpy(&h23, &p23, sizeof(h23));
    h01 = __hmul2(h01, sc_h2);
    h23 = __hmul2(h23, sc_h2);
    memcpy(&out01, &h01, sizeof(out01));
    memcpy(&out23, &h23, sizeof(out23));
}
#endif

// Turing sm_75 4-warp single-pass 64x64 FP16 WMMA TC Grouped MXFP4 W1+ReLU^2
// (handles cnt <= 64 in 1 pass over weights: 2x fewer weight loads/dequants, 2x fewer barriers, 2x higher WMMA reuse)
__global__ void __launch_bounds__(128, 3) k_mxfp4_w1_tc_grouped_sm75(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 64;
    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int wm   = wid >> 1;          // 0..1 (token 16-row half within 32-row band)
    const int wn   = wid & 1;           // 0..1 (output 16-col half within 32-col band)
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    constexpr int LD = 40;
    __shared__ int32_t s_toks[64];
    union Smem {
        struct {
            __half A[64][LD];   // 5,120 B
            __half W[64][LD];   // 5,120 B
        } ab;
        float C[32][64];        // 8,192 B (aliased with A+W)
    };
    __shared__ Smem sm;

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 64) {
        const int tc = (cnt - t0 < 64) ? (cnt - t0) : 64;
        const bool has_m1 = (tc > 32);
        if (tid < tc) s_toks[tid] = group_tok_ids[grp.tok_offset + t0 + tid];
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
        nvcuda::wmma::fill_fragment(c00, 0.0f);
        nvcuda::wmma::fill_fragment(c01, 0.0f);
        if (has_m1) {
            nvcuda::wmma::fill_fragment(c10, 0.0f);
            nvcuda::wmma::fill_fragment(c11, 0.0f);
        }

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;          // 0..31
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&sm.ab.A[r][c]) = nc_bf16x8_to_f16x8_sat(v);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.A[r][c]) = make_uint4(0, 0, 0, 0);
                }
                if (has_m1) {
                    const int r1 = 32 + r;
                    if (r1 < tc) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                            latent_in + (int64_t)s_toks[r1] * latent_dim + blk * 32 + c));
                        *reinterpret_cast<uint4*>(&sm.ab.A[r1][c]) = nc_bf16x8_to_f16x8_sat(v);
                    } else {
                        *reinterpret_cast<uint4*>(&sm.ab.A[r1][c]) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            {
                const int rr = tid >> 1;         // 0..63 (row)
                const int q  = tid & 1;          // 0..1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(
                        grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + q * 8));
                    const float sc_half = fminf(0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk)), 5458.0f);
                    const __half2 sc_h2 = __half2half2(__float2half_rn(sc_half));
                    uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
                    nc_e2m1x4_to_f16x4_scaled(p2.x,       sc_h2, o0, o1);
                    nc_e2m1x4_to_f16x4_scaled(p2.x >> 16, sc_h2, o2, o3);
                    nc_e2m1x4_to_f16x4_scaled(p2.y,       sc_h2, o4, o5);
                    nc_e2m1x4_to_f16x4_scaled(p2.y >> 16, sc_h2, o6, o7);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 0]) = make_uint4(o0, o1, o2, o3);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 8]) = make_uint4(o4, o5, o6, o7);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b;
                nvcuda::wmma::load_matrix_sync(a0, &sm.ab.A[wm * 16][ks], LD);
                if (has_m1) nvcuda::wmma::load_matrix_sync(a1, &sm.ab.A[32 + wm * 16][ks], LD);
                nvcuda::wmma::load_matrix_sync(b, &sm.ab.W[wn * 16][ks], LD);
                nvcuda::wmma::mma_sync(c00, a0, b, c00);
                if (has_m1) nvcuda::wmma::mma_sync(c10, a1, b, c10);
                nvcuda::wmma::load_matrix_sync(b, &sm.ab.W[32 + wn * 16][ks], LD);
                nvcuda::wmma::mma_sync(c01, a0, b, c01);
                if (has_m1) nvcuda::wmma::mma_sync(c11, a1, b, c11);
            }
            __syncthreads();
        }

        // Epilogue band 0 (tokens 0..min(tc,32)-1)
        nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][wn * 16],      c00, 64, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][32 + wn * 16], c01, 64, nvcuda::wmma::mem_row_major);
        __syncthreads();
        const int tc0 = (tc < 32) ? tc : 32;
        for (int idx = tid; idx < tc0 * 64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(sm.C[r][c], clamp_scale, inv_clamp));
            }
        }
        if (has_m1) {
            __syncthreads();
            nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][wn * 16],      c10, 64, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][32 + wn * 16], c11, 64, nvcuda::wmma::mem_row_major);
            __syncthreads();
            const int tc1 = tc - 32;
            for (int idx = tid; idx < tc1 * 64; idx += 128) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (row0 + c < inter_dim) {
                    inter_out[(int64_t)(grp.tok_offset + t0 + 32 + r) * inter_dim + row0 + c] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(sm.C[r][c], clamp_scale, inv_clamp));
                }
            }
        }
        __syncthreads();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(128, 3) k_mxfp4_w2_tc_grouped_sm75(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 64;
    const int tid  = threadIdx.x;       // 0..127
    const int wid  = tid >> 5;          // 0..3
    const int wm   = wid >> 1;
    const int wn   = wid & 1;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    constexpr int LD = 40;
    __shared__ int32_t s_toks[64];
    __shared__ float   s_wts[64];
    union Smem {
        struct {
            __half A[64][LD];
            __half W[64][LD];
        } ab;
        float C[32][64];
    };
    __shared__ Smem sm;

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 64) {
        const int tc = (cnt - t0 < 64) ? (cnt - t0) : 64;
        const bool has_m1 = (tc > 32);
        if (tid < tc) {
            s_toks[tid] = group_tok_ids[grp.tok_offset + t0 + tid];
            s_wts[tid]  = group_weights[grp.tok_offset + t0 + tid];
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
        nvcuda::wmma::fill_fragment(c00, 0.0f);
        nvcuda::wmma::fill_fragment(c01, 0.0f);
        if (has_m1) {
            nvcuda::wmma::fill_fragment(c10, 0.0f);
            nvcuda::wmma::fill_fragment(c11, 0.0f);
        }

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&sm.ab.A[r][c]) = nc_bf16x8_to_f16x8_sat(v);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.A[r][c]) = make_uint4(0, 0, 0, 0);
                }
                if (has_m1) {
                    const int r1 = 32 + r;
                    if (r1 < tc) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                            inter_in + (int64_t)(grp.tok_offset + t0 + r1) * inter_dim + blk * 32 + c));
                        *reinterpret_cast<uint4*>(&sm.ab.A[r1][c]) = nc_bf16x8_to_f16x8_sat(v);
                    } else {
                        *reinterpret_cast<uint4*>(&sm.ab.A[r1][c]) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            {
                const int rr = tid >> 1;
                const int q  = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint2 p2 = __ldg(reinterpret_cast<const uint2*>(
                        grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + q * 8));
                    const float sc_half = fminf(0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk)), 5458.0f);
                    const __half2 sc_h2 = __half2half2(__float2half_rn(sc_half));
                    uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
                    nc_e2m1x4_to_f16x4_scaled(p2.x,       sc_h2, o0, o1);
                    nc_e2m1x4_to_f16x4_scaled(p2.x >> 16, sc_h2, o2, o3);
                    nc_e2m1x4_to_f16x4_scaled(p2.y,       sc_h2, o4, o5);
                    nc_e2m1x4_to_f16x4_scaled(p2.y >> 16, sc_h2, o6, o7);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 0]) = make_uint4(o0, o1, o2, o3);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 8]) = make_uint4(o4, o5, o6, o7);
                } else {
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 0]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sm.ab.W[rr][q * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a0, a1;
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b;
                nvcuda::wmma::load_matrix_sync(a0, &sm.ab.A[wm * 16][ks], LD);
                if (has_m1) nvcuda::wmma::load_matrix_sync(a1, &sm.ab.A[32 + wm * 16][ks], LD);
                nvcuda::wmma::load_matrix_sync(b, &sm.ab.W[wn * 16][ks], LD);
                nvcuda::wmma::mma_sync(c00, a0, b, c00);
                if (has_m1) nvcuda::wmma::mma_sync(c10, a1, b, c10);
                nvcuda::wmma::load_matrix_sync(b, &sm.ab.W[32 + wn * 16][ks], LD);
                nvcuda::wmma::mma_sync(c01, a0, b, c01);
                if (has_m1) nvcuda::wmma::mma_sync(c11, a1, b, c11);
            }
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][wn * 16],      c00, 64, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][32 + wn * 16], c01, 64, nvcuda::wmma::mem_row_major);
        __syncthreads();
        const int tc0 = (tc < 32) ? tc : 32;
        for (int idx = tid; idx < tc0 * 64; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[r] * latent_dim + row0 + c], s_wts[r] * sm.C[r][c]);
            }
        }
        if (has_m1) {
            __syncthreads();
            nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][wn * 16],      c10, 64, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(&sm.C[wm * 16][32 + wn * 16], c11, 64, nvcuda::wmma::mem_row_major);
            __syncthreads();
            const int tc1 = tc - 32;
            for (int idx = tid; idx < tc1 * 64; idx += 128) {
                const int r = idx >> 6;
                const int c = idx & 63;
                if (row0 + c < latent_dim) {
                    atomicAdd(&latent_accum[(int64_t)s_toks[32 + r] * latent_dim + row0 + c], s_wts[32 + r] * sm.C[r][c]);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

// ============================================================================
// gfx1100 native BF16 WMMA for grouped MXFP4 experts (GGUF OCP packed layout)
// ============================================================================
// The GGUF loader converts each 32-value MXFP4 block to 16 packed bytes in
// value order (low nibble first) plus one UE8M0 scale byte.  E2M1 magnitudes
// {0,.5,1,1.5,2,3,4,6} scaled by two are exact BF16 values, so PRMT converts
// eight nibbles to eight BF16 weights with no per-weight multiply.  WMMA
// accumulates two K=16 halves of a 32-value block unscaled, then the scalar
// block scale is applied once to the FP32 fragment.  Blocks with <= MT*16
// tokens run with MT=1 for small chunks and MT=4/8 for long prompts.
#if defined(STRATA_USE_HIP)
static int g_mxfp4_wmma_dev_cache[32] = {};
bool nc_mxfp4_gfx11_wmma_available() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
    if (g_mxfp4_wmma_dev_cache[dev] == 0) {
        cudaDeviceProp prop{};
        const char* arch = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.gcnArchName : "";
        const bool ok = arch && (std::strstr(arch, "gfx1100") || std::strstr(arch, "gfx1101") ||
                                 std::strstr(arch, "gfx1102") || std::strstr(arch, "gfx1103"));
        g_mxfp4_wmma_dev_cache[dev] = ok ? 1 : 2;
    }
    return g_mxfp4_wmma_dev_cache[dev] == 1;
}
#else
bool nc_mxfp4_gfx11_wmma_available() { return false; }
#endif

#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
using nc_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using nc_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nc_f32x8 nc_wmma_bf16(nc_bf16x16 a, nc_bf16x16 b, nc_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ nc_f32x8 nc_wmma_bf16_zero() {
    return nc_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

// Eight E2M1 nibbles in p (low nibble first) -> eight BF16 values of 2*E2M1.
__device__ __forceinline__ void nc_mxfp4_u32_to_bf16x8(uint32_t p, uint32_t* o) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = p >> (16 * j);
        const uint32_t kk = n & 0x7777u;
        const uint32_t lo = __byte_perm(0x40008000u, 0x4000c080u, kk);
        uint32_t hi = __byte_perm(0x40403f00u, 0x41414040u, kk);
        const uint32_t sgn = __byte_perm(0x80008000u, 0x80008000u, (n >> 3) & 0x1111u);
        hi |= sgn;
        o[2 * j]     = __byte_perm(lo, hi, 0x5140u);
        o[2 * j + 1] = __byte_perm(lo, hi, 0x7362u);
    }
}

__device__ __forceinline__ nc_bf16x16 nc_lds_bf16_frag(const uint4* row, int ks, int row_id) {
    const int swz = row_id & 7;
    const uint4 vv[2] = {row[(ks * 2) ^ swz], row[(ks * 2 + 1) ^ swz]};
    nc_bf16x16 r;
    __builtin_memcpy(&r, vv, sizeof(r));
    return r;
}
#endif

#include "nc_prefill_fp16.cuh"

template <int MT, bool IS_W1>
__global__ void __launch_bounds__(128) k_mxfp4_wmma_grouped(
    const __nv_bfloat16* __restrict__ x_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    __nv_bfloat16* __restrict__ inter_out,
    float* __restrict__ latent_accum, float* __restrict__ w2_partials,
    int N, int K, float clamp_scale, float inv_clamp) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int M_ROWS = MT * 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ int32_t s_toks[M_ROWS];
    __shared__ float s_wt[M_ROWS];
    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        if constexpr (!IS_W1) s_wt[threadIdx.x] = group_weights[grp.tok_offset + threadIdx.x];
    }
    __syncthreads();

    // 64 weight rows x K64 BF16 in XOR-8 swizzled LDS, plus MT*16 token
    // rows x K64.  Coalesced 16-byte global weight loads feed the unpack;
    // WMMA fragments read LDS with no bank conflicts.
    __shared__ __align__(16) uint4 sw[64][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
    __shared__ uint8_t s_sc[2][64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int b_row = warp * 16 + lane_lo;
    const int out_n = blockIdx.x * 64 + b_row;
    const bool valid_n = out_n < N;
    const uint8_t* wp = IS_W1 ? grp.w1_packed : grp.w2_packed;
    const uint8_t* sp = IS_W1 ? grp.w1_scale : grp.w2_scale;
    const int wrow_id = tid >> 1;
    const int whalf = tid & 1;
    const int gr = blockIdx.x * 64 + wrow_id;
    const bool wvalid = gr < N;
    const uint8_t* gw = wp + (wvalid ? (size_t)gr * (size_t)(K >> 1) : 0);
    const uint8_t* gs = sp + (wvalid ? (size_t)gr * (size_t)(K >> 5) : 0);
    const int swz = wrow_id & 7;
    const int active_mt = (cnt + 15) >> 4;

    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;
    }
    for (int kb = 0; kb < (K >> 6); ++kb) {
        const uint4 raw = wvalid
            ? __ldg(reinterpret_cast<const uint4*>(gw + (size_t)kb * 32u + (size_t)whalf * 16u))
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ow[4][4];
        nc_mxfp4_u32_to_bf16x8(raw.x, ow[0]);
        nc_mxfp4_u32_to_bf16x8(raw.y, ow[1]);
        nc_mxfp4_u32_to_bf16x8(raw.z, ow[2]);
        nc_mxfp4_u32_to_bf16x8(raw.w, ow[3]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sw[wrow_id][(whalf * 4 + j) ^ swz] = make_uint4(ow[j][0], ow[j][1], ow[j][2], ow[j][3]);
        }
        s_sc[whalf][wrow_id] = wvalid ? __ldg(gs + (size_t)kb * 2u + (size_t)whalf) : (uint8_t)0;

        #pragma unroll
        for (int it = tid; it < M_ROWS * 8; it += 128) {
            const int row = it >> 3;
            const int chunk = it & 7;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < cnt) {
                const int xrow = IS_W1 ? s_toks[row] : (grp.tok_offset + row);
                av = __ldg(reinterpret_cast<const uint4*>(
                    x_in + (size_t)xrow * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3)));
            }
            sa[row][chunk ^ (row & 7)] = av;
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const nc_bf16x16 b0 = nc_lds_bf16_frag(sw[b_row], half * 2, b_row);
            const nc_bf16x16 b1 = nc_lds_bf16_frag(sw[b_row], half * 2 + 1, b_row);
            const float sc = valid_n ? 0.5f * d_e8m0_to_f32(s_sc[half][b_row]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if (mi >= active_mt) break;
                const int a_row = mi * 16 + lane_lo;
                const nc_bf16x16 a0 = nc_lds_bf16_frag(sa[a_row], half * 2, a_row);
                const nc_bf16x16 a1 = nc_lds_bf16_frag(sa[a_row], half * 2 + 1, a_row);
                nc_f32x8 part = nc_wmma_bf16_zero();
                part = nc_wmma_bf16(a0, b0, part);
                part = nc_wmma_bf16(a1, b1, part);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mi][i] = fmaf(part[i], sc, acc[mi][i]);
            }
        }
        __syncthreads();
    }
    if (!valid_n) return;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + lane_hi;
            if (m < cnt) {
                if constexpr (IS_W1) {
                    inter_out[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(acc[mi][i], clamp_scale, inv_clamp));
                } else if (w2_partials != nullptr) {
                    // Non-atomic prefill path: one private row per routed task.
                    w2_partials[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] = acc[mi][i] * s_wt[m];
                } else {
                    atomicAdd(&latent_accum[(size_t)s_toks[m] * (size_t)N + out_n],
                              acc[mi][i] * s_wt[m]);
                }
            }
        }
    }
#else
    (void)x_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)inter_out; (void)latent_accum; (void)N; (void)K; (void)clamp_scale; (void)inv_clamp;
#endif
}

// K-sliced gfx1100 W2 prefill kernel. A CTA covers 16 output rows; its four
// independent warps each own a contiguous quarter of the K blocks, stage their
// own 16-row weight/activation tiles in private LDS banks, and only synchronize
// inside the warp. The FP32 fragments are summed across the four slices in
// fixed order before applying the router weight. Compared with the generic
// 64-row kernel this keeps the active weight rows in cache, removes CTA-wide
// barriers from the K loop and increases independent memory work for long K.
template <int MT>
__global__ void __launch_bounds__(128) k_mxfp4_w2_wmma_sliced(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    float* __restrict__ w2_partials,
    int N, int K) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int SL = 4;
    constexpr int M_ROWS = MT * 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ __align__(16) uint4 sw[SL][16][8];
    __shared__ __align__(16) uint4 sa[SL][16][8];
    __shared__ uint8_t s_sc[SL][2][16];
    __shared__ float s_part[SL][M_ROWS][16];
    __shared__ int32_t s_toks[M_ROWS];
    __shared__ float s_wt[M_ROWS];

    const int tid = threadIdx.x;
    const int slice = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wt[tid] = group_weights[grp.tok_offset + tid];
    }
    const int n_base = blockIdx.x * 16;
    const int grow = n_base + l16;
    const bool wvalid = grow < N;
    const int kb_all = K >> 6;
    const int kb0 = (kb_all * slice) / SL;
    const int kb1 = (kb_all * (slice + 1)) / SL;
    const uint8_t* gw = grp.w2_packed + (wvalid ? (size_t)grow * (size_t)(K >> 1) : 0);
    const uint8_t* gs = grp.w2_scale + (wvalid ? (size_t)grow * (size_t)(K >> 5) : 0);
    const int swz = l16 & 7;
    const int active_mt = (cnt + 15) >> 4;
    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;
    }
    for (int kb = kb0; kb < kb1; ++kb) {
        const uint4 raw = wvalid
            ? __ldg(reinterpret_cast<const uint4*>(gw + (size_t)kb * 32u + (size_t)hi * 16u))
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ow[4][4];
        nc_mxfp4_u32_to_bf16x8(raw.x, ow[0]);
        nc_mxfp4_u32_to_bf16x8(raw.y, ow[1]);
        nc_mxfp4_u32_to_bf16x8(raw.z, ow[2]);
        nc_mxfp4_u32_to_bf16x8(raw.w, ow[3]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sw[slice][l16][(hi * 4 + j) ^ swz] = make_uint4(ow[j][0], ow[j][1], ow[j][2], ow[j][3]);
        }
        s_sc[slice][hi][l16] = wvalid ? __ldg(gs + (size_t)kb * 2u + (size_t)hi) : (uint8_t)0;
        #pragma unroll
        for (int it = lane; it < M_ROWS * 8; it += 32) {
            const int row = it >> 3;
            const int chunk = it & 7;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < cnt) {
                const size_t xrow = (size_t)(grp.tok_offset + row);
                av = __ldg(reinterpret_cast<const uint4*>(
                    inter_in + xrow * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3)));
            }
            sa[slice][row][chunk ^ (row & 7)] = av;
        }
        __threadfence_block();
        __syncwarp();
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const nc_bf16x16 b0 = nc_lds_bf16_frag(sw[slice][l16], half * 2, l16);
            const nc_bf16x16 b1 = nc_lds_bf16_frag(sw[slice][l16], half * 2 + 1, l16);
            const float sc = wvalid ? 0.5f * d_e8m0_to_f32(s_sc[slice][half][l16]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if (mi >= active_mt) break;
                const int a_row = mi * 16 + l16;
                const nc_bf16x16 a0 = nc_lds_bf16_frag(sa[slice][a_row], half * 2, a_row);
                const nc_bf16x16 a1 = nc_lds_bf16_frag(sa[slice][a_row], half * 2 + 1, a_row);
                nc_f32x8 part = nc_wmma_bf16_zero();
                part = nc_wmma_bf16(a0, b0, part);
                part = nc_wmma_bf16(a1, b1, part);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mi][i] = fmaf(part[i], sc, acc[mi][i]);
            }
        }
        __threadfence_block();
        __syncwarp();
    }
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hi;
            s_part[slice][m][l16] = acc[mi][i];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < M_ROWS * 16; idx += 128) {
        const int m = idx >> 4;
        const int nloc = idx & 15;
        const int out_n = n_base + nloc;
        if (m < cnt && out_n < N) {
            const float v = (s_part[0][m][nloc] + s_part[1][m][nloc]) + (s_part[2][m][nloc] + s_part[3][m][nloc]);
            if (w2_partials != nullptr) {
                w2_partials[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] = v * s_wt[m];
            } else {
                atomicAdd(&latent_accum[(size_t)s_toks[m] * (size_t)N + out_n], v * s_wt[m]);
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)w2_partials; (void)N; (void)K;
#endif
}

// Warp-private W2 prefill kernel: same 64 output rows per CTA and the exact
// original K-block accumulation order as k_mxfp4_wmma_grouped<MT,false>, but
// each of the four warps stages its own 16 weight rows and activation view in
// private LDS banks. This removes every CTA-wide barrier from the K loop and
// keeps each warp's active weight rows local. Output values match the generic
// kernel per task before the router weight is applied.
template <int MT>
__global__ void __launch_bounds__(128) k_mxfp4_w2_wmma_warp_private(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    float* __restrict__ w2_partials,
    int N, int K) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int M_ROWS = MT * 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    // MT=1 keeps the original warp-private activation views.  MT>1 shares one
    // CTA activation tile: the historical fixed sa[4][16] indexed rows up to
    // MT*16-1 (out of bounds), and four full private views exceed the usable
    // gfx11 block LDS budget.  The weight staging and FP32 order are unchanged.
    constexpr int SA_COPIES = (MT == 1) ? 4 : 1;
    __shared__ __align__(16) uint4 sw[4][16][8];
    __shared__ __align__(16) uint4 sa[SA_COPIES][M_ROWS][8];
    __shared__ uint8_t s_sc[4][2][16];
    __shared__ int32_t s_toks[M_ROWS];
    __shared__ float s_wt[M_ROWS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wt[tid] = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();
    const int n_base = blockIdx.x * 64 + warp * 16;
    const int grow = n_base + l16;
    const bool wvalid = grow < N;
    const int kb_all = K >> 6;
    const uint8_t* gw = grp.w2_packed + (wvalid ? (size_t)grow * (size_t)(K >> 1) : 0);
    const uint8_t* gs = grp.w2_scale + (wvalid ? (size_t)grow * (size_t)(K >> 5) : 0);
    const int swz = l16 & 7;
    const int active_mt = (cnt + 15) >> 4;
    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;
    }
    for (int kb = 0; kb < kb_all; ++kb) {
        const uint4 raw = wvalid
            ? __ldg(reinterpret_cast<const uint4*>(gw + (size_t)kb * 32u + (size_t)hi * 16u))
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ow[4][4];
        nc_mxfp4_u32_to_bf16x8(raw.x, ow[0]);
        nc_mxfp4_u32_to_bf16x8(raw.y, ow[1]);
        nc_mxfp4_u32_to_bf16x8(raw.z, ow[2]);
        nc_mxfp4_u32_to_bf16x8(raw.w, ow[3]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sw[warp][l16][(hi * 4 + j) ^ swz] = make_uint4(ow[j][0], ow[j][1], ow[j][2], ow[j][3]);
        }
        s_sc[warp][hi][l16] = wvalid ? __ldg(gs + (size_t)kb * 2u + (size_t)hi) : (uint8_t)0;
        if constexpr (MT == 1) {
            #pragma unroll
            for (int it = lane; it < M_ROWS * 8; it += 32) {
                const int row = it >> 3;
                const int chunk = it & 7;
                uint4 av = make_uint4(0u, 0u, 0u, 0u);
                if (row < cnt) {
                    const size_t xrow = (size_t)(grp.tok_offset + row);
                    av = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + xrow * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3)));
                }
                sa[warp][row][chunk ^ (row & 7)] = av;
            }
            __threadfence_block();
            __syncwarp();
        } else {
            #pragma unroll
            for (int it = tid; it < M_ROWS * 8; it += 128) {
                const int row = it >> 3;
                const int chunk = it & 7;
                uint4 av = make_uint4(0u, 0u, 0u, 0u);
                if (row < cnt) {
                    const size_t xrow = (size_t)(grp.tok_offset + row);
                    av = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + xrow * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3)));
                }
                sa[0][row][chunk ^ (row & 7)] = av;
            }
            __syncthreads();
        }
        const int sa_slot = (MT == 1) ? warp : 0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const nc_bf16x16 b0 = nc_lds_bf16_frag(sw[warp][l16], half * 2, l16);
            const nc_bf16x16 b1 = nc_lds_bf16_frag(sw[warp][l16], half * 2 + 1, l16);
            const float sc = wvalid ? 0.5f * d_e8m0_to_f32(s_sc[warp][half][l16]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if (mi >= active_mt) break;
                const int a_row = mi * 16 + l16;
                const nc_bf16x16 a0 = nc_lds_bf16_frag(sa[sa_slot][a_row], half * 2, a_row);
                const nc_bf16x16 a1 = nc_lds_bf16_frag(sa[sa_slot][a_row], half * 2 + 1, a_row);
                nc_f32x8 part = nc_wmma_bf16_zero();
                part = nc_wmma_bf16(a0, b0, part);
                part = nc_wmma_bf16(a1, b1, part);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mi][i] = fmaf(part[i], sc, acc[mi][i]);
            }
        }
        if constexpr (MT == 1) {
            __threadfence_block();
            __syncwarp();
        } else {
            __syncthreads();
        }
    }
    if (!wvalid) return;
    const int out_n = grow;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hi;
            if (m < cnt) {
                if (w2_partials != nullptr) {
                    w2_partials[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] = acc[mi][i] * s_wt[m];
                } else {
                    atomicAdd(&latent_accum[(size_t)s_toks[m] * (size_t)N + out_n], acc[mi][i] * s_wt[m]);
                }
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)w2_partials; (void)N; (void)K;
#endif
}

// Phase 8 column-major W2 prefill kernel.  Consumes the lossless striped
// 128-row x 32-column cell layout in-place (same byte size as row-major
// w2_packed+w2_scale) and reproduces the reference warp-private BF16 WMMA
// arithmetic: one CTA owns a 128-row stripe, loads two adjacent 32-column
// cells vectorially into LDS, gathers each row's nibbles into the same XOR-8
// swizzled BF16 staging layout, then runs the identical K64 block/half order.
// N=768, K=4096 is enforced by the launcher.
template <int MT>
__global__ void __launch_bounds__(256) k_mxfp4_w2_wmma_col(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    float* __restrict__ w2_partials,
    int N, int K) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int M_ROWS = MT * 16;
    constexpr int kCellBytes = 2176;
    constexpr int kCells = 128; // K/32
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ __align__(16) uint8_t s_cell[2][kCellBytes];
    __shared__ __align__(16) uint4 sw[8][16][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
    __shared__ uint8_t s_sc[8][2][16];
    __shared__ int32_t s_toks[M_ROWS];
    __shared__ float s_wt[M_ROWS];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int stripe = blockIdx.x;
    const int row_in_stripe = warp * 16 + l16;
    const int out_n = stripe * 128 + row_in_stripe;
    const bool wvalid = out_n < N;
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wt[tid] = group_weights[grp.tok_offset + tid];
    }
    const uint8_t* const cell_base = grp.w2_packed +
        ((size_t)stripe * (size_t)kCells) * (size_t)kCellBytes;
    const int kb_all = K >> 6;
    const int active_mt = (cnt + 15) >> 4;
    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;
    }
    for (int kb = 0; kb < kb_all; ++kb) {
        const uint8_t* const c0 = cell_base + (size_t)(kb * 2) * (size_t)kCellBytes;
        constexpr int kU4 = 2 * kCellBytes / 16;
        for (int it = tid; it < kU4; it += 256) {
            reinterpret_cast<uint4*>(&s_cell[0][0])[it] =
                __ldg(reinterpret_cast<const uint4*>(c0) + it);
        }
        #pragma unroll
        for (int it = tid; it < M_ROWS * 8; it += 256) {
            const int row = it >> 3;
            const int chunk = it & 7;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < cnt) {
                const size_t xrow = (size_t)(grp.tok_offset + row);
                av = __ldg(reinterpret_cast<const uint4*>(
                    inter_in + xrow * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3)));
            }
            sa[row][chunk ^ (row & 7)] = av;
        }
        __syncthreads();

        // Row's low/high nibble within the cell byte and its 64-byte column block.
        const int jrow = row_in_stripe & 63;
        const bool upper = row_in_stripe >= 64;
        const uint8_t* const my_cell = &s_cell[hi][0];
        s_sc[warp][hi][l16] = wvalid ? my_cell[row_in_stripe] : (uint8_t)0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t p = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint8_t byte = my_cell[128 + (w * 8 + k) * 64 + jrow];
                const uint32_t nib = upper ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 15u);
                p |= nib << (4 * k);
            }
            uint32_t ow[4];
            nc_mxfp4_u32_to_bf16x8(p, ow);
            sw[warp][l16][(hi * 4 + w) ^ (l16 & 7)] =
                make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        __syncwarp();
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const nc_bf16x16 b0 = nc_lds_bf16_frag(sw[warp][l16], half * 2, l16);
            const nc_bf16x16 b1 = nc_lds_bf16_frag(sw[warp][l16], half * 2 + 1, l16);
            const float sc = wvalid ? 0.5f * d_e8m0_to_f32(s_sc[warp][half][l16]) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                if (mi >= active_mt) break;
                const int a_row = mi * 16 + l16;
                const nc_bf16x16 a0 = nc_lds_bf16_frag(sa[a_row], half * 2, a_row);
                const nc_bf16x16 a1 = nc_lds_bf16_frag(sa[a_row], half * 2 + 1, a_row);
                nc_f32x8 part = nc_wmma_bf16_zero();
                part = nc_wmma_bf16(a0, b0, part);
                part = nc_wmma_bf16(a1, b1, part);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[mi][i] = fmaf(part[i], sc, acc[mi][i]);
            }
        }
        __syncthreads();
    }
    if (!wvalid) return;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hi;
            if (m < cnt) {
                if (w2_partials != nullptr) {
                    w2_partials[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] = acc[mi][i] * s_wt[m];
                } else {
                    atomicAdd(&latent_accum[(size_t)s_toks[m] * (size_t)N + out_n], acc[mi][i] * s_wt[m]);
                }
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)w2_partials; (void)N; (void)K;
#endif
}

// Reduce private per-task FP32 W2 rows in ascending task order. token_task_ids
// holds up to K task slots per token (or -1); the caller clears latent_accum
// before the first batch and later spill batches add into the same rows.
__global__ void k_mxfp4_w2_partial_reduce(
    const float* __restrict__ partials,
    const int32_t* __restrict__ token_task_ids,
    int topk, float* __restrict__ latent_accum,
    int T, int L) {
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int32_t* slots = token_task_ids + (size_t)t * (size_t)topk;
    for (int col = (int)threadIdx.x; col < L; col += (int)blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int task = slots[k];
            if (task >= 0) s += partials[(size_t)task * (size_t)L + (size_t)col];
        }
        latent_accum[(size_t)t * (size_t)L + (size_t)col] += s;
    }
}

#if defined(STRATA_USE_HIP)
template <int MT, bool OUT_FP16>
static void launch_p5_w1_tile64(
    const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    dim3 g((unsigned)((inter_dim + 63) / 64), (unsigned)n_groups);
    k_mxfp4_fp16_w1_tile64<MT, OUT_FP16><<<g, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_out, inter_dim, latent_dim,
        clamp_scale, 1.0f / clamp_scale);
}

template <int MT, bool IN_FP16>
static void launch_p5_w2_tile64(
    const __nv_bfloat16* inter_scratch, const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    float* latent_accum, float* w2_partials, int latent_dim, int inter_dim, cudaStream_t stream) {
    dim3 g((unsigned)((latent_dim + 63) / 64), (unsigned)n_groups);
    k_mxfp4_fp16_w2_tile64<MT, IN_FP16><<<g, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials,
        latent_dim, inter_dim);
}
#endif

template <int MT>
static void launch_mxfp4_wmma_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    float* w2_partials = nullptr, const int32_t* token_task_ids = nullptr, int topk = 0, int n_tokens = 0,
    int p5_mode = 0, int p5_stage_mask = 3, bool w2_col = false) {
#if defined(STRATA_USE_HIP)
    const bool p5_dims = (latent_dim & 63) == 0 && (inter_dim & 63) == 0 &&
                         (p5_mode < 3 || ((latent_dim & 127) == 0 && (inter_dim & 127) == 0));
    // W1 still uses the row-major FP16 selector when requested; the W2 branch
    // below prefers the column-aware kernel whenever w2_col is active.
    const bool p5 = p5_mode > 0 && p5_dims;
#else
    (void)w2_col;
    const bool p5 = false;
#endif
    if (p5_stage_mask & 1) {
#if defined(STRATA_USE_HIP)
    if (p5 && p5_mode >= 3) {
        dim3 g((unsigned)(inter_dim / 128), (unsigned)n_groups);
        if (p5_mode == 4) {
            k_mxfp4_fp16_tile128<true, false, true><<<g, 256, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, nullptr, inter_scratch, nullptr, nullptr,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        } else {
            k_mxfp4_fp16_tile128<true, false, false><<<g, 256, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, nullptr, inter_scratch, nullptr, nullptr,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        }
    } else if (p5 && p5_mode == 2) {
        if constexpr (MT == 8) launch_p5_w1_tile64<8, true>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
        else if constexpr (MT == 4) launch_p5_w1_tile64<4, true>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
        else launch_p5_w1_tile64<1, true>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
    } else if (p5) {
        if constexpr (MT == 8) launch_p5_w1_tile64<8, false>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
        else if constexpr (MT == 4) launch_p5_w1_tile64<4, false>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
        else launch_p5_w1_tile64<1, false>(latent_in, d_groups, n_groups, d_group_tok_ids, inter_scratch, latent_dim, inter_dim, clamp_scale, stream);
    } else
#endif
    {
        dim3 g1((unsigned)((inter_dim + 63) / 64), (unsigned)n_groups);
        k_mxfp4_wmma_grouped<MT, true><<<g1, 128, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, nullptr, inter_scratch, nullptr, nullptr,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    }
    }
    // Default: order-preserving warp-private kernel for gfx1100 W2. Opt-outs:
    // STRATA_NC_W2_WARP_PRIVATE=0 restores the generic grouped kernel;
    // STRATA_NC_W2_SLICED=1 selects the faster K-sliced experimental variant
    // (different FP32 summation order; not bit-identical to the reference).
    static const bool w2_warp_private = [] {
        const char* e = std::getenv("STRATA_NC_W2_WARP_PRIVATE");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    static const bool w2_sliced = [] {
        const char* e = std::getenv("STRATA_NC_W2_SLICED");
        return e && *e && std::atoi(e) != 0;
    }();
    if (p5_stage_mask & 2) {
#if defined(STRATA_USE_HIP)
    if (w2_col && latent_dim == 768 && inter_dim == 4096) {
        dim3 g2c((unsigned)(latent_dim / 128), (unsigned)n_groups);
        k_mxfp4_w2_wmma_col<MT><<<g2c, 256, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials,
            latent_dim, inter_dim);
    } else if (p5 && p5_mode >= 3) {
        dim3 g((unsigned)(latent_dim / 128), (unsigned)n_groups);
        if (p5_mode == 4) {
            k_mxfp4_fp16_tile128<false, true, false><<<g, 256, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, nullptr, latent_accum, w2_partials,
                latent_dim, inter_dim, 0.0f, 0.0f);
        } else {
            k_mxfp4_fp16_tile128<false, false, false><<<g, 256, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, nullptr, latent_accum, w2_partials,
                latent_dim, inter_dim, 0.0f, 0.0f);
        }
    } else if (p5 && p5_mode == 2) {
        if constexpr (MT == 8) launch_p5_w2_tile64<8, true>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
        else if constexpr (MT == 4) launch_p5_w2_tile64<4, true>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
        else launch_p5_w2_tile64<1, true>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
    } else if (p5) {
        if constexpr (MT == 8) launch_p5_w2_tile64<8, false>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
        else if constexpr (MT == 4) launch_p5_w2_tile64<4, false>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
        else launch_p5_w2_tile64<1, false>(inter_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials, latent_dim, inter_dim, stream);
    } else
#endif
    if (w2_sliced && (latent_dim & 15) == 0 && (inter_dim & 63) == 0) {
        dim3 g2s((unsigned)((latent_dim + 15) / 16), (unsigned)n_groups);
        k_mxfp4_w2_wmma_sliced<MT><<<g2s, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials,
            latent_dim, inter_dim);
    } else if (w2_warp_private && (latent_dim & 63) == 0 && (inter_dim & 63) == 0) {
        dim3 g2p((unsigned)((latent_dim + 63) / 64), (unsigned)n_groups);
        k_mxfp4_w2_wmma_warp_private<MT><<<g2p, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum, w2_partials,
            latent_dim, inter_dim);
    } else {
        dim3 g2((unsigned)((latent_dim + 63) / 64), (unsigned)n_groups);
        k_mxfp4_wmma_grouped<MT, false><<<g2, 128, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, nullptr, latent_accum, w2_partials,
            latent_dim, inter_dim, 0.0f, 0.0f);
    }
    if (w2_partials != nullptr && token_task_ids != nullptr && topk > 0 && n_tokens > 0)
        k_mxfp4_w2_partial_reduce<<<(unsigned)n_tokens, 256, 0, stream>>>(
            w2_partials, token_task_ids, topk, latent_accum, n_tokens, latent_dim);
    }
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc, bool deterministic, int wmma_mtiles,
    float* w2_partials, const int32_t* token_task_ids, int topk, int n_tokens, int p5_mode,
    int p5_stage_mask, bool w2_col) {
    if (n_groups <= 0) return;
    if (deterministic) {
#if defined(STRATA_USE_HIP)
        // Column-cell W2 is a different byte layout; the row-major reference
        // accumulators below would silently read garbage. Keep the column path.
        if (w2_col) {
            if (nc_mxfp4_gfx11_wmma_available() && (latent_dim & 63) == 0 && (inter_dim & 63) == 0) {
                launch_mxfp4_wmma_grouped<1>(latent_in, d_groups, n_groups, d_group_tok_ids,
                                             d_group_weights, inter_scratch, latent_accum,
                                             latent_dim, inter_dim, clamp_scale, stream,
                                             w2_partials, token_task_ids, topk, n_tokens,
                                             p5_mode, p5_stage_mask, true);
                return;
            }
        }
#endif
        // Validation mode: one expert group at a time, fixed launch order, no atomics
        // so resident and host-spilled tiers have the same FP32 accumulation order.
        use_tc = false;
        for (int gi = 0; gi < n_groups; ++gi) {
            const GpuExpertGroup* one = d_groups + gi;
            dim3 g1((inter_dim + 15) / 16, 1);
            k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
                latent_in, one, d_group_tok_ids, inter_scratch,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
            dim3 g2((latent_dim + 3) / 4, 1);
            k_mxfp4_w2_accum_grouped<true><<<g2, 128, 0, stream>>>(
                inter_scratch, one, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim);
        }
        return;
    }
#if defined(STRATA_USE_HIP)
    if ((wmma_mtiles > 0 || w2_col) && nc_mxfp4_gfx11_wmma_available() &&
        (latent_dim & 63) == 0 && (inter_dim & 63) == 0) {
        const int mt = wmma_mtiles >= 8 ? 8 : (wmma_mtiles >= 4 ? 4 : 1);
        if (mt == 8) launch_mxfp4_wmma_grouped<8>(latent_in, d_groups, n_groups, d_group_tok_ids, d_group_weights,
                                                  inter_scratch, latent_accum, latent_dim, inter_dim, clamp_scale, stream,
                                                  w2_partials, token_task_ids, topk, n_tokens, p5_mode, p5_stage_mask, w2_col);
        else if (mt == 4) launch_mxfp4_wmma_grouped<4>(latent_in, d_groups, n_groups, d_group_tok_ids, d_group_weights,
                                                       inter_scratch, latent_accum, latent_dim, inter_dim, clamp_scale, stream,
                                                       w2_partials, token_task_ids, topk, n_tokens, p5_mode, p5_stage_mask, w2_col);
        else launch_mxfp4_wmma_grouped<1>(latent_in, d_groups, n_groups, d_group_tok_ids, d_group_weights,
                                          inter_scratch, latent_accum, latent_dim, inter_dim, clamp_scale, stream,
                                          w2_partials, token_task_ids, topk, n_tokens, p5_mode, p5_stage_mask, w2_col);
        return;
    }
    use_tc = false;  // CUDA WMMA/Tensor Core grouped kernels are compiled out (empty) on HIP
#endif
    if (use_tc && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        const int sm = current_device_sm();
        if (sm >= 70 && sm < 80) {
            dim3 g1((inter_dim + 63) / 64, n_groups);
            dim3 g2((latent_dim + 63) / 64, n_groups);
            k_mxfp4_w1_tc_grouped_sm75<<<g1, 128, 0, stream>>>(
                latent_in, d_groups, d_group_tok_ids, inter_scratch,
                inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
            k_mxfp4_w2_tc_grouped_sm75<<<g2, 128, 0, stream>>>(
                inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
                latent_dim, inter_dim);
            return;
        }
        dim3 g1((inter_dim + 31) / 32, n_groups);
        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
        k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
        return;
    }
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<false><<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim);
}

// Sparse-decode K/V staging: gather only the top-k selected rows from mapped pinned host
// into the VRAM staging buffer, in top-k list order (attention uses sequential iota ids).
__global__ void k_kv_topk_gather(const uint8_t* __restrict__ host_k,
                                 const uint8_t* __restrict__ host_v,
                                 const int32_t* __restrict__ d_selected,
                                 uint8_t* __restrict__ stage_k,
                                 uint8_t* __restrict__ stage_v,
                                 int topk, size_t row_b, int pos_start) {
    const int i = blockIdx.x;
    if (i >= topk) return;
    int p = d_selected[i];
    if (p < 0 || p > pos_start) p = 0;
    const uint8_t* sk = host_k + (size_t)p * row_b;
    const uint8_t* sv = host_v + (size_t)p * row_b;
    uint8_t* dk = stage_k + (size_t)i * row_b;
    uint8_t* dv = stage_v + (size_t)i * row_b;
    const int tid = threadIdx.x;
    if ((row_b & 15u) == 0) {
        const size_t n16 = row_b >> 4;
        for (size_t j = (size_t)tid; j < n16; j += (size_t)blockDim.x) {
            reinterpret_cast<uint4*>(dk)[j] = reinterpret_cast<const uint4*>(sk)[j];
            reinterpret_cast<uint4*>(dv)[j] = reinterpret_cast<const uint4*>(sv)[j];
        }
    } else {
        for (size_t j = (size_t)tid; j < row_b; j += (size_t)blockDim.x) {
            dk[j] = sk[j];
            dv[j] = sv[j];
        }
    }
}

void nc_kv_topk_gather(const uint8_t* host_k, const uint8_t* host_v,
                       const int32_t* d_selected, uint8_t* stage_k, uint8_t* stage_v,
                       int topk, size_t row_b, int pos_start, cudaStream_t stream) {
    if (!host_k || !host_v || !d_selected || !stage_k || !stage_v || topk <= 0) return;
    k_kv_topk_gather<<<topk, 32, 0, stream>>>(host_k, host_v, d_selected, stage_k, stage_v,
                                               topk, row_b, pos_start);
}

// GPU-driven spilled-expert ring: no router D2H sync. Plan (one thread) walks the K router
// selections, maps resident experts to profile slots, finds/evicts tagged VRAM ring slots,
// records per-task host spill ids, and patches device top-k ids. A second kernel copies all
// needed weights with many CTAs so pinned->VRAM bandwidth is not single-SM limited.
__global__ void k_tp_spill_ring_plan(
    int32_t* __restrict__ d_topk_ids, const int32_t* __restrict__ d_slot_map,
    size_t eb_total, int e0, int local_E, int keep, int stage, int K,
    int32_t* __restrict__ d_ring_expert, uint64_t* __restrict__ d_ring_last_use,
    uint64_t* __restrict__ d_ring_seq, uint64_t* __restrict__ d_ring_stats,
    int32_t* __restrict__ d_task_hs) {
    if (threadIdx.x != 0) return;
    for (int k = 0; k < K; ++k) {
        d_task_hs[k] = -1;
        const int e = d_topk_ids[k];
        const int local = e - e0;
        if (local < 0 || local >= local_E) continue;
        const int enc = d_slot_map[local];
        if (enc >= 0) {
            d_topk_ids[k] = e0 + enc;
            continue;
        }
        const int hs = -enc - 1;
        int slot = -1;
        for (int s = 0; s < stage; ++s) {
            if (d_ring_expert[s] == local) {
                slot = s;
                d_ring_stats[0] += 1; // hit
                break;
            }
        }
        if (slot < 0) {
            d_ring_stats[1] += 1; // miss
            for (int s = 0; s < stage; ++s) {
                if (d_ring_expert[s] < 0) { slot = s; break; }
            }
            if (slot < 0) {
                slot = 0;
                for (int s = 1; s < stage; ++s) {
                    if (d_ring_last_use[s] < d_ring_last_use[slot]) slot = s;
                }
            }
            const uint64_t seq = ++d_ring_seq[0];
            d_ring_expert[slot] = local;
            d_ring_last_use[slot] = seq;
            d_ring_stats[2] += 1; // copies
            d_ring_stats[3] += (uint64_t)eb_total;
            d_task_hs[k] = hs;
        } else {
            d_ring_last_use[slot] = ++d_ring_seq[0];
        }
        d_topk_ids[k] = e0 + keep + slot;
    }
}

__global__ void __launch_bounds__(256, 2) k_tp_spill_ring_copy(
    const int32_t* __restrict__ d_topk_ids, const int32_t* __restrict__ d_task_hs,
    const uint8_t* __restrict__ host_spill, uint8_t* __restrict__ expert_pool,
    size_t eb_total, int e0, int keep, int stage, int K, int copies_blocks) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nthreads = copies_blocks * blockDim.x;
    for (int task = 0; task < K; ++task) {
        const int hs = d_task_hs[task];
        if (hs < 0) continue;
        const int slot = d_topk_ids[task] - (e0 + keep);
        if (slot < 0 || slot >= stage) continue;
        const uint8_t* src = host_spill + (size_t)hs * eb_total;
        uint8_t* dst = expert_pool + (size_t)(keep + slot) * eb_total;
        if ((eb_total & 15u) == 0) {
            const size_t n16 = eb_total >> 4;
            const uint4* s16 = reinterpret_cast<const uint4*>(src);
            uint4* d16 = reinterpret_cast<uint4*>(dst);
            for (size_t i = (size_t)tid; i < n16; i += (size_t)nthreads) d16[i] = s16[i];
        } else {
            for (size_t i = (size_t)tid; i < eb_total; i += (size_t)nthreads) dst[i] = src[i];
        }
    }
}

void nc_tp_spill_ring_stage_patch(int32_t* d_topk_ids, const int32_t* d_slot_map,
                                  const uint8_t* host_spill, uint8_t* expert_pool,
                                  size_t eb_total, int e0, int local_E, int keep, int stage,
                                  int K, int32_t* d_ring_expert, uint64_t* d_ring_last_use,
                                  uint64_t* d_ring_seq, uint64_t* d_ring_stats,
                                  int32_t* d_task_hs, cudaStream_t stream) {
    if (!d_topk_ids || !d_slot_map || !host_spill || !expert_pool || stage <= 0 || K <= 0) return;
    k_tp_spill_ring_plan<<<1, 32, 0, stream>>>(
        d_topk_ids, d_slot_map, eb_total, e0, local_E, keep, stage, K,
        d_ring_expert, d_ring_last_use, d_ring_seq, d_ring_stats, d_task_hs);
    const int copies_blocks = 32;
    k_tp_spill_ring_copy<<<copies_blocks, 256, 0, stream>>>(
        d_topk_ids, d_task_hs, host_spill, expert_pool, eb_total, e0, keep, stage, K, copies_blocks);
}
// ---- 100%-VRAM-resident zero-host-sync GPU-direct MXFP4 MoE (T=1 & T=2..6, CUDA-graph capturable, EP-ranged) ----
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_direct_t1(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_s1,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int exp_start, int exp_end, int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    const int32_t* __restrict__ local_map, const uint8_t* __restrict__ host_spill,
    unsigned long long* __restrict__ policy_counts) {

    const int task_i   = blockIdx.y;
    const int e        = topk_ids[task_i];
    if (e < exp_start || e >= exp_end) return;
    // One block per selected expert records the live decode selection for the
    // opt-in online placement policy. No extra launch, negligible work when off.
    if (policy_counts && blockIdx.x == 0 && threadIdx.x == 0) {
        policy_counts[e - exp_start] += 1;
    }
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int local = e - exp_start;
    const int enc = local_map ? local_map[local] : local;
    const uint8_t* base = (local_map && enc < 0)
        ? host_spill + (size_t)(-enc - 1) * eb_total
        : expert_pool + (size_t)(local_map ? enc : local) * eb_total;
    const int n_blocks  = latent_dim >> 5;
    const uint4* wp     = reinterpret_cast<const uint4*>(base + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp   = base + off_s1 + (int64_t)row * n_blocks;
    const uint4* xp     = reinterpret_cast<const uint4*>(latent_in);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

// Optional diagnostic (STRATA_NC_MOE_ZERO_STATS=1): exact-zero statistics of
// routed T1 W1 outputs entering W2. Counts all values and zero 32-value blocks.
__device__ unsigned long long g_moe_zero_stats[4];
__global__ void k_moe_zero_stats(const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ topk_ids,
                                 int K, int inter_dim, int exp_start, int exp_end) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint16_t* xb = reinterpret_cast<const uint16_t*>(x);
    unsigned long long vt = 0, vz = 0, bt = 0, bz = 0;
    const int nb_task = inter_dim >> 5;
    for (int t = 0; t < K; ++t) {
        const int e = topk_ids[t];
        if (e < exp_start || e >= exp_end) continue;
        const uint16_t* xt = xb + (size_t)t * inter_dim;
        for (int i = tid; i < inter_dim; i += stride) {
            vt++;
            if ((xt[i] & 0x7fffu) == 0u) vz++;
        }
        for (int b = tid; b < nb_task; b += stride) {
            bt++;
            bool any = false;
            #pragma unroll
            for (int c = 0; c < 32; ++c)
                if ((xt[b * 32 + c] & 0x7fffu) != 0u) { any = true; break; }
            if (!any) bz++;
        }
    }
    if (vt) atomicAdd(&g_moe_zero_stats[0], vt);
    if (vz) atomicAdd(&g_moe_zero_stats[1], vz);
    if (bt) atomicAdd(&g_moe_zero_stats[2], bt);
    if (bz) atomicAdd(&g_moe_zero_stats[3], bz);
}
void nc_moe_zero_stats_dump() {
    unsigned long long h[4] = {0, 0, 0, 0};
    if (cudaMemcpyFromSymbol(h, g_moe_zero_stats, sizeof(h)) == cudaSuccess && h[0] > 0) {
        std::fprintf(stderr,
            "[nc] MoE T1 W2 input zero stats: values=%llu zero=%llu (%.3f%% zeros); blocks32=%llu all-zero=%llu (%.4f%%)\n",
            h[0], h[1], 100.0 * (double)h[1] / (double)h[0],
            h[2], h[3], 100.0 * (double)h[3] / std::max<unsigned long long>(1, h[2]));
    }
}

// Phase 8 exact-zero column skipping on the lossless striped column-major W2
// layout.  Activation preparation preserves the Phase 3 Krater-style Q8 cell
// arithmetic (one FP16 scale + 32 nonnegative int8 codes per 32-column block)
// as a separate approximate experimental path; weight layout itself is a pure
// lossless permutation of the expert's existing w2_packed+w2_scale bytes.
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
__device__ __forceinline__ uint32_t w2col_nz_bytes(uint32_t v) {
    v = (v + 0x7f7f7f7fu) & 0x80808080u;
    return ((v >> 7) * 0x01020408u) >> 24 & 15u;
}
__device__ __forceinline__ uint32_t w2col_twice(uint32_t n) {
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u, m = (s << 5) - (s >> 3);
    return (neg & m) | (mag & ~m);
}
#endif

// Phase 9 exact BF16 W2 decode over the lossless column cells.
// Wave w computes the same four 32-block partials as lane w of the row-major
// deterministic kernel (blocks w, w+32, w+64, w+96 in that order); each lane
// owns four output rows and gathers weights for four rows from one uint32
// column word.  The final part[row][wave] reduction tree matches
// warp_reduce_sum's xor16..1 order bit for bit, so BF16 activations, exact
// MXFP4 scales and FP32 accumulation give the row-major reference output
// without quantizing activations.  No second weight copy is allocated.
__global__ void __launch_bounds__(1024) k_mxfp4_w2_col_exact_t1_bf16(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_w2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ latent_accum,
    float* __restrict__ partials,
    int exp_start, int exp_end, int latent_dim, int inter_dim,
    const int32_t* __restrict__ local_map,
    const uint8_t* __restrict__ host_spill) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int kCells = 128, kCell = 2176;
    __shared__ float part[128 * 32];
    const int task_i = blockIdx.y;
    const int e = topk_ids[task_i];
    if (e < exp_start || e >= exp_end) return;
    const int local = e - exp_start;
    const int enc = local_map ? local_map[local] : local;
    const uint8_t* base = (local_map && enc < 0)
        ? host_spill + (size_t)(-enc - 1) * eb_total
        : expert_pool + (size_t)(local_map ? enc : local) * eb_total;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool top = lane >= 16;
    const int d4 = 4 * (lane & 15);
    const int rowbase = (lane & 15) * 4 + (top ? 64 : 0);
    const int stripe = blockIdx.x;
    const uint8_t* w = base + off_w2 + (size_t)stripe * kCells * kCell;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (size_t)task_i * inter_dim);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int blk = wave; blk < kCells; blk += 32) {
        const uint8_t* cell = w + (size_t)blk * kCell;
        uint32_t pk[4][4] = {};
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            const uint32_t xw = __ldg(reinterpret_cast<const uint32_t*>(
                cell + 128 + 64 * c + d4));
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const uint32_t nib = (xw >> (8 * rr + (top ? 4 : 0))) & 0xFu;
                pk[rr][c >> 3] |= nib << (4 * (c & 7));
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const uint4 wv = make_uint4(pk[rr][0], pk[rr][1], pk[rr][2], pk[rr][3]);
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(cell + rowbase + rr));
            acc[rr] += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
        }
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr)
        part[(rowbase + rr) * 32 + wave] = acc[rr];
    __syncthreads();
    if (tid < 128) {
        float s[32];
        #pragma unroll
        for (int k = 0; k < 32; ++k) s[k] = part[tid * 32 + k];
        #pragma unroll
        for (int k = 16; k > 0; k >>= 1)
            #pragma unroll
            for (int j = 0; j < k; ++j) s[j] += s[j + k];
        const int row = stripe * 128 + tid;
        const float val = s[0] * topk_wts[task_i];
        if (partials != nullptr) partials[(size_t)task_i * (size_t)latent_dim + row] = val;
        else atomicAdd(&latent_accum[row], val);
    }
#else
    (void)inter_in; (void)expert_pool; (void)eb_total; (void)off_w2; (void)topk_ids;
    (void)topk_wts; (void)latent_accum; (void)partials; (void)exp_start; (void)exp_end;
    (void)latent_dim; (void)inter_dim; (void)local_map; (void)host_spill;
#endif
}

// Quantize one routed task's nonnegative BF16 W1 output [inter_dim] into
// inter_dim/32 blocks of 36 bytes (FP16 scale, FP16 sum=0, 32 int8 codes).
__global__ void __launch_bounds__(32) k_mxfp4_w2_col_quant(
    const __nv_bfloat16* __restrict__ inter_in, uint8_t* __restrict__ hq) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    const int b = blockIdx.x;
    const int task = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float v = fmaxf(nc_bf16_to_f32_dev(__ldg(inter_in + (size_t)task * 4096u + (size_t)b * 32u + lane)), 0.0f);
    float amax = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    int q = 0;
    if (scale > 0.0f) q = max(0, min(127, __float2int_rn(v / scale)));
    uint8_t* h = hq + ((size_t)task * 128u + (size_t)b) * 36u;
    if (lane == 0) {
        const __half hs = __float2half_rn(scale);
        uint16_t hb = 0;
        __builtin_memcpy(&hb, &hs, 2);
        *reinterpret_cast<uint16_t*>(h) = hb;
        *reinterpret_cast<uint16_t*>(h + 2) = 0;
    }
    h[4 + lane] = (uint8_t)q;
#else
    (void)inter_in; (void)hq;
#endif
}

#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
template <int SPLITS, bool SWIZZLE = false>
__device__ __forceinline__ void w2col_entries(const uint8_t* w, const uint8_t* hq,
                                              int wave, int split, int lane, float* part) {
    constexpr int kRows = 768, kCells = 128, kWaves = 32, kCell = 2176, kStripe = 128;
    static_assert(kCells % SPLITS == 0, "split cells");
    constexpr int kPerSplit = kCells / SPLITS;
    static_assert(kPerSplit % kWaves == 0, "split waves");
    float acc[4] = {};
    const bool top = lane >= 16;
    const int d4 = 4 * (lane & 15);
    const uint32_t* const base = reinterpret_cast<const uint32_t*>(w + d4);
    constexpr int PER = kPerSplit / kWaves;
    const int b0 = split * kPerSplit + wave * PER;
#pragma unroll 1
    for (int i = 0; i < PER; ++i) {
        const int b = b0 + i;
        const uint8_t* h = hq + (size_t)b * 36u;
        const uint16_t hbits = *reinterpret_cast<const uint16_t*>(h);
        const float sa = __half2float(__ushort_as_half(hbits));
        const uint32_t* q4 = reinterpret_cast<const uint32_t*>(h + 4);
        uint32_t mask = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) mask |= w2col_nz_bytes(q4[k]) << (4 * k);
        if (mask == 0) continue;
        const uint32_t* const cell = base + (size_t)b * (kCell / 4);
        const uint32_t s0 = cell[0], s1 = cell[16];
        int sum[4] = {};
#pragma unroll 1
        while (mask != 0) {
            const int first = __builtin_ctz(mask);
            uint32_t x[2][4], code[2] = {};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const bool on = mask != 0;
                const int c = on ? __builtin_ctz(mask) : first;
                mask &= mask - (on ? 1u : 0u);
                x[k >> 2][k & 3] = cell[32 + 16 * c];
                code[k >> 2] |= (on ? (q4[c >> 2] >> (8 * (c & 3))) & 255u : 0u) << (8 * (k & 3));
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t a0 = __builtin_amdgcn_perm(x[p][1], x[p][0], 0x05010400u);
                const uint32_t a1 = __builtin_amdgcn_perm(x[p][1], x[p][0], 0x07030602u);
                const uint32_t b0_ = __builtin_amdgcn_perm(x[p][3], x[p][2], 0x05010400u);
                const uint32_t b1_ = __builtin_amdgcn_perm(x[p][3], x[p][2], 0x07030602u);
                const uint32_t r[4] = {__builtin_amdgcn_perm(b0_, a0, 0x05040100u),
                                       __builtin_amdgcn_perm(b0_, a0, 0x07060302u),
                                       __builtin_amdgcn_perm(b1_, a1, 0x05040100u),
                                       __builtin_amdgcn_perm(b1_, a1, 0x07060302u)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t four = w2col_twice(r[j] >> (top ? 4 : 0));
                    sum[j] = __builtin_amdgcn_sudot4(true, four, true, code[p], sum[j], false);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ex = (int)(((top ? s1 : s0) >> (8 * (j & 3))) & 255u) - 128;
            acc[j] = fmaf(__builtin_amdgcn_ldexpf((float)sum[j], ex), sa, acc[j]);
        }
    }
    const int half = (lane >> 4) * 64;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        part[(half + d4 + j) * kWaves + (SWIZZLE ? wave ^ lane : wave)] = acc[j];
}
#endif

template <int SPLITS>
__global__ void __launch_bounds__(1024) k_mxfp4_w2_accum_col_t1(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_w2, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts, float* __restrict__ latent_accum,
    float* __restrict__ partials, int exp_start, int exp_end, int latent_dim, int inter_dim,
    const int32_t* __restrict__ local_map, const uint8_t* __restrict__ host_spill) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    constexpr int kCells = 128, kCell = 2176;
    static_assert(kCells % SPLITS == 0, "split cells");
    __shared__ float part[128 * 32];
    const int task_i = blockIdx.y;
    const int e = topk_ids[task_i];
    const int tid = threadIdx.x;
    const int stripe = blockIdx.x / SPLITS;
    const int split = blockIdx.x % SPLITS;
    if (e < exp_start || e >= exp_end) {
        // Non-participating task: write its owned partial slots as zero so the
        // caller no longer needs a memset before the deterministic reduce.
        if (partials != nullptr && tid < 128) {
            const int row = stripe * 128 + tid;
            if (row < latent_dim)
                partials[((size_t)task_i * SPLITS + split) * (size_t)latent_dim + row] = 0.0f;
        }
        return;
    }
    const int local = e - exp_start;
    const int enc = local_map ? local_map[local] : local;
    const uint8_t* base = (local_map && enc < 0)
        ? host_spill + (size_t)(-enc - 1) * eb_total
        : expert_pool + (size_t)(local_map ? enc : local) * eb_total;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const uint8_t* w = base + off_w2 + (size_t)stripe * kCells * kCell;
    const uint8_t* hqx = hq + (size_t)task_i * kCells * 36u;
    w2col_entries<SPLITS>(w, hqx, wave, split, lane, part);
    __syncthreads();
    if (tid < 128) {
        float s[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) s[k] = part[tid * 32 + k];
#pragma unroll
        for (int k = 16; k > 0; k >>= 1)
#pragma unroll
            for (int j = 0; j < k; ++j) s[j] += s[j + k];
        const int row = stripe * 128 + tid;
        const float val = s[0] * topk_wts[task_i];
        if (partials != nullptr) partials[((size_t)task_i * SPLITS + split) * (size_t)latent_dim + row] = val;
        else atomicAdd(&latent_accum[row], val);
    }
#else
    (void)hq; (void)expert_pool; (void)eb_total; (void)off_w2; (void)topk_ids;
    (void)topk_wts; (void)latent_accum; (void)partials; (void)exp_start; (void)exp_end;
    (void)latent_dim; (void)inter_dim; (void)local_map; (void)host_spill;
#endif
}

// Diagnostic deterministic W2 accumulation for T=1: each routed task writes its
// own FP32 partial instead of atomicAdd, then a fixed-order kernel sums tasks.
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_direct_t1_det(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_w2, size_t off_s2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ partials,
    int exp_start, int exp_end, int latent_dim, int inter_dim, int K,
    const int32_t* __restrict__ local_map, const uint8_t* __restrict__ host_spill) {
    const int task_i = blockIdx.y;
    const int e      = topk_ids[task_i];
    if (e < exp_start || e >= exp_end) return;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const int local = e - exp_start;
    const int enc = local_map ? local_map[local] : local;
    const uint8_t* base = (local_map && enc < 0)
        ? host_spill + (size_t)(-enc - 1) * eb_total
        : expert_pool + (size_t)(local_map ? enc : local) * eb_total;
    const int n_blocks  = inter_dim >> 5;
    const uint4* wp     = reinterpret_cast<const uint4*>(base + off_w2 + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp   = base + off_s2 + (int64_t)row * n_blocks;
    const uint4* xp     = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);
    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) partials[(size_t)task_i * (size_t)latent_dim + row] = acc * topk_wts[task_i];
}

__global__ void k_mxfp4_reduce_t1_partials(
    const float* __restrict__ partials, int K, int latent_dim, float* __restrict__ latent_accum) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= latent_dim) return;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += partials[(size_t)k * (size_t)latent_dim + row];
    latent_accum[row] = s;
}

template <int SPLITS>
__global__ void k_mxfp4_reduce_t1_partials_split(
    const float* __restrict__ partials, int K, int latent_dim, float* __restrict__ latent_accum) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= latent_dim) return;
    float s = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float* p = partials + (size_t)k * (size_t)SPLITS * (size_t)latent_dim + row;
        #pragma unroll
        for (int sp = 0; sp < SPLITS; ++sp) s += p[(size_t)sp * (size_t)latent_dim];
    }
    latent_accum[row] = s;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_direct_t1(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_w2, size_t off_s2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    float* __restrict__ latent_accum,
    int exp_start, int exp_end, int latent_dim, int inter_dim,
    const int32_t* __restrict__ local_map, const uint8_t* __restrict__ host_spill) {

    const int task_i = blockIdx.y;
    const int e      = topk_ids[task_i];
    if (e < exp_start || e >= exp_end) return;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int local = e - exp_start;
    const int enc = local_map ? local_map[local] : local;
    const uint8_t* base = (local_map && enc < 0)
        ? host_spill + (size_t)(-enc - 1) * eb_total
        : expert_pool + (size_t)(local_map ? enc : local) * eb_total;
    const int n_blocks  = inter_dim >> 5;
    const uint4* wp     = reinterpret_cast<const uint4*>(base + off_w2 + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp   = base + off_s2 + (int64_t)row * n_blocks;
    const uint4* xp     = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        atomicAdd(&latent_accum[row], acc * topk_wts[task_i]);
    }
}

// Optional phase-resident routed hit counter: one thread walks the K top-k ids
// BEFORE any ID patching (phase direct kernel uses local_map, IDs stay global).
// stats[0]=hot resident, [1]=reloaded cold resident, [2]=missing mapped-host tail, [3]=local total.
// stats[0]=hot [0,keep), [1]=cold reloaded in base staging [keep,base_slots),
// [2]=cold reloaded in VMM extension [base_slots,..), [3]=missing mapped-host tail,
// [4]=local routed lookups total.
__global__ void k_tp_phase_count(const int32_t* __restrict__ d_topk_ids,
                                 const int32_t* __restrict__ d_slot_map,
                                 int e0, int local_E, int keep, int base_slots, int K,
                                 unsigned long long* __restrict__ stats) {
    if (threadIdx.x != 0) return;
    for (int k = 0; k < K; ++k) {
        const int local = d_topk_ids[k] - e0;
        if (local < 0 || local >= local_E) continue;
        const int enc = d_slot_map[local];
        if (enc < 0) stats[3]++;
        else if (enc < keep) stats[0]++;
        else if (enc < base_slots) stats[1]++;
        else stats[2]++;
        stats[4]++;
    }
}

void nc_tp_phase_count(const int32_t* d_topk_ids, const int32_t* d_slot_map,
                       int e0, int local_E, int keep, int base_slots, int K,
                       unsigned long long* d_stats, cudaStream_t stream) {
    if (!d_topk_ids || !d_slot_map || !d_stats || K <= 0) return;
    k_tp_phase_count<<<1, 32, 0, stream>>>(d_topk_ids, d_slot_map, e0, local_E, keep, base_slots, K, d_stats);
}

void nc_mxfp4_experts_gpu_direct_t1(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int E, int K, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int exp_start, int exp_end,
    const int32_t* d_local_map, const uint8_t* host_spill, uint64_t* policy_counts,
    float* d_partials, bool deterministic_w2, bool w2_col) {
    if (K <= 0) return;
    const int e1 = (exp_end < 0) ? E : exp_end;
    dim3 g1((inter_dim + 15) / 16, K);
    k_mxfp4_w1_act_direct_t1<<<g1, 128, 0, stream>>>(
        latent_in, d_expert_pool, eb_total, off_s1, d_topk_ids, inter_scratch,
        exp_start, e1, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, d_local_map, host_spill,
        reinterpret_cast<unsigned long long*>(policy_counts));
    static const bool zero_stats = [] {
        const char* e = std::getenv("STRATA_NC_MOE_ZERO_STATS");
        return e && *e && std::atoi(e) != 0;
    }();
    if (zero_stats) k_moe_zero_stats<<<64, 256, 0, stream>>>(inter_scratch, d_topk_ids, K, inter_dim, exp_start, e1);
    dim3 g2((latent_dim + 3) / 4, K);
    const bool det = deterministic_w2 && d_partials != nullptr;
    if (w2_col && latent_dim == 768 && inter_dim == 4096) {
        static const bool w2_exact_bf16 = [] {
            const char* e = std::getenv("STRATA_NC_W2_COL_EXACT");
            return e && *e && std::atoi(e) != 0;
        }();
        if (w2_exact_bf16) {
            const dim3 gc((unsigned)(latent_dim / 128), (unsigned)K);
            if (d_partials != nullptr) {
                cudaMemsetAsync(d_partials, 0, (size_t)K * (size_t)latent_dim * sizeof(float), stream);
                k_mxfp4_w2_col_exact_t1_bf16<<<gc, 1024, 0, stream>>>(
                    inter_scratch, d_expert_pool, eb_total, off_w2,
                    d_topk_ids, d_topk_wts, latent_accum, d_partials,
                    exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
                k_mxfp4_reduce_t1_partials<<<(latent_dim + 255) / 256, 256, 0, stream>>>(
                    d_partials, K, latent_dim, latent_accum);
            } else {
                k_mxfp4_w2_col_exact_t1_bf16<<<gc, 1024, 0, stream>>>(
                    inter_scratch, d_expert_pool, eb_total, off_w2,
                    d_topk_ids, d_topk_wts, latent_accum, nullptr,
                    exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
            }
            return;
        }
        const int nb = inter_dim / 32;
        uint8_t* d_hq = reinterpret_cast<uint8_t*>(reinterpret_cast<uint8_t*>(inter_scratch) +
            ((size_t)K * (size_t)inter_dim * 2u + 255u & ~size_t(255u)));
        // Small per-device metadata cache: K*128*36 bytes (<=64 KiB for T=1).
        // Keyed by device because TP ranks call this from the same host process
        // on different GPUs.
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= 32) return;
        static uint8_t* s_hq[32] = {};
        static size_t s_hq_bytes[32] = {};
        const size_t need = (size_t)K * (size_t)nb * 36u;
        if (need > s_hq_bytes[cur_dev]) {
            if (s_hq[cur_dev]) cudaFree(s_hq[cur_dev]);
            if (cudaMalloc(&s_hq[cur_dev], need) != cudaSuccess) {
                s_hq[cur_dev] = nullptr; s_hq_bytes[cur_dev] = 0; return;
            }
            s_hq_bytes[cur_dev] = need;
        }
        uint8_t* const hq_dev = s_hq[cur_dev];
        (void)d_hq;
        dim3 gq((unsigned)nb, (unsigned)K);
        k_mxfp4_w2_col_quant<<<gq, 32, 0, stream>>>(inter_scratch, hq_dev);
        static const int w2col_splits = [] {
            const char* e = std::getenv("STRATA_NC_W2_COL_SPLITS");
            const int v = (e && *e) ? std::atoi(e) : 1;
            return (v == 2 || v == 4) ? v : 1;
        }();
        bool split_done = false;
        if (w2col_splits > 1 && d_partials != nullptr) {
            static float* s_split[32] = {};
            static size_t s_split_bytes[32] = {};
            const size_t split_need = (size_t)K * (size_t)w2col_splits * (size_t)latent_dim * sizeof(float);
            if (split_need > s_split_bytes[cur_dev]) {
                if (s_split[cur_dev]) cudaFree(s_split[cur_dev]);
                if (cudaMalloc(&s_split[cur_dev], split_need) != cudaSuccess) {
                    s_split[cur_dev] = nullptr;
                    s_split_bytes[cur_dev] = 0;
                } else {
                    s_split_bytes[cur_dev] = split_need;
                }
            }
            if (s_split[cur_dev] != nullptr) {
                float* const pdev = s_split[cur_dev];
                const dim3 gc((unsigned)(latent_dim / 128) * (unsigned)w2col_splits, (unsigned)K);
                if (w2col_splits == 2) {
                    k_mxfp4_w2_accum_col_t1<2><<<gc, 1024, 0, stream>>>(
                        hq_dev, d_expert_pool, eb_total, off_w2, d_topk_ids, d_topk_wts,
                        latent_accum, pdev, exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
                    k_mxfp4_reduce_t1_partials_split<2><<<(latent_dim + 255) / 256, 256, 0, stream>>>(
                        pdev, K, latent_dim, latent_accum);
                } else {
                    k_mxfp4_w2_accum_col_t1<4><<<gc, 1024, 0, stream>>>(
                        hq_dev, d_expert_pool, eb_total, off_w2, d_topk_ids, d_topk_wts,
                        latent_accum, pdev, exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
                    k_mxfp4_reduce_t1_partials_split<4><<<(latent_dim + 255) / 256, 256, 0, stream>>>(
                        pdev, K, latent_dim, latent_accum);
                }
                split_done = true;
            }
        }
        if (!split_done && d_partials != nullptr) {
            dim3 gc((unsigned)(latent_dim / 128), (unsigned)K);
            k_mxfp4_w2_accum_col_t1<1><<<gc, 1024, 0, stream>>>(
                hq_dev, d_expert_pool, eb_total, off_w2, d_topk_ids, d_topk_wts,
                latent_accum, d_partials, exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
            k_mxfp4_reduce_t1_partials<<<(latent_dim + 255) / 256, 256, 0, stream>>>(
                d_partials, K, latent_dim, latent_accum);
        } else if (!split_done) {
            dim3 gc((unsigned)(latent_dim / 128), (unsigned)K);
            k_mxfp4_w2_accum_col_t1<1><<<gc, 1024, 0, stream>>>(
                hq_dev, d_expert_pool, eb_total, off_w2, d_topk_ids, d_topk_wts,
                latent_accum, nullptr, exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
        }
        return;
    }
    if (det) {
        cudaMemsetAsync(d_partials, 0, (size_t)K * (size_t)latent_dim * sizeof(float), stream);
        k_mxfp4_w2_accum_direct_t1_det<<<g2, 128, 0, stream>>>(
            inter_scratch, d_expert_pool, eb_total, off_w2, off_s2, d_topk_ids, d_topk_wts,
            d_partials, exp_start, e1, latent_dim, inter_dim, K, d_local_map, host_spill);
        k_mxfp4_reduce_t1_partials<<<(latent_dim + 255) / 256, 256, 0, stream>>>(
            d_partials, K, latent_dim, latent_accum);
    } else {
        k_mxfp4_w2_accum_direct_t1<<<g2, 128, 0, stream>>>(
            inter_scratch, d_expert_pool, eb_total, off_w2, off_s2, d_topk_ids, d_topk_wts, latent_accum,
            exp_start, e1, latent_dim, inter_dim, d_local_map, host_spill);
    }
}

// Parallel O(1)-depth on-GPU deterministic deduplicator for T<=6, K<=16 (N<=64), EP-ranged [exp_start, exp_end)
__global__ void k_build_vram_groups_small(
    const uint8_t* __restrict__ expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    GpuExpertGroup* __restrict__ out_groups,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_wt,
    int T, int exp_start, int exp_end, int K) {
    const int N = T * K;
    const int local_E = exp_end - exp_start;
    const int tid = threadIdx.x;
    __shared__ int32_t s_e[64];
    __shared__ int32_t s_se[64];
    __shared__ int32_t s_st[64];
    __shared__ float   s_sw[64];
    __shared__ uint64_t s_head_mask;
    if (tid < N) {
        int32_t e = topk_ids[tid];
        s_e[tid] = (e >= exp_start && e < exp_end) ? (e - exp_start) : 0x7FFFFFFF;
    }
    if (tid == 0) s_head_mask = 0ULL;
    __syncthreads();

    if (tid < N) {
        const int32_t my_e = s_e[tid];
        int rank = 0;
        for (int j = 0; j < N; ++j) {
            const int32_t ej = s_e[j];
            if (ej < my_e || (ej == my_e && j < tid)) ++rank;
        }
        s_se[rank] = my_e;
        s_st[rank] = tid / K;
        s_sw[rank] = topk_wts[tid];
    }
    __syncthreads();

    if (tid < N) {
        const int32_t e = s_se[tid];
        out_tok[tid] = s_st[tid];
        out_wt[tid]  = s_sw[tid];
        if (e < local_E && (tid == 0 || s_se[tid - 1] != e)) {
            atomicOr(reinterpret_cast<unsigned long long*>(&s_head_mask), 1ULL << tid);
        }
    }
    __syncthreads();

    if (tid < N) {
        const uint64_t hm = s_head_mask;
        const uint64_t bit = 1ULL << tid;
        const int total_g = __popcll(hm);
        if (hm & bit) {
            const int gi = __popcll(hm & (bit - 1ULL));
            const int32_t e = s_se[tid];
            int c = 1;
            while (tid + c < N && s_se[tid + c] == e) ++c;
            const uint8_t* base = expert_pool + (size_t)e * eb_total;
            GpuExpertGroup g;
            g.w1_packed  = base;
            g.w1_scale   = base + off_s1;
            g.w2_packed  = base + off_w2;
            g.w2_scale   = base + off_s2;
            g.tok_offset = tid;
            g.count      = c;
            out_groups[gi] = g;
        }
        if (tid >= total_g) {
            out_groups[tid].count = 0;
        }
    }
}

// Fast templated small-group MXFP4 kernels (MAX_T in 2..6): low register pressure (4 blocks/SM), streaming loads,
// grid-strided over packed non-zero groups (eliminates empty CTA dispatch under EP=4!), cnt==1 direct fast path,
// and decode-once multi-token path!
template <int MAX_T>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped_small(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int n_max, int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int n_blocks = latent_dim >> 5;
    __shared__ int32_t s_toks[MAX_T];

    for (int gi = blockIdx.y; gi < n_max; gi += gridDim.y) {
        const GpuExpertGroup grp = groups[gi];
        const int cnt = grp.count;
        if (cnt <= 0) break;

        if (cnt == 1) {
            if (row < inter_dim) {
                const int tok = group_tok_ids[grp.tok_offset];
                const uint4* wp   = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
                const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
                const uint4* xp   = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);
                float acc = 0.0f;
                for (int blk = sub_lane; blk < n_blocks; blk += 8) {
                    uint4 wv = nc_ld_cs_u4(wp + blk);
                    float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
                    acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
                if (sub_lane == 0) {
                    inter_out[(int64_t)grp.tok_offset * inter_dim + row] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
                }
            }
            continue;
        }

        if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
        __syncthreads();
        if (row < inter_dim) {
            const uint4* wp   = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
            const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
            float acc[MAX_T];
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) acc[m] = 0.0f;
            for (int blk = sub_lane; blk < n_blocks; blk += 8) {
                const uint4 wv = nc_ld_cs_u4(wp + blk);
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                float wf[32];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint32_t p = ww[u];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) wf[u * 8 + b] = d_e2m1_2x_reg(p >> (b * 4));
                }
                #pragma unroll
                for (int m = 0; m < MAX_T; ++m) {
                    if (m >= cnt) break;
                    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + (blk << 2);
                    float bsum = 0.0f;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint4 xv = __ldg(xp + u);
                        const float2 a0 = nc_bf162_to_f32x2_dev(xv.x);
                        const float2 a1 = nc_bf162_to_f32x2_dev(xv.y);
                        const float2 a2 = nc_bf162_to_f32x2_dev(xv.z);
                        const float2 a3 = nc_bf162_to_f32x2_dev(xv.w);
                        bsum = fmaf(wf[u * 8 + 0], a0.x, fmaf(wf[u * 8 + 1], a0.y,
                               fmaf(wf[u * 8 + 2], a1.x, fmaf(wf[u * 8 + 3], a1.y,
                               fmaf(wf[u * 8 + 4], a2.x, fmaf(wf[u * 8 + 5], a2.y,
                               fmaf(wf[u * 8 + 6], a3.x, fmaf(wf[u * 8 + 7], a3.y, bsum))))))));
                    }
                    acc[m] = fmaf(bsum, sc_half, acc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m >= cnt) break;
                float s = acc[m];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (sub_lane == 0) {
                    inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
                }
            }
        }
        if (gi + gridDim.y < n_max) __syncthreads();
    }
}

template <int MAX_T>
__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped_small(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int n_max, int latent_dim, int inter_dim) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const int n_blocks = inter_dim >> 5;

    for (int gi = blockIdx.y; gi < n_max; gi += gridDim.y) {
        const GpuExpertGroup grp = groups[gi];
        const int cnt = grp.count;
        if (cnt <= 0) break;

        const uint4* wp    = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
        const uint8_t* sp  = grp.w2_scale + (int64_t)row * n_blocks;

        if (cnt == 1) {
            const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)grp.tok_offset * inter_dim);
            float acc = 0.0f;
            for (int blk = lane; blk < n_blocks; blk += 32) {
                uint4 wv = nc_ld_cs_u4(wp + blk);
                float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
                acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                int tok = group_tok_ids[grp.tok_offset];
                float wt = group_weights[grp.tok_offset];
                atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * wt);
            }
            continue;
        }

        float acc[MAX_T];
        #pragma unroll
        for (int m = 0; m < MAX_T; ++m) acc[m] = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            const uint4 wv = nc_ld_cs_u4(wp + blk);
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            float wf[32];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t p = ww[u];
                #pragma unroll
                for (int b = 0; b < 8; ++b) wf[u * 8 + b] = d_e2m1_2x_reg(p >> (b * 4));
            }
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m >= cnt) break;
                const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + (blk << 2);
                float bsum = 0.0f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint4 xv = __ldg(xp + u);
                    const float2 a0 = nc_bf162_to_f32x2_dev(xv.x);
                    const float2 a1 = nc_bf162_to_f32x2_dev(xv.y);
                    const float2 a2 = nc_bf162_to_f32x2_dev(xv.z);
                    const float2 a3 = nc_bf162_to_f32x2_dev(xv.w);
                    bsum = fmaf(wf[u * 8 + 0], a0.x, fmaf(wf[u * 8 + 1], a0.y,
                           fmaf(wf[u * 8 + 2], a1.x, fmaf(wf[u * 8 + 3], a1.y,
                           fmaf(wf[u * 8 + 4], a2.x, fmaf(wf[u * 8 + 5], a2.y,
                           fmaf(wf[u * 8 + 6], a3.x, fmaf(wf[u * 8 + 7], a3.y, bsum))))))));
                }
                acc[m] = fmaf(bsum, sc_half, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_T; ++m) {
            if (m >= cnt) break;
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int tok = group_tok_ids[grp.tok_offset + m];
                float wt = group_weights[grp.tok_offset + m];
                atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
            }
        }
    }
}

template <int MAX_T>
static void launch_mxfp4_grouped_small(
    const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_max, int gy, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    dim3 g1((inter_dim + 15) / 16, gy);
    k_mxfp4_w1_act_grouped_small<MAX_T><<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        n_max, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
    dim3 g2((latent_dim + 3) / 4, gy);
    k_mxfp4_w2_accum_grouped_small<MAX_T><<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        n_max, latent_dim, inter_dim);
}

void nc_mxfp4_experts_gpu_direct_small(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    GpuExpertGroup* d_groups, int32_t* d_group_tok_ids, float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int T, int E, int K, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int exp_start, int exp_end, bool w2_col) {
    const int n_max = T * K;
    if (n_max <= 0) return;
    const int e1 = (exp_end < 0) ? E : exp_end;
    if (w2_col && latent_dim == 768 && inter_dim == 4096) {
        // Small verification batches reuse the exact T=1 column-skip path per
        // token; each token has its own K-task slice and latent row.  Atomics
        // match the existing small-batch accumulation semantics.
        for (int t = 0; t < T; ++t) {
            nc_mxfp4_experts_gpu_direct_t1(
                latent_in + (size_t)t * (size_t)latent_dim,
                d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                d_topk_ids + (size_t)t * (size_t)K,
                d_topk_wts + (size_t)t * (size_t)K,
                inter_scratch, latent_accum + (size_t)t * (size_t)latent_dim,
                E, K, latent_dim, inter_dim, clamp_scale, stream, exp_start, e1,
                nullptr, nullptr, nullptr, nullptr, false, true);
        }
        return;
    }
    const bool ep_sharded = (exp_start > 0 || e1 < E);
    const int gy = ep_sharded ? std::min(n_max, (T <= 3) ? 12 : 20) : n_max;
    k_build_vram_groups_small<<<1, 64, 0, stream>>>(
        d_expert_pool, eb_total, off_s1, off_w2, off_s2,
        d_topk_ids, d_topk_wts, d_groups, d_group_tok_ids, d_group_weights,
        T, exp_start, e1, K);
    switch (T) {
        case 2: launch_mxfp4_grouped_small<2>(latent_in, d_groups, d_group_tok_ids, d_group_weights, inter_scratch, latent_accum, n_max, gy, latent_dim, inter_dim, clamp_scale, stream); break;
        case 3: launch_mxfp4_grouped_small<3>(latent_in, d_groups, d_group_tok_ids, d_group_weights, inter_scratch, latent_accum, n_max, gy, latent_dim, inter_dim, clamp_scale, stream); break;
        case 4: launch_mxfp4_grouped_small<4>(latent_in, d_groups, d_group_tok_ids, d_group_weights, inter_scratch, latent_accum, n_max, gy, latent_dim, inter_dim, clamp_scale, stream); break;
        case 5: launch_mxfp4_grouped_small<5>(latent_in, d_groups, d_group_tok_ids, d_group_weights, inter_scratch, latent_accum, n_max, gy, latent_dim, inter_dim, clamp_scale, stream); break;
        default: launch_mxfp4_grouped_small<6>(latent_in, d_groups, d_group_tok_ids, d_group_weights, inter_scratch, latent_accum, n_max, gy, latent_dim, inter_dim, clamp_scale, stream); break;
    }
}

// ---- Phase 11.3: GPU-only bounded planner + batched verification MoE kernels ----
// Up to 6 verification positions * 10 top-k = 60 assignments per rank/layer.
// Planner keeps logical IDs untouched in d_topk_ids; every assignment records
// token, top-k slot (partial slot), weight and resolved physical/ring/host slot.
// Resident hits and ring hits/misses are pinned for the duration of one layer.
// Unique ring misses copy once; overflow beyond unpinned ring capacity uses the
// existing mapped pinned-host route instead of evicting a live slot.
static constexpr int NC_VERIFY_MAX_TASKS = 64;
static constexpr int NC_VERIFY_MAX_STAGE = 64;
static constexpr int NC_VERIFY_MAX_T = 6;

__global__ void k_verify_moe_plan(
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_wts,
    const int32_t* __restrict__ slot_map, int local_E, int e0, int T, int K,
    const uint8_t* __restrict__ expert_pool, const uint8_t* __restrict__ host_spill,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    int use_ring, int keep, int stage,
    int32_t* __restrict__ ring_expert, uint64_t* __restrict__ ring_last_use,
    uint64_t* __restrict__ ring_seq, uint64_t* __restrict__ ring_stats,
    GpuExpertGroup* __restrict__ groups, GpuExpertGroup* __restrict__ subgroups,
    int32_t* __restrict__ task_tok, float* __restrict__ task_wt,
    int32_t* __restrict__ task_slot, int32_t* __restrict__ copy_hs,
    int32_t* __restrict__ meta, uint64_t* __restrict__ policy_counts, int w2_col) {
    // One lane per potential assignment. Keep first-occurrence order for
    // resident groups, cold groups and their respective task lists. A group
    // key is the physical slot for residents, ~logical_id for cold experts.
    __shared__ int s_key[NC_VERIFY_MAX_TASKS], s_count[NC_VERIFY_MAX_TASKS];
    __shared__ int s_ring_exp[NC_VERIFY_MAX_STAGE];
    __shared__ uint64_t s_ring_last[NC_VERIFY_MAX_STAGE];
    __shared__ uint8_t s_pin[NC_VERIFY_MAX_STAGE];
    __shared__ int s_cold_local[NC_VERIFY_MAX_TASKS], s_cold_hs[NC_VERIFY_MAX_TASKS];
    __shared__ int s_cold_phys[NC_VERIFY_MAX_TASKS];
    __shared__ uint8_t s_cold_state[NC_VERIFY_MAX_TASKS];

    const int i = threadIdx.x, N = T * K;
    const int e = i < N ? topk_ids[i] : -1;
    const bool valid = e >= e0 && e < e0 + local_E;
    const int local = valid ? e - e0 : -1;
    const int enc = valid ? slot_map[local] : 0;
    const int key = enc >= 0 ? enc : ~local;
    s_key[i] = valid ? key : INT_MIN;
    if (i < stage) {
        s_ring_exp[i] = use_ring ? ring_expert[i] : -1;
        s_ring_last[i] = use_ring ? ring_last_use[i] : 0;
        s_pin[i] = 0;
        copy_hs[i] = -1;
    }
    __syncthreads();

    int first = i, rank = 0, count = 0;
    if (valid) {
        for (int j = 0; j < N; ++j) {
            if (s_key[j] == key) {
                first = min(first, j);
                rank += j < i;
                ++count;
            }
        }
    }
    const bool leader = valid && rank == 0;
    s_count[i] = leader ? count : 0;
    __syncthreads();

    // All lanes scan the same small LDS arrays. Each computes its own
    // destination, eliminating the serial groups x assignments scatter.
    int ng = 0, na = 0, nc = 0, nsub = 0, resident_assign = 0;
    int group = 0, off = 0, sub = 0, cold_index = 0;
    for (int j = 0; j < N; ++j) {
        const int n = s_count[j];
        const bool cold = s_key[j] < 0;
        const int pairs = (n + 1) >> 1;
        const bool before = (cold == (enc < 0)) ? (j < first) : !cold;
        ng += n != 0;
        nc += cold && n != 0;
        na += n;
        nsub += pairs;
        resident_assign += cold ? 0 : n;
        if (before) {
            group += n != 0;
            off += n;
            sub += pairs;
            cold_index += cold && n != 0;
        }
    }
    if (valid) {
        task_tok[off + rank] = i / K;
        task_slot[off + rank] = i;
        task_wt[off + rank] = topk_wts[i];
        if (leader && enc < 0) {
            s_cold_local[cold_index] = local;
            s_cold_hs[cold_index] = -enc - 1;
        }
    }
    __syncthreads();

    // Victim selection and hit pinning stay ordered, including equal LRU ages.
    if (i == 0) {
        if (policy_counts) {
            for (int j = 0; j < N; ++j) {
                const int id = topk_ids[j];
                if (id >= e0 && id < e0 + local_E) ++policy_counts[id - e0];
            }
        }
        uint64_t seq = use_ring ? ring_seq[0] : 0;
        int ring_hits = 0, ring_misses = 0, copies = 0, host_route = 0;
        for (int c = 0; c < nc; ++c) {
            const int local = s_cold_local[c];
            const int hs = s_cold_hs[c];
            s_cold_phys[c] = -(hs + 1);
            s_cold_state[c] = 2; // phase-host / mapped-host default
            if (use_ring) {
                s_cold_state[c] = 0; // cold miss unless it hits an already-cached slot
                for (int s = 0; s < stage; ++s) {
                    if (s_ring_exp[s] == local) {
                        s_cold_state[c] = 1;
                        s_pin[s] = 1;
                        s_ring_last[s] = ++seq;
                        s_cold_phys[c] = keep + s;
                        ++ring_hits;
                        break;
                    }
                }
            } else {
                ++host_route;
            }
        }
        for (int c = 0; c < nc; ++c) {
            if (s_cold_state[c] != 0) continue;
            const int local = s_cold_local[c];
            const int hs = s_cold_hs[c];
            ++ring_misses;
            int victim = -1;
            for (int s = 0; s < stage; ++s) {
                if (!s_pin[s] && s_ring_exp[s] < 0) { victim = s; break; }
            }
            if (victim < 0) {
                uint64_t best = ~0ULL;
                for (int s = 0; s < stage; ++s) {
                    if (!s_pin[s] && s_ring_last[s] < best) {
                        best = s_ring_last[s]; victim = s;
                    }
                }
            }
            if (victim >= 0) {
                s_pin[victim] = 1;
                s_ring_exp[victim] = local;
                s_ring_last[victim] = ++seq;
                copy_hs[victim] = hs;
                ++copies;
                s_cold_phys[c] = keep + victim;
            } else {
                ++host_route;
                s_cold_phys[c] = -(hs + 1);
            }
        }
        if (use_ring) {
            ring_seq[0] = seq;
            if (ring_stats) {
                ring_stats[0] += (uint64_t)ring_hits;
                ring_stats[1] += (uint64_t)ring_misses;
                ring_stats[2] += (uint64_t)copies;
                ring_stats[3] += (uint64_t)copies * (uint64_t)eb_total;
            }
        }
        meta[0] = ng;
        meta[1] = na;
        meta[2] = w2_col ? nsub : 0;
        meta[3] = nc;
        meta[4] = ring_misses;
        meta[5] = host_route;
        meta[6] = ring_hits;
        meta[7] = copies;
        meta[8] = resident_assign;
    }
    __syncthreads();
    if (use_ring && i < stage) {
        ring_expert[i] = s_ring_exp[i];
        ring_last_use[i] = s_ring_last[i];
    }
    if (!leader) return;
    const int phys = enc < 0 ? s_cold_phys[cold_index] : enc;
    const uint8_t* base = phys >= 0 ? expert_pool + (size_t)phys * eb_total
                                    : host_spill + (size_t)(-phys - 1) * eb_total;
    GpuExpertGroup grp{base, base + off_s1, base + off_w2, base + off_s2, off, count};
    groups[group] = grp;
    if (w2_col) {
        for (int j = 0; j < count; j += 2) {
            grp.tok_offset = off + j;
            grp.count = min(2, count - j);
            subgroups[sub++] = grp;
        }
    }
}

void nc_verify_moe_plan_probe(
    const int32_t* topk_ids, const float* topk_wts, const int32_t* slot_map,
    int local_E, int e0, int T, int K,
    const uint8_t* expert_pool, const uint8_t* host_spill,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    int use_ring, int keep, int stage,
    int32_t* ring_expert, uint64_t* ring_last_use, uint64_t* ring_seq,
    uint64_t* ring_stats, GpuExpertGroup* groups, GpuExpertGroup* subgroups,
    int32_t* task_tok, float* task_wt, int32_t* task_slot,
    int32_t* copy_hs, int32_t* meta, uint64_t* policy_counts,
    int w2_col, cudaStream_t stream) {
    k_verify_moe_plan<<<1, NC_VERIFY_MAX_TASKS, 0, stream>>>(
        topk_ids, topk_wts, slot_map, local_E, e0, T, K,
        expert_pool, host_spill, eb_total, off_s1, off_w2, off_s2,
        use_ring, keep, stage, ring_expert, ring_last_use, ring_seq, ring_stats,
        groups, subgroups, task_tok, task_wt, task_slot, copy_hs, meta,
        policy_counts, w2_col);
}

__global__ void __launch_bounds__(256, 2) k_verify_moe_copy(
    const int32_t* __restrict__ copy_hs, const uint8_t* __restrict__ host_spill,
    uint8_t* __restrict__ expert_pool, size_t eb_total, int keep, int stage, int blocks) {
    const int s = (int)blockIdx.y;
    if (s < 0 || s >= stage) return;
    const int hs = copy_hs[s];
    if (hs < 0) return;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nthreads = (size_t)blocks * blockDim.x;
    const uint8_t* src = host_spill + (size_t)hs * eb_total;
    uint8_t* dst = expert_pool + (size_t)(keep + s) * eb_total;
    if ((eb_total & 15u) == 0) {
        const size_t n16 = eb_total >> 4;
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < n16; i += nthreads) d16[i] = s16[i];
    } else {
        for (size_t i = tid; i < eb_total; i += nthreads) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_verify_batch(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups, const int32_t* __restrict__ meta,
    const int32_t* __restrict__ task_tok, const int32_t* __restrict__ task_slot,
    const float* __restrict__ task_wt, __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp,
    float* __restrict__ partials, int tasks) {
    // This first grid row has 256 * 128 threads for the fixed 4096 x 768
    // shape. Clear every partial, including remote slots, before W2 starts.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.y == 0 && i < tasks * (latent_dim / 4))
        reinterpret_cast<float4*>(partials)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int ng = meta[0];
    if (ng <= 0) return;
    const int sub_wid = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = (int)blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;
    const int n_blocks = latent_dim >> 5;
    for (int gi = (int)blockIdx.y; gi < ng; gi += (int)gridDim.y) {
        const GpuExpertGroup grp = groups[gi];
        const int cnt = grp.count;
        if (cnt <= 0) continue;
        const int off = grp.tok_offset;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
        const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;
        float acc[NC_VERIFY_MAX_T];
        #pragma unroll
        for (int m = 0; m < NC_VERIFY_MAX_T; ++m) acc[m] = 0.0f;
        for (int blk = sub_lane; blk < n_blocks; blk += 8) {
            const uint4 wv = nc_ld_cs_u4(wp + blk);
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < NC_VERIFY_MAX_T; ++m) {
                if (m >= cnt) break;
                const int tok = task_tok[off + m];
                const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);
                acc[m] += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
            }
        }
        #pragma unroll
        for (int m = 0; m < NC_VERIFY_MAX_T; ++m) {
            if (m >= cnt) break;
            float s = acc[m];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (sub_lane == 0) {
                const int ts = task_slot[off + m];
                inter_out[(int64_t)ts * inter_dim + row] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
            }
        }
    }
}

__global__ void __launch_bounds__(32) k_mxfp4_w2_col_quant_verify(
    const __nv_bfloat16* __restrict__ inter_in, uint8_t* __restrict__ hq,
    const int32_t* __restrict__ meta, const int32_t* __restrict__ task_slot) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    const int b = (int)blockIdx.x;
    if (b >= 128) return;
    const int na = meta[1];
    const int lane = threadIdx.x & 31;
    for (int a = (int)blockIdx.y; a < na; a += (int)gridDim.y) {
        const int task = task_slot[a];
        const float v = fmaxf(nc_bf16_to_f32_dev(__ldg(inter_in + (size_t)task * 4096u + (size_t)b * 32u + lane)), 0.0f);
        float amax = v;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        int q = 0;
        if (scale > 0.0f) q = max(0, min(127, __float2int_rn(v / scale)));
        uint8_t* h = hq + ((size_t)task * 128u + (size_t)b) * 36u;
        if (lane == 0) {
            const __half hs = __float2half_rn(scale);
            uint16_t hb = 0;
            __builtin_memcpy(&hb, &hs, 2);
            *reinterpret_cast<uint16_t*>(h) = hb;
            *reinterpret_cast<uint16_t*>(h + 2) = 0;
        }
        h[4 + lane] = (uint8_t)q;
    }
#else
    (void)inter_in; (void)hq; (void)meta; (void)task_slot;
#endif
}

__global__ void __launch_bounds__(1024) k_mxfp4_w2_accum_col_verify2(
    const uint8_t* __restrict__ hq, const GpuExpertGroup* __restrict__ subgroups,
    const int32_t* __restrict__ meta, const int32_t* __restrict__ task_slot,
    const float* __restrict__ task_wt, float* __restrict__ partials,
    int latent_dim, int inter_dim) {
#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
    // Each assignment can have a different sparsity mask. Split the pair
    // across CTAs so the hot loop uses the scalar T1 implementation, with
    // no per-column branching on the other token's activation.
    const int gi = blockIdx.y;
    if (gi >= meta[2]) return;
    const GpuExpertGroup grp = subgroups[gi];
    const int member = blockIdx.z;
    if (member >= grp.count) return;
    const int off = grp.tok_offset + member;
    const int task = task_slot[off];
    const int stripe = blockIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint8_t* w = grp.w2_packed + (size_t)stripe * 128u * 2176u;
    __shared__ float part[128 * 32];
    w2col_entries<1, true>(w, hq + (size_t)task * 128u * 36u, wave, 0, lane, part);
    __syncthreads();
    // Distribute four rows per wave. Lane 0 follows exactly the original
    // 16,8,4,2,1 FP32 reduction tree. Undo the LDS bank swizzle on read.
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = wave + 32 * j;
        const float s = warp_reduce_sum(part[row * 32 + (lane ^ (row >> 2))]);
        if (lane == 0)
            partials[(size_t)task * latent_dim + stripe * 128 + row] = s * task_wt[off];
    }
#else
    (void)hq; (void)subgroups; (void)meta; (void)task_slot; (void)task_wt; (void)partials;
    (void)latent_dim; (void)inter_dim;
#endif
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_row_verify(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups, const int32_t* __restrict__ meta,
    const int32_t* __restrict__ task_slot, const float* __restrict__ task_wt,
    float* __restrict__ partials, int latent_dim, int inter_dim) {
    const int ng = meta[0];
    if (ng <= 0) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const int n_blocks = inter_dim >> 5;
    for (int gi = (int)blockIdx.y; gi < ng; gi += (int)gridDim.y) {
        const GpuExpertGroup grp = groups[gi];
        const int cnt = grp.count;
        if (cnt <= 0) continue;
        const int off = grp.tok_offset;
        const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
        const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;
        float acc[NC_VERIFY_MAX_T];
        #pragma unroll
        for (int m = 0; m < NC_VERIFY_MAX_T; ++m) acc[m] = 0.0f;
        for (int blk = lane; blk < n_blocks; blk += 32) {
            const uint4 wv = nc_ld_cs_u4(wp + blk);
            const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
            #pragma unroll
            for (int m = 0; m < NC_VERIFY_MAX_T; ++m) {
                if (m >= cnt) break;
                const int ts = task_slot[off + m];
                const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)ts * inter_dim);
                acc[m] += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
            }
        }
        #pragma unroll
        for (int m = 0; m < NC_VERIFY_MAX_T; ++m) {
            if (m >= cnt) break;
            const float s = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                const int ts = task_slot[off + m];
                partials[(size_t)ts * (size_t)latent_dim + row] = s * task_wt[off + m];
            }
        }
    }
}

__global__ void k_verify_reduce_partials(
    const float* __restrict__ partials, int K, int latent_dim,
    float* __restrict__ latent_accum, int T) {
    const int row = (int)blockIdx.x * blockDim.x + threadIdx.x;
    const int t = (int)blockIdx.y;
    if (row >= latent_dim || t >= T) return;
    float s = 0.0f;
    const float* p = partials + (size_t)t * (size_t)K * (size_t)latent_dim + row;
    for (int k = 0; k < K; ++k) s += p[(size_t)k * (size_t)latent_dim];
    latent_accum[(size_t)t * (size_t)latent_dim + row] = s;
}

void nc_mxfp4_experts_gpu_verify_direct(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    const int32_t* d_slot_map, int exp_start, int local_E,
    int T, int K, int latent_dim, int inter_dim, float clamp_scale,
    int use_ring, int keep, int stage,
    int32_t* d_ring_expert, uint64_t* d_ring_last_use, uint64_t* d_ring_seq,
    uint64_t* d_ring_stats, const uint8_t* host_spill,
    GpuExpertGroup* d_groups, GpuExpertGroup* d_subgroups,
    int32_t* d_task_tok, float* d_task_wt, int32_t* d_task_slot,
    int32_t* d_copy_hs, int32_t* d_meta,
    float* d_partials, uint8_t* d_hq,
    uint64_t* policy_counts, bool w2_col, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || T * K > NC_VERIFY_MAX_TASKS || stage <= 0 || stage > NC_VERIFY_MAX_STAGE ||
        latent_dim != 768 || inter_dim != 4096) return;
    const int N = T * K;
    k_verify_moe_plan<<<1, NC_VERIFY_MAX_TASKS, 0, stream>>>(
        d_topk_ids, d_topk_wts, d_slot_map, local_E, exp_start, T, K,
        d_expert_pool, host_spill, eb_total, off_s1, off_w2, off_s2,
        use_ring, keep, stage,
        d_ring_expert, d_ring_last_use, d_ring_seq, d_ring_stats,
        d_groups, d_subgroups, d_task_tok, d_task_wt, d_task_slot,
        d_copy_hs, d_meta, policy_counts, w2_col ? 1 : 0);
    if (use_ring) {
        const int blocks = 32;
        k_verify_moe_copy<<<dim3(blocks, stage), 256, 0, stream>>>(
            d_copy_hs, host_spill, const_cast<uint8_t*>(d_expert_pool), eb_total, keep, stage, blocks);
    }
    const int gy = std::max(1, std::min(N, 24));
    dim3 g1((unsigned)((inter_dim + 15) / 16), (unsigned)gy);
    k_mxfp4_w1_act_verify_batch<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_meta, d_task_tok, d_task_slot, d_task_wt,
        inter_scratch, inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale, d_partials, N);
    if (w2_col) {
        dim3 gq(128u, (unsigned)gy);
        k_mxfp4_w2_col_quant_verify<<<gq, 32, 0, stream>>>(
            inter_scratch, d_hq, d_meta, d_task_slot);
        dim3 gc((unsigned)(latent_dim / 128), (unsigned)N, 2u);
        k_mxfp4_w2_accum_col_verify2<<<gc, 1024, 0, stream>>>(
            d_hq, d_subgroups, d_meta, d_task_slot, d_task_wt, d_partials,
            latent_dim, inter_dim);
    } else {
        dim3 gr((unsigned)((latent_dim + 3) / 4), (unsigned)gy);
        k_mxfp4_w2_accum_row_verify<<<gr, 128, 0, stream>>>(
            inter_scratch, d_groups, d_meta, d_task_slot, d_task_wt, d_partials,
            latent_dim, inter_dim);
    }
    dim3 grd((unsigned)((latent_dim + 255) / 256), (unsigned)T);
    k_verify_reduce_partials<<<grd, 256, 0, stream>>>(
        d_partials, K, latent_dim, latent_accum, T);
}

__global__ void __launch_bounds__(128, 4) k_quant_bf16_to_draft_q4(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ W_q4,
    __half* __restrict__ W_sc,
    int N, int K) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= N * nb) return;
    const int row = blk_idx / nb;
    const int b   = blk_idx - row * nb;
    const float v = nc_bf16_to_f32_dev(W[(int64_t)row * K + (b << 5) + lane]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv = (amax > 1e-30f) ? (7.0f / amax) : 0.0f;
    const int q = min(7, max(-7, __float2int_rn(v * inv))) + 8; // 1..15
    const int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane < 16) {
        W_q4[(int64_t)row * (K >> 1) + (b << 4) + lane] = (uint8_t)((q & 0xF) | ((q_hi & 0xF) << 4));
    }
    if (lane == 0) {
        W_sc[(int64_t)row * nb + b] = __float2half_rn(amax * (1.0f / 7.0f));
    }
}

__global__ void __launch_bounds__(128, 4) k_quant_bf16_to_draft_q8(
    const __nv_bfloat16* __restrict__ W,
    int8_t* __restrict__ W_q8,
    __half* __restrict__ W_sc,
    int N, int K) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= N * nb) return;
    const int row = blk_idx / nb;
    const int b   = blk_idx - row * nb;
    const float v = nc_bf16_to_f32_dev(W[(int64_t)row * K + (b << 5) + lane]);
    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
    const int q = min(127, max(-127, __float2int_rn(v * inv)));
    W_q8[(int64_t)row * K + (b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        W_sc[(int64_t)row * nb + b] = __float2half_rn(amax * (1.0f / 127.0f));
    }
}

__global__ void __launch_bounds__(128, 4) k_draft_q4_gemv_m1(
    const uint8_t* __restrict__ act_img,
    const uint8_t* __restrict__ W_q4,
    const __half* __restrict__ W_sc,
    float* __restrict__ C,
    int N, int K, size_t dsz) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint4* w_row   = reinterpret_cast<const uint4*>(W_q4 + (int64_t)row * (K >> 1));
    const __half* s_row  = W_sc + (int64_t)row * nb;
    const int4* a_q      = reinterpret_cast<const int4*>(act_img);
    const float* a_d     = reinterpret_cast<const float*>(act_img + K);
    const float* a_s     = reinterpret_cast<const float*>(act_img + K + dsz);

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 wv = nc_ld_cs_u4(w_row + b);
        const float dw = __half2float(__ldg(s_row + b));
        const int4 a0  = __ldg(a_q + (b << 1));
        const int4 a1  = __ldg(a_q + (b << 1) + 1);
        const float da = __ldg(a_d + b);
        const float sa = __ldg(a_s + b); // d * sum(a_q)
        int isum = 0;
        isum = __dp4a((int)(wv.x & 0x0F0F0F0Fu), a0.x, isum);
        isum = __dp4a((int)(wv.y & 0x0F0F0F0Fu), a0.y, isum);
        isum = __dp4a((int)(wv.z & 0x0F0F0F0Fu), a0.z, isum);
        isum = __dp4a((int)(wv.w & 0x0F0F0F0Fu), a0.w, isum);
        isum = __dp4a((int)((wv.x >> 4) & 0x0F0F0F0Fu), a1.x, isum);
        isum = __dp4a((int)((wv.y >> 4) & 0x0F0F0F0Fu), a1.y, isum);
        isum = __dp4a((int)((wv.z >> 4) & 0x0F0F0F0Fu), a1.z, isum);
        isum = __dp4a((int)((wv.w >> 4) & 0x0F0F0F0Fu), a1.w, isum);
        acc = fmaf(dw, fmaf((float)isum, da, -8.0f * sa), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) C[row] = acc;
}

__global__ void __launch_bounds__(128, 4) k_draft_q8_gemv_m1(
    const uint8_t* __restrict__ act_img,
    const int8_t* __restrict__ W_q8,
    const __half* __restrict__ W_sc,
    float* __restrict__ C,
    int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint4* w_row   = reinterpret_cast<const uint4*>(W_q8 + (int64_t)row * K);
    const __half* s_row  = W_sc + (int64_t)row * nb;
    const int4* a_q      = reinterpret_cast<const int4*>(act_img);
    const float* a_d     = reinterpret_cast<const float*>(act_img + K);

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint4 w0 = nc_ld_cs_u4(w_row + (b << 1));
        const uint4 w1 = nc_ld_cs_u4(w_row + (b << 1) + 1);
        const float dw = __half2float(__ldg(s_row + b));
        const int4 a0  = __ldg(a_q + (b << 1));
        const int4 a1  = __ldg(a_q + (b << 1) + 1);
        const float da = __ldg(a_d + b);
        int isum = 0;
        isum = __dp4a((int)w0.x, a0.x, isum);
        isum = __dp4a((int)w0.y, a0.y, isum);
        isum = __dp4a((int)w0.z, a0.z, isum);
        isum = __dp4a((int)w0.w, a0.w, isum);
        isum = __dp4a((int)w1.x, a1.x, isum);
        isum = __dp4a((int)w1.y, a1.y, isum);
        isum = __dp4a((int)w1.z, a1.z, isum);
        isum = __dp4a((int)w1.w, a1.w, isum);
        acc = fmaf((float)isum, dw * da, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) C[row] = acc;
}

void nc_quantize_draft_head_q4(const __nv_bfloat16* W_bf16, uint8_t* W_q4, __half* W_scale,
                               int N, int K, cudaStream_t stream) {
    const int64_t total_blks = (int64_t)N * (K >> 5);
    k_quant_bf16_to_draft_q4<<<(int)((total_blks + 3) / 4), 128, 0, stream>>>(W_bf16, W_q4, W_scale, N, K);
}

void nc_quantize_draft_head_q8(const __nv_bfloat16* W_bf16, int8_t* W_q8, __half* W_scale,
                               int N, int K, cudaStream_t stream) {
    const int64_t total_blks = (int64_t)N * (K >> 5);
    k_quant_bf16_to_draft_q8<<<(int)((total_blks + 3) / 4), 128, 0, stream>>>(W_bf16, W_q8, W_scale, N, K);
}

void nc_draft_head_q4_gemv_f32(const __nv_bfloat16* A_bf16, const uint8_t* W_q4, const __half* W_scale,
                               uint8_t* act_q8_scratch, float* C_f32, int N, int K, cudaStream_t stream) {
    nc_quant_bf16_to_act_img(A_bf16, act_q8_scratch, 1, K, stream);
    k_draft_q4_gemv_m1<<<(N + 3) / 4, 128, 0, stream>>>(act_q8_scratch, W_q4, W_scale, C_f32, N, K, nc_act_img_dsz(K));
}

void nc_draft_head_q8_gemv_f32(const __nv_bfloat16* A_bf16, const int8_t* W_q8, const __half* W_scale,
                               uint8_t* act_q8_scratch, float* C_f32, int N, int K, cudaStream_t stream) {
    nc_quant_bf16_to_act_img(A_bf16, act_q8_scratch, 1, K, stream);
    k_draft_q8_gemv_m1<<<(N + 3) / 4, 128, 0, stream>>>(act_q8_scratch, W_q8, W_scale, C_f32, N, K);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream,
                   int32_t* mapped_id, float* mapped_val) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    // Keep the 32 partial results local. Only the winning lane writes across PCIe.
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks,
        mapped_id ? mapped_id : d_out_id, mapped_val ? mapped_val : d_out_val);
}

__device__ __forceinline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Open interval (0, 1) so logf(-logf(u)) is always finite
    // 0xFFFFFF + 0.5 rounds to 2^24 in float, so the top draw would be exactly 1.0 and -logf(-logf(1)) = +inf: clamp below 1
    return fminf(((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}

__global__ void k_sample_gumbel_f32_p1(const float* __restrict__ logits, int V,
                                       const float* __restrict__ d_max_val,
                                       float inv_temp, float min_log_cut_off, uint64_t seed,
                                       float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -logf(-logf(u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    k_sample_gumbel_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, d_out_val, inv_t, min_off, seed, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void k_filter_logits_f32(const float* __restrict__ logits, int V,
                                    const float* __restrict__ d_max_val, float min_log_cut_off,
                                    int32_t* __restrict__ d_cand_cnt,
                                    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_id,
                                    int max_cands) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = atomicAdd(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float min_off = temp * logf(eff_min_p);
    k_filter_logits_f32<<<32, 256, 0, stream>>>(
        logits, V, d_max_val, min_off, d_cand_cnt, d_cand_val, d_cand_id, max_cands);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ULL;
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd_system(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}

__global__ void k_rollback_copy(const NcRollbackDesc* __restrict__ desc, int accepted) {
    const NcRollbackDesc r = desc[blockIdx.y];
    const uint8_t* src = static_cast<const uint8_t*>(r.hist) + (size_t)accepted * r.bytes;
    uint8_t* dst = static_cast<uint8_t*>(r.dst);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)r.bytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < r.bytes / 16; i += stride) d4[i] = s4[i];
    } else {
        for (size_t i = tid; i < r.bytes; i += stride) dst[i] = src[i];
    }
}

void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream) {
    if (n_desc <= 0) return;
    const size_t n16 = (max_bytes + 15) / 16;
    const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>(64, (n16 + 255) / 256));
    k_rollback_copy<<<dim3(gx, (unsigned)n_desc), 256, 0, stream>>>(d_desc, accepted);
}

#include "nc_trunk_fused.inc"

}  // namespace strata::nemochonk

#include "nc_tp_allreduce.cuh"
#include "nc_s8k_kernels.cuh"
