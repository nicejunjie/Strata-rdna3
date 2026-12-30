// engine/src/nemochonk/nc_s8k_kernels.cuh
// On-load planar S8_K (int8 [N,K] + per-64 float scale [N,K/64]) dense linear kernels:
//   - k_quant_bf16_to_s8k: GPU on-load quantization of BF16 weights -> S8_K
//   - Decode (M <= 6): X16 two-plane 16-bit activation quantization + DP4A zero-I2F GEMV (no static globals; multi-GPU safe)
//   - Prefill (M > 6): Turing sm_75 mma.sync.m8n8k16 / Ampere+ m16n8k32 INT8 Tensor Core GEMM (1-plane 170 TOPS or 2-plane X16)
#pragma once

namespace strata::nemochonk {

namespace s8k {

__device__ __forceinline__ float i2f_fast(int v) {
    return __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.0f;
}

template <bool X16>
__device__ __forceinline__ float pp_i2f(int v) {
    if constexpr (X16) return (float)v;
    else return i2f_fast(v);
}

template <bool X16>
__device__ __forceinline__ void quant128_warp(const float (&v)[4], float& scale, uint32_t& wh, uint32_t& wl) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    constexpr float QMAX = X16 ? 32512.0f : 127.0f;
    scale = (m > 0.f) ? (m * (1.0f / QMAX)) : 0.0f;
    const float inv = (m > 0.f) ? (QMAX / m) : 0.0f;
    wh = 0;
    wl = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-(int)QMAX, min((int)QMAX, q));
        if constexpr (X16) {
            const int hi = (q + 128) >> 8;
            const int lo = q - hi * 256;
            wh |= (uint32_t)(hi & 255) << (8 * i);
            wl |= (uint32_t)(lo & 255) << (8 * i);
        } else {
            wh |= (uint32_t)(q & 255) << (8 * i);
        }
    }
}

// Quantize BF16 [N, K] (K % 64 == 0) -> int8 [N, K] + float scale [N, K/64]
__global__ void __launch_bounds__(128) k_quant_bf16_to_s8k(
    const __nv_bfloat16* __restrict__ src, int8_t* __restrict__ dst_q, float* __restrict__ dst_sc,
    int N, int K) {
    const int n_blk_row = K >> 6;
    const int64_t gblk = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int64_t total_blks = (int64_t)N * n_blk_row;
    if (gblk >= total_blks) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = gblk << 6;
    const uint32_t pair = *reinterpret_cast<const uint32_t*>(src + base + lane * 2);
    const float2 fv = nc_bf162_to_f32x2_dev(pair);
    float amax = fmaxf(fabsf(fv.x), fabsf(fv.y));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = (amax > 0.f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(fv.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(fv.y * inv)));
    dst_q[base + lane * 2 + 0] = (int8_t)q0;
    dst_q[base + lane * 2 + 1] = (int8_t)q1;
    if (lane == 0) dst_sc[gblk] = sc;
}

// Quantize BF16 [N, K] (K % 128 == 0) -> packed signed INT4 [N, K/2] + FP32 scale [N, K/128].
// Each group of 8 weights is four bytes: byte j holds (u_j in low nibble | u_{j+4} in high nibble),
// u = two's-complement 4-bit q. This lets the GEMV unpack 4 contiguous signed weights at a time.
__global__ void __launch_bounds__(128) k_quant_bf16_to_q4(
    const __nv_bfloat16* __restrict__ src, uint8_t* __restrict__ dst_q, __nv_bfloat16* __restrict__ dst_sc,
    int N, int K) {
    const int n_blk = K >> 7;
    const int64_t gblk = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int64_t total_blks = (int64_t)N * n_blk;
    if (gblk >= total_blks) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = gblk * 128 + (int64_t)lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(src + base);
    const float2 v01 = nc_bf162_to_f32x2_dev(raw.x);
    const float2 v23 = nc_bf162_to_f32x2_dev(raw.y);
    float amax = fmaxf(fmaxf(fabsf(v01.x), fabsf(v01.y)), fmaxf(fabsf(v23.x), fabsf(v23.y)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    const int q0 = max(-7, min(7, __float2int_rn(v01.x * inv)));
    const int q1 = max(-7, min(7, __float2int_rn(v01.y * inv)));
    const int q2 = max(-7, min(7, __float2int_rn(v23.x * inv)));
    const int q3 = max(-7, min(7, __float2int_rn(v23.y * inv)));
    const uint32_t packed = (uint32_t)(q0 & 15)
                          | ((uint32_t)(q1 & 15) << 8)
                          | ((uint32_t)(q2 & 15) << 16)
                          | ((uint32_t)(q3 & 15) << 24);
    const uint32_t odd = __shfl_xor_sync(0xffffffffu, packed, 1);
    if ((lane & 1) == 0) {
        const uint32_t out = packed | (odd << 4);
        *reinterpret_cast<uint32_t*>(dst_q + gblk * 64 + (int64_t)(lane >> 1) * 4) = out;
    }
    if (lane == 0) dst_sc[gblk] = nc_f32_to_bf16_dev(sc);
}

// ---- Decode X16 activation prep: 1 warp per (m, 128-col block) ----
template <bool X16>
__global__ void __launch_bounds__(32) k_s8k_act_prep(
    const __nv_bfloat16* __restrict__ x, int K,
    int8_t* __restrict__ xh, int8_t* __restrict__ xl, float* __restrict__ xsc) {
    const int ch = blockIdx.x;
    const int m  = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t off = (size_t)m * K + (size_t)ch * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
    float v[4];
    v[0] = __uint_as_float(raw.x << 16);
    v[1] = __uint_as_float(raw.x & 0xffff0000u);
    v[2] = __uint_as_float(raw.y << 16);
    v[3] = __uint_as_float(raw.y & 0xffff0000u);
    float s;
    uint32_t wh, wl;
    quant128_warp<X16>(v, s, wh, wl);
    *reinterpret_cast<uint32_t*>(xh + off) = wh;
    if constexpr (X16) *reinterpret_cast<uint32_t*>(xl + off) = wl;
    if (lane == 0) xsc[(size_t)m * (K >> 7) + ch] = s;
}

// ---- Decode S8_K DP4A GEMV for K % 512 == 0 (16 weights / lane / iter, 100% uint4 coalesced) ----
template <int MT, bool X16, typename OutT, int NW = 8>
__global__ void __launch_bounds__(NW * 32, (NW <= 4) ? 4 : 2) k_s8k_gemv_512(
    const int8_t* __restrict__ q, const float* __restrict__ sc,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * NW + warp;
    if (row >= N) return;

    const int NC  = K >> 9;
    const int NCH = K >> 7;
    const int8_t* qr = q + (size_t)row * K;
    const float*  sr = sc + (size_t)row * (K >> 6);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 qq = nc_ld_cs_u4(reinterpret_cast<const uint4*>(qr + base));
        const float ec = __ldg(sr + (base >> 6));
        const int ch = base >> 7;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a((int)qq.x, (int)h4.x, 0x4B400000);
                sh = __dp4a((int)qq.y, (int)h4.y, sh);
                sh = __dp4a((int)qq.z, (int)h4.z, sh);
                sh = __dp4a((int)qq.w, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a((int)qq.x, (int)l4.x, 0x4B400000);
                    sl = __dp4a((int)qq.y, (int)l4.y, sl);
                    sl = __dp4a((int)qq.z, (int)l4.z, sl);
                    sl = __dp4a((int)qq.w, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(ec * xsc[(size_t)m * NCH + ch], fv, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                y[(size_t)m * N + row] = nc_f32_to_bf16_dev(a);
            else
                y[(size_t)m * N + row] = a;
        }
    }
}

// ---- Decode S8_K DP4A GEMV for K % 128 == 0 (e.g. K=384 GDP wo, K=768 MoE up_proj):
// 8-lane sub-warp x 128-bit streaming uint4 loads (16 weights/lane, 4 rows/warp, 16 rows/CTA, 3 shuffles!) ----
template <int MT, bool X16, typename OutT>
__global__ void __launch_bounds__(128, 4) k_s8k_gemv_128(
    const int8_t* __restrict__ q, const float* __restrict__ sc,
    const int8_t* __restrict__ xh, const int8_t* __restrict__ xl, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
    const int sub_w = threadIdx.x >> 3; // 0..15
    const int slane = threadIdx.x & 7;  // 0..7 (8 lanes x 16 weights = 128 weights per ch!)
    const int row   = blockIdx.x * 16 + sub_w;
    if (row >= N) return;

    const int NCH = K >> 7;
    const int8_t* qr = q + (size_t)row * K;
    const float*  sr = sc + (size_t)row * (K >> 6);

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int ch = 0; ch < NCH; ++ch) {
        const int base = ch * 128 + slane * 16;
        const uint4 qq = nc_ld_cs_u4(reinterpret_cast<const uint4*>(qr + base));
        const float ec = __ldg(sr + (base >> 6));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a((int)qq.x, (int)h4.x, 0x4B400000);
                sh = __dp4a((int)qq.y, (int)h4.y, sh);
                sh = __dp4a((int)qq.z, (int)h4.z, sh);
                sh = __dp4a((int)qq.w, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a((int)qq.x, (int)l4.x, 0x4B400000);
                    sl = __dp4a((int)qq.y, (int)l4.y, sl);
                    sl = __dp4a((int)qq.z, (int)l4.z, sl);
                    sl = __dp4a((int)qq.w, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(ec * xsc[(size_t)m * NCH + ch], fv, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        if (slane == 0 && m < M) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                y[(size_t)m * N + row] = nc_f32_to_bf16_dev(a);
            else
                y[(size_t)m * N + row] = a;
        }
    }
}

// ---- Producer-fused decode GEMV (M=1, bf16, 1-plane): identical dot product,
// last CTA performs the mapped-host all-reduce in its epilogue. ----
template <int NW>
__global__ void __launch_bounds__(NW * 32, (NW <= 4) ? 4 : 2) k_s8k_gemv_512_ar(
    const int8_t* __restrict__ q, const float* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int N, int K, __nv_bfloat16* __restrict__ y, NcTpProducerAr ar) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * NW + warp;
    const bool valid = row < N;
    if (valid) {
        const int NC  = K >> 9;
        const int NCH = K >> 7;
        const int8_t* qr = q + (size_t)row * K;
        const float*  sr = sc + (size_t)row * (K >> 6);
        float acc = 0.0f;
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            const uint4 qq = nc_ld_cs_u4(reinterpret_cast<const uint4*>(qr + base));
            const float ec = __ldg(sr + (base >> 6));
            const int ch = base >> 7;
            const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
            int sh = __dp4a((int)qq.x, (int)h4.x, 0x4B400000);
            sh = __dp4a((int)qq.y, (int)h4.y, sh);
            sh = __dp4a((int)qq.z, (int)h4.z, sh);
            sh = __dp4a((int)qq.w, (int)h4.w, sh);
            const float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
            acc = fmaf(ec * xsc[ch], fv, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (lane == 0) y[row] = nc_f32_to_bf16_dev(acc);
    }
    nc_tp_producer_epilogue(ar);
}

__global__ void __launch_bounds__(128, 4) k_s8k_gemv_128_ar(
    const int8_t* __restrict__ q, const float* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int N, int K, __nv_bfloat16* __restrict__ y, NcTpProducerAr ar) {
    const int sub_w = threadIdx.x >> 3;
    const int slane = threadIdx.x & 7;
    const int row   = blockIdx.x * 16 + sub_w;
    const bool valid = row < N;
    if (valid) {
        const int NCH = K >> 7;
        const int8_t* qr = q + (size_t)row * K;
        const float*  sr = sc + (size_t)row * (K >> 6);
        float acc = 0.0f;
        for (int ch = 0; ch < NCH; ++ch) {
            const int base = ch * 128 + slane * 16;
            const uint4 qq = nc_ld_cs_u4(reinterpret_cast<const uint4*>(qr + base));
            const float ec = __ldg(sr + (base >> 6));
            const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
            int sh = __dp4a((int)qq.x, (int)h4.x, 0x4B400000);
            sh = __dp4a((int)qq.y, (int)h4.y, sh);
            sh = __dp4a((int)qq.z, (int)h4.z, sh);
            sh = __dp4a((int)qq.w, (int)h4.w, sh);
            const float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
            acc = fmaf(ec * xsc[ch], fv, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (slane == 0) y[row] = nc_f32_to_bf16_dev(acc);
    }
    nc_tp_producer_epilogue(ar);
}

// ---- Packed INT4 decode GEMV (K % 256 == 0): signed nibbles unpacked with
// SWAR sign extension, INT8 activation prep from k_s8k_act_prep<false>. ----
template <int MT, typename OutT, int NW, bool FusedAr>
__global__ void __launch_bounds__(NW * 32, (NW <= 4) ? 4 : ((NW == 32) ? 1 : 2)) k_q4_gemv_256(
    const uint8_t* __restrict__ q, const __nv_bfloat16* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y, NcTpProducerAr ar) {
    // The launcher dispatches the exact row count, including remainders
    // in the prefill fallback. Let the compiler remove per-row bounds tests.
    if constexpr (MT > 1) {
        if (M != MT) return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * NW + warp;
    const bool valid = row < N;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    if (valid) {
        const int NIT = K >> 10;  // full 1024-weight chunks (32 weights/lane)
        const uint32_t* rowp = reinterpret_cast<const uint32_t*>(q + (size_t)row * (size_t)(K >> 1));
        const __nv_bfloat16* rowsc = sc + (size_t)row * (size_t)(K >> 7);
        for (int c = 0; c < NIT; ++c) {
            const uint4 pw = __ldg(reinterpret_cast<const uint4*>(rowp + c * 128 + lane * 4));
            const uint32_t slo0 = (pw.x & 0x0F0F0F0Fu) | ((((pw.x & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi0 = ((pw.x >> 4) & 0x0F0F0F0Fu) | (((((pw.x >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo1 = (pw.y & 0x0F0F0F0Fu) | ((((pw.y & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi1 = ((pw.y >> 4) & 0x0F0F0F0Fu) | (((((pw.y >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo2 = (pw.z & 0x0F0F0F0Fu) | ((((pw.z & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi2 = ((pw.z >> 4) & 0x0F0F0F0Fu) | (((((pw.z >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo3 = (pw.w & 0x0F0F0F0Fu) | ((((pw.w & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi3 = ((pw.w >> 4) & 0x0F0F0F0Fu) | (((((pw.w >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const int blk = (c << 3) + (lane >> 2);
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int8_t* xp = xh + (size_t)m * K + (c << 10) + (lane << 5);
                    const uint4 a0 = *reinterpret_cast<const uint4*>(xp);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(xp + 16);
                    int s = __dp4a((int)slo0, (int)a0.x, 0);
                    s = __dp4a((int)shi0, (int)a0.y, s);
                    s = __dp4a((int)slo1, (int)a0.z, s);
                    s = __dp4a((int)shi1, (int)a0.w, s);
                    s = __dp4a((int)slo2, (int)a1.x, s);
                    s = __dp4a((int)shi2, (int)a1.y, s);
                    s = __dp4a((int)slo3, (int)a1.z, s);
                    s = __dp4a((int)shi3, (int)a1.w, s);
                    acc[m] = fmaf(wsc * xsc[(size_t)m * (K >> 7) + blk], (float)s, acc[m]);
                }
            }
        }
        int woff = NIT << 10;
        if ((K - woff) >= 512) {  // 512-weight remainder (16 weights/lane)
            const uint2 pw = __ldg(reinterpret_cast<const uint2*>(rowp + (woff >> 3) + lane * 2));
            const uint32_t slo0 = ((pw.x & 0x0F0F0F0Fu)) | ((((pw.x & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi0 = (((pw.x >> 4) & 0x0F0F0F0Fu)) | (((((pw.x >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo1 = ((pw.y & 0x0F0F0F0Fu)) | ((((pw.y & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi1 = (((pw.y >> 4) & 0x0F0F0F0Fu)) | (((((pw.y >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const int blk = (woff >> 7) + (lane >> 3);
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint4 av = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + woff + (lane << 4));
                    int s = __dp4a((int)slo0, (int)av.x, 0);
                    s = __dp4a((int)shi0, (int)av.y, s);
                    s = __dp4a((int)slo1, (int)av.z, s);
                    s = __dp4a((int)shi1, (int)av.w, s);
                    acc[m] = fmaf(wsc * xsc[(size_t)m * (K >> 7) + blk], (float)s, acc[m]);
                }
            }
            woff += 512;
        }
        if (woff < K) {           // 256-weight tail (8 weights/lane)
            const int base = woff + (lane << 3);
            const uint32_t pw = __ldg(rowp + (woff >> 3) + lane);
            const uint32_t lo0 = pw & 0x0F0F0F0Fu;
            const uint32_t hi0 = (pw >> 4) & 0x0F0F0F0Fu;
            const uint32_t slo = lo0 | (((lo0 & 0x08080808u) >> 3) * 0xF0u);
            const uint32_t shi = hi0 | (((hi0 & 0x08080808u) >> 3) * 0xF0u);
            const int blk = (base >> 7);
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const uint2 av = *reinterpret_cast<const uint2*>(xh + (size_t)m * K + base);
                    int s = __dp4a((int)slo, (int)av.x, 0);
                    s = __dp4a((int)shi, (int)av.y, s);
                    acc[m] = fmaf(wsc * xsc[(size_t)m * (K >> 7) + blk], (float)s, acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                float a = acc[m];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (lane == 0) {
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                        y[(size_t)m * N + row] = nc_f32_to_bf16_dev(a);
                    else
                        y[(size_t)m * N + row] = a;
                }
            }
        }
    }
    if constexpr (FusedAr) nc_tp_producer_epilogue(ar);
}

// ---- M=1 Q4 GEMV with in-block activation prep (removes the separate quantize kernel launch).
// Each warp quantizes its 128-wide K chunk(s) into shared memory with the exact same
// quant128_warp<false> arithmetic as k_s8k_act_prep, then all warps run the unchanged
// per-row dp4a/FP32 accumulation. Bit-identical output to prep+GEMV, one launch less.
template <int NW, typename OutT, bool FusedAr>
__global__ void __launch_bounds__(NW * 32, (NW == 32) ? 1 : 2) k_q4_gemv_256_prep(
    const uint8_t* __restrict__ q, const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ A,
    int N, int K, OutT* __restrict__ y, NcTpProducerAr ar) {
    extern __shared__ uint8_t smem[];
    int8_t* xh = reinterpret_cast<int8_t*>(smem);
    float* xsc = reinterpret_cast<float*>(smem + (((size_t)K + 15u) & ~size_t(15)));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nch = K >> 7;
    for (int ch = warp; ch < nch; ch += NW) {
        const size_t off = (size_t)ch * 128u + (size_t)lane * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(A + off);
        float v[4];
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xffff0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xffff0000u);
        float s;
        uint32_t wh, wl;
        quant128_warp<false>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + off) = wh;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    const int row = blockIdx.x * NW + warp;
    const bool valid = row < N;
    if (valid) {
        float acc = 0.0f;
        const int NIT = K >> 10;
        const uint32_t* rowp = reinterpret_cast<const uint32_t*>(q + (size_t)row * (size_t)(K >> 1));
        const __nv_bfloat16* rowsc = sc + (size_t)row * (size_t)(K >> 7);
        for (int c = 0; c < NIT; ++c) {
            const uint4 pw = __ldg(reinterpret_cast<const uint4*>(rowp + c * 128 + lane * 4));
            const uint32_t slo0 = (pw.x & 0x0F0F0F0Fu) | ((((pw.x & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi0 = ((pw.x >> 4) & 0x0F0F0F0Fu) | (((((pw.x >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo1 = (pw.y & 0x0F0F0F0Fu) | ((((pw.y & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi1 = ((pw.y >> 4) & 0x0F0F0F0Fu) | (((((pw.y >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo2 = (pw.z & 0x0F0F0F0Fu) | ((((pw.z & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi2 = ((pw.z >> 4) & 0x0F0F0F0Fu) | (((((pw.z >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo3 = (pw.w & 0x0F0F0F0Fu) | ((((pw.w & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi3 = ((pw.w >> 4) & 0x0F0F0F0Fu) | (((((pw.w >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const int blk = (c << 3) + (lane >> 2);
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            const int8_t* xp = xh + (c << 10) + (lane << 5);
            const uint4 a0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 a1 = *reinterpret_cast<const uint4*>(xp + 16);
            int s = __dp4a((int)slo0, (int)a0.x, 0);
            s = __dp4a((int)shi0, (int)a0.y, s);
            s = __dp4a((int)slo1, (int)a0.z, s);
            s = __dp4a((int)shi1, (int)a0.w, s);
            s = __dp4a((int)slo2, (int)a1.x, s);
            s = __dp4a((int)shi2, (int)a1.y, s);
            s = __dp4a((int)slo3, (int)a1.z, s);
            s = __dp4a((int)shi3, (int)a1.w, s);
            acc = fmaf(wsc * xsc[blk], (float)s, acc);
        }
        int woff = NIT << 10;
        if ((K - woff) >= 512) {
            const uint2 pw = __ldg(reinterpret_cast<const uint2*>(rowp + (woff >> 3) + lane * 2));
            const uint32_t slo0 = ((pw.x & 0x0F0F0F0Fu)) | ((((pw.x & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi0 = (((pw.x >> 4) & 0x0F0F0F0Fu)) | (((((pw.x >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t slo1 = ((pw.y & 0x0F0F0F0Fu)) | ((((pw.y & 0x08080808u) >> 3)) * 0xF0u);
            const uint32_t shi1 = (((pw.y >> 4) & 0x0F0F0F0Fu)) | (((((pw.y >> 4) & 0x08080808u) >> 3)) * 0xF0u);
            const int blk = (woff >> 7) + (lane >> 3);
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            const uint4 av = *reinterpret_cast<const uint4*>(xh + woff + (lane << 4));
            int s = __dp4a((int)slo0, (int)av.x, 0);
            s = __dp4a((int)shi0, (int)av.y, s);
            s = __dp4a((int)slo1, (int)av.z, s);
            s = __dp4a((int)shi1, (int)av.w, s);
            acc = fmaf(wsc * xsc[blk], (float)s, acc);
            woff += 512;
        }
        if (woff < K) {
            const int base = woff + (lane << 3);
            const uint32_t pw = __ldg(rowp + (woff >> 3) + lane);
            const uint32_t lo0 = pw & 0x0F0F0F0Fu;
            const uint32_t hi0 = (pw >> 4) & 0x0F0F0F0Fu;
            const uint32_t slo = lo0 | (((lo0 & 0x08080808u) >> 3) * 0xF0u);
            const uint32_t shi = hi0 | (((hi0 & 0x08080808u) >> 3) * 0xF0u);
            const int blk = base >> 7;
            const float wsc = nc_bf16_to_f32_dev(__ldg(rowsc + blk));
            const uint2 av = *reinterpret_cast<const uint2*>(xh + base);
            int s = __dp4a((int)slo, (int)av.x, 0);
            s = __dp4a((int)shi, (int)av.y, s);
            acc = fmaf(wsc * xsc[blk], (float)s, acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                y[row] = nc_f32_to_bf16_dev(acc);
            else
                y[row] = acc;
        }
    }
    if constexpr (FusedAr) nc_tp_producer_epilogue(ar);
}

// ---- Prefill INT8 Tensor Core GEMM (sm_75 m8n8k16 / sm_80+ m16n8k32, 128x128x64, kGrpM=8 L2 swizzle) ----
#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#elif !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (pred) v = __ldg(reinterpret_cast<const uint4*>(src));
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const unsigned v = pred ? __ldg(reinterpret_cast<const unsigned*>(src)) : 0u;
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
}
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
#endif

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma8_s8(int& d0, int& d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8(d[0], d[1], a[0], b0);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8(d[2], d[3], a[1], b0);
    mma8_s8(d[2], d[3], a[3], b1);
}
#endif
#endif

constexpr int PP_BM = 128, PP_BN = 128, PP_THREADS = 256;
constexpr int PP_TILE = 128 * 64;
constexpr int PP_GRP_M = 8;

template <bool X16>
__global__ void __launch_bounds__(256) k_s8k_pp_xq(
    const __nv_bfloat16* __restrict__ x, int M, int K,
    int8_t* __restrict__ ah, int8_t* __restrict__ al, float* __restrict__ xs) {
    const int lane = threadIdx.x & 31;
    const long long nch = K >> 7;
    const long long total = (long long)M * nch;
    for (long long it = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += (long long)gridDim.x * 8) {
        const long long m = it / nch, ch = it - m * nch;
        const size_t off = (size_t)m * K + (size_t)ch * 128 + lane * 4;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + off));
        float v[4];
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xffff0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xffff0000u);
        float s;
        uint32_t wh, wl;
        quant128_warp<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(ah + off) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(al + off) = wl;
        if (lane == 0) xs[it] = s;
    }
}

template <bool X16, int PP_STAGES, typename OutT>
__global__ void __launch_bounds__(PP_THREADS, 1) k_s8k_pp_gemm(
    const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs,
    const int8_t* __restrict__ wq, const float* __restrict__ wsc,
    int M, int N, int K, OutT* __restrict__ y) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int NA = X16 ? 2 : 1;
    constexpr int STAGE_BYTES = (NA + 1) * PP_TILE + 2 * 128 * 4;
    extern __shared__ __align__(128) uint8_t pp_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;

    const int num_m = (M + PP_BM - 1) / PP_BM;
    const int num_n = (N + PP_BN - 1) / PP_BN;
    const int grp_sz = PP_GRP_M * num_n;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_m = grp_id * PP_GRP_M;
    const int cur_m = min(PP_GRP_M, num_m - first_m);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_m);
    const int bn = in_grp / cur_m;
    const int m0 = bm * PP_BM, n0 = bn * PP_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = smem_u32(pp_smem);

    auto load_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            cp16(sb + so, ah + ao, okm);
            if constexpr (X16) cp16(sb + PP_TILE + so, al + ao, okm);
            const int gn = n0 + row;
            const bool okn = gn < N;
            cp16(sb + NA * PP_TILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc_base = sb + (NA + 1) * PP_TILE;
        if (tid < 128) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else {
            const int r = tid - 128, gn = n0 + r;
            const bool ok = gn < N;
            cp4(sc_base + 512 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int s = 0; s < PP_STAGES - 1; ++s) {
        if (s < KB) load_stage(s, s);
        cp_commit();
    }

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<PP_STAGES - 2>();
        __syncthreads();
        {
            const int nk = kb + PP_STAGES - 1;
            if (nk < KB) load_stage(nk % PP_STAGES, nk);
            cp_commit();
        }
        const uint32_t sb = sbase0 + (kb % PP_STAGES) * STAGE_BYTES;
        const float* sxs = reinterpret_cast<const float*>(pp_smem + (kb % PP_STAGES) * STAGE_BYTES + (NA + 1) * PP_TILE);
        const float* sws = sxs + 128;

        int t[4][4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

        uint32_t b[2][4][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c = ks * 2 + (lmi & 1);
                const uint32_t addr = sb + NA * PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
        #pragma unroll
        for (int p = 0; p < NA; ++p) {
            if (p == 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                    const int c = ks * 2 + (lmi >> 1);
                    ldsm_x4(sb + p * PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                }
        }
        float swc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + 2 * t4;
            swc[j][0] = sws[c];
            swc[j][1] = sws[c + 1];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = wm * 64 + i * 16 + g;
            const float s0 = sxs[r], s1 = sxs[r + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        if (col + 1 < N && ((N & 1) == 0)) {
                            __nv_bfloat162 o;
                            o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                            o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                            *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                        } else {
                            y[(size_t)row * N + col] = __float2bfloat16_rn(acc[i][j][2 * h]);
                            if (col + 1 < N) y[(size_t)row * N + col + 1] = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                        }
                    } else {
                        y[(size_t)row * N + col] = acc[i][j][2 * h];
                        if (col + 1 < N) y[(size_t)row * N + col + 1] = acc[i][j][2 * h + 1];
                    }
                }
            }
        }
#else
    (void)ah; (void)al; (void)xs; (void)wq; (void)wsc; (void)M; (void)N; (void)K; (void)y;
#endif
}

constexpr int PP64_BM = 64, PP64_BN = 128;
constexpr int PP64_ATILE = 64 * 64, PP64_BTILE = 128 * 64;

template <bool X16, typename OutT>
__global__ void __launch_bounds__(PP_THREADS, 2) k_s8k_pp_gemm_64x128(
    const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs,
    const int8_t* __restrict__ wq, const float* __restrict__ wsc,
    int M, int N, int K, OutT* __restrict__ y) {
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int NA = X16 ? 2 : 1;
    constexpr int STAGE_BYTES = NA * PP64_ATILE + PP64_BTILE + (64 + 128) * 4;
    extern __shared__ __align__(128) uint8_t pp_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;

    const int num_m = (M + PP64_BM - 1) / PP64_BM;
    const int num_n = (N + PP64_BN - 1) / PP64_BN;
    const int grp_sz = PP_GRP_M * num_n;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_m = grp_id * PP_GRP_M;
    const int cur_m = min(PP_GRP_M, num_m - first_m);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_m);
    const int bn = in_grp / cur_m;
    const int m0 = bm * PP64_BM, n0 = bn * PP64_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = smem_u32(pp_smem);

    auto load_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        {
            const int row = tid >> 2, c = tid & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            cp16(sb + so, ah + ao, okm);
            if constexpr (X16) cp16(sb + PP64_ATILE + so, al + ao, okm);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gn = n0 + row;
            const bool okn = gn < N;
            cp16(sb + NA * PP64_ATILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc_base = sb + NA * PP64_ATILE + PP64_BTILE;
        if (tid < 64) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else if (tid >= 128) {
            const int r = tid - 128, gn = n0 + r;
            const bool ok = gn < N;
            cp4(sc_base + 256 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    if (KB > 0) load_stage(0, 0);
    cp_commit();

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < KB) load_stage((kb + 1) & 1, kb + 1);
        cp_commit();

        const uint32_t sb = sbase0 + (kb & 1) * STAGE_BYTES;
        const float* sxs = reinterpret_cast<const float*>(pp_smem + (kb & 1) * STAGE_BYTES + NA * PP64_ATILE + PP64_BTILE);
        const float* sws = sxs + 64;

        int t[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

        uint32_t b[2][4][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c = ks * 2 + (lmi & 1);
                const uint32_t addr = sb + NA * PP64_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
        #pragma unroll
        for (int p = 0; p < NA; ++p) {
            if (p == 1) {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t a[4];
                    const int row = wm * 32 + i * 16 + (lmi & 1) * 8 + lr;
                    const int c = ks * 2 + (lmi >> 1);
                    ldsm_x4(sb + p * PP64_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                }
        }
        float swc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + 2 * t4;
            swc[j][0] = sws[c];
            swc[j][1] = sws[c + 1];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = wm * 32 + i * 16 + g;
            const float s0 = sxs[r], s1 = sxs[r + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 32 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        if (col + 1 < N && ((N & 1) == 0)) {
                            __nv_bfloat162 o;
                            o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                            o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                            *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                        } else {
                            y[(size_t)row * N + col] = __float2bfloat16_rn(acc[i][j][2 * h]);
                            if (col + 1 < N) y[(size_t)row * N + col + 1] = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                        }
                    } else {
                        y[(size_t)row * N + col] = acc[i][j][2 * h];
                        if (col + 1 < N) y[(size_t)row * N + col + 1] = acc[i][j][2 * h + 1];
                    }
                }
            }
        }
#else
    (void)ah; (void)al; (void)xs; (void)wq; (void)wsc; (void)M; (void)N; (void)K; (void)y;
#endif
}

template <bool X16, typename OutT>
inline void launch_pp_s8k_gemm(
    const int8_t* wq, const float* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, void* scratch, size_t scratch_bytes, cudaStream_t stream) {
    constexpr int NA = X16 ? 2 : 1;
    constexpr int SMEM64 = 2 * (NA * PP64_ATILE + PP64_BTILE + (64 + 128) * 4);
    static bool attr_set[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && !attr_set[dev]) {
        cudaFuncSetAttribute(k_s8k_pp_gemm_64x128<X16, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM64);
        attr_set[dev] = true;
    }
    const size_t per_row = (size_t)NA * (size_t)K + (size_t)(K >> 7) * sizeof(float) + 16u;
    int step = (int)std::min<size_t>((size_t)M, std::max<size_t>(128u, (scratch_bytes / per_row) & ~size_t(127)));
    if (step > M) step = M;
    for (int m0 = 0; m0 < M; m0 += step) {
        const int mc = std::min(step, M - m0);
        const size_t ah_b = ((size_t)mc * (size_t)K + 127u) & ~size_t(127);
        int8_t* ah = static_cast<int8_t*>(scratch);
        int8_t* al = X16 ? (ah + ah_b) : nullptr;
        float*  xs = reinterpret_cast<float*>(ah + (X16 ? 2u * ah_b : ah_b));
        const long long items = (long long)mc * (K >> 7);
        const unsigned blocks = (unsigned)std::min<long long>((items + 7) / 8, 1 << 20);
        k_s8k_pp_xq<X16><<<blocks, 256, 0, stream>>>(A + (size_t)m0 * K, mc, K, ah, al, xs);
        const int nblk = ((mc + PP64_BM - 1) / PP64_BM) * ((N + PP64_BN - 1) / PP64_BN);
        k_s8k_pp_gemm_64x128<X16, OutT><<<nblk, PP_THREADS, SMEM64, stream>>>(
            ah, al, xs, wq, wsc, mc, N, K, C + (size_t)m0 * N);
    }
}
#endif  // !STRATA_USE_HIP

inline bool s8k_dec_use_x16() {
    static int mode = -1;
    if (mode < 0) {
        const char* e = std::getenv("STRATA_NC_S8K_DEC_X16");
        mode = (e && std::atoi(e) != 0) ? 1 : 0; // default 0: 1-plane INT8 DP4A (2x less ALU/L1 traffic, cos > 0.99997!)
    }
    return mode != 0;
}

template <bool X16, typename OutT>
inline void launch_s8k_decode_impl(
    const int8_t* wq, const float* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, uint8_t* act_scratch, cudaStream_t stream,
    const NcTpProducerAr* ar = nullptr) {
    const size_t ah_b = (size_t)M * (size_t)K;
    int8_t* xh = reinterpret_cast<int8_t*>(act_scratch);
    int8_t* xl = X16 ? (xh + ah_b) : nullptr;
    float*  xsc = reinterpret_cast<float*>(xh + (X16 ? 2u * ah_b : ah_b));
    if constexpr (!X16 && std::is_same_v<OutT, __nv_bfloat16>) {
        if (ar != nullptr && ar->enabled && M == 1 && (K & 127) == 0) {
            k_s8k_act_prep<false><<<dim3(K >> 7, M), 32, 0, stream>>>(A, K, xh, nullptr, xsc);
            if ((K & 511) == 0) {
                if (N <= 2048) k_s8k_gemv_512_ar<4><<<dim3((N + 3) / 4), 128, 0, stream>>>(wq, wsc, xh, xsc, N, K, C, *ar);
                else           k_s8k_gemv_512_ar<8><<<dim3((N + 7) / 8), 256, 0, stream>>>(wq, wsc, xh, xsc, N, K, C, *ar);
            } else {
                k_s8k_gemv_128_ar<<<dim3((N + 15) / 16), 128, 0, stream>>>(wq, wsc, xh, xsc, N, K, C, *ar);
            }
            return;
        }
    }
    k_s8k_act_prep<X16><<<dim3(K >> 7, M), 32, 0, stream>>>(A, K, xh, xl, xsc);
    if ((K & 511) == 0) {
        if (N <= 2048) {
            const dim3 g4((N + 3) / 4);
            switch (M) {
                case 1: k_s8k_gemv_512<1, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 2: k_s8k_gemv_512<2, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 3: k_s8k_gemv_512<3, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 4: k_s8k_gemv_512<4, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 5: k_s8k_gemv_512<5, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                default: k_s8k_gemv_512<6, X16, OutT, 4><<<g4, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            }
        } else {
            const dim3 g8((N + 7) / 8);
            switch (M) {
                case 1: k_s8k_gemv_512<1, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 2: k_s8k_gemv_512<2, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 3: k_s8k_gemv_512<3, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 4: k_s8k_gemv_512<4, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                case 5: k_s8k_gemv_512<5, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
                default: k_s8k_gemv_512<6, X16, OutT, 8><<<g8, 256, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            }
        }
    } else {
        const dim3 g16((N + 15) / 16);
        switch (M) {
            case 1: k_s8k_gemv_128<1, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            case 2: k_s8k_gemv_128<2, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            case 3: k_s8k_gemv_128<3, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            case 4: k_s8k_gemv_128<4, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            case 5: k_s8k_gemv_128<5, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
            default: k_s8k_gemv_128<6, X16, OutT><<<g16, 128, 0, stream>>>(wq, wsc, xh, xl, xsc, M, N, K, C); break;
        }
    }
}

template <typename OutT>
inline void launch_s8k_decode(
    const int8_t* wq, const float* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, uint8_t* act_scratch, cudaStream_t stream,
    const NcTpProducerAr* ar = nullptr) {
    if (s8k_dec_use_x16()) {
        launch_s8k_decode_impl<true, OutT>(wq, wsc, A, M, N, K, C, act_scratch, stream, ar);
    } else {
        launch_s8k_decode_impl<false, OutT>(wq, wsc, A, M, N, K, C, act_scratch, stream, ar);
    }
}

inline bool s8k_pp_use_x16() {
    static int mode = -1;
    if (mode < 0) {
        const char* e = std::getenv("STRATA_NC_S8K_X16");
        mode = (e && std::atoi(e) != 0) ? 1 : 0; // default 0: 1-plane INT8 TC (170 TOPS on sm_75!)
    }
    return mode != 0;
}

// ---- gfx1100 INT8 WMMA prefill for packed signed INT4 dense weights ----
// Q4 weights are signed nibbles -7..7 with a BF16 scale per 128 K weights; activations are the
// existing symmetric int8 image (scale per 128 K). RDNA3's wave32 iu8 WMMA takes signed*signed
// operands, so each 16-weight K-step is unpacked from 8 bytes in registers and accumulated in an
// exact int32 fragment; the float scale product is applied once per 128-weight block.
typedef int q4_i4v __attribute__((ext_vector_type(4)));
typedef int q4_i8v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q4_i8v q4_wmma_s8(q4_i4v a, q4_i4v b, q4_i8v c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t q4_unpack_lo(uint32_t w) {
    return (w & 0x0F0F0F0Fu) | (((w & 0x08080808u) >> 3) * 0xF0u);
}

__device__ __forceinline__ uint32_t q4_unpack_hi(uint32_t w) {
    const uint32_t h = w >> 4;
    return (h & 0x0F0F0F0Fu) | (((h & 0x08080808u) >> 3) * 0xF0u);
}

inline bool q4_prefill_wmma_available() {
#if defined(STRATA_USE_HIP)
    static int cache[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return false;
    int c = cache[dev];
    if (c == 0) {
        cudaDeviceProp prop{};
        const char* arch = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) ? prop.gcnArchName : "";
        const bool ok = arch && (std::strstr(arch, "gfx1100") || std::strstr(arch, "gfx1101") ||
                                 std::strstr(arch, "gfx1102") || std::strstr(arch, "gfx1103") ||
                                 std::strstr(arch, "gfx1150") || std::strstr(arch, "gfx1151"));
        c = ok ? 1 : 2;
        cache[dev] = c;
    }
    return c == 1;
#else
    return false;
#endif
}

// Coalesced LDS-staged signed-INT4 x INT8 WMMA prefill.  One CTA covers
// 64 output rows x MT*16 token rows; weight nibbles and activations are staged
// once per K128 block into XOR-8 swizzled LDS, then MT exact-int32 WMMA
// fragment chains consume them.  MT=8 halves/quarters the weight re-reads of
// the old M32 tile for long prompts while keeping the same arithmetic order.
template <typename OutT, int MT>
__global__ void __launch_bounds__(128) k_q4_prefill_wmma_lds(
    const uint8_t* __restrict__ q, const __nv_bfloat16* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int M_ROWS = MT * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int m0 = blockIdx.y * M_ROWS;
    const int b_row = warp * 16 + l16;
    const int out_n = blockIdx.x * 64 + b_row;
    const bool valid_n = out_n < N;
    const int KB = K >> 7;
    const int wrow_id = tid >> 1;
    const int whalf = tid & 1;
    const int grow = blockIdx.x * 64 + wrow_id;
    const bool wvalid = grow < N;
    const uint8_t* gw = q + (wvalid ? (size_t)grow * (size_t)(K >> 1) : 0);
    const __nv_bfloat16* gs = sc + (wvalid ? (size_t)grow * (size_t)KB : 0);
    const int swz = wrow_id & 7;

    __shared__ __align__(16) uint4 sw[64][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
    __shared__ float s_wsc[64];
    __shared__ float s_xsc[M_ROWS];

    float acc[MT][8];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;

    for (int kb = 0; kb < KB; ++kb) {
        const size_t woff = (size_t)kb * 64u + (size_t)whalf * 32u;
        const uint4 r0 = wvalid ? __ldg(reinterpret_cast<const uint4*>(gw + woff)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r1 = wvalid ? __ldg(reinterpret_cast<const uint4*>(gw + woff + 16u)) : make_uint4(0u, 0u, 0u, 0u);
        sw[wrow_id][(whalf * 4 + 0) ^ swz] = make_uint4(
            q4_unpack_lo(r0.x), q4_unpack_hi(r0.x), q4_unpack_lo(r0.y), q4_unpack_hi(r0.y));
        sw[wrow_id][(whalf * 4 + 1) ^ swz] = make_uint4(
            q4_unpack_lo(r0.z), q4_unpack_hi(r0.z), q4_unpack_lo(r0.w), q4_unpack_hi(r0.w));
        sw[wrow_id][(whalf * 4 + 2) ^ swz] = make_uint4(
            q4_unpack_lo(r1.x), q4_unpack_hi(r1.x), q4_unpack_lo(r1.y), q4_unpack_hi(r1.y));
        sw[wrow_id][(whalf * 4 + 3) ^ swz] = make_uint4(
            q4_unpack_lo(r1.z), q4_unpack_hi(r1.z), q4_unpack_lo(r1.w), q4_unpack_hi(r1.w));
        if (whalf == 0) s_wsc[wrow_id] = wvalid ? nc_bf16_to_f32_dev(__ldg(gs + kb)) : 0.0f;

        #pragma unroll
        for (int it = tid; it < M_ROWS * 8; it += 128) {
            const int row = it >> 3;
            const int chunk = it & 7;
            const int gm = m0 + row;
            const uint4 av = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(xh + (size_t)gm * (size_t)K + (size_t)(kb << 7) + (size_t)(chunk << 4)))
                : make_uint4(0u, 0u, 0u, 0u);
            sa[row][chunk ^ (row & 7)] = av;
        }
        if (tid < M_ROWS) {
            const int gm = m0 + tid;
            s_xsc[tid] = (gm < M) ? xsc[(size_t)gm * (size_t)KB + kb] : 0.0f;
        }
        __syncthreads();

        q4_i8v c[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) c[mi] = q4_i8v{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint4 bv = sw[b_row][ks ^ (b_row & 7)];
            const q4_i4v b = {(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int a_row = mi * 16 + l16;
                const uint4 av = sa[a_row][ks ^ (a_row & 7)];
                const q4_i4v af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
                c[mi] = q4_wmma_s8(af, b, c[mi]);
            }
        }
        const float ws = valid_n ? s_wsc[b_row] : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int mt0 = mi * 16 + 2 * i + hi;
                const int gm = m0 + mt0;
                if (gm < M) {
                    acc[mi][i] = fmaf(ws * s_xsc[mt0], i2f_fast(c[mi][i]), acc[mi][i]);
                }
            }
        }
        __syncthreads();
    }
    if (!valid_n) return;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m0 + mi * 16 + 2 * i + hi;
            if (gm < M) {
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                    y[(size_t)gm * (size_t)N + out_n] = nc_f32_to_bf16_dev(acc[mi][i]);
                else
                    y[(size_t)gm * (size_t)N + out_n] = acc[mi][i];
            }
        }
    }
#else
    (void)q; (void)sc; (void)xh; (void)xsc; (void)M; (void)N; (void)K; (void)y;
#endif
}

// Phase 8 Dense-Q4 prefill v2: 256-thread, rectangular N_TILE x (M_WARPS*MTW*16)
// tile with register prefetch across K128 blocks.  Each CTA stages a larger
// weight/activation tile into the same XOR-8 swizzled LDS, cutting weight reads
// and unpack work per token while preserving the exact per-output arithmetic
// order of the Phase 7 kernel (integer WMMA per K128 block, then one FP32 scale
// FMA).  Template geometry:
//   N_TILE=64/128 output rows, N_WARPS=N_TILE/16, M_WARPS=8/N_WARPS,
//   MTW = 16-token fragments per warp, M_ROWS=M_WARPS*MTW*16.
template <typename OutT, int N_TILE, int M_WARPS, int MTW, int MINB = 1>
__global__ void __launch_bounds__(256, MINB) k_q4_prefill_wmma_v2(
    const uint8_t* __restrict__ q, const __nv_bfloat16* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int N_WARPS = N_TILE / 16;
    static_assert(N_WARPS * M_WARPS == 8, "v2 tile must use 8 warps");
    constexpr int M_ROWS = M_WARPS * MTW * 16;
    constexpr int W_U4 = N_TILE * 4;   // 64 packed bytes = 4 uint4 per row and K128 block
    constexpr int A_U4 = M_ROWS * 8;   // 128 activation bytes = 8 uint4 per row
    static_assert(W_U4 % 256 == 0 && A_U4 % 256 == 0, "v2 tile mapping must divide 256 threads");
    constexpr int WPT = W_U4 / 256;
    constexpr int APT = A_U4 / 256;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int warp_n = warp % N_WARPS;
    const int warp_m = warp / N_WARPS;
    const int m0 = blockIdx.y * M_ROWS;
    const int b_row = warp_n * 16 + l16;
    const int out_n = blockIdx.x * N_TILE + b_row;
    const bool valid_n = out_n < N;
    const int KB = K >> 7;

    __shared__ __align__(16) uint4 sw[N_TILE][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
    __shared__ float s_wsc[N_TILE];
    __shared__ float s_xsc[M_ROWS];

    float acc[MTW][8];
    #pragma unroll
    for (int mi = 0; mi < MTW; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[mi][i] = 0.0f;

    uint4 wraw[WPT];
    uint4 araw[APT];
    float wsc_raw = 0.0f;
    float xsc_raw = 0.0f;

    auto load_blk = [&](int kbv) {
        const size_t woff = (size_t)kbv * 64u;
        #pragma unroll
        for (int i = 0; i < WPT; ++i) {
            const int idx = tid * WPT + i;
            const int row = idx >> 2;
            const int qchunk = idx & 3;
            const int grow = blockIdx.x * N_TILE + row;
            wraw[i] = (grow < N)
                ? __ldg(reinterpret_cast<const uint4*>(q + (size_t)grow * (size_t)(K >> 1) + woff + (size_t)qchunk * 16u))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < N_TILE) {
            const int grow = blockIdx.x * N_TILE + tid;
            wsc_raw = (grow < N) ? nc_bf16_to_f32_dev(__ldg(sc + (size_t)grow * (size_t)KB + kbv)) : 0.0f;
        }
        const size_t aoff = (size_t)kbv * 128u;
        #pragma unroll
        for (int i = 0; i < APT; ++i) {
            const int idx = tid * APT + i;
            const int row = idx >> 3;
            const int achunk = idx & 7;
            const int gm = m0 + row;
            araw[i] = (gm < M)
                ? __ldg(reinterpret_cast<const uint4*>(xh + (size_t)gm * (size_t)K + aoff + (size_t)achunk * 16u))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < M_ROWS) {
            const int gm = m0 + tid;
            xsc_raw = (gm < M) ? __ldg(xsc + (size_t)gm * (size_t)KB + kbv) : 0.0f;
        }
    };

    load_blk(0);
    for (int kb = 0; kb < KB; ++kb) {
        #pragma unroll
        for (int i = 0; i < WPT; ++i) {
            const int idx = tid * WPT + i;
            const int row = idx >> 2;
            const int qchunk = idx & 3;
            const uint4 r = wraw[i];
            const int swz = row & 7;
            sw[row][(2 * qchunk) ^ swz] = make_uint4(
                q4_unpack_lo(r.x), q4_unpack_hi(r.x), q4_unpack_lo(r.y), q4_unpack_hi(r.y));
            sw[row][(2 * qchunk + 1) ^ swz] = make_uint4(
                q4_unpack_lo(r.z), q4_unpack_hi(r.z), q4_unpack_lo(r.w), q4_unpack_hi(r.w));
        }
        #pragma unroll
        for (int i = 0; i < APT; ++i) {
            const int idx = tid * APT + i;
            const int row = idx >> 3;
            const int achunk = idx & 7;
            sa[row][achunk ^ (row & 7)] = araw[i];
        }
        if (tid < N_TILE) s_wsc[tid] = wsc_raw;
        if (tid < M_ROWS) s_xsc[tid] = xsc_raw;
        __syncthreads();

        if (kb + 1 < KB) load_blk(kb + 1);

        q4_i8v c[MTW];
        #pragma unroll
        for (int mi = 0; mi < MTW; ++mi) c[mi] = q4_i8v{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint4 bv = sw[b_row][ks ^ (b_row & 7)];
            const q4_i4v b = {(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
            #pragma unroll
            for (int mi = 0; mi < MTW; ++mi) {
                const int a_row = (warp_m * MTW + mi) * 16 + l16;
                const uint4 av = sa[a_row][ks ^ (a_row & 7)];
                const q4_i4v af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
                c[mi] = q4_wmma_s8(af, b, c[mi]);
            }
        }
        const float ws = valid_n ? s_wsc[b_row] : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < MTW; ++mi) {
            const int mi_glob = warp_m * MTW + mi;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int mt0 = mi_glob * 16 + 2 * i + hi;
                const int gm = m0 + mt0;
                if (gm < M) {
                    acc[mi][i] = fmaf(ws * s_xsc[mt0], i2f_fast(c[mi][i]), acc[mi][i]);
                }
            }
        }
        __syncthreads();
    }
    if (!valid_n) return;
    #pragma unroll
    for (int mi = 0; mi < MTW; ++mi) {
        const int mi_glob = warp_m * MTW + mi;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = m0 + mi_glob * 16 + 2 * i + hi;
            if (gm < M) {
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                    y[(size_t)gm * (size_t)N + out_n] = nc_f32_to_bf16_dev(acc[mi][i]);
                else
                    y[(size_t)gm * (size_t)N + out_n] = acc[mi][i];
            }
        }
    }
#else
    (void)q; (void)sc; (void)xh; (void)xsc; (void)M; (void)N; (void)K; (void)y;
#endif
}

// Variant selector for A/B benchmarking and rollback. 0 keeps the original
// Phase 7 64x32 kernel; 1..6 select v2 geometries.
inline int& q4_tile_variant_ref() {
    static int v = [] {
        const char* e = std::getenv("STRATA_NC_Q4_TILE");
        if (!e || !*e) return -1; // auto shape dispatch; 0 restores Phase 7 kernel
        if (!std::strcmp(e, "old") || !std::strcmp(e, "0")) return 0;
        if (!std::strcmp(e, "64x32")) return 1;
        if (!std::strcmp(e, "64x64")) return 2;
        if (!std::strcmp(e, "128x32")) return 3;
        if (!std::strcmp(e, "128x64")) return 4;
        if (!std::strcmp(e, "128x128")) return 5;
        if (!std::strcmp(e, "64x128")) return 6;
        return std::atoi(e);
    }();
    return v;
}

inline int q4_tile_variant_for(int M, int N, int K) {
    const int sel = q4_tile_variant_ref();
    if (sel >= 0) return sel;
    // Deterministic offline-tuned static table (no startup benchmark):
    // 64x128 wins nearly all long-prompt shapes; small resident batches keep
    // higher-occupancy 64x64/64x32 tiles instead of over-padding M to 128.
    if (M <= 512 && N <= 768) return 1;
    if (M <= 2048 && N <= 2048) return 2;
    if (M <= 2048 && N <= 3072 && K <= 2048) return 2;
    if (M <= 512 && K <= 1024) return 2;
    return 6;
}

template <typename OutT>
inline bool launch_q4_prefill_v2(
    const uint8_t* wq, const __nv_bfloat16* wsc,
    const int8_t* xh, const float* xsc,
    int M, int N, int K, OutT* C, cudaStream_t stream, int variant) {
#if defined(STRATA_USE_HIP)
    auto launch = [&](auto n_tile_tag, auto m_warps_tag, auto mtw_tag, auto minb_tag) {
        constexpr int NT = decltype(n_tile_tag)::value;
        constexpr int MW = decltype(m_warps_tag)::value;
        constexpr int MT = decltype(mtw_tag)::value;
        constexpr int MB = decltype(minb_tag)::value;
        constexpr int MR = MW * MT * 16;
        dim3 grid((unsigned)((N + NT - 1) / NT), (unsigned)((M + MR - 1) / MR));
        k_q4_prefill_wmma_v2<OutT, NT, MW, MT, MB><<<grid, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C);
    };
    constexpr auto B1 = std::integral_constant<int, 1>{};
    constexpr auto B2 = std::integral_constant<int, 2>{};
    switch (variant) {
        case 1: launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, B1); return true;
        case 2: launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, B1); return true;
        case 3: launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, B1); return true;
        case 4: launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, B1); return true;
        case 5: launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, B1); return true;
        case 6: launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, B1); return true;
        case 7: launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, B2); return true;
        case 8: launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, B2); return true;
        case 9: launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, B2); return true;
        default: return false;
    }
#else
    (void)wq; (void)wsc; (void)xh; (void)xsc; (void)M; (void)N; (void)K; (void)C; (void)stream; (void)variant;
    return false;
#endif
}

// Krater-style decode window on gfx1100 matrix units: K is split over SL waves per
// 32-row output tile so the small-M case has enough waves to fill the XTX. Each wave
// keeps its own WMMA fragments, writes the valid rows to LDS, and slice 0 reduces in
// fixed slice order. Works for M=1..6 and fused TP all-reduce (last-CTA epilogue).
template <typename OutT, int SL>
__global__ void __launch_bounds__(SL * 64) k_q4_decode_wmma_sliced(
    const uint8_t* __restrict__ q, const __nv_bfloat16* __restrict__ sc,
    const int8_t* __restrict__ xh, const float* __restrict__ xsc,
    int M, int N, int K, OutT* __restrict__ y, NcTpProducerAr ar) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int rg    = warp & 1;          // 16 output rows each: warps 0/1, 2/3, ...
    const int slice = warp >> 1;         // K slice
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int n0    = blockIdx.x * 32 + rg * 16;
    const int out_n = n0 + l16;
    const bool valid_n = out_n < N;
    const int KB = K >> 7;
    const int kb0 = (KB * slice) / SL;
    const int kb1 = (KB * (slice + 1)) / SL;
    const uint8_t* qrow = valid_n ? q + (size_t)out_n * (size_t)(K >> 1) : q;
    const __nv_bfloat16* srow = valid_n ? sc + (size_t)out_n * (size_t)KB : sc;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = kb0; kb < kb1; ++kb) {
        // Four independent exact-int32 chains hide the WMMA latency. Integer
        // addition is associative here, so this keeps the same exact block sum.
        q4_i8v c0 = {0, 0, 0, 0, 0, 0, 0, 0};
        q4_i8v c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        q4_i8v c2 = {0, 0, 0, 0, 0, 0, 0, 0};
        q4_i8v c3 = {0, 0, 0, 0, 0, 0, 0, 0};
        const int kbase = kb << 7;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k = kbase + (ks << 4);
            const uint2 wv = valid_n ? __ldg(reinterpret_cast<const uint2*>(qrow + (size_t)(k >> 1)))
                                     : make_uint2(0u, 0u);
            const q4_i4v b = {(int)q4_unpack_lo(wv.x), (int)q4_unpack_hi(wv.x),
                              (int)q4_unpack_lo(wv.y), (int)q4_unpack_hi(wv.y)};
            const uint4 a0 = (l16 < M) ? __ldg(reinterpret_cast<const uint4*>(xh + (size_t)l16 * K + k))
                                       : make_uint4(0u, 0u, 0u, 0u);
            const q4_i4v av = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
            if ((ks & 3) == 0)      c0 = q4_wmma_s8(av, b, c0);
            else if ((ks & 3) == 1) c1 = q4_wmma_s8(av, b, c1);
            else if ((ks & 3) == 2) c2 = q4_wmma_s8(av, b, c2);
            else              c3 = q4_wmma_s8(av, b, c3);
        }
        const float ws = valid_n ? nc_bf16_to_f32_dev(__ldg(srow + kb)) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int mt = 2 * i + hi;
            if (mt < M) {
                const int sum = c0[i] + c1[i] + c2[i] + c3[i];
                const float xs = xsc[(size_t)mt * (size_t)KB + kb];
                acc[i] = fmaf(ws * xs, i2f_fast(sum), acc[i]);
            }
        }
    }

    __shared__ float s_part[SL][32][8];
    if (valid_n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int mt = 2 * i + hi;
            if (mt < M) s_part[slice][rg * 16 + l16][mt] = acc[i];
        }
    }
    __syncthreads();

    if (slice == 0 && hi == 0 && valid_n) {
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt >= M) break;
            float s = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < SL; ++sl) s += s_part[sl][rg * 16 + l16][mt];
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                y[(size_t)mt * N + out_n] = nc_f32_to_bf16_dev(s);
            else
                y[(size_t)mt * N + out_n] = s;
        }
    }
    if (ar.enabled) nc_tp_producer_epilogue(ar);
#else
    (void)q; (void)sc; (void)xh; (void)xsc; (void)M; (void)N; (void)K; (void)y; (void)ar;
#endif
}

inline bool q4_wmma_decode_enabled() {
#if defined(STRATA_USE_HIP)
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_Q4_WMMA_DECODE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
#else
    return false;
#endif
}

template <typename OutT>
inline bool launch_q4_hip_wmma_decode(
    const uint8_t* wq, const __nv_bfloat16* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, uint8_t* act_scratch, cudaStream_t stream,
    bool act_prepared, const NcTpProducerAr* ar) {
#if defined(STRATA_USE_HIP)
    if (!q4_wmma_decode_enabled() || M < 1 || M > 6 || act_scratch == nullptr || !q4_prefill_wmma_available())
        return false;
    const int KB = K >> 7;
    if (KB < 1) return false;
    int8_t* xh = reinterpret_cast<int8_t*>(act_scratch);
    float* xsc = reinterpret_cast<float*>(xh + (size_t)M * (size_t)K);
    if (!act_prepared) {
        dim3 pg((unsigned)(K >> 7), (unsigned)M);
        k_s8k_act_prep<false><<<pg, 32, 0, stream>>>(A, K, xh, nullptr, xsc);
    }
    const dim3 grid((unsigned)((N + 31) / 32));
    const NcTpProducerAr par = (ar != nullptr) ? *ar : NcTpProducerAr{};
    const int sl_level = (KB >= 16) ? 3 : ((KB >= 8) ? 2 : ((KB >= 4) ? 1 : 0));
    switch (sl_level) {
        case 3: k_q4_decode_wmma_sliced<OutT, 8><<<grid, 8 * 64, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, par); break;
        case 2: k_q4_decode_wmma_sliced<OutT, 4><<<grid, 4 * 64, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, par); break;
        case 1: k_q4_decode_wmma_sliced<OutT, 2><<<grid, 2 * 64, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, par); break;
        default: k_q4_decode_wmma_sliced<OutT, 1><<<grid, 1 * 64, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, par); break;
    }
    return true;
#else
    (void)wq; (void)wsc; (void)A; (void)M; (void)N; (void)K; (void)C; (void)act_scratch;
    (void)stream; (void)act_prepared; (void)ar;
    return false;
#endif
}

template <typename OutT>
inline bool launch_q4_hip_prefill(
    const uint8_t* wq, const __nv_bfloat16* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, uint8_t* act_scratch, cudaStream_t stream,
    bool act_prepared) {
#if defined(STRATA_USE_HIP)
    if (M < 16 || act_scratch == nullptr || !q4_prefill_wmma_available() || (K & 127) != 0) return false;
    int8_t* xh = reinterpret_cast<int8_t*>(act_scratch);
    float* xsc = reinterpret_cast<float*>(xh + (size_t)M * (size_t)K);
    if (!act_prepared) {
        dim3 pg((unsigned)(K >> 7), (unsigned)M);
        k_s8k_act_prep<false><<<pg, 32, 0, stream>>>(A, K, xh, nullptr, xsc);
    }
    const int tile_variant = s8k::q4_tile_variant_for(M, N, K);
    if (tile_variant > 0 && s8k::launch_q4_prefill_v2<OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, tile_variant))
        return true;
    // MT=2 measured fastest on gfx1100 (better occupancy than MT=4 at chunk
    // 192/256); the arithmetic order per output element is unchanged.
    static const int q4_mt = [] {
        const char* e = std::getenv("STRATA_NC_Q4_MT");
        const int v = (e && *e) ? std::atoi(e) : 2;
        return (v == 1 || v == 2 || v == 4) ? v : 2;
    }();
    if (q4_mt == 1) {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 15) / 16));
        k_q4_prefill_wmma_lds<OutT, 1><<<grid, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C);
    } else if (q4_mt == 2) {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32));
        k_q4_prefill_wmma_lds<OutT, 2><<<grid, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C);
    } else {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        k_q4_prefill_wmma_lds<OutT, 4><<<grid, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C);
    }
    return true;
#else
    (void)wq; (void)wsc; (void)A; (void)M; (void)N; (void)K; (void)C; (void)act_scratch;
    (void)stream; (void)act_prepared;
    return false;
#endif
}

inline int q4_nw_override() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_Q4_NW");
        if (!e || !*e) return 0;
        const int n = std::atoi(e);
        return (n == 4 || n == 8 || n == 16 || n == 32) ? n : 0;
    }();
    return v;
}

// Phase 12 M3: wave override for multi-row Q4 producers (verify T=2..6).
// M=2..6 default to 32 waves after D2 3-pair/full-matrix gains and a D5
// JSON gain with matching responses; the env variable overrides any
// M=2..6 when set to 4, 8, 16 or 32.
inline int q4_multi_nw_override() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_NC_Q4_MULTI_NW");
        if (!e || !*e) return 0;
        const int n = std::atoi(e);
        return (n == 4 || n == 8 || n == 16 || n == 32) ? n : 0;
    }();
    return v;
}

template <int MT, typename OutT>
inline void launch_q4_gemv_multi_nw(
    const uint8_t* wq, const __nv_bfloat16* wsc, const int8_t* xh, const float* xsc,
    int M, int N, int K, OutT* C, cudaStream_t stream, NcTpProducerAr ar, int nw) {
    const dim3 g((N + nw - 1) / nw);
    switch (nw) {
        case 4:  k_q4_gemv_256<MT, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, ar); break;
        case 8:  k_q4_gemv_256<MT, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, ar); break;
        case 16: k_q4_gemv_256<MT, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, ar); break;
        case 32: k_q4_gemv_256<MT, OutT, 32, true><<<g, 1024, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, ar); break;
    }
}

}  // namespace s8k

template <typename OutT>
inline void launch_q4_decode_impl(
    const uint8_t* wq, const __nv_bfloat16* wsc, const __nv_bfloat16* A,
    int M, int N, int K, OutT* C, uint8_t* act_scratch, cudaStream_t stream,
    const NcTpProducerAr* ar, bool act_prepared = false) {
    int8_t* xh = reinterpret_cast<int8_t*>(act_scratch);
    float* xsc = reinterpret_cast<float*>(xh + (size_t)M * (size_t)K);
    {
        static const bool fused_prep_on = [] {
            const char* e = std::getenv("STRATA_NC_Q4_FUSED_PREP");
            return !(e && *e) || std::atoi(e) != 0;
        }();
        const size_t prep_smem = (((size_t)K + 15u) & ~size_t(15)) + (size_t)(K >> 7) * 4u;
        static const bool t1_consistent = [] {
            const char* e = std::getenv("STRATA_NC_T1_CONSISTENT");
            return e && *e && std::atoi(e) != 0;
        }();
        if (fused_prep_on && !t1_consistent && M == 1 && !act_prepared && A != nullptr &&
            (K & 127) == 0 && K > 0 && prep_smem <= 32768u) {
            const int ov = s8k::q4_nw_override();
            const int nw = (ov == 4 || ov == 8 || ov == 16 || ov == 32) ? ov : 32;
            const dim3 go((N + nw - 1) / nw);
            const bool ar_on = (ar != nullptr && ar->enabled);
#define NC_Q4_PREP_CASE(NWV) \
            if (nw == (NWV)) { \
                if (ar_on) { \
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) { \
                        s8k::k_q4_gemv_256_prep<(NWV), OutT, true><<<go, (NWV) * 32, (int)prep_smem, stream>>>(wq, wsc, A, N, K, C, *ar); \
                        return; \
                    } \
                } else { \
                    s8k::k_q4_gemv_256_prep<(NWV), OutT, false><<<go, (NWV) * 32, (int)prep_smem, stream>>>(wq, wsc, A, N, K, C, NcTpProducerAr{}); \
                    return; \
                } \
            }
            NC_Q4_PREP_CASE(4)
            NC_Q4_PREP_CASE(8)
            NC_Q4_PREP_CASE(16)
            NC_Q4_PREP_CASE(32)
#undef NC_Q4_PREP_CASE
        }
    }
    if (!act_prepared)
        s8k::k_s8k_act_prep<false><<<dim3(K >> 7, M), 32, 0, stream>>>(A, K, xh, nullptr, xsc);
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (M == 1) {
            const int ov = s8k::q4_nw_override();
            if (ov != 0) {
                const dim3 go((N + ov - 1) / ov);
                if (ar != nullptr && ar->enabled) {
                    if (ov == 4) s8k::k_q4_gemv_256<1, OutT, 4, true><<<go, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar);
                    else if (ov == 16) s8k::k_q4_gemv_256<1, OutT, 16, true><<<go, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar);
                    else if (ov == 32) s8k::k_q4_gemv_256<1, OutT, 32, true><<<go, 1024, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar);
                    else s8k::k_q4_gemv_256<1, OutT, 8, true><<<go, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar);
                } else {
                    if (ov == 4) s8k::k_q4_gemv_256<1, OutT, 4, false><<<go, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{});
                    else if (ov == 16) s8k::k_q4_gemv_256<1, OutT, 16, false><<<go, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{});
                    else if (ov == 32) s8k::k_q4_gemv_256<1, OutT, 32, false><<<go, 1024, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{});
                    else s8k::k_q4_gemv_256<1, OutT, 8, false><<<go, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{});
                }
                return;
            }
            if (ar != nullptr && ar->enabled) {
                s8k::k_q4_gemv_256<1, OutT, 32, true><<<dim3((N + 31) / 32), 1024, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar);
                return;
            }
        }
    }
    if (M == 1) {
        s8k::k_q4_gemv_256<1, OutT, 32, false><<<dim3((N + 31) / 32), 1024, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{});
        return;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (ar != nullptr && ar->enabled && M >= 2 && M <= 6) {
            // Multi-row verify producers use the same completion counter and
            // mapped-host exchange as the M=1 path. Every dispatched kernel
            // covers all N rows with the selected wave count and calls the
            // epilogue once per CTA after its output writes.
            const int multi_env = s8k::q4_multi_nw_override();
            const int multi_nw = multi_env != 0 ? multi_env : 32;
            if (multi_nw != 0) {
                switch (M) {
                    case 2: s8k::launch_q4_gemv_multi_nw<2, OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, *ar, multi_nw); break;
                    case 3: s8k::launch_q4_gemv_multi_nw<3, OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, *ar, multi_nw); break;
                    case 4: s8k::launch_q4_gemv_multi_nw<4, OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, *ar, multi_nw); break;
                    case 5: s8k::launch_q4_gemv_multi_nw<5, OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, *ar, multi_nw); break;
                    default: s8k::launch_q4_gemv_multi_nw<6, OutT>(wq, wsc, xh, xsc, M, N, K, C, stream, *ar, multi_nw); break;
                }
                return;
            }
            if (act_prepared || (K <= 1024 && N > 2048)) {
                const dim3 g((N + 15) / 16);
                switch (M) {
                    case 2: s8k::k_q4_gemv_256<2, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 3: s8k::k_q4_gemv_256<3, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 4: s8k::k_q4_gemv_256<4, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 5: s8k::k_q4_gemv_256<5, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    default: s8k::k_q4_gemv_256<6, OutT, 16, true><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                }
                return;
            }
            if (N <= 2048) {
                const dim3 g((N + 3) / 4);
                switch (M) {
                    case 2: s8k::k_q4_gemv_256<2, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 3: s8k::k_q4_gemv_256<3, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 4: s8k::k_q4_gemv_256<4, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    case 5: s8k::k_q4_gemv_256<5, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                    default: s8k::k_q4_gemv_256<6, OutT, 4, true><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                }
                return;
            }
            const dim3 g((N + 7) / 8);
            switch (M) {
                case 2: s8k::k_q4_gemv_256<2, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                case 3: s8k::k_q4_gemv_256<3, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                case 4: s8k::k_q4_gemv_256<4, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                case 5: s8k::k_q4_gemv_256<5, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
                default: s8k::k_q4_gemv_256<6, OutT, 8, true><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, *ar); break;
            }
            return;
        }
    }
    // A prepared multi-row activation is shared with the verify epilogue.
    // Use 16 waves for these tiles, retaining the T=1 launch policy above.
    if (act_prepared || (K <= 1024 && N > 2048)) {
        const dim3 g((N + 15) / 16);
        switch (M) {
            case 1: s8k::k_q4_gemv_256<1, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 2: s8k::k_q4_gemv_256<2, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 3: s8k::k_q4_gemv_256<3, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 4: s8k::k_q4_gemv_256<4, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 5: s8k::k_q4_gemv_256<5, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            default: s8k::k_q4_gemv_256<6, OutT, 16, false><<<g, 512, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
        }
        return;
    }
    if (N <= 2048) {
        const dim3 g((N + 3) / 4);
        switch (M) {
            case 1: s8k::k_q4_gemv_256<1, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 2: s8k::k_q4_gemv_256<2, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 3: s8k::k_q4_gemv_256<3, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 4: s8k::k_q4_gemv_256<4, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 5: s8k::k_q4_gemv_256<5, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            default: s8k::k_q4_gemv_256<6, OutT, 4, false><<<g, 128, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
        }
    } else {
        const dim3 g((N + 7) / 8);
        switch (M) {
            case 1: s8k::k_q4_gemv_256<1, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 2: s8k::k_q4_gemv_256<2, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 3: s8k::k_q4_gemv_256<3, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 4: s8k::k_q4_gemv_256<4, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            case 5: s8k::k_q4_gemv_256<5, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
            default: s8k::k_q4_gemv_256<6, OutT, 8, false><<<g, 256, 0, stream>>>(wq, wsc, xh, xsc, M, N, K, C, NcTpProducerAr{}); break;
        }
    }
}

void nc_q4_prefill_set_variant(int variant) {
    s8k::q4_tile_variant_ref() = variant;
}

void nc_quant_bf16_to_q4(const __nv_bfloat16* src, uint8_t* dst_q, __nv_bfloat16* dst_sc,
                         int N, int K, cudaStream_t stream) {
    const int64_t total_blks = (int64_t)N * (int64_t)(K >> 7);
    const int grid = (int)((total_blks + 3) / 4);
    s8k::k_quant_bf16_to_q4<<<grid, 128, 0, stream>>>(src, dst_q, dst_sc, N, K);
}

void nc_q4_linear(const __nv_bfloat16* A, const NcLinearWeight& W,
                  __nv_bfloat16* C, int M, uint8_t* act_scratch, cudaStream_t stream,
                  const NcTpProducerAr* ar, bool act_prepared) {
    if ((W.K & 255) != 0) return;
    if (M <= 6) {
        if (s8k::launch_q4_hip_wmma_decode<__nv_bfloat16>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, act_prepared, ar))
            return;
        launch_q4_decode_impl<__nv_bfloat16>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, ar, act_prepared);
        return;
    }
    if (s8k::launch_q4_hip_prefill<__nv_bfloat16>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, act_prepared))
        return;
    for (int m0 = 0; m0 < M; m0 += 6) {
        const int mc = std::min(6, M - m0);
        launch_q4_decode_impl<__nv_bfloat16>(W.q4_q, W.q4_sc, A + (size_t)m0 * W.K, mc, W.N, W.K,
                                             C + (size_t)m0 * W.N, act_scratch, stream, nullptr);
    }
}

void nc_q4_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                      float* C, int M, uint8_t* act_scratch, cudaStream_t stream, bool act_prepared) {
    if ((W.K & 255) != 0) return;
    if (M <= 6) {
        if (s8k::launch_q4_hip_wmma_decode<float>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, act_prepared, nullptr))
            return;
        launch_q4_decode_impl<float>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, nullptr, act_prepared);
        return;
    }
    if (s8k::launch_q4_hip_prefill<float>(W.q4_q, W.q4_sc, A, M, W.N, W.K, C, act_scratch, stream, false))
        return;
    for (int m0 = 0; m0 < M; m0 += 6) {
        const int mc = std::min(6, M - m0);
        launch_q4_decode_impl<float>(W.q4_q, W.q4_sc, A + (size_t)m0 * W.K, mc, W.N, W.K,
                                     C + (size_t)m0 * W.N, act_scratch, stream, nullptr);
    }
}

void nc_quant_bf16_to_s8k(const __nv_bfloat16* src, int8_t* dst_q, float* dst_sc,
                          int N, int K, cudaStream_t stream) {
    const int64_t total_blks = (int64_t)N * (K >> 6);
    const int grid = (int)((total_blks + 3) / 4);
    s8k::k_quant_bf16_to_s8k<<<grid, 128, 0, stream>>>(src, dst_q, dst_sc, N, K);
}

void nc_s8k_linear(const __nv_bfloat16* A, const NcLinearWeight& W,
                   __nv_bfloat16* C, int M, void* scratch, size_t scratch_bytes,
                   uint8_t* act_scratch, cudaStream_t stream,
                   const NcTpProducerAr* ar) {
    if (M <= 6) {
        s8k::launch_s8k_decode<__nv_bfloat16>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, act_scratch, stream, ar);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (scratch != nullptr && scratch_bytes >= (size_t)256 * (size_t)W.K * 2u + 4096u) {
        if (s8k::s8k_pp_use_x16()) {
            s8k::launch_pp_s8k_gemm<true, __nv_bfloat16>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, scratch, scratch_bytes, stream);
        } else {
            s8k::launch_pp_s8k_gemm<false, __nv_bfloat16>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, scratch, scratch_bytes, stream);
        }
        return;
    }
#endif
    for (int m0 = 0; m0 < M; m0 += 6) {
        int mc = std::min(6, M - m0);
        s8k::launch_s8k_decode<__nv_bfloat16>(W.s8_q, W.s8_sc, A + (size_t)m0 * W.K, mc, W.N, W.K, C + (size_t)m0 * W.N, act_scratch, stream);
    }
}

void nc_s8k_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                       float* C, int M, void* scratch, size_t scratch_bytes,
                       uint8_t* act_scratch, cudaStream_t stream) {
    if (M <= 6) {
        s8k::launch_s8k_decode<float>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, act_scratch, stream);
        return;
    }
#if !defined(STRATA_USE_HIP)
    if (scratch != nullptr && scratch_bytes >= (size_t)256 * (size_t)W.K * 2u + 4096u) {
        if (s8k::s8k_pp_use_x16()) {
            s8k::launch_pp_s8k_gemm<true, float>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, scratch, scratch_bytes, stream);
        } else {
            s8k::launch_pp_s8k_gemm<false, float>(W.s8_q, W.s8_sc, A, M, W.N, W.K, C, scratch, scratch_bytes, stream);
        }
        return;
    }
#endif
    for (int m0 = 0; m0 < M; m0 += 6) {
        int mc = std::min(6, M - m0);
        s8k::launch_s8k_decode<float>(W.s8_q, W.s8_sc, A + (size_t)m0 * W.K, mc, W.N, W.K, C + (size_t)m0 * W.N, act_scratch, stream);
    }
}

}  // namespace strata::nemochonk
