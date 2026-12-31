// Isolated MXFP4 expert W2 benchmark: current row-major direct_t1 layout/kernel
// vs a striped column-major 128-row x 32-column cell layout with exact zero-skip.
// Same weights/activations for both; timing includes the atomic output update.
#include "cuda_runtime.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
}
__device__ __forceinline__ float e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}
__device__ __forceinline__ float bf16u(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float dot8_exact(uint32_t packed, const uint16_t* x) {
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nib = (packed >> (4 * j)) & 15u;
        s = fmaf(e2m1_2x_reg(nib), bf16u(x[j]), s);
    }
    return s;
}
__device__ __forceinline__ float dot32_exact(uint4 wv, const uint16_t* x, float sc_half) {
    float b = dot8_exact(wv.x, x + 0) + dot8_exact(wv.y, x + 8)
            + dot8_exact(wv.z, x + 16) + dot8_exact(wv.w, x + 24);
    return b * sc_half;
}
// Baseline: exact copy of k_mxfp4_w2_accum_direct_t1 / det (one warp per output row,
// 128-thread block, four rows; task blocks outside [exp_start,exp_end) return).
__global__ void __launch_bounds__(128, 4) k_w2_row(
    const __nv_bfloat16* __restrict__ inter_in, const uint8_t* __restrict__ pool,
    size_t eb, size_t off_w2, size_t off_s2, const int32_t* topk_ids,
    const float* topk_wts, float* accum, int exp_start, int exp_end,
    int latent_dim, int inter_dim) {
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const uint8_t* base = pool + (size_t)(e - exp_start) * eb;
    const int nb = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(base + off_w2 + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = base + off_s2 + (int64_t)row * nb;
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)task * inter_dim);
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_exact(wv, xp + (blk << 5), sc_half);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd(&accum[row], acc * topk_wts[task]);
}
// Row-major layout with Q8_0 activation and AMD packed sudot4: no weight
// layout migration, same 32-weight blocks, 8 dot4 products instead of 32 BF16
// FMAs. This measures whether packed INT8 math helps even without zero skipping.
#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t spread4(uint32_t n16) {
    const uint32_t x = n16 & 0xFFFFu;
    return (x & 0x000Fu) | ((x & 0x00F0u) << 4) | ((x & 0x0F00u) << 8) | ((x & 0xF000u) << 12);
}
__device__ __forceinline__ uint32_t twice_row(uint32_t n) {
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u, m = (s << 5) - (s >> 3);
    return (neg & m) | (mag & ~m);
}
#endif
__global__ void __launch_bounds__(128, 4) k_w2_row_q8(
    const uint8_t* __restrict__ hq, const uint8_t* __restrict__ pool,
    size_t eb, size_t off_w2, size_t off_s2, const int32_t* topk_ids,
    const float* topk_wts, float* accum, int exp_start, int exp_end,
    int latent_dim, int inter_dim) {
#if defined(__HIP_PLATFORM_AMD__)
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;
    const uint8_t* base = pool + (size_t)(e - exp_start) * eb;
    const int nb = inter_dim >> 5;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(base + off_w2 + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = base + off_s2 + (int64_t)row * nb;
    const uint8_t* hqrow = hq + (size_t)task * (size_t)nb * 36u;
    float acc = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wp + blk * 4));
        const uint8_t* h = hqrow + (size_t)blk * 36u;
        const uint16_t hbits = *reinterpret_cast<const uint16_t*>(h);
        const float sa = __half2float(__ushort_as_half(hbits));
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(h + 4);
        int sum = 0;
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint32_t wlo = twice_row(spread4(ww[q4] & 0xFFFFu));
            const uint32_t whi = twice_row(spread4(ww[q4] >> 16));
            sum = __builtin_amdgcn_sudot4(true, wlo, true, codes[2 * q4], sum, false);
            sum = __builtin_amdgcn_sudot4(true, whi, true, codes[2 * q4 + 1], sum, false);
        }
        const float wscale = e8m0_to_f32(__ldg(sp + blk));
        acc = fmaf((float)sum * 0.5f, wscale * sa, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) atomicAdd(&accum[row], acc * topk_wts[task]);
#endif
}

// Column-major prototype: cell = 128 rows x 32 cols = 128 scale bytes + 32*64 weight bytes = 2176 B.
// One CTA per (task, 128-row stripe): 128 threads, one output row per thread.
// All threads share the same activation column, so exact BF16 zeros skip uniformly
// (no weight-byte load, no decode, no FMA for zero columns).
__global__ void __launch_bounds__(128, 2) k_w2_col(
    const __nv_bfloat16* __restrict__ inter_in, const uint8_t* __restrict__ colpool,
    size_t col_eb, const int32_t* topk_ids, const float* topk_wts,
    float* accum, int exp_start, int exp_end, int latent_dim, int inter_dim) {
    __shared__ uint16_t sx[4096];
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int stripe = blockIdx.x;
    const int r = threadIdx.x; // 0..127
    const int row = stripe * 128 + r;
    const uint16_t* xg = reinterpret_cast<const uint16_t*>(inter_in + (int64_t)task * inter_dim);
    for (int c = r; c < inter_dim; c += 128) sx[c] = xg[c];
    __syncthreads();
    const uint8_t* base = colpool + (size_t)(e - exp_start) * col_eb;
    const int ncell = inter_dim >> 5;
    const int j = r & 63;
    const bool high = (r >= 64);
    float acc = 0.0f;
    for (int b = 0; b < ncell; ++b) {
        const uint16_t* xcell = sx + (b << 5);
        bool any = false;
        #pragma unroll
        for (int c = 0; c < 32; ++c) any |= (xcell[c] != 0);
        if (!any) continue;
        const uint8_t* cell = base + ((size_t)stripe * ncell + b) * 2176u;
        const float sc_half = 0.5f * e8m0_to_f32(cell[r]);
        const uint8_t* wcol = cell + 128 + j;
        float local = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            const uint16_t xb = xcell[c];
            if (xb == 0) continue;
            const uint8_t byte = __ldg(wcol + (size_t)c * 64u);
            const uint32_t nib = high ? (byte >> 4) : (byte & 15u);
            local = fmaf(e2m1_2x_reg(nib), bf16u(xb), local);
        }
        acc += local * sc_half;
    }
    atomicAdd(&accum[row], acc * topk_wts[task]);
}

// Krater-style optimized column prototype (mxfp4_col.cu entries), adapted to
// one expert/token per block: 32 waves/CTA, AMD packed sudot4, Q8_0 activation
// cells (FP16 scale + 32 int8 nonnegative codes in a 36-byte block), exact
// zero-column skip at 32-column-cell granularity.
#if defined(__HIP_PLATFORM_AMD__)
using v8u = unsigned __attribute__((ext_vector_type(8), aligned(4)));
__device__ __forceinline__ uint32_t nz_bytes(uint32_t v) {
    v = (v + 0x7f7f7f7fu) & 0x80808080u;
    return ((v >> 7) * 0x01020408u) >> 24 & 15u;
}
__device__ __forceinline__ uint32_t twice(uint32_t n) {
    const uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, n & 0x07070707u);
    const uint32_t neg = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, n & 0x07070707u);
    const uint32_t s = n & 0x08080808u, m = (s << 5) - (s >> 3);
    return (neg & m) | (mag & ~m);
}
__device__ __forceinline__ void col_entries(const uint8_t* w, const uint8_t* hq,
                                            int wave, int lane, float* part) {
    constexpr int kRowsK = 768, kCells = 128, kWaves = 32, kColCell = 2176, kColStripe = 128;
    float acc[4] = {};
    const bool top = lane >= 16;
    const int d4 = 4 * (lane & 15);
    const uint32_t* const base = reinterpret_cast<const uint32_t*>(w + d4);
    constexpr int PER = kCells / kWaves;
    const int b0 = wave * PER;
#pragma unroll 1
    for (int i = 0; i < PER; ++i) {
        const int b = b0 + i;
        const uint8_t* h = hq + (size_t)b * 36;
        const uint16_t hbits = *reinterpret_cast<const uint16_t*>(h);
        const float sa = __half2float(__ushort_as_half(hbits));
        const v8u q = *reinterpret_cast<const v8u*>(h + 4);
        uint32_t mask = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) mask |= nz_bytes(q[k]) << (4 * k);
        if (mask == 0) continue;
        const uint32_t* const cell = base + (size_t)b * (kColCell / 4);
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
                code[k >> 2] |= (on ? (q[c >> 2] >> (8 * (c & 3))) & 255u : 0u) << (8 * (k & 3));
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
                    const uint32_t four = twice(r[j] >> (top ? 4 : 0));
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
    for (int j = 0; j < 4; ++j) part[(half + d4 + j) * kWaves + wave] = acc[j];
}
#endif
__global__ void __launch_bounds__(1024) k_w2_col_opt(
    const uint8_t* __restrict__ colpool, size_t col_eb,
    const uint8_t* __restrict__ hq, const int32_t* topk_ids, const float* topk_wts,
    float* accum, int exp_start, int exp_end, int latent, int inter) {
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int kCells = 128, kColCell = 2176;
    __shared__ float part[128 * 32];
    const int task = blockIdx.y;
    const int e = topk_ids[task];
    if (e < exp_start || e >= exp_end) return;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const uint8_t* w = colpool + (size_t)(e - exp_start) * col_eb
                     + (size_t)blockIdx.x * kCells * kColCell;
    const uint8_t* hqx = hq + (size_t)task * kCells * 36;
    col_entries(w, hqx, wave, lane, part);
    __syncthreads();
    if (tid < 128) {
        float s[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) s[k] = part[tid * 32 + k];
#pragma unroll
        for (int k = 16; k > 0; k >>= 1)
#pragma unroll
            for (int j = 0; j < k; ++j) s[j] += s[j + k];
        atomicAdd(&accum[blockIdx.x * 128 + tid], s[0] * topk_wts[task]);
    }
#endif
}

static inline uint16_t f2bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32_host(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

int main(int argc, char** argv) {
    const int K = 10, latent = 768, inter = 4096;
    const int active_e = 5; // per-rank active expert IDs (typical top-k split across 2 ranks)
    const int iters = argc > 1 ? std::atoi(argv[1]) : 120;
    const float zeros_list[] = {0.0f, 0.25f, 0.5f, 0.75f, 0.9f};
    const int E = 5;
    const size_t row_packed_per = (size_t)latent * inter / 2;
    const size_t row_scale_per = (size_t)latent * (inter / 32);
    const size_t row_eb = row_packed_per + row_scale_per;
    const size_t col_eb = (size_t)(latent / 128) * (inter / 32) * 2176u;
    if (col_eb != row_eb) { std::fprintf(stderr, "size mismatch %zu %zu\n", col_eb, row_eb); return 2; }
    std::mt19937 rng(424242);
    std::vector<uint8_t> hrow((size_t)E * row_eb), hcol((size_t)E * col_eb);
    for (size_t i = 0; i < hrow.size(); ++i) hrow[i] = (uint8_t)(rng() & 0xff);
    // Sanitize E8M0 scales to finite small powers around 0.03..1 so outputs are finite.
    for (int e = 0; e < E; ++e)
        for (size_t r = 0; r < (size_t)latent; ++r)
            for (int b = 0; b < inter / 32; ++b)
                hrow[(size_t)e * row_eb + row_packed_per + r * (inter / 32) + b] = (uint8_t)(122 + (rng() % 4));
    auto row_nib = [&](int e, int row, int col) -> uint8_t {
        const uint8_t* rp = hrow.data() + (size_t)e * row_eb;
        uint8_t byte = rp[(size_t)row * (inter / 2) + (col >> 1)];
        return (col & 1) ? (byte >> 4) : (byte & 15u);
    };
    for (int e = 0; e < E; ++e) {
        const uint8_t* rp = hrow.data() + (size_t)e * row_eb;
        const uint8_t* rs = rp + row_packed_per;
        uint8_t* cp = hcol.data() + (size_t)e * col_eb;
        for (int s = 0; s < latent / 128; ++s)
            for (int b = 0; b < inter / 32; ++b) {
                uint8_t* cell = cp + ((size_t)s * (inter / 32) + b) * 2176u;
                for (int j = 0; j < 128; ++j) cell[j] = rs[(size_t)(s * 128 + j) * (inter / 32) + b];
                for (int c = 0; c < 32; ++c)
                    for (int j = 0; j < 64; ++j) {
                        const int col = b * 32 + c;
                        const uint8_t lo = row_nib(e, s * 128 + j, col);
                        const uint8_t hi = row_nib(e, s * 128 + j + 64, col);
                        cell[128 + c * 64 + j] = (uint8_t)(lo | (hi << 4));
                    }
            }
    }
    uint8_t *d_row = nullptr, *d_col = nullptr;
    check(cudaMalloc(&d_row, hrow.size()), "drow");
    check(cudaMalloc(&d_col, hcol.size()), "dcol");
    check(cudaMemcpy(d_row, hrow.data(), hrow.size(), cudaMemcpyHostToDevice), "cpyrow");
    check(cudaMemcpy(d_col, hcol.data(), hcol.size(), cudaMemcpyHostToDevice), "cpycol");
    int32_t h_ids[10] = {0, 1, 2, 3, 4, 256, 257, 258, 259, 260};
    float h_wts[10] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int32_t* d_ids = nullptr; float* d_wts = nullptr; float* d_acc = nullptr; __nv_bfloat16* d_x = nullptr;
    uint8_t* d_hq = nullptr;
    check(cudaMalloc(&d_ids, sizeof(h_ids)), "ids");
    check(cudaMalloc(&d_wts, sizeof(h_wts)), "wts");
    check(cudaMalloc(&d_acc, (size_t)latent * 4), "acc");
    check(cudaMalloc(&d_x, (size_t)K * inter * 2), "x");
    check(cudaMalloc(&d_hq, (size_t)K * (inter / 32) * 36), "hq");
    check(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice), "cpids");
    check(cudaMemcpy(d_wts, h_wts, sizeof(h_wts), cudaMemcpyHostToDevice), "cpwts");
    cudaStream_t stream; check(cudaStreamCreate(&stream), "stream");
    cudaEvent_t e0, e1; check(cudaEventCreate(&e0), "e0"); check(cudaEventCreate(&e1), "e1");
    std::printf("W2 prototype K=%d active_local=%d latent=%d inter=%d row_bytes=%zu col_bytes=%zu\n",
                K, active_e, latent, inter, row_eb, col_eb);
    for (float zfrac : zeros_list) {
        std::vector<uint16_t> hx((size_t)K * inter);
        std::normal_distribution<float> nd(0.22f, 0.18f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (int t = 0; t < K; ++t)
            for (int c = 0; c < inter; ++c) {
                float v = std::fabs(nd(rng));
                if (ud(rng) < zfrac) v = 0.0f;
                hx[(size_t)t * inter + c] = f2bf16(v);
            }
        std::vector<uint8_t> hhq((size_t)K * (inter / 32) * 36, 0);
        for (int t = 0; t < K; ++t)
            for (int b = 0; b < inter / 32; ++b) {
                uint8_t* h = hhq.data() + ((size_t)t * (inter / 32) + b) * 36;
                float amax = 0.0f;
                for (int c = 0; c < 32; ++c) amax = std::max(amax, std::fabs(bf16_to_f32_host(hx[(size_t)t * inter + b * 32 + c])));
                const float scale = amax / 127.0f;
                __half hs = __float2half_rn(scale);
                uint16_t hb; std::memcpy(&hb, &hs, 2);
                std::memcpy(h, &hb, 2);
                for (int c = 0; c < 32; ++c) {
                    const float v = bf16_to_f32_host(hx[(size_t)t * inter + b * 32 + c]);
                    int qv = 0;
                    if (scale > 0.0f) qv = (int)std::lrintf(v / scale);
                    if (qv < 0) qv = 0; if (qv > 127) qv = 127;
                    h[4 + c] = (uint8_t)(int8_t)qv;
                }
            }
        check(cudaMemcpyAsync(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, stream), "cpx");
        check(cudaMemcpyAsync(d_hq, hhq.data(), hhq.size(), cudaMemcpyHostToDevice, stream), "cphq");
        check(cudaStreamSynchronize(stream), "syncx");
        dim3 grow((latent + 3) / 4, K), gcol(latent / 128, K);
        auto launch_row = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z0");
            k_w2_row<<<grow, 128, 0, stream>>>((const __nv_bfloat16*)d_x, d_row, row_eb, 0,
                row_packed_per, d_ids, d_wts, d_acc, 0, E, latent, inter);
        };
        auto launch_col = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z1");
            k_w2_col<<<gcol, 128, 0, stream>>>((const __nv_bfloat16*)d_x, d_col, col_eb, d_ids, d_wts,
                d_acc, 0, E, latent, inter);
        };
        auto launch_col_opt = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z2");
            k_w2_col_opt<<<dim3(latent / 128, K), 1024, 0, stream>>>(d_col, col_eb, d_hq, d_ids, d_wts,
                d_acc, 0, E, latent, inter);
        };
        auto launch_row_q8 = [&]() {
            check(cudaMemsetAsync(d_acc, 0, (size_t)latent * 4, stream), "z3");
            k_w2_row_q8<<<grow, 128, 0, stream>>>(d_hq, d_row, row_eb, 0, row_packed_per,
                d_ids, d_wts, d_acc, 0, E, latent, inter);
        };
        for (int w = 0; w < 20; ++w) { launch_row(); launch_col(); launch_col_opt(); launch_row_q8(); }
        check(cudaStreamSynchronize(stream), "warm");
        float ms_row = 0, ms_col = 0, ms_opt = 0, ms_rq = 0;
        std::vector<float> out_row(latent), out_col(latent), out_opt(latent), out_rq(latent);
        check(cudaEventRecord(e0, stream), "r0");
        for (int i = 0; i < iters; ++i) launch_row();
        check(cudaEventRecord(e1, stream), "r1");
        check(cudaStreamSynchronize(stream), "sr");
        check(cudaEventElapsedTime(&ms_row, e0, e1), "er");
        check(cudaMemcpy(out_row.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "or");
        check(cudaEventRecord(e0, stream), "c0");
        for (int i = 0; i < iters; ++i) launch_col();
        check(cudaEventRecord(e1, stream), "c1");
        check(cudaStreamSynchronize(stream), "sc");
        check(cudaEventElapsedTime(&ms_col, e0, e1), "ec");
        check(cudaMemcpy(out_col.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "oc");
        check(cudaEventRecord(e0, stream), "o0");
        for (int i = 0; i < iters; ++i) launch_col_opt();
        check(cudaEventRecord(e1, stream), "o1");
        check(cudaStreamSynchronize(stream), "so");
        check(cudaEventElapsedTime(&ms_opt, e0, e1), "eo");
        check(cudaMemcpy(out_opt.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "oo");
        check(cudaEventRecord(e0, stream), "q0");
        for (int i = 0; i < iters; ++i) launch_row_q8();
        check(cudaEventRecord(e1, stream), "q1");
        check(cudaStreamSynchronize(stream), "sq");
        check(cudaEventElapsedTime(&ms_rq, e0, e1), "eq");
        check(cudaMemcpy(out_rq.data(), d_acc, (size_t)latent * 4, cudaMemcpyDeviceToHost), "oq");
        double max_abs = 0, max_rel = 0, opt_abs = 0, opt_rel = 0, rq_abs = 0, rq_sq = 0;
        double sq_ref = 0, sq_err = 0, row_peak = 0;
        for (int i = 0; i < latent; ++i) {
            double ad = std::fabs((double)out_row[i] - (double)out_col[i]);
            max_abs = std::max(max_abs, ad);
            max_rel = std::max(max_rel, ad / (std::fabs((double)out_row[i]) + 1e-5));
            double ao = std::fabs((double)out_row[i] - (double)out_opt[i]);
            opt_abs = std::max(opt_abs, ao);
            opt_rel = std::max(opt_rel, ao / (std::fabs((double)out_row[i]) + 1e-5));
            sq_ref += (double)out_row[i] * (double)out_row[i];
            sq_err += (double)((double)out_row[i] - (double)out_opt[i]) * ((double)out_row[i] - (double)out_opt[i]);
            row_peak = std::max(row_peak, std::fabs((double)out_row[i]));
            rq_abs = std::max(rq_abs, std::fabs((double)out_row[i] - (double)out_rq[i]));
            rq_sq += (double)((double)out_row[i] - (double)out_rq[i]) * ((double)out_row[i] - (double)out_rq[i]);
        }
        std::printf("zeros=%.2f row_us=%.2f row_q8_us=%.2f row_q8_speedup=%.2fx row_q8_rms_rel=%.3g row_q8_abs=%.3g | col_opt_us=%.2f opt_speedup=%.3fx opt_rms_rel=%.3g | col_naive_us=%.2f\n",
                    zfrac, 1000.0 * ms_row / iters, 1000.0 * ms_rq / iters,
                    ms_row / std::max(ms_rq, 1e-9f), std::sqrt(rq_sq / std::max(sq_ref, 1e-30)), rq_abs,
                    1000.0 * ms_opt / iters, ms_row / std::max(ms_opt, 1e-9f),
                    std::sqrt(sq_err / std::max(sq_ref, 1e-30)), 1000.0 * ms_col / iters);
    }
    return 0;
}
