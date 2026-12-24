// src/kernels/cuda/mtp_batch.cu - the kernels of the batched MTP drafter (include/strata/core/mtp_batch.hpp): each slot's K/V of the
// draft layer in a ring of its last W cells (FP16), one append for the round's rows, one attention over every slot's ring.
// Drafts only: the verify window decides every token, so nothing here has to match the one-row drafter bit for bit.
#include "strata/kernels/mtp_batch.hpp"
#include "strata/kernels/kacq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int HD = 256, GQA = 8, CH = 128;   // head width, queries a K/V head, keys a chunk

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mtp batch ") + what + ": " + cudaGetErrorString(e));
}

// row r's K and V (NKV heads of HD floats each) to its slot's ring at cell % W; ring: [slot][K, V][head][W][HD] halves
__global__ void __launch_bounds__(HD) ring_append_kernel(const float* __restrict__ k, const float* __restrict__ v, const int32_t* __restrict__ row_slot,
                                                         const int32_t* __restrict__ cell, __half* __restrict__ ring, int nkv, int W) { STRATA_KACQ();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t head = (size_t) W * HD, at = (size_t) (cell[r] % W) * HD + d;
    __half* const base = ring + (size_t) row_slot[r] * 2 * nkv * head + (size_t) h * head;
    const size_t src = ((size_t) r * nkv + h) * HD + d;
    base[at] = __float2half(k[src]);
    base[(size_t) nkv * head + at] = __float2half(v[src]);
}

// Slot blockIdx.z, K/V head blockIdx.x, ring positions [chunk * CH, + CH): the partial softmax of its GQA queries.  part (one query):
// max, sum, then HD values.  A ring position i holds the newest cell c <= p with c % W == i; it is read when c >= lo.
__global__ void __launch_bounds__(HD) ring_attn_kernel(const float* __restrict__ q, const __half* __restrict__ ring, const int32_t* __restrict__ slot,
                                                       const int32_t* __restrict__ last, const int32_t* __restrict__ first, float* __restrict__ part,
                                                       int nkv, int W) { STRATA_KACQ();
    __shared__ __align__(16) float Q[GQA * HD];
    __shared__ float S[2][CH][GQA];
    __shared__ float ml[GQA][2];
    const int i = blockIdx.z, h = blockIdx.x, c0 = blockIdx.y * CH, t = threadIdx.x;
    const int p = last[i], lo = first[i], chunks = W / CH;
    float* const out = part + (((size_t) i * nkv + h) * chunks + blockIdx.y) * GQA * (HD + 2);
    if (p - lo + 1 < W) {   // a part-filled ring: is any position of this chunk in [lo, p]?
        const int a = lo % W, n = p - lo + 1;
        const int off = ((c0 - a) % W + W) % W;             // the chunk's first position, counted from lo's
        if (n <= 0 || (off >= n && off + CH <= W)) {         // (no wrap back to lo inside the chunk)
            if (t < GQA) out[t * (HD + 2)] = -INFINITY;
            return;
        }
    }
    const size_t head = (size_t) W * HD;
    const __half* const K = ring + (size_t) slot[i] * 2 * nkv * head + (size_t) h * head + (size_t) c0 * HD;
    const __half* const V = K + (size_t) nkv * head;
    const float scale = rsqrtf((float) HD);
    for (int g = 0; g < GQA; ++g) Q[g * HD + t] = q[(((size_t) i * nkv + h) * GQA + g) * HD + t] * scale;
    __syncthreads();
    {   // S: key kt, one half of the dims a thread
        const int kt = t % CH, half = t / CH;
        const int back = ((p - (c0 + kt)) % W + W) % W;     // cells behind p
        const bool live = p - back >= lo;
        float acc[GQA];
#pragma unroll
        for (int g = 0; g < GQA; ++g) acc[g] = 0.0f;
        if (live) {
            const __half2* kr = reinterpret_cast<const __half2*>(K + (size_t) kt * HD + half * (HD / 2));
#pragma unroll 8
            for (int d = 0; d < HD / 4; ++d) {
                const float2 kv = __half22float2(kr[d]);
#pragma unroll
                for (int g = 0; g < GQA; ++g) {
                    const float2 qv = *reinterpret_cast<const float2*>(&Q[g * HD + half * (HD / 2) + d * 2]);
                    acc[g] = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, acc[g]));
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GQA; ++g) S[half][kt][g] = live ? acc[g] : -INFINITY;
    }
    __syncthreads();
    {   // 32 threads a query
        const int g = t / 32, u = t % 32;
        float s[CH / 32], m = -INFINITY;
#pragma unroll
        for (int j = 0; j < CH / 32; ++j) { s[j] = S[0][j * 32 + u][g] + S[1][j * 32 + u][g]; m = fmaxf(m, s[j]); }
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
        float l = 0.0f;
#pragma unroll
        for (int j = 0; j < CH / 32; ++j) { const float e = s[j] == -INFINITY ? 0.0f : __expf(s[j] - m); S[0][j * 32 + u][g] = e; l += e; }
#pragma unroll
        for (int x = 1; x < 32; x <<= 1) l += __shfl_xor_sync(0xffffffffu, l, x);
        if (u == 0) { ml[g][0] = m; ml[g][1] = l; }
    }
    __syncthreads();
    float o[GQA];
#pragma unroll
    for (int g = 0; g < GQA; ++g) o[g] = 0.0f;
#pragma unroll 8
    for (int k = 0; k < CH; ++k) {
        const float v = __half2float(V[(size_t) k * HD + t]);   // (a position not written yet: zeros, and its weight is 0)
#pragma unroll
        for (int g = 0; g < GQA; ++g) o[g] = fmaf(S[0][k][g], v, o[g]);
    }
#pragma unroll
    for (int g = 0; g < GQA; ++g) out[g * (HD + 2) + 2 + t] = o[g];
    if (t < GQA * 2) out[(t >> 1) * (HD + 2) + (t & 1)] = ml[t >> 1][t & 1];
}

__global__ void __launch_bounds__(HD) ring_merge_kernel(const float* __restrict__ part, float* __restrict__ attn, int chunks) { STRATA_KACQ();
    const int a = blockIdx.x, g = blockIdx.y, d = threadIdx.x;   // a = slot * nkv + head
    const float* const base = part + ((size_t) a * chunks) * GQA * (HD + 2) + g * (HD + 2);
    const size_t step = (size_t) GQA * (HD + 2);
    float M = -INFINITY, L = 0.0f, o = 0.0f;
    for (int c = 0; c < chunks; ++c) M = fmaxf(M, base[c * step]);
    for (int c = 0; c < chunks; ++c) {
        const float m = base[c * step];
        if (m == -INFINITY) continue;
        const float w = __expf(m - M);
        L += w * base[c * step + 1];
        o = fmaf(w, base[c * step + 2 + d], o);
    }
    attn[((size_t) a * GQA + g) * HD + d] = L > 0.0f ? o / L : 0.0f;
}

// the round's drafts and probabilities to the host, the token last
__global__ void publish_kernel(const int32_t* __restrict__ ids, const float* __restrict__ probs, int n, int32_t* out, float* out_p) { STRATA_KACQ();
    const int t = threadIdx.x;
    if (t < n) ((volatile float*) out_p)[t] = probs[t];
    __threadfence_system();
    if (t < n) ((volatile int32_t*) out)[t] = ids[t];
    __threadfence_system();
}
}  // namespace

size_t mtp_ring_bytes(int nkv, int W) { return (size_t) 2 * nkv * W * HD * sizeof(__half); }
size_t mtp_ring_part_floats(int n_slots, int nkv, int W) { return (size_t) n_slots * nkv * (W / CH) * GQA * (HD + 2); }

void mtp_ring_append(const float* k, const float* v, const int32_t* row_slot, const int32_t* cell, void* ring, int rows, int nkv, int W, void* stream) {
    ring_append_kernel<<<dim3(rows, nkv), HD, 0, (cudaStream_t) stream>>>(k, v, row_slot, cell, (__half*) ring, nkv, W);
    check("append");
}
void mtp_ring_attention(const float* q, const void* ring, const int32_t* slot, const int32_t* last, const int32_t* first, float* part, float* attn,
                        int n_slots, int nkv, int W, void* stream) {
    if (W % CH != 0) throw std::invalid_argument("mtp batch: the ring is a multiple of 128 cells");
    ring_attn_kernel<<<dim3(nkv, W / CH, n_slots), HD, 0, (cudaStream_t) stream>>>(q, (const __half*) ring, slot, last, first, part, nkv, W);
    check("attention");
    ring_merge_kernel<<<dim3(n_slots * nkv, GQA), HD, 0, (cudaStream_t) stream>>>(part, attn, W / CH);
    check("attention merge");
}
void mtp_publish(const int32_t* ids, const float* probs, int n, int32_t* out, float* out_p, void* stream) {
    publish_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, probs, n, out, out_p);
    check("publish");
}
}  // namespace strata::kernels
