// [claude 12-15] multi-stream W1: the exact wide Q8_0 GEMV on gfx11 matrix cores (Qwen4 geometry only; included by
// megakernel_gdn.cu and native_mmvq.cu under geometry_selected).  y[j][r] = sum over the row's 32-value blocks, every
// output BITWISE native_mmvq_wave_exact_kernel / gemv_q80_body's (the canonical virtual-warp order):
//   lane L = 4 b0 + q, g: chain c(b, q) = sum over k = b, b + 32, ... of (d0 * d1) * float(dot8(w seg q, x seg q)), b = b0 + 8 g;
//   v_L = ((c(b0) + c(b0+8)) + c(b0+16)) + c(b0+24); the xor butterfly 16, 8, 4, 2, 1 over L, lane 0's tree.
// The 8-byte segment dots are exact int32 from v_wmma_i32_16x16x16_iu8 (16 output columns = 8 activation columns x 2
// segments: B column n < 8 holds column n's segment in k 0-7, n >= 8 column n-8's next segment in k 8-15); a wave
// runs one b0 (8 waves a block, 16 weight rows), the chains and the g sum in registers, the butterfly tree from LDS.
// Harness q80wmma.cpp: bitwise at 8/16/32 columns, 2048->4096 8 cols 31.0 -> 13.6 us, 16 cols 43.2 -> 20.9 us.
#pragma once
#if defined(STRATA_USE_HIP)
namespace q80w {
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8 __attribute__((ext_vector_type(8)));
struct Map { int pitch = 0, nr = 0, cshift = 30, cgap = 0, cadd = 0; int rlo[8] = {}, radd[8] = {}; };
__device__ __forceinline__ int b2(const int8_t* p, int i) {
    const uint16_t* x = reinterpret_cast<const uint16_t*>(p);
    return int(x[2 * i]) | (int(x[2 * i + 1]) << 16);
}
template <int CT>
__global__ void __launch_bounds__(256) kern(const Q80Block* __restrict__ w, Map m, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int NC = 8 * CT, WAVES = 4, BPI = 32;
    __shared__ float V[8][4][16][NC];
    const int l = threadIdx.x & 31, b0 = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4, h = (l & 15) >> 3, jn = l & 7;
    const int row0 = blockIdx.x * 16, bpr = n_in / 32;
    // this lane's weight row (r16), through the TP alias map where there is one
    const int row = row0 + r16;
    int pitch = bpr, prow = row;
    if (m.pitch > 0) {
        pitch = m.pitch;
        int add = m.radd[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (k < m.nr && row >= m.rlo[k]) add = m.radd[k];
        prow = row + add;
    }
    const Q80Block* __restrict__ wrow = w + std::size_t(prow) * pitch;
    float v1[CT][8], v2[CT][8];
#pragma unroll
    for (int g = 0; g < WAVES; ++g) {
        float c1[CT][8], c2[CT][8];
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) { c1[t][i] = 0.0f; c2[t][i] = 0.0f; }
        for (int k = b0 + 8 * g; k < bpr; k += BPI) {
            const Q80Block* wb = wrow + k + m.cadd + (k >> m.cshift) * m.cgap;
            // [claude 12-19] two 16-byte loads (a Q8_0 block is 2-byte aligned; gfx11 unaligned global loads, as rdna_mmvq's
            // ld32u) instead of 16 two-byte loads: the same bytes, so the same ints.  Harness rowcost-20261219/h/q80pf:
            // bitwise; 2048->2048 12.4 -> 10.2 us (8 cols), 2048->4096 16 cols 23.9 -> 22.8, 4096->2048 17.9 -> 17.0
            typedef i4 i4u __attribute__((aligned(2)));
            const i4 A1 = *reinterpret_cast<const i4u*>(wb->qs);
            const i4 A2 = *reinterpret_cast<const i4u*>(wb->qs + 16);
            const float dme = __half2float(wb->d);
            float d0[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) d0[i] = __shfl(dme, 2 * i + hi, 32);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int j = t * 8 + jn;
                i4 B1 = i4{0, 0, 0, 0}, B2 = i4{0, 0, 0, 0};
                float d1 = 0.0f;
                if (j < ncols) {
                    const Q81Block* xb = x + std::size_t(j) * bpr + k;
                    const int* xq = reinterpret_cast<const int*>(xb->qs);
                    d1 = __low2float(xb->ds);
                    if (h == 0) { B1.x = xq[0]; B1.y = xq[1]; B2.x = xq[4]; B2.y = xq[5]; }
                    else        { B1.z = xq[2]; B1.w = xq[3]; B2.z = xq[6]; B2.w = xq[7]; }
                }
                const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                const i8 D1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false);
                const i8 D2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2, z, false);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    c1[t][i] += d0[i] * d1 * float(D1[i]);
                    c2[t][i] += d0[i] * d1 * float(D2[i]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < CT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v1[t][i] = g == 0 ? c1[t][i] : v1[t][i] + c1[t][i];
                v2[t][i] = g == 0 ? c2[t][i] : v2[t][i] + c2[t][i];
            }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            V[b0][h][2 * i + hi][t * 8 + jn] = v1[t][i];
            V[b0][2 + h][2 * i + hi][t * 8 + jn] = v2[t][i];
        }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, j = e % NC;
        if (j >= ncols || row0 + mr >= n_out) continue;
        float C[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float A[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) A[b] = V[b][q][mr][j] + V[b + 4][q][mr][j];
            C[q] = (A[0] + A[2]) + (A[1] + A[3]);
        }
        y[std::size_t(j) * n_out + row0 + mr] = (C[0] + C[2]) + (C[1] + C[3]);
    }
#endif
}
template <int NC_MAX>
__global__ void __launch_bounds__(256) kern_fast(const Q80Block* __restrict__ w, Map m, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float V[8][16][NC_MAX];
    const int l = threadIdx.x & 31, b0 = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4;
    const bool valid_col = r16 < ncols;
    const int row0 = (int) blockIdx.x * 16, bpr = n_in / 32;
    const int row = row0 + r16 < n_out ? row0 + r16 : n_out - 1;
    int pitch = bpr, prow = row;
    if (m.pitch > 0) {
        pitch = m.pitch;
        int add = m.radd[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) if (k < m.nr && row >= m.rlo[k]) add = m.radd[k];
        prow = row + add;
    }
    const Q80Block* __restrict__ wrow = w + std::size_t(prow) * pitch;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll 2
    for (int k = b0; k < bpr; k += 8) {
        const Q80Block* wb = wrow + k + m.cadd + (k >> m.cshift) * m.cgap;
        typedef i4 i4u __attribute__((aligned(2)));
        const i4 A1 = *reinterpret_cast<const i4u*>(wb->qs);
        const i4 A2 = *reinterpret_cast<const i4u*>(wb->qs + 16);
        const float dme = __half2float(wb->d);
        i4 B1 = i4{0, 0, 0, 0}, B2 = i4{0, 0, 0, 0};
        float d1 = 0.0f;
        if (valid_col) {
            const Q81Block* xb = x + std::size_t(r16) * bpr + k;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = i4{xq[4], xq[5], xq[6], xq[7]};
            d1 = __low2float(xb->ds);
        }
        const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
        const i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2,
                     __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d0 = __shfl(dme, 2 * i + hi, 32);
            acc[i] = fmaf(d0 * d1, float(D[i]), acc[i]);
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[b0][2 * i + hi][r16] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        if (row0 + mr >= n_out) continue;
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) s += V[b][mr][c];
        y[std::size_t(c) * n_out + row0 + mr] = s;
    }
#endif
}

template <int NC_MAX>
__global__ void __launch_bounds__(256) kern_fast3(
    const Q80Block* __restrict__ w1, float* __restrict__ y1, int n1,
    const Q80Block* __restrict__ w2, float* __restrict__ y2, int n2,
    const Q80Block* __restrict__ w3, float* __restrict__ y3, int n3,
    const Q81Block* __restrict__ x, int n_in, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __shared__ float V[8][16][NC_MAX];
    const int nb1 = n1 >> 4, nb2 = n2 >> 4;
    const int bid = (int) blockIdx.x;
    const Q80Block* __restrict__ w = w1;
    float* __restrict__ y = y1;
    int n_out = n1, row0 = bid * 16;
    if (bid >= nb1 + nb2) { w = w3; y = y3; n_out = n3; row0 = (bid - nb1 - nb2) * 16; }
    else if (bid >= nb1) { w = w2; y = y2; n_out = n2; row0 = (bid - nb1) * 16; }
    const int l = threadIdx.x & 31, b0 = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4;
    const bool valid_col = r16 < ncols;
    const int bpr = n_in / 32;
    const Q80Block* __restrict__ wrow = w + std::size_t(row0 + r16) * bpr;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll 2
    for (int k = b0; k < bpr; k += 8) {
        const Q80Block* wb = wrow + k;
        typedef i4 i4u __attribute__((aligned(2)));
        const i4 A1 = *reinterpret_cast<const i4u*>(wb->qs);
        const i4 A2 = *reinterpret_cast<const i4u*>(wb->qs + 16);
        const float dme = __half2float(wb->d);
        i4 B1 = i4{0, 0, 0, 0}, B2 = i4{0, 0, 0, 0};
        float d1 = 0.0f;
        if (valid_col) {
            const Q81Block* xb = x + std::size_t(r16) * bpr + k;
            const int* xq = reinterpret_cast<const int*>(xb->qs);
            B1 = i4{xq[0], xq[1], xq[2], xq[3]};
            B2 = i4{xq[4], xq[5], xq[6], xq[7]};
            d1 = __low2float(xb->ds);
        }
        const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
        const i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A2, true, B2,
                     __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, A1, true, B1, z, false), false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d0 = __shfl(dme, 2 * i + hi, 32);
            acc[i] = fmaf(d0 * d1, float(D[i]), acc[i]);
        }
    }
    if (valid_col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[b0][2 * i + hi][r16] = acc[i];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * ncols; e += 256) {
        const int mr = e / ncols, c = e % ncols;
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) s += V[b][mr][c];
        y[std::size_t(c) * n_out + row0 + mr] = s;
    }
#endif
}

inline int min_cols() {
    static const int v = [] { const char* e = std::getenv("STRATA_Q80_WMMA_MIN"); return e ? std::atoi(e) : 1; }();
    return v;
}
inline bool fast_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_Q80_WMMA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    return v;
}
inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_Q80_WMMA");
        if (e != nullptr && e[0] == '0') return false;
        int dev = 0;
        hipDeviceProp_t p;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
        return std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
    }();
    return v;
}
// true: ran (ncols >= STRATA_Q80_WMMA_MIN, n_out % 16 == 0); mm (MkMat-like, may be null): the TP alias map
template <class MM>
inline bool launch(const void* w, const MM* mm, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (!on() || ncols < min_cols() || ncols < 1 || n_in % 32 != 0 || n_out % 16 != 0 || n_in <= 0) return false;
    Map m;
    if (mm != nullptr && mm->pitch > 0) {
        m.pitch = mm->pitch; m.nr = mm->nr; m.cadd = mm->cadd;
        if (mm->cw > 0) { m.cshift = __builtin_ctz((unsigned) mm->cw); m.cgap = mm->cgap; }
        for (int k = 0; k < 8; ++k) { m.rlo[k] = mm->rlo[k]; m.radd[k] = mm->radd[k]; }
    }
    const unsigned grid = unsigned(n_out / 16);
    const Q80Block* W = static_cast<const Q80Block*>(w);
    const Q81Block* X = static_cast<const Q81Block*>(xq);
    const bool fast = fast_on();
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        const Q81Block* Xc = X + std::size_t(c0) * (n_in / 32);
        float* yc = y + std::size_t(c0) * n_out;
        if (fast) {
            if (nc > 8) kern_fast<16><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
            else kern_fast<8><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
        } else {
            if (nc > 8) kern<2><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
            else kern<1><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
        }
    }
    return true;
}
inline bool launch3(const void* w1, float* y1, int n1, const void* w2, float* y2, int n2,
                    const void* w3, float* y3, int n3, const void* xq, int n_in, int ncols, cudaStream_t s) {
    if (!on() || !fast_on() || ncols < 1 || n_in <= 0 || n_in % 32 != 0 ||
        n1 <= 0 || n2 <= 0 || n3 <= 0 || (n1 | n2 | n3) % 16 != 0)
        return false;
    const unsigned grid = unsigned((n1 + n2 + n3) / 16);
    const Q80Block* W1 = static_cast<const Q80Block*>(w1);
    const Q80Block* W2 = static_cast<const Q80Block*>(w2);
    const Q80Block* W3 = static_cast<const Q80Block*>(w3);
    const Q81Block* X = static_cast<const Q81Block*>(xq);
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        const Q81Block* Xc = X + std::size_t(c0) * (n_in / 32);
        float* yc1 = y1 + std::size_t(c0) * n1;
        float* yc2 = y2 + std::size_t(c0) * n2;
        float* yc3 = y3 + std::size_t(c0) * n3;
        if (nc > 8) kern_fast3<16><<<grid, 256, 0, s>>>(W1, yc1, n1, W2, yc2, n2, W3, yc3, n3, Xc, n_in, nc);
        else kern_fast3<8><<<grid, 256, 0, s>>>(W1, yc1, n1, W2, yc2, n2, W3, yc3, n3, Xc, n_in, nc);
    }
    return true;
}
}  // namespace q80w
#endif
