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
// [claude 12-23] the 32 values of a block summed as integers (kqw::kern32's order: a chain over blocks k = b, b + 8, ... for each place b, then
// ((0+1)+(2+3)) + ((4+5)+(6+7))): two int32 tiles a block and 16 columns instead of four, 32 columns a pass.  Fewer roundings than kern, not its bits.
template <int CT>
__global__ void __launch_bounds__(256) kern32(const Q80Block* __restrict__ w, Map m, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out, int ncols) { STRATA_KACQ();
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int NC = 16 * CT, U = 2;
    __shared__ float V[8][16][NC];
    const int l = threadIdx.x & 31, jb = threadIdx.x >> 5, r16 = l & 15, hi = l >> 4;
    const int row0 = blockIdx.x * 16, bpr = n_in / 32;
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
    typedef i4 i4u __attribute__((aligned(2)));
    float acc[CT][8];
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    struct W { i4 a, b; float d; }; struct A { i4 a, b; float d; };
    for (int k0 = jb; k0 < bpr; k0 += 8 * U) {
        W rw[U]; A ra[U][CT];
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || k0 + 8 * u < bpr) {
            const int k = k0 + 8 * u;
            const Q80Block* wb = wrow + k + m.cadd + (k >> m.cshift) * m.cgap;
            rw[u] = W{*reinterpret_cast<const i4u*>(wb->qs), *reinterpret_cast<const i4u*>(wb->qs + 16), __half2float(wb->d)};
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const int c = t * 16 + r16;
                ra[u][t] = A{i4{0, 0, 0, 0}, i4{0, 0, 0, 0}, 0.0f};
                if (c < ncols) {
                    const Q81Block* xb = x + std::size_t(c) * bpr + k;
                    const int* q = reinterpret_cast<const int*>(xb->qs);
                    ra[u][t] = A{i4{q[0], q[1], q[2], q[3]}, i4{q[4], q[5], q[6], q[7]}, __low2float(xb->ds)};
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) if (u == 0 || k0 + 8 * u < bpr) {
            float d0[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) d0[i] = __shfl(rw[u].d, 2 * i + hi, 32);
#pragma unroll
            for (int t = 0; t < CT; ++t) {
                const i8 z = i8{0, 0, 0, 0, 0, 0, 0, 0};
                const i8 D = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, rw[u].b, true, ra[u][t].b,
                             __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, rw[u].a, true, ra[u][t].a, z, false), false);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = fmaf(ra[u][t].d * d0[i], (float) D[i], acc[t][i]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < CT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + r16] = acc[t][i];
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * NC; e += 256) {
        const int mr = e / NC, c = e % NC;
        if (c >= ncols || row0 + mr >= n_out) continue;
        y[std::size_t(c) * n_out + row0 + mr] = ((V[0][mr][c] + V[1][mr][c]) + (V[2][mr][c] + V[3][mr][c])) + ((V[4][mr][c] + V[5][mr][c]) + (V[6][mr][c] + V[7][mr][c]));
    }
#endif
}
inline bool b32_on() { static const bool v = [] { const char* e = std::getenv("STRATA_Q80_B32"); return e != nullptr && e[0] == '1'; }(); return v; }
inline int min_cols() {
    static const int v = [] { const char* e = std::getenv("STRATA_Q80_WMMA_MIN"); return e ? std::atoi(e) : 5; }();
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
    if (b32_on()) {   // (measurement: the few-column paths keep the old order so far)
        for (int c0 = 0; c0 < ncols; c0 += 32) {
            const int nc = ncols - c0 < 32 ? ncols - c0 : 32;
            const Q81Block* Xc = X + std::size_t(c0) * (n_in / 32); float* yc = y + std::size_t(c0) * n_out;
            if (nc > 16) kern32<2><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
            else kern32<1><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
        }
        return true;
    }
    for (int c0 = 0; c0 < ncols; c0 += 16) {
        const int nc = ncols - c0 < 16 ? ncols - c0 : 16;
        const Q81Block* Xc = X + std::size_t(c0) * (n_in / 32);
        float* yc = y + std::size_t(c0) * n_out;
        if (nc > 8) kern<2><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
        else kern<1><<<grid, 256, 0, s>>>(W, m, Xc, yc, n_in, n_out, nc);
    }
    return true;
}
}  // namespace q80w
#endif
