// [claude 12-24] the 9..16-row mixer read, each part of the work done once.  rdna_gr_fused2h reads every weight once per 8 rows, stages each
// input slice in 8 blocks and folds the partials in all 64 up blocks; here a down block takes a narrow input slice (256 values) and 64
// weight rows for all the tokens on the matrix cores, a second grid barrier lets one wave fold each 32 values of lo, and the up
// blocks read the folded int8 lo.  Arguments are read in one batch (a field read at its use is a serial miss each).
// Every output is bitwise rdna_gr_fused2<1>'s (gr_leaf's order).  Harness hco: 16 rows 22.7 -> 15.4 us.
#pragma once
typedef int go4 __attribute__((ext_vector_type(4)));
typedef int go8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ go4 go_load(const int8_t* p) { return __builtin_nontemporal_load(reinterpret_cast<const go4*>(p)); }
__device__ __forceinline__ go8 go_mma(go4 a, go4 b, go8 c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false); }
__device__ __forceinline__ void go_scale(uint32_t h, int hi, float (&o)[8]) {   // lanes r and 16 + r hold row r's fp16 -> rows 2 i + hi
    const float v = h2f((uint16_t) h);
    const float t = __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x87654321, 0x0fedcba9, false, false)), x = hi ? t : v;
#define GO_SH(R) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x150 + R, 0xf, 0xf, true))
    o[0] = GO_SH(0); o[1] = GO_SH(2); o[2] = GO_SH(4); o[3] = GO_SH(6); o[4] = GO_SH(8); o[5] = GO_SH(10); o[6] = GO_SH(12); o[7] = GO_SH(14);
#undef GO_SH
}

constexpr int kOnceFold = 16 * 32 * LR + 16 * 32 + 16 * 64 + 16 * 64 + 16 * 12;
constexpr int ONCE_GRID = 160;   // 128 down blocks (32 slices of 256 values x 4 groups of 64 rows), 32 inject blocks (8 half streams x 4 tokens each)
// m.fold (kOnceFold floats, its own per device): part [token][32 slices][LR], ip [token][8][4], sq [token][64 waves of 128 values], lq [token][LR int8], ls [token][8 scales + HC rs]
// RX = GrRecv [claude 12-24]: the blocks load their weights and own halves first, then wait for the peer's half of bo_prev and add it
template <class RX>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_once(RdnaGrOnce m, RX rx) { STRATA_KACQ();
    static_assert(kGrWideT == 16 && N == 2048 && HC == 4 && LR == 256 && TH == 256, "rdna_gr_once: q4_lite's shape");
    GR2_STH(0);
    const int nt = m.n;   // the rows of this window, 9..16: the arguments of the rest repeat row 0, nothing is written for them
    __shared__ __align__(16) uint32_t A[2 * H];              // the staged int8 slice [16 pieces of 16 values][16 tokens, turned by the piece][4 words] / two inject rows / the int8 lo
    __shared__ __align__(16) float B[8 * 16 * 16];           // the down tiles / g
    __shared__ float xd[8 * 16];                             // [group][token] scales
    __shared__ float rsl[16 * HC];
    float* const part = m.fold; float* const ip = part + 16 * 32 * LR; float* const sq = ip + 16 * 32; uint32_t* const lq = reinterpret_cast<uint32_t*>(sq + 16 * 64); float* const ls = reinterpret_cast<float*>(lq + 16 * 64);
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const bool inj_blk = b >= 128;
    const int ub = b;
    const bool up = b < UB2;
    const int r16 = lane & 15, hi = lane >> 4, jn = r16;
    const int wuc = wv & 3, wx = wv >> 2;
    go4 wu4[UQ][2]; uint4 wus;
    if (inj_blk) {   // fused2h's inject rows, tokens to .. to + 3
        const int slice = (b - 128) >> 2, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
        const int to = ((b - 128) & 3) * 4;
        float (*xsi)[H] = reinterpret_cast<float (*)[H]>(A);
        if (m.a[0].w_inject != nullptr) {
#if !defined(GO_INJ2)
            // the four tokens in one pass, everything that does not come from the other card loaded before the wait: these 32 blocks were the
            // last at the first barrier (harness mxr: 8.5 us after the peer's half arrived, the down blocks 3.1)
            const int ir = wv & 3;
            static_assert(sizeof(A) == 2 * H * 4 && sizeof(B) >= 2 * H * 4, "two inject rows each");
            const float *aR[4], *aB[4], *aI[4]; bool aA[4];
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const FusedGrArgs& a = m.a[to + x];   // (absent rows repeat row 0's arguments)
                aR[x] = a.R; aA[x] = a.apply; aI[x] = a.apply ? a.inj_prev : a.R; aB[x] = a.apply ? a.bo_prev : a.R;
            }
            uint4 wb[HQ]; float4 r[4], bb[4]; float gi[4];
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) ir * D + e0);
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) wb[qq] = ntload(w4 + lane + 32 * qq);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                r[x] = *reinterpret_cast<const float4*>(aR[x] + e0 + 4 * t);
                bb[x] = *reinterpret_cast<const float4*>(aB[x] + h * H + 4 * t);
                gi[x] = aI[x][c];
            }
            if constexpr (RX::on) {
                gr_recv_wait(rx, m.bar + 14, gr_recv_look(rx, A));
                float4 pp[4];
#pragma unroll
                for (int x = 0; x < 4; ++x) pp[x] = *reinterpret_cast<const float4*>(rx.in + (size_t) (to + x < nt ? to + x : 0) * N + h * H + 4 * t);
#pragma unroll
                for (int x = 0; x < 4; ++x) bb[x] = gr_recv_add(bb[x], pp[x], rx.rank);
            }
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                float4 q = r[x];
                if (aA[x]) {
                    const float gw = 2.0f * sigm(gi[x] / (float) HC);
                    q.x = fmaf(bb[x].x, gw, q.x); q.y = fmaf(bb[x].y, gw, q.y); q.z = fmaf(bb[x].z, gw, q.z); q.w = fmaf(bb[x].w, gw, q.w);
                }
                float* o = x < 2 ? reinterpret_cast<float*>(A) + x * H : B + (x - 2) * H;
                *reinterpret_cast<float4*>(o + 4 * t) = make_float4(q.x * gn.x, q.y * gn.y, q.z * gn.z, q.w * gn.w);
            }
            lds_barrier();
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                const int x = (wv >> 2) + 2 * y, k = to + x;
                const float* o = y == 0 ? reinterpret_cast<const float*>(A) + x * H : B + (x - 2) * H;
                float acc = 0.0f;
#pragma unroll
                for (int qq = 0; qq < HQ; ++qq) {
                    const int i = (lane + 32 * qq) * 8;
                    acc = dot8(wb[qq], *reinterpret_cast<const float4*>(o + i), *reinterpret_cast<const float4*>(o + i + 4), acc);
                }
                const float s = wsum(acc);
                if (lane == 0 && k < nt) ip[(k * 8 + slice) * 4 + ir] = s;
            }
#else
            const int ir = wv & 3;
            uint4 wb[HQ];
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) ir * D + e0);
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) wb[qq] = ntload(w4 + lane + 32 * qq);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + 4 * t);
            if constexpr (RX::on) gr_recv_wait(rx, m.bar + 14, false);
#pragma unroll 1
            for (int k0 = to; k0 < to + 4 && k0 < nt; k0 += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k = k0 + u;
                    if (k < nt) {
                        const FusedGrArgs& a = m.a[k];
                        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                        const float ip = (a.apply ? a.inj_prev : a.R)[c];
                        float4 bb = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
                        if constexpr (RX::on) bb = gr_recv_add(bb, *reinterpret_cast<const float4*>(rx.in + (size_t) k * N + h * H + 4 * t), rx.rank);
                        if (a.apply) {
                            const float gw = 2.0f * sigm(ip / (float) HC);
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
                lds_barrier();
                const int k = k0 + (wv >> 2);
                if (k < nt) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = dot8(wb[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) ip[(k * 8 + slice) * 4 + ir] = s;
                }
                lds_barrier();
            }
#endif
        }
    } else {
        const int sl = b >> 2, rg = b & 3, c = sl >> 3, e0 = sl * 256;   // 256 values of stream c, 64 rows
        go4 wd4[4][2]; uint2 wds;
        float4 sr[4], sb[4]; float sg[4];
        const int half = wv & 1, el = half * 128 + 4 * lane;            // wave: 128 values of tokens (wv >> 1) + 8 x ... two waves a token
        // every argument first, in one batch of scalar loads: a field read where it is used is a serial miss each (5 us of the 6 before the dots)
        const float *aR[4], *aB[4], *aI[4]; bool aA[4];
        const float* const aW = m.a[0].w_norm; const int8_t* const qd = m.a[0].r8_down;
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int k = __builtin_amdgcn_readfirstlane((wv >> 1) + 4 * x);
            const FusedGrArgs& a = m.a[k];
            aR[x] = a.R; aB[x] = a.bo_prev; aI[x] = a.inj_prev; aA[x] = a.apply;
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) if (!aA[x]) { aI[x] = aR[x]; aB[x] = aR[x]; }
        const float4 gn = *reinterpret_cast<const float4*>(aW + e0 + el);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            sr[x] = *reinterpret_cast<const float4*>(aR[x] + e0 + el);
            if constexpr (!RX::on) sb[x] = *reinterpret_cast<const float4*>(aB[x] + (e0 & (N - 1)) + el);
            sg[x] = aI[x][c];
        }
        {
            const int kh = wv >> 2;                                     // the wave's dots: rows 16 (wv & 3) .. + 15, groups 4 kh .. + 3
            const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
            const size_t row = (size_t) rg * 64 + (wv & 3) * 16 + r16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int p = 0; p < 2; ++p) wd4[j][p] = go_load(qd + row * D + e0 + 128 * kh + 32 * j + 16 * p);
            wds = *reinterpret_cast<const uint2*>(sd + row * (D / 32) + e0 / 32 + 4 * kh);
        }
        bool here = false;
        if constexpr (RX::on) here = gr_recv_look(rx, A);
#if !defined(GO_NOTOUCH)
        if constexpr (RX::on) if (up && !here) {   // while the peer's half is on its way: the up part's weights into the L2 (no registers to keep them in)
#if defined(GO_TOUCH2)   // behind this block's own weights
#pragma unroll
            for (int j = 0; j < 4; ++j) asm volatile("" : "+v"(wd4[j][0]), "+v"(wd4[j][1]));
#endif
            const int8_t* q = m.a[0].r8_up + ((size_t) wuc * N + ub * UC2 + wx * 16 + r16) * LR;
#pragma unroll 1
            for (int u = 0; u < 4 && !gr_recv_here(m.bar + 14); ++u) {
                const go4 v = *reinterpret_cast<const volatile go4*>(q + 64 * u);
                asm volatile("" :: "v"(v));
            }
        }
#endif
        if constexpr (RX::on) {
            gr_recv_wait(rx, m.bar + 14, here);
#pragma unroll
            for (int x = 0; x < 4; x += 2) {   // both halves, two rows at a time: four at once pass 144 registers (4 groups a WGP, GR_ROOM refuses)
                int at = (e0 & (N - 1)) + el;
                if (x > 0) asm volatile("" : "+v"(at) : "v"(sb[0].x), "v"(sb[0].w), "v"(sb[1].x), "v"(sb[1].w));   // not before the first two are added
                const int k = __builtin_amdgcn_readfirstlane((wv >> 1) + 4 * x), k1 = k + 4;
                const float4 m0 = *reinterpret_cast<const float4*>(aB[x] + at), m1 = *reinterpret_cast<const float4*>(aB[x + 1] + at);
                const float4 p0 = *reinterpret_cast<const float4*>(rx.in + (size_t) (k < nt ? k : 0) * N + at);
                const float4 p1 = *reinterpret_cast<const float4*>(rx.in + (size_t) (k1 < nt ? k1 : 0) * N + at);
                sb[x] = gr_recv_add(m0, p0, rx.rank); sb[x + 1] = gr_recv_add(m1, p1, rx.rank);
            }
        }
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int k = __builtin_amdgcn_readfirstlane((wv >> 1) + 4 * x);
            float4 r = sr[x];
            if (aA[x]) {
                const float gw = 2.0f * sigm(sg[x] / (float) HC);
                const float4 bb = sb[x];
                r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
            }
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            const int pc = half * 8 + (lane >> 2), gg = pc >> 1;
            quant4(v, &A[pc * 64 + ((k + pc) & 15) * 4 + (lane & 3)], &xd[gg * 16 + k], (lane & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[k * 64 + sl * 2 + half] = ws;
            }
        }
        lds_barrier();
        float v4[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gg = 4 * (wv >> 2) + j;
            go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pc = 2 * gg + p;
                R = go_mma(wd4[j][p], *reinterpret_cast<const go4*>(&A[pc * 64 + ((jn + pc) & 15) * 4]), R);
            }
            const uint32_t sw = j < 2 ? wds.x : wds.y;
            float f[8]; go_scale((j & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
            const float ad = xd[gg * 16 + jn];
#pragma unroll
            for (int i = 0; i < 8; ++i) v4[j][i] = gr_leaf(f[i] * ad, R[i]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) B[(wv * 16 + 2 * i + hi) * 16 + ((jn + i) & 15)] = (v4[0][i] + v4[1][i]) + (v4[2][i] + v4[3][i]);
        lds_barrier();
#pragma unroll
        for (int x = 0; x < 4; ++x) {                                   // wave: 32 rows of token k
            const int it = wv + 8 * x, k = it >> 1, row = (it & 1) * 32 + lane;
            {
                const int col = (k + ((row & 15) >> 1)) & 15;
                part[(k * 32 + sl) * LR + rg * 64 + row] = B[row * 16 + col] + B[(64 + row) * 16 + col];
            }
        }
    }
    if (up) {
        const int8_t* qu = m.a[0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const size_t row = (size_t) wuc * N + ub * UC2 + wx * 16 + r16;
#pragma unroll
        for (int u = 0; u < UQ; ++u)
#pragma unroll
            for (int p = 0; p < 2; ++p) wu4[u][p] = go_load(qu + row * LR + 32 * u + 16 * p);
        wus = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
    }
    GR2_STH(1);
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 8), gridDim.x);
    GR2_STH(2);
    // ---- the fold, once: block b < 128, token b >> 3, 32 rows of lo (wave 0);  every eighth block also rs and inject_out (wave 1)
    if (b < 128 && t < 64) {
        const int k = b >> 3, g8 = b & 7;
        const FusedGrArgs& a = m.a[k];
        if (t < 32) {
            float p[32], w[16];
#pragma unroll
            for (int s = 0; s < 32; ++s) p[s] = part[(k * 32 + s) * LR + g8 * 32 + lane];
#pragma unroll
            for (int s = 0; s < 16; ++s) w[s] = sq[k * 64 + (lane & 3) * 16 + s];
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) { s0 += w[s]; s1 += w[8 + s]; }
            const float r1 = rsqrtf((s0 + s1) / (float) N + m.a[0].eps);
            const float rr[4] = {STRATA_DPP(r1, 0x00), STRATA_DPP(r1, 0x55), STRATA_DPP(r1, 0xAA), STRATA_DPP(r1, 0xFF)};
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const float* q = p + 8 * cc;
                s = fmaf(rr[cc], ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])), s);
            }
            const float y = s / (float) HC, v = y / (1.0f + __expf(-y));
            if (k < nt) a.lo[g8 * 32 + lane] = v;
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float id = am > 0.0f ? 127.0f / am : 0.0f;
            reinterpret_cast<int8_t*>(lq)[k * LR + g8 * 32 + lane] = (int8_t) __float2int_rn(v * id);
            if (lane == 0) ls[k * 12 + g8] = am / 127.0f;
            if (g8 == 0 && lane < HC) { ls[k * 12 + 8 + lane] = r1; if (k < nt) a.rs[lane] = r1; }
        } else if (g8 == 0) {
            float w[16], q[8];
#pragma unroll
            for (int s = 0; s < 16; ++s) w[s] = sq[k * 64 + (lane & 3) * 16 + s];
#pragma unroll
            for (int s = 0; s < 8; ++s) q[s] = ip[(k * 8 + s) * 4 + ((lane >> 2) & 3)];
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) { s0 += w[s]; s1 += w[8 + s]; }
            const float r1 = rsqrtf((s0 + s1) / (float) N + m.a[0].eps);
            const float rr[4] = {STRATA_DPP(r1, 0x00), STRATA_DPP(r1, 0x55), STRATA_DPP(r1, 0xAA), STRATA_DPP(r1, 0xFF)};
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(rr[cc], q[2 * cc] + q[2 * cc + 1], s);
            if (k < nt && lane < 16 && (lane & 3) == 0 && a.w_inject != nullptr) a.inject_out[lane >> 2] = s;
        }
    }
    GR2_STH(6);
    if (!up) { grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 8), gridDim.x); return; }
    const int ru = wuc * N + ub * UC2 + wx * 16 + hi, rb = ub * UC2 + wx * 16 + hi;   // rows ru + 2 i of token jn
    float rv[8], bv[8], wn[8], gu;
    bool ap; float* ro;
    {
        const float *pR = m.a[0].R, *pI = m.a[0].inj_prev, *pB = m.a[0].bo_prev;
        ap = m.a[0].apply; ro = m.a[0].R_out;
#pragma unroll
        for (int jj = 1; jj < 16; ++jj)
            if (jn == jj) { pR = m.a[jj].R; pI = m.a[jj].inj_prev; pB = m.a[jj].bo_prev; ap = m.a[jj].apply; ro = m.a[jj].R_out; }
        gu = (ap ? pI : pR)[wuc];
        const float* pw = m.a[0].w_norm;
#pragma unroll
        for (int i = 0; i < 8; ++i) bv[i] = (ap ? pB + rb : pR + rb)[2 * i];
        int r2 = ru;
        if constexpr (RX::on) {   // the sum first, the other rows after it: all four at once pass 144 registers
            const float* q = rx.in + (size_t) (jn < nt ? jn : 0) * N + rb;
#pragma unroll
            for (int i = 0; i < 8; ++i) bv[i] = gr_recv_add(bv[i], q[2 * i], rx.rank);
            asm volatile("" : "+v"(r2) : "v"(bv[0]), "v"(bv[1]), "v"(bv[2]), "v"(bv[3]), "v"(bv[4]), "v"(bv[5]), "v"(bv[6]), "v"(bv[7]));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { wn[i] = pw[r2 + 2 * i]; rv[i] = pR[r2 + 2 * i]; }
    }
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 8), gridDim.x);
    if constexpr (RX::on) gr_recv_done(m.bar + 14);
    GR2_STH(5);

    // ---- up: the folded, quantized lo of every token, then the rows' dots, the gate and the q8_1 tail
    *reinterpret_cast<uint4*>(&A[(t & 15) * 64 + (((t >> 4) + (t & 15)) & 15) * 4]) = reinterpret_cast<const uint4*>(lq)[t];
    if (t < 12 * 16) { const int k = t / 12, i = t - k * 12; const float v = ls[t]; if (i < 8) xd[i * 16 + k] = v; else rsl[k * 4 + i - 8] = v; }
    lds_barrier();
    float a2[8], st1[8], st2[8], st4[8];   // the tree over the 8 groups: st1 / st2 / st4 the pending sums of 1, 2, 4
#pragma unroll
    for (int u = 0; u < UQ; ++u) {
        const unsigned sw = u < 2 ? wus.x : u < 4 ? wus.y : u < 6 ? wus.z : wus.w;
        float f[8]; go_scale((u & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
        const float ld = xd[u * 16 + jn];
        go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int pc = 2 * u + p;
            R = go_mma(wu4[u][p], *reinterpret_cast<const go4*>(&A[pc * 64 + ((jn + pc) & 15) * 4]), R);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = gr_leaf(f[i] * ld, R[i]);
            if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
            else st1[i] = v;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(a2[i]));   // pinned: clang sank the matrix products into the branch below, where the lanes of the absent rows are off (wrong sums, spills)
    if (jn < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r = rv[i];
            if (ap) {
                r = fmaf(bv[i], 2.0f * sigm(gu / (float) HC), r);
                ro[ru + 2 * i] = r;
            }
            const int col = wx * 16 + hi + 2 * i;
            B[(wuc * UC2 + col) * 16 + ((jn + col) & 15)] = r * wn[i] * rsl[jn * 4 + wuc] * sigm(a2[i]);
        }
    }
    GR2_STH(3);
    lds_barrier();
#pragma unroll 1
    for (int tp = 0; tp < 2; ++tp) {
        const int k = tp * 8 + wv, col = lane;
        if (k >= nt) break;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += B[(cc * UC2 + col) * 16 + ((k + col) & 15)];
        const float xi = s / (float) HC;
        m.a[k].mixed[ub * UC2 + col] = xi;
        if (m.a[0].q8_mixed != nullptr) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qv = q8_1_quant(xi, d, amax);
            RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + ub;
            y->qs[col] = qv;
            if (col == 0) y->ds = q8_1_ds(d, sum);
        }
    }
    GR2_STH(4);
}
