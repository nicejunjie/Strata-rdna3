// [claude 12-23] rdna_gr_fused2h with its two int8 products on the matrix cores (10..16-row windows).  Included by rdna_gr.cu under
// geometry_selected.  GENERATED from rdna_gr_fused2h's body: the staging, the inject rows, the grid barrier, the fold and the q8_1
// tail are its text; only the down and up dots differ, and every output is BITWISE its own:
//   down: lane L of wsum holds the 8-byte segments L of each 256 bytes, chained; the tree 1, 2, 4, 8, 16 over L
//   up:   quarter q holds the segments q of each 32 bytes, chained; the tree 1, 2 over q
// A v_wmma_i32_16x16x16_iu8 gives 16 rows x 8 tokens x 2 segments of exact int32 dots (columns as q80_wmma.cuh).
#pragma once
typedef int gw4 __attribute__((ext_vector_type(4)));
typedef int gw8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gw4 ntloadw(const int8_t* p) { return __builtin_nontemporal_load(reinterpret_cast<const gw4*>(p)); }
__device__ __forceinline__ gw8 gw_mma(gw4 a, uint2 x, int sh) {
    const gw4 b = sh == 0 ? gw4{(int) x.x, (int) x.y, 0, 0} : gw4{0, 0, (int) x.x, (int) x.y};
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, gw8{0, 0, 0, 0, 0, 0, 0, 0}, false);
}
// a per-row value held in lanes r and 16 + r -> rows 2 i (lanes 0-15) / 2 i + 1 (lanes 16-31), i = 0..7
__device__ __forceinline__ float gw_turn(float v, int hi) {
    const float t = __int_as_float(__builtin_amdgcn_permlane16(0, __float_as_int(v), 0x87654321, 0x0fedcba9, false, false));
    return hi ? t : v;
}
__device__ __forceinline__ void gw_share8(float v, float (&o)[8]) {
#define GW_SH(R) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x150 + R, 0xf, 0xf, true))
    o[0] = GW_SH(0); o[1] = GW_SH(2); o[2] = GW_SH(4); o[3] = GW_SH(6); o[4] = GW_SH(8); o[5] = GW_SH(10); o[6] = GW_SH(12); o[7] = GW_SH(14);
#undef GW_SH
}
template <int T>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_fused2w(GrArgT<2 * T> m) { STRATA_KACQ();   // [claude 12-19] RdnaGrWide for 2T > 8 (T <= 4: RdnaGr, code unchanged)
    GR2_STH(0);
    constexpr int RW2 = gr2_rw<T>(), NB2 = gr2_nbx<T>();
    // the int8 rows (row groups 0..15) or, in the inject group, two tokens' float rows: one LDS region
    constexpr int XQW = T * (H / 4) > 2 * H ? T * (H / 4) : 2 * H;
    __shared__ __align__(16) uint32_t xqw[XQW];
    uint32_t (*xq)[H / 4] = reinterpret_cast<uint32_t (*)[H / 4]>(xqw);
    float (*xsi)[H] = reinterpret_cast<float (*)[H]>(xqw);
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    __shared__ __align__(16) uint32_t loq[T][LR / 4];
    __shared__ float lod[T][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float injv[T][HC];
    __shared__ float g[T][HC][UC2];
    const int nbh = (int) gridDim.x / 2, hh = (int) blockIdx.x / nbh, b = (int) blockIdx.x - hh * nbh, to = hh * T;
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = b % NB2, slice = b / NB2, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const bool inj_blk = rg == LR / (RW2 * WV);
    // the up pass: block ub of UB2 (the int8 row groups of slices 0..3) takes 32 columns, so it owns whole q8_1 groups;
    // four lanes a row as up_body, each quad two rows: stream uc, columns ud and ud + 16
    const int ub = slice * (NB2 - 1) + rg;
    const bool up = !inj_blk && ub < UB2;
    // matrix cores: lane = (r16 = the weight row of 16, jn = the token, h = the 8-byte segment of a 16-byte weight piece)
    const int r16 = lane & 15, hi = lane >> 4, sh = r16 >> 3, jn = lane & 7;
    const int dset = wv >> 2, dp4 = wv & 3;            // down: rows dset * 16 + r16 of the block's 32, 16-byte pieces 4 dp4 .. + 3 of each 256
    const int wuc = wv & 3, wx = wv >> 2;              // up: stream, 16-column half of the block's 32
    gw4 wd4[4][HQ], wu4[2][UQ];
    uint32_t wds[HQ];
    uint4 wus;
    static_assert(UQ == 8, "rdna_gr_fused2: a row's 8 scales are one uint4");
    if (!inj_blk) {
        // the staging inputs first (L2), then the DRAM rows: vector loads return in order, so the staging below
        // waits for its own loads only
        const float4 gn = *reinterpret_cast<const float4*>(m.a[to + 0].w_norm + e0 + 4 * t);
        float4 sr[T], sb[T];
        float sg[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[to + k];
            sr[k] = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
            // branch-free loads (a conditional load is waited for inside its branch): a token that does not apply reads
            // its own R instead and discards the values
            sg[k] = (a.apply ? a.inj_prev : a.R)[c];
            sb[k] = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
        }
        const int8_t* qd = m.a[to + 0].r8_down;
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
        {
            const size_t row = (size_t) rg * 32 + dset * 16 + r16;
            const int8_t* w = qd + row * D + e0 + 64 * dp4;
            const uint16_t* s2 = sd + row * (D / 32) + e0 / 32 + 2 * dp4;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
#pragma unroll
                for (int u = 0; u < 4; ++u) wd4[u][qq] = ntloadw(w + 256 * qq + 16 * u);
                wds[qq] = *reinterpret_cast<const uint32_t*>(s2 + 8 * qq);
            }
        }
        // stage R'[c,h] * w_norm, token k = iteration k (thread t: elements 4t..4t+3); row group 0 also takes the sums of squares
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[to + k];
            float4 r = sr[k];
            if (a.apply) {
                const float gw = 2.0f * sigm(sg[k] / (float) HC);
                const float4 bb = sb[k];
                r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
            }
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &xq[k][t], &xd[k][t >> 3], (t & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[wv][k] = ws;
            }
        }
    }
    if (inj_blk) {
        // inject_slice's items (row, token) with its arithmetic: wave w takes row w & 3 of token k0 + (w >> 2); the two
        // tokens' R'[c,h] * w_norm rows are staged in LDS a round at a time, the BF16 row stays in registers
        if (m.a[to + 0].w_inject != nullptr) {
            const int ir = wv & 3;
            uint4 wb[HQ];
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[to + 0].w_inject + (size_t) ir * D + e0);
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) wb[qq] = ntload(w4 + lane + 32 * qq);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[to + 0].w_norm + e0 + 4 * t);
#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k = k0 + u;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[to + k];
                        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                        const float ip = (a.apply ? a.inj_prev : a.R)[c];
                        const float4 bb = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
                        if (a.apply) {
                            const float gw = 2.0f * sigm(ip / (float) HC);
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
                lds_barrier();
                const int k = k0 + (wv >> 2);
                if (k < T) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = dot8(wb[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + LR + ir] = s;
                }
                lds_barrier();
            }
        }
    } else {
        lds_barrier();   // LDS only: a full __syncthreads would wait for the up rows in flight (vmcnt(0))
        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WV; ++w) s += sq[w][t];
            (m.ss + to * 2 * HC)[t * 2 * HC + slice] = s;
        }
        // down: chain over the 256-byte pieces a segment, segments 2 p + h summed 1, 2, 4 in the wave (dpp_f order), 8, 16 from LDS
        float a4[4][8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) a4[u][i] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
                const int seg = qq * 32 + 2 * (4 * dp4 + u) + sh;
                const uint2 av = jn < T ? *reinterpret_cast<const uint2*>(&xq[jn < T ? jn : 0][seg * 2]) : make_uint2(0, 0);
                const float ad = jn < T ? xd[jn < T ? jn : 0][seg >> 2] : 0.0f;
                float f[8]; gw_share8(gw_turn(h2f((uint16_t) (u < 2 ? wds[qq] : wds[qq] >> 16)), hi), f);
                const gw8 R = gw_mma(wd4[u][qq], av, sh);
#pragma unroll
                for (int i = 0; i < 8; ++i) a4[u][i] = fmaf(f[i] * ad, (float) R[i], a4[u][i]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) a4[u][i] += STRATA_DPP(a4[u][i], 0x168);   // segments 2 p, 2 p + 1
        }
        float (*V)[32][T] = reinterpret_cast<float (*)[32][T]>(&lo[0][0]);
        if (jn < T && sh == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) V[dp4][dset * 16 + 2 * i + hi][jn] = (a4[0][i] + a4[1][i]) + (a4[2][i] + a4[3][i]);
        lds_barrier();
        if (t < 32 * T) {
            const int row = t / T, k = t - row * T;
            (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + rg * 32 + row] = (V[0][row][k] + V[1][row][k]) + (V[2][row][k] + V[3][row][k]);
        }
    }
    if (up) {   // the up pass's DRAM rows, in flight across the barrier
        const int8_t* qu = m.a[to + 0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const size_t row = (size_t) wuc * N + ub * UC2 + wx * 16 + r16;
#pragma unroll
        for (int u = 0; u < UQ; ++u)
#pragma unroll
            for (int p = 0; p < 2; ++p) wu4[p][u] = ntloadw(qu + row * LR + 32 * u + 16 * p);
        wus = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
    }
    GR2_STH(1);
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 4), gridDim.x);   // [claude 12-15] its own counter: the ticket barrier needs the count at a multiple of the grid (144 here, 72 for every fused2<T>) - a shared counter hung after an odd number of 72-block reads
    GR2_STH(2);
    if (!up) return;
    // ---- up pass (up_body<T, true, true>'s arithmetic)
    constexpr int NF = T * PR4, NI = (NF + TH - 1) / TH;
    float4 pv[NI][2 * HC];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f < NF) {
            const int k = f / PR4, j = (f - k * PR4) * 4;
            const float* p = (m.part + (size_t) to * 2 * HC * PR) + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < 2 * HC; ++cc) pv[u][cc] = *reinterpret_cast<const float4*>(p + cc * PR);
        }
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs] + (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[to + 0].eps);   // eps is the same for every token (fused_gr.hpp)
    }
    lds_barrier();
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f >= NF) continue;
        const int k = f / PR4, j = (f - k * PR4) * 4;
        float s4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const float a0 = e == 0 ? pv[u][2 * cc].x : e == 1 ? pv[u][2 * cc].y : e == 2 ? pv[u][2 * cc].z : pv[u][2 * cc].w;
                const float a1 = e == 0 ? pv[u][2 * cc + 1].x : e == 1 ? pv[u][2 * cc + 1].y : e == 2 ? pv[u][2 * cc + 1].z : pv[u][2 * cc + 1].w;
                s = fmaf(rs[k][cc], a0 + a1, s);
            }
            s4[e] = s;
        }
        if (j < LR) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float x = s4[e] / (float) HC; lo[k][j + e] = x / (1.0f + __expf(-x)); }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) injv[k][j - LR + e] = s4[e];
        }
    }
    // the gate tail: lane = token jn, rows 2 (4 sh + e) + hi, e = 0..3; its token's arguments are picked from the kernel's (scalar) ones
    const int ru = wuc * N + ub * UC2 + wx * 16 + 8 * sh + hi, rb = ub * UC2 + wx * 16 + 8 * sh + hi;
    float rv[4], bv[4], wn[4], gu;
    bool ap; float* ro;
    {
        const float *pR = m.a[to].R, *pI = m.a[to].inj_prev, *pB = m.a[to].bo_prev;
        ap = m.a[to].apply; ro = m.a[to].R_out;
#pragma unroll
        for (int jj = 1; jj < T; ++jj)
            if (jn == jj) { pR = m.a[to + jj].R; pI = m.a[to + jj].inj_prev; pB = m.a[to + jj].bo_prev; ap = m.a[to + jj].apply; ro = m.a[to + jj].R_out; }
        gu = (ap ? pI : pR)[wuc];   // before any R_out store (may alias)
        const float* pw = m.a[to].w_norm;
#pragma unroll
        for (int e = 0; e < 4; ++e) { wn[e] = pw[ru + 2 * e]; rv[e] = pR[ru + 2 * e]; bv[e] = (ap ? pB + rb : pR + rb)[2 * e]; }
    }
    lds_barrier();
    if (ub == 0) {   // up block 0 publishes rs, lo and inject_out
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            if (t < HC) m.a[to + k].rs[t] = rs[k][t];
            for (int j = t; j < LR; j += TH) m.a[to + k].lo[j] = lo[k][j];
            if (t < HC && m.a[to + 0].w_inject != nullptr) m.a[to + k].inject_out[t] = injv[k][t];
        }
    }
    for (int i = t; i < T * (LR / 4); i += TH) {   // lo -> int8 per 32
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
        quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    lds_barrier();
    float a2[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int i = 0; i < 8; ++i) a2[p][i] = 0.0f;
#pragma unroll
    for (int u = 0; u < UQ; ++u) {
        const unsigned sw = u < 2 ? wus.x : u < 4 ? wus.y : u < 6 ? wus.z : wus.w;
        float f[8]; gw_share8(gw_turn(h2f((uint16_t) ((u & 1) ? sw >> 16 : sw)), hi), f);
        const float ld = jn < T ? lod[jn < T ? jn : 0][u] : 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint2 lq = jn < T ? *reinterpret_cast<const uint2*>(&loq[jn < T ? jn : 0][8 * u + 4 * p + 2 * sh]) : make_uint2(0, 0);
            const gw8 R = gw_mma(wu4[p][u], lq, sh);
#pragma unroll
            for (int i = 0; i < 8; ++i) a2[p][i] = fmaf(f[i] * ld, (float) R[i], a2[p][i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a2[0][i] += STRATA_DPP(a2[0][i], 0x168); a2[1][i] += STRATA_DPP(a2[1][i], 0x168);
        a2[0][i] += a2[1][i];
    }
    if (jn < T) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float ak = sh ? a2[0][4 + e] : a2[0][e];
            float r = rv[e];
            if (ap) {
                r = fmaf(bv[e], 2.0f * sigm(gu / (float) HC), r);
                ro[ru + 2 * e] = r;
            }
            g[jn][wuc][wx * 16 + 8 * sh + hi + 2 * e] = r * wn[e] * rs[jn][wuc] * sigm(ak);
        }
    }
    GR2_STH(3);
    lds_barrier();
    if constexpr (T <= kFusedGrMaxT) {   // [claude 12-15] the single pass, unchanged code for T <= 8
        if (t < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane(t / UC2), col = t - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[to + 0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    } else {   // T > 8 (STRATA_GR_WIDE): passes of 256 threads; a wave still holds one token's 32 columns
    #pragma unroll 1
        for (int tp = 0; tp < (T * UC2 + TH - 1) / TH; ++tp)   // [claude 12-15] T > 8: a second pass of 256 (T <= 8: one, as before)
        if (t + tp * TH < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane((t + tp * TH) / UC2), col = t + tp * TH - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[to + 0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
    GR2_STH(4);
}
template <int T>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_fused2d(GrArgT<2 * T> m) { STRATA_KACQ();   // [claude 12-19] RdnaGrWide for 2T > 8 (T <= 4: RdnaGr, code unchanged)
    GR2_STH(0);
    constexpr int RW2 = gr2_rw<T>(), NB2 = gr2_nbx<T>();
    // the int8 rows (row groups 0..15) or, in the inject group, two tokens' float rows: one LDS region
    constexpr int XQW = T * (H / 4) > 2 * H ? T * (H / 4) : 2 * H;
    __shared__ __align__(16) uint32_t xqw[XQW];
    uint32_t (*xq)[H / 4] = reinterpret_cast<uint32_t (*)[H / 4]>(xqw);
    float (*xsi)[H] = reinterpret_cast<float (*)[H]>(xqw);
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    __shared__ __align__(16) uint32_t loq[T][LR / 4];
    __shared__ float lod[T][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float injv[T][HC];
    __shared__ float g[T][HC][UC2];
    const int nbh = (int) gridDim.x / 2, hh = (int) blockIdx.x / nbh, b = (int) blockIdx.x - hh * nbh, to = hh * T;
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = b % NB2, slice = b / NB2, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const bool inj_blk = rg == LR / (RW2 * WV);
    // the up pass: block ub of UB2 (the int8 row groups of slices 0..3) takes 32 columns, so it owns whole q8_1 groups;
    // four lanes a row as up_body, each quad two rows: stream uc, columns ud and ud + 16
    const int ub = slice * (NB2 - 1) + rg;
    const bool up = !inj_blk && ub < UB2;
    const int rr = t >> 2, q = t & 3, uc = rr / UC, dd = rr - uc * UC, ud = ub * UC2 + dd, ui = uc * N + ud;
    uint2 w8[2][UQ];
    uint4 s8[2];   // the row's UQ fp16 scales (lane quarter q reads chunk q + 4u: scale u)
    static_assert(UQ == 8, "rdna_gr_fused2: a row's 8 scales are one uint4");
    const int r16 = lane & 15, hi = lane >> 4, sh = r16 >> 3, jn = lane & 7, dset = wv >> 2, dp4 = wv & 3;
    gw4 wd4[4][HQ]; uint32_t wds[HQ];
    if (!inj_blk) {
        // the staging inputs first (L2), then the DRAM rows: vector loads return in order, so the staging below
        // waits for its own loads only
        const float4 gn = *reinterpret_cast<const float4*>(m.a[to + 0].w_norm + e0 + 4 * t);
        float4 sr[T], sb[T];
        float sg[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[to + k];
            sr[k] = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
            // branch-free loads (a conditional load is waited for inside its branch): a token that does not apply reads
            // its own R instead and discards the values
            sg[k] = (a.apply ? a.inj_prev : a.R)[c];
            sb[k] = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
        }
        const int8_t* qd = m.a[to + 0].r8_down;
        const uint16_t* sd = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qd) + r8_soff((size_t) LR * D));
        {
            const size_t row = (size_t) rg * 32 + dset * 16 + r16;
            const int8_t* w = qd + row * D + e0 + 64 * dp4;
            const uint16_t* s2 = sd + row * (D / 32) + e0 / 32 + 2 * dp4;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
#pragma unroll
                for (int u = 0; u < 4; ++u) wd4[u][qq] = ntloadw(w + 256 * qq + 16 * u);
                wds[qq] = *reinterpret_cast<const uint32_t*>(s2 + 8 * qq);
            }
        }
        // stage R'[c,h] * w_norm, token k = iteration k (thread t: elements 4t..4t+3); row group 0 also takes the sums of squares
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[to + k];
            float4 r = sr[k];
            if (a.apply) {
                const float gw = 2.0f * sigm(sg[k] / (float) HC);
                const float4 bb = sb[k];
                r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
            }
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            quant4(v, &xq[k][t], &xd[k][t >> 3], (t & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[wv][k] = ws;
            }
        }
    }
    if (up) {   // the up pass's DRAM rows, in flight across the down pass and the barrier
        const int8_t* qu = m.a[to + 0].r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const size_t row = (size_t) ui + x * UC;
            const uint2* w2 = reinterpret_cast<const uint2*>(qu + row * LR);
#pragma unroll
            for (int u = 0; u < UQ; ++u) w8[x][u] = ntload2(w2 + q + 4 * u);
            s8[x] = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
        }
    }
    if (inj_blk) {
        // inject_slice's items (row, token) with its arithmetic: wave w takes row w & 3 of token k0 + (w >> 2); the two
        // tokens' R'[c,h] * w_norm rows are staged in LDS a round at a time, the BF16 row stays in registers
        if (m.a[to + 0].w_inject != nullptr) {
            const int ir = wv & 3;
            uint4 wb[HQ];
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[to + 0].w_inject + (size_t) ir * D + e0);
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) wb[qq] = ntload(w4 + lane + 32 * qq);
            const float4 gn = *reinterpret_cast<const float4*>(m.a[to + 0].w_norm + e0 + 4 * t);
#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k = k0 + u;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[to + k];
                        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + 4 * t);
                        const float ip = (a.apply ? a.inj_prev : a.R)[c];
                        const float4 bb = *reinterpret_cast<const float4*>((a.apply ? a.bo_prev : a.R) + h * H + 4 * t);
                        if (a.apply) {
                            const float gw = 2.0f * sigm(ip / (float) HC);
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                }
                lds_barrier();
                const int k = k0 + (wv >> 2);
                if (k < T) {
                    float acc = 0.0f;
#pragma unroll
                    for (int qq = 0; qq < HQ; ++qq) {
                        const int i = (lane + 32 * qq) * 8;
                        acc = dot8(wb[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                    }
                    const float s = wsum(acc);
                    if (lane == 0) (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + LR + ir] = s;
                }
                lds_barrier();
            }
        }
    } else {
        lds_barrier();   // LDS only: a full __syncthreads would wait for the up rows in flight (vmcnt(0))
        if (rg == 0 && t < T) {
            float s = 0.0f;
            for (int w = 0; w < WV; ++w) s += sq[w][t];
            (m.ss + to * 2 * HC)[t * 2 * HC + slice] = s;
        }
        // down: chain over the 256-byte pieces a segment, segments 2 p + h summed 1, 2, 4 in the wave (dpp_f order), 8, 16 from LDS
        float a4[4][8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) a4[u][i] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < HQ; ++qq) {
                const int seg = qq * 32 + 2 * (4 * dp4 + u) + sh;
                const uint2 av = jn < T ? *reinterpret_cast<const uint2*>(&xq[jn < T ? jn : 0][seg * 2]) : make_uint2(0, 0);
                const float ad = jn < T ? xd[jn < T ? jn : 0][seg >> 2] : 0.0f;
                float f[8]; gw_share8(gw_turn(h2f((uint16_t) (u < 2 ? wds[qq] : wds[qq] >> 16)), hi), f);
                const gw8 R = gw_mma(wd4[u][qq], av, sh);
#pragma unroll
                for (int i = 0; i < 8; ++i) a4[u][i] = fmaf(f[i] * ad, (float) R[i], a4[u][i]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) a4[u][i] += STRATA_DPP(a4[u][i], 0x168);   // segments 2 p, 2 p + 1
        }
        float (*V)[32][T] = reinterpret_cast<float (*)[32][T]>(&lo[0][0]);
        if (jn < T && sh == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) V[dp4][dset * 16 + 2 * i + hi][jn] = (a4[0][i] + a4[1][i]) + (a4[2][i] + a4[3][i]);
        lds_barrier();
        if (t < 32 * T) {
            const int row = t / T, k = t - row * T;
            (m.part + (size_t) to * 2 * HC * PR)[((size_t) k * 2 * HC + slice) * PR + rg * 32 + row] = (V[0][row][k] + V[1][row][k]) + (V[2][row][k] + V[3][row][k]);
        }
    }
    GR2_STH(1);
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 4), gridDim.x);   // [claude 12-15] its own counter: the ticket barrier needs the count at a multiple of the grid (144 here, 72 for every fused2<T>) - a shared counter hung after an odd number of 72-block reads
    GR2_STH(2);
    if (!up) return;
    // ---- up pass (up_body<T, true, true>'s arithmetic)
    constexpr int NF = T * PR4, NI = (NF + TH - 1) / TH;
    float4 pv[NI][2 * HC];
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f < NF) {
            const int k = f / PR4, j = (f - k * PR4) * 4;
            const float* p = (m.part + (size_t) to * 2 * HC * PR) + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < 2 * HC; ++cc) pv[u][cc] = *reinterpret_cast<const float4*>(p + cc * PR);
        }
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs] + (m.ss + to * 2 * HC)[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[to + 0].eps);   // eps is the same for every token (fused_gr.hpp)
    }
    lds_barrier();
#pragma unroll
    for (int u = 0; u < NI; ++u) {
        const int f = t + u * TH;
        if (f >= NF) continue;
        const int k = f / PR4, j = (f - k * PR4) * 4;
        float s4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const float a0 = e == 0 ? pv[u][2 * cc].x : e == 1 ? pv[u][2 * cc].y : e == 2 ? pv[u][2 * cc].z : pv[u][2 * cc].w;
                const float a1 = e == 0 ? pv[u][2 * cc + 1].x : e == 1 ? pv[u][2 * cc + 1].y : e == 2 ? pv[u][2 * cc + 1].z : pv[u][2 * cc + 1].w;
                s = fmaf(rs[k][cc], a0 + a1, s);
            }
            s4[e] = s;
        }
        if (j < LR) {
#pragma unroll
            for (int e = 0; e < 4; ++e) { const float x = s4[e] / (float) HC; lo[k][j + e] = x / (1.0f + __expf(-x)); }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) injv[k][j - LR + e] = s4[e];
        }
    }
    // the gate tail runs on all four lanes of a quad (after the DPP sums every lane holds the row's dots): lane q takes
    // tokens q, q + 4; its token's arguments are picked from the kernel's (scalar) ones
    constexpr int NG = (T + 3) / 4;
    float rv[2][NG], bv[2][NG], wn[2], gu[NG];
    bool ap[NG];
    float* ro[NG];
    {   // L2, after the fold (register pressure): consumed after the dot; branch-free (a token that does not apply reads its R)
#pragma unroll
        for (int x = 0; x < 2; ++x) wn[x] = m.a[to + 0].w_norm[ui + x * UC];
#pragma unroll
        for (int i = 0; i < NG; ++i) {
            const float *pR = m.a[to + 4 * i].R, *pI = m.a[to + 4 * i].inj_prev, *pB = m.a[to + 4 * i].bo_prev;
            bool apk = m.a[to + 4 * i].apply;
            float* pO = m.a[to + 4 * i].R_out;
#pragma unroll
            for (int jj = 1; jj < 4; ++jj)
                if (4 * i + jj < T && q == jj) {
                    pR = m.a[to + 4 * i + jj].R; pI = m.a[to + 4 * i + jj].inj_prev; pB = m.a[to + 4 * i + jj].bo_prev;
                    apk = m.a[to + 4 * i + jj].apply; pO = m.a[to + 4 * i + jj].R_out;
                }
            ap[i] = apk; ro[i] = pO;
            gu[i] = (apk ? pI : pR)[uc];   // before any R_out store (may alias)
#pragma unroll
            for (int x = 0; x < 2; ++x) { rv[x][i] = pR[ui + x * UC]; bv[x][i] = (apk ? pB : pR)[ud + x * UC]; }
        }
    }
    lds_barrier();
    if (ub == 0) {   // up block 0 publishes rs, lo and inject_out
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            if (t < HC) m.a[to + k].rs[t] = rs[k][t];
            for (int j = t; j < LR; j += TH) m.a[to + k].lo[j] = lo[k][j];
            if (t < HC && m.a[to + 0].w_inject != nullptr) m.a[to + k].inject_out[t] = injv[k][t];
        }
    }
    for (int i = t; i < T * (LR / 4); i += TH) {   // lo -> int8 per 32
        const int k = i / (LR / 4), f = i - k * (LR / 4);
        const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
        quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    lds_barrier();
    float d8[2][UQ];
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const unsigned w = u < 2 ? (u == 0 ? s8[x].x : s8[x].x >> 16) : u < 4 ? (u == 2 ? s8[x].y : s8[x].y >> 16)
                             : u < 6 ? (u == 4 ? s8[x].z : s8[x].z >> 16) : (u == 6 ? s8[x].w : s8[x].w >> 16);
            d8[x][u] = h2f((uint16_t) w);
        }
    float acc[2][T];
#pragma unroll
    for (int k = 0; k < T; ++k) {   // token-major: a token's int8 lo chunks serve both rows, then die
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const int j = (q + 4 * u) * 8;
            const uint2 lq = *reinterpret_cast<const uint2*>(&loq[k][j >> 2]);
            const float ld = lod[k][j >> 5];
            a0 = fmaf(d8[0][u] * ld, (float) dot8i(w8[0][u], lq), a0);
            a1 = fmaf(d8[1][u] * ld, (float) dot8i(w8[1][u], lq), a1);
        }
        a0 += STRATA_DPP(a0, 0xB1);   // = __shfl_xor(a, 1): quad_perm [1,0,3,2]
        a0 += STRATA_DPP(a0, 0x4E);   // = __shfl_xor(a, 2): quad_perm [2,3,0,1]
        a1 += STRATA_DPP(a1, 0xB1);
        a1 += STRATA_DPP(a1, 0x4E);
        acc[0][k] = a0; acc[1][k] = a1;
    }
#pragma unroll
    for (int i = 0; i < NG; ++i) {
        const int k = 4 * i + q;
        if (k < T) {
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                float ak = acc[x][4 * i];
#pragma unroll
                for (int jj = 1; jj < 4; ++jj) if (4 * i + jj < T && q == jj) ak = acc[x][4 * i + jj];
                float r = rv[x][i];
                if (ap[i]) {
                    r = fmaf(bv[x][i], 2.0f * sigm(gu[i] / (float) HC), r);
                    ro[i][ui + x * UC] = r;
                }
                g[k][uc][dd + x * UC] = r * wn[x] * rs[k][uc] * sigm(ak);
            }
        }
    }
    GR2_STH(3);
    lds_barrier();
    if constexpr (T <= kFusedGrMaxT) {   // [claude 12-15] the single pass, unchanged code for T <= 8
        if (t < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane(t / UC2), col = t - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[to + 0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    } else {   // T > 8 (STRATA_GR_WIDE): passes of 256 threads; a wave still holds one token's 32 columns
    #pragma unroll 1
        for (int tp = 0; tp < (T * UC2 + TH - 1) / TH; ++tp)   // [claude 12-15] T > 8: a second pass of 256 (T <= 8: one, as before)
        if (t + tp * TH < T * UC2) {   // wave k: token k's 32 columns = one q8_1 group (q8_tail's arithmetic, from the register)
            const int k = __builtin_amdgcn_readfirstlane((t + tp * TH) / UC2), col = t + tp * TH - k * UC2;   // wave-uniform: scalar argument loads
            float s = 0.0f;
    #pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float xi = s / (float) HC;
            m.a[to + k].mixed[ub * UC2 + col] = xi;
            if (m.a[to + 0].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, d, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[to + k].q8_mixed) + ub;
                y->qs[col] = qv;
                if (col == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
    GR2_STH(4);
}
