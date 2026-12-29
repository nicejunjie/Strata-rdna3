// [claude 12-24] the 17..32-row mixer read in one launch: rdna_gr_once's grid (128 down blocks, the inject blocks, 64 of the down blocks
// also up blocks) and its arithmetic, row by row, with every weight read once for up to 32 rows - a window of 16 streams with one draft
// each took two rdna_gr_once launches a mixer point (all weights read twice).  A down block stages 32 tokens' slices (two 16-token
// operand sets for the matrix cores against the same weight registers), the fold takes two tokens a block, the up blocks run their
// dots twice.  The per-row arguments are a compact block (9 pointers a row; apply is one bit a row; a row without apply names R as
// its bo / inj, as the kernels before chose at run time).  Every output is bitwise rdna_gr_once's / rdna_gr_fused2<1>'s.
#pragma once
constexpr int kOnce32T = 32;
// The groups of one launch: 128 down blocks and 16 inject blocks.  All of them must be on the card at once, and a WGP holds 4 of this
// kernel's groups at most (192 VGPRs, 8 waves): 144 is 3 a WGP, so one unevenly filled WGP does no harm.  With 32 inject blocks (160)
// 16 WGPs had to take a 4th group, and beside another queue's kernel 1 or 2 groups never found a place (X99 pair, MEC 0xae6).
constexpr int ONCE32_GRID = 144;
struct GrRow32 { const float* R; float* R_out; const float* bo; const float* inj; float* lo; float* rs; float* inject_out; float* mixed; uint8_t* q8; };
struct RdnaGrOnce32 {
    GrRow32 a[kOnce32T];
    const float* w_norm; const uint16_t* w_inject; const int8_t* r8_down; const int8_t* r8_up;
    float* fold; unsigned* bar;
    unsigned apply; int n; float eps; int q8; int q8_inj;
};
constexpr int kOnce32Fold = 32 * 32 * LR + 32 * 32 + 32 * 64 + 32 * 64 + 32 * 12;
// m.fold (kOnce32Fold floats, its own per device): part [token][32 slices][LR], ip [token][8][4], sq [token][64 waves of 128 values], lq [token][LR int8], ls [token][8 scales + HC rs]
// RX = GrRecv [claude 12-24]: as in rdna_gr_once.cuh, the peer's half of bo is waited for after the weights are asked for
template <class RX, int XB = 0>
__global__ void __launch_bounds__(TH) __attribute__((amdgpu_waves_per_eu(STRATA_GR_WPE, 16))) rdna_gr_once32(RdnaGrOnce32 m, RX rx) { STRATA_KACQ();
    static_assert(N == 2048 && HC == 4 && LR == 256 && TH == 256, "rdna_gr_once32: q4_lite's shape");
    GR2_STH(0);
    const int nt = m.n;   // the rows of this window, 17..32: the arguments of the rest repeat row 0, nothing is written for them
    __shared__ __align__(16) uint32_t A[2 * H];              // the staged int8 slices, two sets of [16 pieces of 16 values][16 tokens, turned by the piece][4 words] / two inject rows / the int8 lo
    __shared__ __align__(16) float B[2 * 8 * 16 * 16];       // the down tiles / g, two sets
    __shared__ float xd[8 * 32];                             // [group][token] scales
    __shared__ int xo[XB == 4 ? 256 : 1];                   // (Q4_K) [group][token] the activation's own sum
    __shared__ float rsl[32 * HC];
    float* const part = m.fold; float* const ip = part + 32 * 32 * LR; float* const sq = ip + 32 * 32; uint32_t* const lq = reinterpret_cast<uint32_t*>(sq + 32 * 64); float* const ls = reinterpret_cast<float*>(lq + 32 * 64);
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const bool inj_blk = b >= 128;
    const int ub = b;
    const bool up = b < UB2;
    const int r16 = lane & 15, hi = lane >> 4, jn = r16;
    const int wuc = wv & 3, wx = wv >> 2;
    const unsigned apm = m.apply;
    go4 wu4[XB ? 1 : UQ][2]; uint4 wus;
    x6v4 x6w[XB ? 4 : 1][3]; uint32_t x6d = 0;
    if (inj_blk) {   // rdna_gr_once's inject rows, 16 tokens a block, every token's inputs asked for at the start of its eight
        const int slice = (b - 128) >> 1, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
        float (*xsi)[H] = reinterpret_cast<float (*)[H]>(A);
        if (m.w_inject != nullptr) {
            const int ir = wv & 3;
            const GrInj wb = inj_load(m.w_inject, m.q8_inj != 0, ir, e0, lane);
            const float4 gn = *reinterpret_cast<const float4*>(m.w_norm + e0 + 4 * t);
#pragma unroll 1
            for (int ps = 0; ps < 2; ++ps) {   // 8 tokens at a time, the weights read once
            const int to = ((b - 128) & 1) * 16 + ps * 8;
            if (to >= nt) break;
            const float *aR[8], *aB[8], *aI[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) { const GrRow32& a = m.a[to + x]; aR[x] = a.R; aB[x] = a.bo; aI[x] = a.inj; }
            float4 sr[8], sb[8]; float sg[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                sr[x] = *reinterpret_cast<const float4*>(aR[x] + e0 + 4 * t);
                sg[x] = aI[x][c];
                sb[x] = *reinterpret_cast<const float4*>(aB[x] + h * H + 4 * t);
            }
            if constexpr (RX::on) {   // (this card's inputs are on their way before the wait)
                if (ps == 0) gr_recv_wait(rx, m.bar + 14, gr_recv_look(rx, A));
#pragma unroll
                for (int x = 0; x < 8; ++x)
                    sb[x] = gr_recv_add(sb[x], *reinterpret_cast<const float4*>(rx.in + (size_t) (to + x < nt ? to + x : 0) * N + h * H + 4 * t), rx.rank);
            }
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int k0 = to + 2 * it;
                if (k0 < nt) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int k = k0 + u;
                        float4 r = sr[2 * it + u];
                        if ((apm >> k) & 1u) {
                            const float gw = 2.0f * sigm(sg[2 * it + u] / (float) HC);
                            const float4 bb = sb[2 * it + u];
                            r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
                        }
                        *reinterpret_cast<float4*>(&xsi[u][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                    }
                    lds_barrier();
                    const int k = k0 + (wv >> 2);
                    if (k < nt) {
                        float acc = 0.0f;
#pragma unroll
                        for (int qq = 0; qq < HQ; ++qq) {
                            const int i = (lane + 32 * qq) * 8;
                            acc = inj_dot(wb.v[qq], *reinterpret_cast<const float4*>(&xsi[wv >> 2][i]), *reinterpret_cast<const float4*>(&xsi[wv >> 2][i + 4]), acc);
                        }
                        const float s = wsum(acc);
                        if (lane == 0) ip[(k * 8 + slice) * 4 + ir] = s;
                    }
                    lds_barrier();
                }
            }
            }
        }
    } else {
        const int sl = b >> 2, rg = b & 3, c = sl >> 3, e0 = sl * 256;   // 256 values of stream c, 64 rows
        go4 wd4[4][2]; uint2 wds;
        float4 sr[8], sb[8]; float sg[8];
        const int half = wv & 1, el = half * 128 + 4 * lane;            // wave: 128 values of tokens (wv >> 1) + 4 x: two waves a token
        const int kb = __builtin_amdgcn_readfirstlane(wv >> 1);
        // every argument first, in one batch of scalar loads
        const float *aR[8], *aB[8], *aI[8];
        const float* const aW = m.w_norm; const int8_t* const qd = m.r8_down;
#pragma unroll
        for (int x = 0; x < 8; ++x) { const GrRow32& a = m.a[kb + 4 * x]; aR[x] = a.R; aB[x] = a.bo; aI[x] = a.inj; }
        const float4 gn = *reinterpret_cast<const float4*>(aW + e0 + el);
#pragma unroll
        for (int x = 0; x < 8; ++x) {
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
        if constexpr (RX::on) if (up && !here) {   // rdna_gr_once's early read of the up part's weights, until the peer's half is there
            const int8_t* q = m.r8_up + ((size_t) wuc * N + ub * UC2 + wx * 16 + r16) * (XB == 6 ? kX6P : XB == 4 ? kX4P : (size_t) LR);
#pragma unroll 1
            for (int u = 0; u < (XB == 6 ? 3 : XB == 4 ? 2 : 4) && !gr_recv_here(m.bar + 14); ++u) {
                const go4 v = *reinterpret_cast<const volatile go4*>(q + 64 * u);
                asm volatile("" :: "v"(v));
            }
        }
        if constexpr (RX::on) {
            gr_recv_wait(rx, m.bar + 14, here);
#pragma unroll
            for (int x = 0; x < 8; x += 4) {   // both halves, four rows at a time (registers)
                int at = (e0 & (N - 1)) + el;
                if (x > 0) asm volatile("" : "+v"(at) : "v"(sb[0].x), "v"(sb[0].w), "v"(sb[1].x), "v"(sb[1].w), "v"(sb[2].x), "v"(sb[2].w), "v"(sb[3].x), "v"(sb[3].w));
                float4 mm[4], pp[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int k = kb + 4 * (x + u);
                    mm[u] = *reinterpret_cast<const float4*>(aB[x + u] + at);
                    pp[u] = *reinterpret_cast<const float4*>(rx.in + (size_t) (k < nt ? k : 0) * N + at);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) sb[x + u] = gr_recv_add(mm[u], pp[u], rx.rank);
            }
        }
#pragma unroll
        for (int x = 0; x < 8; ++x) {
            const int k = kb + 4 * x;
            float4 r = sr[x];
            if ((apm >> k) & 1u) {
                const float gw = 2.0f * sigm(sg[x] / (float) HC);
                const float4 bb = sb[x];
                r.x = fmaf(bb.x, gw, r.x); r.y = fmaf(bb.y, gw, r.y); r.z = fmaf(bb.z, gw, r.z); r.w = fmaf(bb.w, gw, r.w);
            }
            const float4 v = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            const int pc = half * 8 + (lane >> 2), gg = pc >> 1;
            quant4(v, &A[(x >> 2) * 1024 + pc * 64 + ((k + pc) & 15) * 4 + (lane & 3)], &xd[gg * 32 + k], (lane & 7) == 0);
            if (rg == 0) {
                const float s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f))));
                const float ws = wsum(s);
                if (lane == 0) sq[k * 64 + sl * 2 + half] = ws;
            }
        }
        lds_barrier();
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            float v4[4][8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gg = 4 * (wv >> 2) + j;
                go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int pc = 2 * gg + p;
                    R = go_mma(wd4[j][p], *reinterpret_cast<const go4*>(&A[s2 * 1024 + pc * 64 + ((jn + pc) & 15) * 4]), R);
                }
                const uint32_t sw = j < 2 ? wds.x : wds.y;
                float f[8]; go_scale((j & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
                const float ad = xd[gg * 32 + s2 * 16 + jn];
#pragma unroll
                for (int i = 0; i < 8; ++i) v4[j][i] = gr_leaf(f[i] * ad, R[i]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) B[s2 * 2048 + (wv * 16 + 2 * i + hi) * 16 + ((jn + i) & 15)] = (v4[0][i] + v4[1][i]) + (v4[2][i] + v4[3][i]);
        }
        lds_barrier();
#pragma unroll
        for (int x = 0; x < 8; ++x) {                                   // wave: 32 rows of token k
            const int it = wv + 8 * x, k = it >> 1, row = (it & 1) * 32 + lane;
            {
                const int col = ((k & 15) + ((row & 15) >> 1)) & 15;
                part[(k * 32 + sl) * LR + rg * 64 + row] = B[(k >> 4) * 2048 + row * 16 + col] + B[(k >> 4) * 2048 + (64 + row) * 16 + col];
            }
        }
    }
    if (up) {
        const int8_t* qu = m.r8_up;
        const uint16_t* su = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(qu) + r8_soff((size_t) D * LR));
        const size_t row = (size_t) wuc * N + ub * UC2 + wx * 16 + r16;
        if constexpr (XB == 4) {
            const X4View v = x4_view(qu, D);
            x4_load16(v, row, x6w);
            wus = reinterpret_cast<const uint4*>(v.s)[row];
            x6d = v.d[row];
        } else if constexpr (XB == 6) {
            const X6View v = x6_view(qu, D);
            x6_load16(v, row, x6w);
            wus = reinterpret_cast<const uint4*>(v.s)[row];
            x6d = v.d[row];
        } else {
#pragma unroll
        for (int u = 0; u < UQ; ++u)
#pragma unroll
            for (int p = 0; p < 2; ++p) wu4[u][p] = go_load(qu + row * LR + 32 * u + 16 * p);
        wus = *reinterpret_cast<const uint4*>(su + row * (LR / 32));
        }
    }
    GR2_STH(1);
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 12), gridDim.x);
    GR2_STH(2);
    // ---- the fold, once: block b < 128, tokens b >> 3 (waves 0, 1) and 16 + (b >> 3) (waves 2, 3): 32 rows of lo (the even wave);
    // every eighth block also rs and inject_out (the odd wave)
    if (b < 128 && t < 128) {
        const int k = __builtin_amdgcn_readfirstlane((b >> 3) + 16 * (wv >> 1)), g8 = b & 7;
        const GrRow32& a = m.a[k];
        if ((wv & 1) == 0) {
            float p[32], w[16];
#pragma unroll
            for (int s = 0; s < 32; ++s) p[s] = part[(k * 32 + s) * LR + g8 * 32 + lane];
#pragma unroll
            for (int s = 0; s < 16; ++s) w[s] = sq[k * 64 + (lane & 3) * 16 + s];
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) { s0 += w[s]; s1 += w[8 + s]; }
            const float r1 = rsqrtf((s0 + s1) / (float) N + m.eps);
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
            const float r1 = rsqrtf((s0 + s1) / (float) N + m.eps);
            const float rr[4] = {STRATA_DPP(r1, 0x00), STRATA_DPP(r1, 0x55), STRATA_DPP(r1, 0xAA), STRATA_DPP(r1, 0xFF)};
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(rr[cc], q[2 * cc] + q[2 * cc + 1], s);
            if (k < nt && lane < 16 && (lane & 3) == 0 && m.w_inject != nullptr) a.inject_out[lane >> 2] = s;
        }
    }

    GR2_STH(6);
    if (!up) { grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 12), gridDim.x); return; }
    const int ru = wuc * N + ub * UC2 + wx * 16 + hi, rb = ub * UC2 + wx * 16 + hi;   // rows ru + 2 i of tokens jn and 16 + jn
    float rv[2][8], bv[2][8], wn[8], gu[2];
    float* ro[2];
    {
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const float *pR = m.a[16 * s2].R, *pI = m.a[16 * s2].inj, *pB = m.a[16 * s2].bo;
            ro[s2] = m.a[16 * s2].R_out;
#pragma unroll
            for (int jj = 1; jj < 16; ++jj)
                if (jn == jj) { pR = m.a[16 * s2 + jj].R; pI = m.a[16 * s2 + jj].inj; pB = m.a[16 * s2 + jj].bo; ro[s2] = m.a[16 * s2 + jj].R_out; }
            gu[s2] = pI[wuc];
#pragma unroll
            for (int i = 0; i < 8; ++i) { rv[s2][i] = pR[ru + 2 * i]; bv[s2][i] = pB[rb + 2 * i]; }
            if constexpr (RX::on) {
                const float* q = rx.in + (size_t) (16 * s2 + jn < nt ? 16 * s2 + jn : 0) * N + rb;
#pragma unroll
                for (int i = 0; i < 8; ++i) bv[s2][i] = gr_recv_add(bv[s2][i], q[2 * i], rx.rank);
                // the first token's sums are done before the second's loads: else 24 registers spill, and a kernel with private memory
                // may get fewer waves at a time on a full card while its barrier needs all of them (gr_room_of refuses such a kernel)
                asm volatile("" : "+v"(bv[s2][0]), "+v"(bv[s2][1]), "+v"(bv[s2][2]), "+v"(bv[s2][3]), "+v"(bv[s2][4]), "+v"(bv[s2][5]), "+v"(bv[s2][6]), "+v"(bv[s2][7]));
            }
        }
        const float* pw = m.w_norm;
#pragma unroll
        for (int i = 0; i < 8; ++i) wn[i] = pw[ru + 2 * i];
    }
    grid_barrier_ticket(reinterpret_cast<unsigned long long*>(m.bar + 12), gridDim.x);
    if constexpr (RX::on) gr_recv_done(m.bar + 14);
    GR2_STH(5);

    // ---- up: the folded, quantized lo of every token, then the rows' dots, the gate and the q8_1 tail
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
        *reinterpret_cast<uint4*>(&A[s2 * 1024 + (t & 15) * 64 + (((t >> 4) + (t & 15)) & 15) * 4]) = reinterpret_cast<const uint4*>(lq)[s2 * 256 + t];
        if constexpr (XB == 4) {   // piece t & 15 of the token: the group's sum with its neighbour's
            const uint4 v = reinterpret_cast<const uint4*>(lq)[s2 * 256 + t];
            int o = dot8i(make_uint2(kX4One, kX4One), make_uint2(v.z, v.w), dot8i(make_uint2(kX4One, kX4One), make_uint2(v.x, v.y)));
            o += __shfl_xor(o, 1);
            if ((t & 1) == 0) xo[((t & 15) >> 1) * 32 + s2 * 16 + (t >> 4)] = o;
        }
        const int x = s2 * 256 + t;
        if (x < 12 * 32) { const int k = x / 12, i = x - k * 12; const float v = ls[x]; if (i < 8) xd[i * 32 + k] = v; else rsl[k * 4 + i - 8] = v; }
    }
    lds_barrier();
    if constexpr (XB != 0)   // R_out and g's other factors first: 16 values stay across the dots instead of 42
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int k = s2 * 16 + jn;
            if (k >= nt) continue;
            const bool ap = ((apm >> k) & 1u) != 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float r = rv[s2][i];
                if (ap) { r = fmaf(bv[s2][i], 2.0f * sigm(gu[s2] / (float) HC), r); ro[s2][ru + 2 * i] = r; }
                rv[s2][i] = r * wn[i] * rsl[k * 4 + wuc];
            }
        }
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
        float a2[8], st1[8], st2[8], st4[8];   // the tree over the 8 groups: st1 / st2 / st4 the pending sums of 1, 2, 4
        float xf[8], xm[XB == 4 ? 8 : 1]; uint32_t xs[8], xl[XB == 4 ? 8 : 1];   // d, dmin; the rows' scales, mins
        if constexpr (XB != 0) go_scale(XB == 4 ? x6d & 0xffffu : x6d, hi, xf);
        if constexpr (XB == 4) go_scale(x6d >> 16, hi, xm);
#pragma unroll
        for (int u = 0; u < UQ; ++u) {
            const unsigned sw = u < 2 ? wus.x : u < 4 ? wus.y : u < 6 ? wus.z : wus.w;
            float f[8];
            if constexpr (XB == 4) { if ((u & 3) == 0) { x6_rows(u ? wus.y : wus.x, hi, xs); x6_rows(u ? wus.w : wus.z, hi, xl); } }
            else if constexpr (XB == 0) go_scale((u & 1) ? sw >> 16 : sw & 0xffffu, hi, f);
            else if ((u & 1) == 0) x6_rows(sw, hi, xs);
            const float ld = xd[u * 32 + s2 * 16 + jn];
            if constexpr (XB == 4) {
                go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int pc = 2 * u + p;
                    R = go_mma(x4_open16(x6w, u, p), *reinterpret_cast<const go4*>(&A[s2 * 1024 + pc * 64 + ((jn + pc) & 15) * 4]), R);
                }
                const int sx = xo[u * 32 + s2 * 16 + jn];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = x4_leaf(xf[i], xm[i], x4_byte(xs[i], u & 3), x4_byte(xl[i], u & 3), R[i], sx, ld);
                    if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
                    else st1[i] = v;
                }
                continue;
            }
            if constexpr (XB == 6) {
                go8 H[2];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int pc = 2 * u + p;
                    H[p] = go_mma(x6_open16(x6w, u, p), *reinterpret_cast<const go4*>(&A[s2 * 1024 + pc * 64 + ((jn + pc) & 15) * 4]), go8{0, 0, 0, 0, 0, 0, 0, 0});
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = gr_leaf(0.25f * xf[i] * ld, x6_join(x6_scale(xs[i], 2 * (u & 1)), H[0][i], x6_scale(xs[i], 2 * (u & 1) + 1), H[1][i]));
                    if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
                    else st1[i] = v;
                }
                continue;
            }
            go8 R = go8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pc = 2 * u + p;
                R = go_mma(wu4[u][p], *reinterpret_cast<const go4*>(&A[s2 * 1024 + pc * 64 + ((jn + pc) & 15) * 4]), R);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = gr_leaf(f[i] * ld, R[i]);
                if (u & 1) { v = st1[i] + v; if (u & 2) { v = st2[i] + v; if (u & 4) a2[i] = st4[i] + v; else st4[i] = v; } else st2[i] = v; }
                else st1[i] = v;
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(a2[i]));   // pinned: clang sinks the matrix products into the branch below, where the lanes of the absent rows are off (wrong sums)
        const int k = s2 * 16 + jn;
        if (k < nt) {
            const bool ap = ((apm >> k) & 1u) != 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float r = rv[s2][i];
                if constexpr (XB != 0) { const int col = wx * 16 + hi + 2 * i; B[s2 * 2048 + (wuc * UC2 + col) * 16 + ((jn + col) & 15)] = r * sigm(a2[i]); continue; }
                if (ap) {
                    r = fmaf(bv[s2][i], 2.0f * sigm(gu[s2] / (float) HC), r);
                    ro[s2][ru + 2 * i] = r;
                }
                const int col = wx * 16 + hi + 2 * i;
                B[s2 * 2048 + (wuc * UC2 + col) * 16 + ((jn + col) & 15)] = r * wn[i] * rsl[k * 4 + wuc] * sigm(a2[i]);
            }
        }
    }
    GR2_STH(3);
    lds_barrier();
#pragma unroll 1
    for (int tp = 0; tp < 4; ++tp) {
        const int k = tp * 8 + wv, col = lane;
        if (k >= nt) break;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += B[(k >> 4) * 2048 + (cc * UC2 + col) * 16 + ((k + col) & 15)];
        const float xi = s / (float) HC;
        const GrRow32& a = m.a[k];
        a.mixed[ub * UC2 + col] = xi;
        if (m.q8 != 0) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qv = q8_1_quant(xi, d, amax);
            RdnaQ81* y = reinterpret_cast<RdnaQ81*>(a.q8) + ub;
            y->qs[col] = qv;
            if (col == 0) y->ds = q8_1_ds(d, sum);
        }
    }
    GR2_STH(4);
}
