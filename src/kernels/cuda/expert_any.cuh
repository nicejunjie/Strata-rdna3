// [claude 12-28] ONE expert tile for every type: gate, up and down each of any GGUF type, chosen while it runs.  Included by iq_kernels.cu.
// q4f_iq_kernel is compiled per gate/up x down pair; other publishers' files hold pairs by the dozen, with gate and up of two types in one layer
// (bartowski's), so here a tile (rows of ONE matrix) branches on the type of its matrix, once a tile.  A type is Q4fIqFmt<T> and nothing else:
// fetch (raw words), decode (8 words of bytes + scales, a lane a 32-value sub-block), apply_u (the products with 32 activations).
#pragma once

// signed bytes out of n-bit codes c - 2^(n-1), four at a time: flip the top bit, then carry it on to the top of the byte (no borrow between bytes)
__device__ __forceinline__ int qa_centre(uint32_t c, uint32_t top, uint32_t ext) { const uint32_t t = c ^ (top * 0x01010101u); return (int) (t | ((t & (top * 0x01010101u)) * ext)); }
__device__ __forceinline__ float qa_h(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ uint32_t qa_word(const q4fi_u4_t& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
typedef q4fi_u4_t qa_u4a1 __attribute__((aligned(1)));
typedef q4fi_u4_t qa_u4a2 __attribute__((aligned(2)));
__device__ __forceinline__ q4fi_u4_t qa_ld4(const void* p) { return *reinterpret_cast<const qa_u4a2*>(p); }

// one scale (and an offset) per 32 values: Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 IQ4_NL.  y = d8 * (d * sum(w u) + m * sum(u))
struct QaW32 { int g[8]; float d, m; };
template<bool OFF> __device__ __forceinline__ float qa_apply32(const QaW32& r, const int (&u)[8], float d8) {
#pragma clang fp contract(off)
    int s = 0, y = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { s = ggml_cuda_dp4a(r.g[j], u[j], s); if constexpr (OFF) y = ggml_cuda_dp4a(0x01010101, u[j], y); }
    if constexpr (OFF) return d8 * (r.d * (float) s + r.m * (float) y);
    return (r.d * d8) * (float) s;
}
template<int TY> struct QaNib {   // 32 four-bit codes, value j in byte j & 15, 5-bit types with a fifth bit in qh
    static constexpr bool OFF = TY == 3 || TY == 7, FIVE = TY == 6 || TY == 7;
    static constexpr int HDR = OFF ? 4 : 2, BYTES = HDR + (FIVE ? 4 : 0) + 16;
    struct Raw { q4fi_u4_t q; uint32_t qh; uint16_t d, m; };
    using W = QaW32;
    __device__ static Raw fetch(const uint8_t* __restrict__ row, int kbx, int sb) {
        const uint8_t* b = row + (size_t) (kbx * 8 + sb) * BYTES;
        Raw r;
        r.d = *reinterpret_cast<const uint16_t*>(b); r.m = OFF ? *reinterpret_cast<const uint16_t*>(b + 2) : (uint16_t) 0;
        r.qh = FIVE ? *reinterpret_cast<const q4fi_u1a2*>(b + HDR) : 0u;
        r.q = qa_ld4(b + BYTES - 16);
        return r;
    }
    __device__ static W decode(const Raw& raw, int, const uint32_t*) {
        W w; w.d = qa_h(raw.d); w.m = OFF ? qa_h(raw.m) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t v = qa_word(raw.q, j);
            if constexpr (TY == 20) { const int2 t = get_int_from_table_16((int) v, kvalues_iq4nl); w.g[j] = t.x; w.g[4 + j] = t.y; continue; }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t c = (v >> (4 * h)) & 0x0F0F0F0Fu;
                if constexpr (FIVE) { const uint32_t b4 = (raw.qh >> (16 * h + 4 * j)) & 0xFu; c |= ((b4 & 1u) << 4) | ((b4 & 2u) << 11) | ((b4 & 4u) << 18) | ((b4 & 8u) << 25); }
                w.g[4 * h + j] = TY == 2 ? qa_centre(c, 8, 0x1E) : TY == 6 ? qa_centre(c, 16, 14) : (int) c;
            }
        }
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return qa_apply32<OFF>(r, u, d8); }
};
template<> struct Q4fIqFmt<2> : QaNib<2> {};
template<> struct Q4fIqFmt<3> : QaNib<3> {};
template<> struct Q4fIqFmt<6> : QaNib<6> {};
template<> struct Q4fIqFmt<7> : QaNib<7> {};
template<> struct Q4fIqFmt<20> : QaNib<20> {};
template<> struct Q4fIqFmt<8> {   // Q8_0
    struct Raw { q4fi_u4_t a, b; uint16_t d; };
    using W = QaW32;
    __device__ static Raw fetch(const uint8_t* __restrict__ row, int kbx, int sb) {
        const uint8_t* b = row + (size_t) (kbx * 8 + sb) * 34;
        Raw r; r.d = *reinterpret_cast<const uint16_t*>(b); r.a = qa_ld4(b + 2); r.b = qa_ld4(b + 18); return r;
    }
    __device__ static W decode(const Raw& raw, int, const uint32_t*) {
        W w; w.d = qa_h(raw.d); w.m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { w.g[j] = (int) qa_word(raw.a, j); w.g[4 + j] = (int) qa_word(raw.b, j); }
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return qa_apply32<false>(r, u, d8); }
};
template<> struct Q4fIqFmt<13> {   // Q5_K: Q4_K with a fifth bit of value j of sub-block sb in bit sb of qh[j]
    struct Raw { q4fi_u4_t lo, hi, h0, h1; uint32_t sc[3], dm; };
    using W = typename Q4fIqFmt<12>::W;
    __device__ static Raw fetch(const uint8_t* __restrict__ vbq, int kbx, int sb) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(vbq) + kbx;
        const uint8_t* q = b->qs + 32 * (sb >> 1);
        Raw r;
        r.lo = qa_ld4(q); r.hi = qa_ld4(q + 16); r.h0 = qa_ld4(b->qh); r.h1 = qa_ld4(b->qh + 16);
        const uint32_t* sc = reinterpret_cast<const uint32_t*>(b->scales);
        r.sc[0] = sc[0]; r.sc[1] = sc[1]; r.sc[2] = sc[2];
        r.dm = *reinterpret_cast<const uint32_t*>(&b->dm);
        return r;
    }
    __device__ static W decode(const Raw& raw, int sb, const uint32_t* g) {
        typename Q4fIqFmt<12>::Raw a; a.lo = raw.lo; a.hi = raw.hi; a.sc[0] = raw.sc[0]; a.sc[1] = raw.sc[1]; a.sc[2] = raw.sc[2]; a.dm = raw.dm;
        W w = Q4fIqFmt<12>::decode(a, sb, g);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w.g[j] |= (int) (((qa_word(raw.h0, j) >> sb) & 0x01010101u) << 4);
            w.g[4 + j] |= (int) (((qa_word(raw.h1, j) >> sb) & 0x01010101u) << 4);
        }
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return Q4fIqFmt<12>::apply_u(r, u, d8); }
};
// one integer scale per 16 values: Q6_K Q3_K (signed) and Q2_K (with a minimum)
struct QaW16 { int g[8]; int s0, s1, m0, m1; float d, dmin; };
template<bool MIN> __device__ __forceinline__ float qa_apply16(const QaW16& r, const int (&u)[8], float d8) {
#pragma clang fp contract(off)
    int a = 0, b = 0, ya = 0, yb = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a = ggml_cuda_dp4a(r.g[j], u[j], a); b = ggml_cuda_dp4a(r.g[4 + j], u[4 + j], b);
        if constexpr (MIN) { ya = ggml_cuda_dp4a(0x01010101, u[j], ya); yb = ggml_cuda_dp4a(0x01010101, u[4 + j], yb); }
    }
    const int s = __mul24(a, r.s0) + __mul24(b, r.s1);
    if constexpr (MIN) return d8 * (r.d * (float) s - r.dmin * (float) (__mul24(ya, r.m0) + __mul24(yb, r.m1)));
    return (r.d * d8) * (float) s;
}
template<> struct Q4fIqFmt<14> {   // Q6_K: qs[128] low four bits, qh[64] two bits, scales[16] signed, d
    struct Raw { q4fi_u4_t lo, hi, h0, h1; uint16_t sc, d; };
    using W = QaW16;
    __device__ static Raw fetch(const uint8_t* __restrict__ vbq, int kbx, int sb) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(vbq) + kbx;
        const uint8_t* q = b->ql + 64 * (sb >> 2) + 32 * (sb & 1); const uint8_t* h = b->qh + 32 * (sb >> 2);
        Raw r; r.lo = qa_ld4(q); r.hi = qa_ld4(q + 16); r.h0 = qa_ld4(h); r.h1 = qa_ld4(h + 16);
        r.sc = *reinterpret_cast<const uint16_t*>(b->scales + 2 * sb); r.d = *reinterpret_cast<const uint16_t*>(&b->d);
        return r;
    }
    __device__ static W decode(const Raw& raw, int sb, const uint32_t*) {
        W w; const int g = sb & 3, sl = 4 * (g >> 1), sh = 2 * g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w.g[j] = qa_centre(((qa_word(raw.lo, j) >> sl) & 0x0F0F0F0Fu) | (((qa_word(raw.h0, j) >> sh) & 0x03030303u) << 4), 32, 6);
            w.g[4 + j] = qa_centre(((qa_word(raw.hi, j) >> sl) & 0x0F0F0F0Fu) | (((qa_word(raw.h1, j) >> sh) & 0x03030303u) << 4), 32, 6);
        }
        w.s0 = (int) (int8_t) (raw.sc & 0xFF); w.s1 = (int) (int8_t) (raw.sc >> 8); w.m0 = w.m1 = 0; w.d = qa_h(raw.d); w.dmin = 0.0f;
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return qa_apply16<false>(r, u, d8); }
};
template<> struct Q4fIqFmt<11> {   // Q3_K: hmask[32] the third bits, qs[64] two bits, scales[12] = 16 of six bits, d
    struct Raw { q4fi_u4_t lo, hi, h0, h1; uint32_t sc[3]; uint16_t d; };
    using W = QaW16;
    __device__ static Raw fetch(const uint8_t* __restrict__ vbq, int kbx, int sb) {
        const block_q3_K* b = reinterpret_cast<const block_q3_K*>(vbq) + kbx;
        const uint8_t* q = b->qs + 32 * (sb >> 2);
        Raw r; r.lo = qa_ld4(q); r.hi = qa_ld4(q + 16); r.h0 = qa_ld4(b->hmask); r.h1 = qa_ld4(b->hmask + 16);
        const q4fi_u1a2* sc = reinterpret_cast<const q4fi_u1a2*>(b->scales); r.sc[0] = sc[0]; r.sc[1] = sc[1]; r.sc[2] = sc[2];
        r.d = *reinterpret_cast<const uint16_t*>(&b->d);
        return r;
    }
    __device__ static W decode(const Raw& raw, int sb, const uint32_t*) {
        W w; const int sh = 2 * (sb & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w.g[j] = qa_centre(((qa_word(raw.lo, j) >> sh) & 0x03030303u) | (((qa_word(raw.h0, j) >> sb) & 0x01010101u) << 2), 4, 62);
            w.g[4 + j] = qa_centre(((qa_word(raw.hi, j) >> sh) & 0x03030303u) | (((qa_word(raw.h1, j) >> sb) & 0x01010101u) << 2), 4, 62);
        }
        const int i = 2 * sb;   // of the 16 scales: low four bits in byte i & 7 (nibble i >> 3), high two in byte 8 + (i & 3), bits 2 (i >> 2)
        auto by = [&](int k) { return (int) ((k < 4 ? raw.sc[0] : k < 8 ? raw.sc[1] : raw.sc[2]) >> (8 * (k & 3))) & 0xFF; };
        auto s6 = [&](int k) { return (((by(k & 7) >> (4 * (k >> 3))) & 15) | (((by(8 + (k & 3)) >> (2 * (k >> 2))) & 3) << 4)) - 32; };
        w.s0 = s6(i); w.s1 = s6(i + 1); w.m0 = w.m1 = 0; w.d = qa_h(raw.d); w.dmin = 0.0f;
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return qa_apply16<false>(r, u, d8); }
};
template<> struct Q4fIqFmt<10> {   // Q2_K: scales[16] (low nibble the scale, high the minimum), qs[64] two bits, d, dmin
    struct Raw { q4fi_u4_t lo, hi; uint16_t sc; uint32_t dm; };
    using W = QaW16;
    __device__ static Raw fetch(const uint8_t* __restrict__ vbq, int kbx, int sb) {
        const block_q2_K* b = reinterpret_cast<const block_q2_K*>(vbq) + kbx;
        const uint8_t* q = b->qs + 32 * (sb >> 2);
        Raw r; r.lo = qa_ld4(q); r.hi = qa_ld4(q + 16); r.sc = *reinterpret_cast<const uint16_t*>(b->scales + 2 * sb); r.dm = *reinterpret_cast<const uint32_t*>(&b->dm);
        return r;
    }
    __device__ static W decode(const Raw& raw, int sb, const uint32_t*) {
        W w; const int sh = 2 * (sb & 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) { w.g[j] = (int) ((qa_word(raw.lo, j) >> sh) & 0x03030303u); w.g[4 + j] = (int) ((qa_word(raw.hi, j) >> sh) & 0x03030303u); }
        w.s0 = raw.sc & 15; w.m0 = (raw.sc >> 4) & 15; w.s1 = (raw.sc >> 8) & 15; w.m1 = raw.sc >> 12;
        w.d = qa_h((uint16_t) (raw.dm & 0xffffu)); w.dmin = qa_h((uint16_t) (raw.dm >> 16));
        return w;
    }
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) { return qa_apply16<true>(r, u, d8); }
};

// ---- the code books of a launch's types, one after the other in local memory
constexpr int qa_grid_words(int t) { return t == 16 ? Q4fIqGrid<16>::WORDS : t == 17 ? Q4fIqGrid<17>::WORDS : t == 18 ? Q4fIqGrid<18>::WORDS : t == 21 ? Q4fIqGrid<21>::WORDS :
                                           t == 22 ? Q4fIqGrid<22>::WORDS : (t == 19 || t == 29) ? Q4fIqGrid<29>::WORDS : 0; }
struct QaTypes { int16_t t[3], at[3]; int stage; };   // gate, up, down; where each one's code book begins; bit i: load book i (another matrix of the same type brings it otherwise)
__device__ __forceinline__ void qa_stage(int t, uint32_t* s, int tid) {
    switch (t) {
        case 16: Q4fIqGrid<16>::stage(s, tid); break;
        case 17: Q4fIqGrid<17>::stage(s, tid); break;
        case 18: Q4fIqGrid<18>::stage(s, tid); break;
        case 21: Q4fIqGrid<21>::stage(s, tid); break;
        case 22: Q4fIqGrid<22>::stage(s, tid); break;
        case 19: case 29: Q4fIqGrid<29>::stage(s, tid); break;
        default: break;
    }
}
template<int TG, int RG>
__device__ __forceinline__ void qa_gu_tile(const uint8_t* m, size_t rb, int r0, int e0, int e1, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ X,
                                           block_q8_1* __restrict__ s_b, const uint32_t* gg, float* __restrict__ dst) {
    using F = Q4fIqFmt<TG>;
    const int lane = threadIdx.x & 31, kbx0 = lane >> 3, kbx1 = (lane + 32) >> 3, sb = lane & 7;
    const uint8_t* wr[RG];
#pragma unroll
    for (int q = 0; q < RG; ++q) wr[q] = m + (size_t) (r0 + q * GU_ROWS) * rb;
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        typename F::Raw raw0[RG], raw1[RG];
#pragma unroll
        for (int q = 0; q < RG; ++q) raw0[q] = F::fetch(wr[q], kbx0, sb);
        __syncthreads();
        for (int i = threadIdx.x; i < n * 64; i += 256) memcpy(&s_b[i], &X[(size_t) ent_tok[e + (i >> 6)] * 64 + (i & 63)], sizeof(block_q8_1));
        __syncthreads();
        float s[RG][GRP_NC];
#pragma unroll
        for (int q = 0; q < RG; ++q)
#pragma unroll
            for (int cc = 0; cc < GRP_NC; ++cc) s[q][cc] = 0.0f;
        typename F::W w[RG];
#pragma unroll
        for (int q = 0; q < RG; ++q) w[q] = F::decode(raw0[q], sb, gg);
#pragma unroll
        for (int q = 0; q < RG; ++q) raw1[q] = F::fetch(wr[q], kbx1, sb);
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
            const int kb = hv ? kbx1 : kbx0;
            if (hv)
#pragma unroll
                for (int q = 0; q < RG; ++q) w[q] = F::decode(raw1[q], sb, gg);
            switch (n) {
                case 1: q4fi_gu_acc<TG, RG, 1>(w, s_b, kb, sb, s); break;
                case 2: q4fi_gu_acc<TG, RG, 2>(w, s_b, kb, sb, s); break;
                case 3: q4fi_gu_acc<TG, RG, 3>(w, s_b, kb, sb, s); break;
                default: q4fi_gu_acc<TG, RG, 4>(w, s_b, kb, sb, s); break;
            }
        }
        int j;
        const float sum = q4x_tsum<RG>(s, lane, j);
        if (j >= 0) {
            const int cc = j % GRP_NC;
            if (cc < n) dst[(size_t) (e + cc) * Q4F_FF + r0 + (j / GRP_NC) * GU_ROWS] = sum;
        }
    }
}
template<int TD>
__device__ __forceinline__ void qa_dn_tile(const uint8_t* m, size_t rb, int r0, int g, int ngu, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                           const block_q8_1* __restrict__ hq, block_q8_1* __restrict__ s_b, const uint32_t* gd, float* __restrict__ out, Q4fCtr* __restrict__ c) {
    using F = Q4fIqFmt<TD>;
    constexpr int RD = 4;
    const int lane = threadIdx.x & 31, k = lane & 15, kbx = k >> 3, sb = k & 7;
    typename F::Raw raw[RD];
#pragma unroll
    for (int q = 0; q < RD; ++q) raw[q] = F::fetch(m + (size_t) (r0 + 16 * q) * rb, kbx, sb);
    typename F::W w[RD];
#pragma unroll
    for (int q = 0; q < RD; ++q) w[q] = F::decode(raw[q], sb, gd);
    if (threadIdx.x < 32)
        while ((unsigned) __builtin_amdgcn_readfirstlane(__hip_atomic_load(&c->grp[g], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) < (unsigned) (ngu + 1) * Q4F_WV) __builtin_amdgcn_s_sleep(1);
    __syncthreads();
    __threadfence();
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        if (e != e0) __syncthreads();
        for (int i = threadIdx.x; i < n * 16; i += 256) memcpy(&s_b[i], &hq[(size_t) (e + (i >> 4)) * 16 + (i & 15)], sizeof(block_q8_1));
        __syncthreads();
        switch (n) {
            case 1: q4fi_dn_acc_store<TD, RD, 1>(w, s_b, kbx, sb, k, r0, e, ent_dst, out); break;
            case 2: q4fi_dn_acc_store<TD, RD, 2>(w, s_b, kbx, sb, k, r0, e, ent_dst, out); break;
            case 3: q4fi_dn_acc_store<TD, RD, 3>(w, s_b, kbx, sb, k, r0, e, ent_dst, out); break;
            default: q4fi_dn_acc_store<TD, RD, 4>(w, s_b, kbx, sb, k, r0, e, ent_dst, out); break;
        }
    }
}
// GW: words of code books in local memory (0: the types without one only).  RG: rows a lane pair of gate / up, as in q4f_iq_kernel
template<int GW, int RG>
__global__ void __launch_bounds__(256) q4f_any_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ X,
    NativeExpertLayout L, QaTypes ty, float* __restrict__ gate, float* __restrict__ up, float* __restrict__ h, block_q8_1* __restrict__ hq,
    float* __restrict__ out, Q4fCtr* __restrict__ c) {
    __shared__ uint32_t s_grid[GW > 0 ? GW : 1] __attribute__((aligned(16)));
    __shared__ block_q8_1 s_b[GRP_NC * 64];
    __shared__ int s_t, s_last;
    if constexpr (GW > 0) {
#pragma unroll 1
        for (int i = 0; i < 3; ++i) if ((ty.stage >> i) & 1) qa_stage(ty.t[i], s_grid + ty.at[i], (int) threadIdx.x);
        __syncthreads();
    }
    const int G = *n_groups;
    constexpr int ngu = (2 * Q4F_FF) / (GU_ROWS * RG), nd = Q4F_H / 64;
    const int tot_gu = G * ngu, tot = tot_gu + G * nd;
    constexpr unsigned U = Q4F_WV;
    const bool w0 = threadIdx.x < 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned nxt = 0;
    if (w0) nxt = atomicAdd(&c->ticket, 1u);
    for (;;) {
        __syncthreads();
        if (w0) {
            const int cur = (int) (__builtin_amdgcn_readfirstlane(nxt) / U);
            s_t = cur;
            if (cur < tot) nxt = atomicAdd(&c->ticket, 1u);
        }
        __syncthreads();
        const int t = __builtin_amdgcn_readfirstlane(s_t);
        if (t >= tot) break;
#define QA_LIST(X) X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(20) X(23)
#define QA_BOOKS(X) X(16) X(17) X(18) X(21) X(22)
        if (t < tot_gu) {
            const int g = t / ngu, bx = t - g * ngu, row = bx * GU_ROWS * RG;
            const bool is_up = row >= Q4F_FF;   // (a tile's rows are of one matrix: 512 is a multiple of them)
            const uint8_t* m = q4x_gptr(grp_ptr[g]) + (is_up ? L.up_off : 0);
            const size_t rb = is_up ? L.u_row : L.gu_row;
            const int r0 = (is_up ? row - Q4F_FF : row) + warp, e0 = grp_start[g], e1 = grp_start[g + 1];
            const uint32_t* gg = s_grid + ty.at[is_up];
            float* dst = is_up ? up : gate;
#define QA_GU(T) case T: qa_gu_tile<T, RG>(m, rb, r0, e0, e1, ent_tok, X, s_b, gg, dst); break;
            switch (ty.t[is_up]) {
                QA_LIST(QA_GU)
                default: if constexpr (GW > 0) switch (ty.t[is_up]) { QA_BOOKS(QA_GU) default: if constexpr (RG == 2) switch (ty.t[is_up]) { QA_GU(19) QA_GU(29) default: break; } break; } break;
            }
            __threadfence();
            __syncthreads();
            if (w0) s_last = __builtin_amdgcn_readfirstlane(atomicAdd(&c->grp[g], 1u)) / U == (unsigned) (ngu - 1);
            __syncthreads();
            if (s_last) {
                __threadfence();
                q4f_swiglu_group(gate, up, h, hq, (long long) e0 * Q4F_FF, (long long) e1 * Q4F_FF);
                __threadfence();
                __syncthreads();
                if (w0) atomicAdd(&c->grp[g], 1u);
            }
        } else {
            const int u = t - tot_gu, g = u / nd, bx = u - g * nd, r0 = bx * 64 + warp * 2 + (lane >> 4);
            const uint8_t* m = q4x_gptr(grp_ptr[g]) + L.down_off;
            const uint32_t* gd = s_grid + ty.at[2];
#define QA_DN(T) case T: qa_dn_tile<T>(m, L.d_row, r0, g, ngu, grp_start, ent_dst, hq, s_b, gd, out, c); break;
            switch (ty.t[2]) {
                QA_LIST(QA_DN)
                default: if constexpr (GW > 0) switch (ty.t[2]) { QA_BOOKS(QA_DN) QA_DN(19) QA_DN(29) default: break; } break;
            }
        }
    }
    if (w0) {
        __threadfence();
        if (__builtin_amdgcn_readfirstlane(atomicAdd(&c->done, 1u)) / U == gridDim.x - 1) {
            for (int g = (int) threadIdx.x; g < G; g += 32) atomicExch(&c->grp[g], 0u);
            __threadfence();
            if (threadIdx.x == 0) {
                atomicExch(&c->ticket, 0u);
                atomicExch(&c->done, 0u);
            }
        }
    }
}
bool q4f_any_type(int t) {
    switch (t) {
#define QA_YES(T) case T:
        QA_LIST(QA_YES) QA_BOOKS(QA_YES) case 19: case 29: return true;
        default: return false;
    }
}
bool q4f_any_launch(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, int blocks) {
    if (cap_groups > Q4F_GMAX || !q4f_any_type(L.gu_type) || !q4f_any_type(L.u_type) || !q4f_any_type(L.d_type)) return false;
    QaTypes ty; int gw = 0; ty.stage = 0;
    const int t3[3] = {L.gu_type, L.u_type, L.d_type};
    auto book = [](int t) { return t == 19 ? 29 : t; };   // IQ1_S reads IQ1_M's
    for (int i = 0; i < 3; ++i) {
        ty.t[i] = (int16_t) t3[i]; ty.at[i] = 0;
        const int n = qa_grid_words(t3[i]);
        if (n == 0) continue;
        int j = 0;
        while (j < i && book(t3[j]) != book(t3[i])) ++j;
        if (j < i) { ty.at[i] = ty.at[j]; continue; }
        ty.at[i] = (int16_t) gw; ty.stage |= 1 << i; gw += n;
    }
    Q4fCtr* c = q4f_slot(s);
    if (c == nullptr) return false;
    const bool one_bit = L.gu_type == 19 || L.gu_type == 29 || L.u_type == 19 || L.u_type == 29, rg2 = one_bit || cap_groups <= 56;
    const int RG = rg2 ? 2 : 4;
    const unsigned nb = (unsigned) std::min<int64_t>(blocks, cap_groups * ((2 * L.n_ff) / (GU_ROWS * RG) + L.n_embd / 64));
#define QA_GO(GW) (rg2 ? (void) (q4f_any_kernel<GW, 2><<<nb, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, L, ty, gate, up, h, hq, out, c)) \
                       : (void) (q4f_any_kernel<GW, 4><<<nb, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, L, ty, gate, up, h, hq, out, c)))
    if (gw == 0) QA_GO(0);
    else if (gw <= 1536) QA_GO(1536);
    else if (gw <= 3584) QA_GO(3584);
    else if (gw <= 6144) QA_GO(6144);
    else return false;
    return true;
}
