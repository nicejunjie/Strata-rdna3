// nc_prefill_fp16.cuh - native gfx1100 FP16 WMMA expert prefill paths.
//
// Phase 5 experimental ports of Krater's d0ad0d8 128x128 FP16 tile and an
// equivalent FP16 tile64 path using NemoChonk's existing OCP MXFP4 row layout
// (packed codes in value order, separate UE8M0 scale bytes) and deterministic
// per-task W2 partials.  The BF16 reference kernels remain unchanged.
#pragma once

#if defined(STRATA_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define NC_PREFILL_FP16_ARCH 1
using nc_p5_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using nc_p5_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

// Four E2M1 codes in the low nibbles of the four input bytes -> the high
// bytes of their exact FP16 values.  Krater's table-permute conversion.
__device__ __forceinline__ uint32_t nc_p5_e2m1x4_to_f16hi(uint32_t nib) {
    return __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nib & 0x07070707u)
         | ((nib & 0x08080808u) << 4);
}

// Power-of-two MXFP4 block scale as packed FP16x2, multiplied by 2^up.
__device__ __forceinline__ uint32_t nc_p5_scale16(uint32_t e, int up) {
    const int x = (int)e - 127 + 15 + up;
    return x < 1 ? 0u : (uint32_t)min(x, 30) * 0x04000400u;
}

__device__ __forceinline__ uint32_t nc_p5_mul16(uint32_t a, uint32_t s) {
    nc_p5_f16x2 x, y;
    __builtin_memcpy(&x, &a, 4);
    __builtin_memcpy(&y, &s, 4);
    x *= y;
    __builtin_memcpy(&a, &x, 4);
    return a;
}

// Eight sequential E2M1 codes from one OCP packed dword (byte j contains
// value 2j in the low nibble and 2j+1 in the high nibble) -> eight FP16
// values in value order, each pair scaled by the block's 2^8-scaled FP16x2.
__device__ __forceinline__ uint4 nc_p5_unpack_ocp8(uint32_t w, uint32_t s16) {
    constexpr uint32_t H1 = 0x46444240u, H0 = 0x3E3C3800u;
    const uint32_t he = __builtin_amdgcn_perm(H1, H0, w & 0x07070707u) | ((w << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(H1, H0, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
    const uint32_t c0 = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    const uint32_t c1 = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    const uint32_t c2 = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    const uint32_t c3 = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
    return make_uint4(nc_p5_mul16(c0, s16), nc_p5_mul16(c1, s16),
                      nc_p5_mul16(c2, s16), nc_p5_mul16(c3, s16));
}

__device__ __forceinline__ nc_p5_f16x16 nc_p5_lds_f16_frag(const uint4* row, int ks, int row_id) {
    const int swz = row_id & 7;
    uint4 v[2] = {row[(ks * 2) ^ swz], row[(ks * 2 + 1) ^ swz]};
    nc_p5_f16x16 r;
    __builtin_memcpy(&r, v, sizeof(r));
    return r;
}

__device__ __forceinline__ nc_f32x8 nc_p5_wmma_f16(nc_p5_f16x16 a, nc_p5_f16x16 b, nc_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif

// ---------------------------------------------------------------------------
// 128 x 128 FP16 tile (Krater d0ad0d8 geometry, adapted to GpuExpertGroup).
// 256 threads / 8 waves: four 32-row token bands x two 64-weight-row bands.
// Each wave computes 32 token rows x 64 weight rows with eight FP16 WMMAs
// per K16, prefetches the next K64 tile into registers, and accumulates in
// FP32.  Weights are pre-scaled by 2^8 in FP16, so the epilogue multiplies
// the accumulator by 1/256.  IS_W1 selects the fused clamped-ReLU2 epilogue;
// IN_FP16/OUT_FP16 select the unrounded FP16 intermediate representation.
// ---------------------------------------------------------------------------
template <bool IS_W1, bool IN_FP16, bool OUT_FP16>
__global__ void __launch_bounds__(256) k_mxfp4_fp16_tile128(
    const void* __restrict__ x_raw,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    void* __restrict__ inter_raw,
    float* __restrict__ latent_accum,
    float* __restrict__ w2_partials,
    int N, int K, float clamp_scale, float inv_clamp) {
#if defined(NC_PREFILL_FP16_ARCH)
    static_assert(IS_W1 || IN_FP16 || !OUT_FP16, "W2 never writes an intermediate");
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int tile_rows = min(grp.count, 128);
    if (tile_rows <= 0) return;
    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, l_row = lane & 15;
    const int wm = warp >> 1, wn = warp & 1;
    const int q4 = tid & 3, base_lr = tid >> 2;
    const int n_sub64 = K >> 6;
    const uint8_t* w_packed = IS_W1 ? grp.w1_packed : grp.w2_packed;
    const uint8_t* w_scale = IS_W1 ? grp.w1_scale : grp.w2_scale;
    const __nv_bfloat16* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(x_raw);
    const uint16_t* x_f16 = reinterpret_cast<const uint16_t*>(x_raw);
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];

    int act_row[2];
    bool act_valid[2], w_valid[2];
    size_t w_poff[2], w_soff[2];
    #pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int lr = pr * 64 + base_lr;
        act_valid[pr] = lr < tile_rows;
        if constexpr (IS_W1)
            act_row[pr] = act_valid[pr] ? group_tok_ids[grp.tok_offset + lr] : 0;
        else
            act_row[pr] = act_valid[pr] ? (grp.tok_offset + lr) : 0;
        const int grow = n0 + lr;
        w_valid[pr] = grow < N;
        w_poff[pr] = (size_t)grow * (size_t)(K >> 1);
        w_soff[pr] = (size_t)grow * (size_t)(K >> 5);
    }
    uint2 wraw[2];
    uint32_t wsc[2] = {0u, 0u};
    uint4 act_next[2][2];
    const auto load_tile = [&](int sb) {
        #pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            if (w_valid[pr]) {
                const size_t boff = (size_t)((sb * 2) + (q4 >> 1)) * 16u + (size_t)((q4 & 1) * 8);
                wraw[pr] = *reinterpret_cast<const uint2*>(w_packed + w_poff[pr] + boff);
                wsc[pr] = __ldg(w_scale + w_soff[pr] + (size_t)(sb * 2 + (q4 >> 1)));
            } else {
                wraw[pr] = make_uint2(0u, 0u);
                wsc[pr] = 0u;
            }
            if (act_valid[pr]) {
                const size_t aoff = (size_t)act_row[pr] * (size_t)K + (size_t)(sb * 64 + q4 * 16);
                if constexpr (IS_W1 || !IN_FP16) {
                    const uint4* src = reinterpret_cast<const uint4*>(x_bf16 + aoff);
                    act_next[pr][0] = nc_bf16x8_to_f16x8_sat(__ldg(src));
                    act_next[pr][1] = nc_bf16x8_to_f16x8_sat(__ldg(src + 1));
                } else {
                    const uint4* src = reinterpret_cast<const uint4*>(x_f16 + aoff);
                    act_next[pr][0] = __ldg(src);
                    act_next[pr][1] = __ldg(src + 1);
                }
            } else {
                act_next[pr][0] = make_uint4(0u, 0u, 0u, 0u);
                act_next[pr][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    const auto store_tile = [&] {
        #pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            const int lr = pr * 64 + base_lr;
            const int swz = lr & 7;
            if (w_valid[pr]) {
                const uint32_t s16 = nc_p5_scale16(wsc[pr], 8);
                sw[lr][(q4 * 2) ^ swz] = nc_p5_unpack_ocp8(wraw[pr].x, s16);
                sw[lr][(q4 * 2 + 1) ^ swz] = nc_p5_unpack_ocp8(wraw[pr].y, s16);
            } else {
                sw[lr][(q4 * 2) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
                sw[lr][(q4 * 2 + 1) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
            }
            sa[lr][(q4 * 2) ^ swz] = act_next[pr][0];
            sa[lr][(q4 * 2 + 1) ^ swz] = act_next[pr][1];
        }
    };

    load_tile(0);
    store_tile();
    __syncthreads();

    nc_f32x8 acc[2][4] = {};
    const int ma = wm * 32 + l_row;
    const int wb = wn * 64 + l_row;
    const bool work = wm * 32 < tile_rows;
    const bool both = wm * 32 + 16 < tile_rows;
    for (int sb = 0; sb < n_sub64; ++sb) {
        if (sb + 1 < n_sub64) load_tile(sb + 1);
        if (work) {
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const nc_p5_f16x16 b0 = nc_p5_lds_f16_frag(sw[wb], ks, wb);
                const nc_p5_f16x16 b1 = nc_p5_lds_f16_frag(sw[wb + 16], ks, wb + 16);
                const nc_p5_f16x16 a0 = nc_p5_lds_f16_frag(sa[ma], ks, ma);
                const nc_p5_f16x16 b2 = nc_p5_lds_f16_frag(sw[wb + 32], ks, wb + 32);
                acc[0][0] = nc_p5_wmma_f16(a0, b0, acc[0][0]);
                const nc_p5_f16x16 b3 = nc_p5_lds_f16_frag(sw[wb + 48], ks, wb + 48);
                acc[0][1] = nc_p5_wmma_f16(a0, b1, acc[0][1]);
                const nc_p5_f16x16 a1 = nc_p5_lds_f16_frag(sa[ma + 16], ks, ma + 16);
                acc[0][2] = nc_p5_wmma_f16(a0, b2, acc[0][2]);
                acc[0][3] = nc_p5_wmma_f16(a0, b3, acc[0][3]);
                if (both) {
                    acc[1][0] = nc_p5_wmma_f16(a1, b0, acc[1][0]);
                    acc[1][1] = nc_p5_wmma_f16(a1, b1, acc[1][1]);
                    acc[1][2] = nc_p5_wmma_f16(a1, b2, acc[1][2]);
                    acc[1][3] = nc_p5_wmma_f16(a1, b3, acc[1][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (sb + 1 < n_sub64) {
            __syncthreads();
            store_tile();
            __syncthreads();
        }
    }
    if (!work) return;
    constexpr float down = 1.0f / 256.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + (lane >> 4) + 2 * i;
            const bool in = lr < tile_rows;
            const int task = grp.tok_offset + lr;
            const int tok = (!IS_W1 && !w2_partials && in) ? group_tok_ids[task] : 0;
            const float wt = (!IS_W1 && in) ? group_weights[task] : 0.0f;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int oc = n0 + wn * 64 + h * 32 + l_row;
                const float v0 = acc[mi][2 * h][i] * down;
                const float v1 = acc[mi][2 * h + 1][i] * down;
                if (!in) continue;
                if constexpr (IS_W1) {
                    const int oc1 = oc + 16;
                    if constexpr (OUT_FP16) {
                        uint16_t* dst = reinterpret_cast<uint16_t*>(inter_raw) + (size_t)task * (size_t)N;
                        if (oc < N) dst[oc] = __half_as_ushort(__float2half_rn(d_clamped_relu2_fp32(v0, clamp_scale, inv_clamp)));
                        if (oc1 < N) dst[oc1] = __half_as_ushort(__float2half_rn(d_clamped_relu2_fp32(v1, clamp_scale, inv_clamp)));
                    } else {
                        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(inter_raw) + (size_t)task * (size_t)N;
                        if (oc < N) dst[oc] = nc_f32_to_bf16_dev(d_clamped_relu2(v0, clamp_scale, inv_clamp));
                        if (oc1 < N) dst[oc1] = nc_f32_to_bf16_dev(d_clamped_relu2(v1, clamp_scale, inv_clamp));
                    }
                } else if (oc < N) {
                    const int oc1 = oc + 16;
                    if (w2_partials != nullptr) {
                        float* dst = w2_partials + (size_t)task * (size_t)N;
                        dst[oc] = v0 * wt;
                        if (oc1 < N) dst[oc1] = v1 * wt;
                    } else {
                        float* dst = latent_accum + (size_t)tok * (size_t)N;
                        atomicAdd(dst + oc, v0 * wt);
                        if (oc1 < N) atomicAdd(dst + oc1, v1 * wt);
                    }
                }
            }
        }
    }
#else
    (void)x_raw; (void)groups; (void)group_tok_ids; (void)group_weights; (void)inter_raw;
    (void)latent_accum; (void)w2_partials; (void)N; (void)K; (void)clamp_scale; (void)inv_clamp;
#endif
}

// ---------------------------------------------------------------------------
// FP16 64x64 tile path.  Same 64-row output geometry / MT*16 token tiles as
// the Phase 4 BF16 kernels, with native FP16 WMMA, 2^8 scaled FP16 operands
// and an FP32 accumulator.  W1 uses one shared weight/activation tile;
// W2 keeps the Phase 4 warp-private 16-row weight and activation LDS views.
// ---------------------------------------------------------------------------
template <int MT, bool OUT_FP16>
__global__ void __launch_bounds__(128) k_mxfp4_fp16_w1_tile64(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int N, int K, float clamp_scale, float inv_clamp) {
#if defined(NC_PREFILL_FP16_ARCH)
    constexpr int M_ROWS = MT * 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    __shared__ __align__(16) uint4 sw[64][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int b_row = warp * 16 + lane_lo;
    const int out_n = blockIdx.x * 64 + b_row;
    const bool valid_n = out_n < N;
    const int wrow_id = tid >> 1;
    const int whalf = tid & 1;
    const int gr = blockIdx.x * 64 + wrow_id;
    const bool wvalid = gr < N;
    const uint8_t* gw = grp.w1_packed + (wvalid ? (size_t)gr * (size_t)(K >> 1) : 0);
    const uint8_t* gs = grp.w1_scale + (wvalid ? (size_t)gr * (size_t)(K >> 5) : 0);
    const int swz = wrow_id & 7;
    const int active_mt = (cnt + 15) >> 4;
    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) acc[mi] = nc_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = 0; kb < (K >> 6); ++kb) {
        if (wvalid) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                gw + (size_t)kb * 32u + (size_t)whalf * 16u));
            const uint32_t s16 = nc_p5_scale16(__ldg(gs + (size_t)kb * 2u + (size_t)whalf), 8);
            sw[wrow_id][(whalf * 4 + 0) ^ swz] = nc_p5_unpack_ocp8(raw.x, s16);
            sw[wrow_id][(whalf * 4 + 1) ^ swz] = nc_p5_unpack_ocp8(raw.y, s16);
            sw[wrow_id][(whalf * 4 + 2) ^ swz] = nc_p5_unpack_ocp8(raw.z, s16);
            sw[wrow_id][(whalf * 4 + 3) ^ swz] = nc_p5_unpack_ocp8(raw.w, s16);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) sw[wrow_id][(whalf * 4 + j) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int it = tid; it < M_ROWS * 8; it += 128) {
            const int row = it >> 3;
            const int chunk = it & 7;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < cnt) {
                const int tok = group_tok_ids[grp.tok_offset + row];
                av = nc_bf16x8_to_f16x8_sat(__ldg(reinterpret_cast<const uint4*>(
                    latent_in + (size_t)tok * (size_t)K + (size_t)(kb << 6) + (size_t)(chunk << 3))));
            }
            sa[row][chunk ^ (row & 7)] = av;
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            if (mi >= active_mt) break;
            const int a_row = mi * 16 + lane_lo;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const nc_p5_f16x16 b = nc_p5_lds_f16_frag(sw[b_row], ks, b_row);
                const nc_p5_f16x16 a = nc_p5_lds_f16_frag(sa[a_row], ks, a_row);
                acc[mi] = nc_p5_wmma_f16(a, b, acc[mi]);
            }
        }
        __syncthreads();
    }
    if (!valid_n) return;
    constexpr float down = 1.0f / 256.0f;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + lane_hi;
            if (m < cnt) {
                const float v = acc[mi][i] * down;
                if constexpr (OUT_FP16) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(inter_out) +
                                    (size_t)(grp.tok_offset + m) * (size_t)N;
                    dst[out_n] = __half_as_ushort(__float2half_rn(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp)));
                } else {
                    inter_out[(size_t)(grp.tok_offset + m) * (size_t)N + out_n] =
                        nc_f32_to_bf16_dev(d_clamped_relu2(v, clamp_scale, inv_clamp));
                }
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)N; (void)K; (void)clamp_scale; (void)inv_clamp;
#endif
}

template <int MT, bool IN_FP16>
__global__ void __launch_bounds__(128) k_mxfp4_fp16_w2_tile64(
    const void* __restrict__ inter_raw,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    float* __restrict__ w2_partials,
    int N, int K) {
#if defined(NC_PREFILL_FP16_ARCH)
    constexpr int M_ROWS = MT * 16;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;
    if (cnt <= 0) return;
    // One shared activation tile keeps total block LDS <= 25.6 KiB for MT=8
    // (and 17.4 KiB for MT=4), below the measured 32 KiB usable block LDS on
    // this gfx11 runtime; weights remain warp-private.
    __shared__ __align__(16) uint4 sw[4][16][8];
    __shared__ __align__(16) uint4 sa[M_ROWS][8];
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
    const int swz = l16 & 7;
    const int active_mt = (cnt + 15) >> 4;
    const uint8_t* w_packed = grp.w2_packed;
    const uint8_t* w_scale = grp.w2_scale;
    const __nv_bfloat16* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(inter_raw);
    const uint16_t* x_f16 = reinterpret_cast<const uint16_t*>(inter_raw);
    nc_f32x8 acc[MT];
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) acc[mi] = nc_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = 0; kb < (K >> 6); ++kb) {
        if (wvalid) {
            const size_t boff = (size_t)grow * (size_t)(K >> 1) + (size_t)kb * 32u + (size_t)hi * 16u;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w_packed + boff));
            const size_t soff = (size_t)grow * (size_t)(K >> 5) + (size_t)kb * 2u + (size_t)hi;
            const uint32_t s16 = nc_p5_scale16(__ldg(w_scale + soff), 8);
            sw[warp][l16][(hi * 4 + 0) ^ swz] = nc_p5_unpack_ocp8(raw.x, s16);
            sw[warp][l16][(hi * 4 + 1) ^ swz] = nc_p5_unpack_ocp8(raw.y, s16);
            sw[warp][l16][(hi * 4 + 2) ^ swz] = nc_p5_unpack_ocp8(raw.z, s16);
            sw[warp][l16][(hi * 4 + 3) ^ swz] = nc_p5_unpack_ocp8(raw.w, s16);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) sw[warp][l16][(hi * 4 + j) ^ swz] = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int it = tid; it < M_ROWS * 8; it += 128) {
            const int row = it >> 3;
            const int chunk = it & 7;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < cnt) {
                const size_t aoff = (size_t)(grp.tok_offset + row) * (size_t)K +
                                    (size_t)(kb << 6) + (size_t)(chunk << 3);
                if constexpr (IN_FP16)
                    av = __ldg(reinterpret_cast<const uint4*>(x_f16 + aoff));
                else
                    av = nc_bf16x8_to_f16x8_sat(__ldg(reinterpret_cast<const uint4*>(x_bf16 + aoff)));
            }
            sa[row][chunk ^ (row & 7)] = av;
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            if (mi >= active_mt) break;
            const int a_row = mi * 16 + l16;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const nc_p5_f16x16 b = nc_p5_lds_f16_frag(sw[warp][l16], ks, l16);
                const nc_p5_f16x16 a = nc_p5_lds_f16_frag(sa[a_row], ks, a_row);
                acc[mi] = nc_p5_wmma_f16(a, b, acc[mi]);
            }
        }
        __syncthreads();
    }
    if (!wvalid) return;
    constexpr float down = 1.0f / 256.0f;
    #pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        if (mi >= active_mt) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + 2 * i + hi;
            if (m < cnt) {
                const float v = acc[mi][i] * down * s_wt[m];
                if (w2_partials != nullptr) {
                    w2_partials[(size_t)(grp.tok_offset + m) * (size_t)N + grow] = v;
                } else {
                    atomicAdd(&latent_accum[(size_t)s_toks[m] * (size_t)N + grow], v);
                }
            }
        }
    }
#else
    (void)inter_raw; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)w2_partials; (void)N; (void)K;
#endif
}
