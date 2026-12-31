// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): BF16-TC on sm_80+, FP16-TC on sm_70+, FP32-SIMT on sm < 70 (Pascal)
bool nc_device_has_bf16_tc(int dev_id);
bool nc_use_fp32_prefill(int dev_id);
int  nc_device_sm_version(int dev_id);
bool nc_mxfp4_gfx11_wmma_available();

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr,
                          uint8_t* out_s8k_act = nullptr);

// One CTA per token for fused R=3 wide_write + wide_read_rmsnorm.
void nc_wide_write_read_norm(float* streams, const __nv_bfloat16* update,
                             const float* d_write_param, const float* d_ret_param,
                             float max_forget, const float* d_read_param,
                             const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                             int H, float eps, cudaStream_t stream, bool prebaked,
                             uint8_t* out_s8k_act, int T = 1,
                             const __nv_bfloat16* extra_update = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0,
                              uint8_t* out_s8k_act = nullptr);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

// Store a unit-RMS tap into the selected H-wide column of [T, 3*H].
void nc_tap_store_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int8_t*        s8_q   = nullptr;      // [N, K] planar symmetric INT8 when is_s8k == true
    float*         s8_sc  = nullptr;      // [N, K/64] FP32 block scales when is_s8k == true
    uint8_t*       q4_q   = nullptr;      // [N, K/2] packed signed INT4 when is_q4 == true
    __nv_bfloat16* q4_sc  = nullptr;      // [N, K/128] BF16 block scales when is_q4 == true
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    bool           is_s8k = false;        // on-load planar S8_K dense quantization (STRATA_NC_DENSE_Q8)
    bool           is_q4  = false;        // on-load packed INT4 dense (STRATA_NC_DENSE_Q4)
};

struct NcTpProducerAr;
void nc_quant_bf16_to_s8k(const __nv_bfloat16* src, int8_t* dst_q, float* dst_sc,
                          int N, int K, cudaStream_t stream);
void nc_q4_prefill_set_variant(int variant);
void nc_quant_bf16_to_q4(const __nv_bfloat16* src, uint8_t* dst_q, __nv_bfloat16* dst_sc,
                         int N, int K, cudaStream_t stream);
void nc_moe_zero_stats_dump();
void nc_q4_linear(const __nv_bfloat16* A, const NcLinearWeight& W,
                  __nv_bfloat16* C, int M, uint8_t* act_scratch, cudaStream_t stream,
                  const NcTpProducerAr* ar = nullptr, bool act_prepared = false);
void nc_q4_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                      float* C, int M, uint8_t* act_scratch, cudaStream_t stream,
                      bool act_prepared = false);
void nc_s8k_linear(const __nv_bfloat16* A, const NcLinearWeight& W,
                   __nv_bfloat16* C, int M, void* scratch, size_t scratch_bytes,
                   uint8_t* act_scratch, cudaStream_t stream,
                   const NcTpProducerAr* ar = nullptr);
void nc_s8k_linear_f32(const __nv_bfloat16* A, const NcLinearWeight& W,
                       float* C, int M, void* scratch, size_t scratch_bytes,
                       uint8_t* act_scratch, cudaStream_t stream);

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0,
               const NcTpProducerAr* ar = nullptr, bool act_prepared = false);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false);

// sp-mega: conv1d+SiLU + recurrence + gated o-norm of one decode token (T = 1) in one launch (bit-identical to the three launches)
void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream);

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
void nc_gdp_wy_warmup(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                      int n_heads, cudaStream_t stream);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16,
                        const int32_t* d_pos = nullptr);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream,
                           const int32_t* d_pos = nullptr);

// Experimental resident compact indexer keys: 128 signed int8 codes + fp32 scale + uint16 L1 of codes + 2B pad.
constexpr size_t NC_IDX8_ROW_BYTES = 136;
void nc_idx8_k_cache_append(const __nv_bfloat16* k_idx, uint8_t* idx8_k_cache,
                            int pos_start, int T, int idx_dim, cudaStream_t stream,
                            const int32_t* d_pos = nullptr);
void nc_dsa_indexer_topk_i8(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                            const uint8_t* idx8_k_cache, const __nv_bfloat16* idx_bf16_k,
                            float* score_scratch, int32_t* topk_out, float* threshold_scratch,
                            int pos_start, int T, int idx_heads, int idx_dim, int topk,
                            cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                            bool scores_only = false, const int32_t* d_pos = nullptr,
                            int max_kv_cap = 0, uint64_t* d_cand_count = nullptr,
                            int32_t* cand_ids = nullptr, int32_t* cand_counts = nullptr,
                            int32_t* cand_overflow = nullptr, __nv_bfloat16* cand_bf16 = nullptr,
                            int cand_cap = 0);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false, bool scores_only = false,
                         const int32_t* d_pos = nullptr, int max_kv_cap = 0);

// Phase 7 test/microbenchmark helper: run exact radix top-k on prepared scores.
void nc_dsa_select_scores(const float* scores, int score_stride, int T, int topk,
                          int pos_start, int32_t* topk_out, cudaStream_t stream = 0);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      bool use_tc = false,
                      const int32_t* d_pos = nullptr);

bool nc_mqa_attention_page_update(const __nv_bfloat16* q,
                                  const void* k_page, const void* v_page,
                                  const int32_t* sparse_idx, int topk,
                                  __nv_bfloat16* out, float* acc_o, float* acc_ml,
                                  int T, int n_heads, int head_dim,
                                  int win_lo, int win_rows, int first, int last,
                                  NcKvType kv_type, cudaStream_t stream);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group
};

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false, bool deterministic = false,
    int wmma_mtiles = 0,
    // Optional deterministic prefill W2 path: write weighted per-task rows to
    // w2_partials[n_tasks][latent_dim] and reduce them in task order instead of
    // issuing global FP32 atomicAdds. Caller guarantees storage and lifetime.
    float* w2_partials = nullptr, const int32_t* token_task_ids = nullptr,
    int topk = 0, int n_tokens = 0, int p5_mode = 0, int p5_stage_mask = 3,
    bool w2_col = false);

// Phase 6 GPU-resident MoE routing plan: local histogram/prefix/stable scatter
// followed by deterministic compact descriptors and token->task mapping.
void nc_moe_plan_prepare(
    const int32_t* d_topk_ids, const float* d_topk_wts,
    int T, int K, int e0, int local_E,
    int32_t* d_counts, int32_t* d_offsets,
    int32_t* d_bucket_tok, float* d_bucket_wt,
    int32_t* d_chunk_hist, int32_t* d_route_pos, cudaStream_t stream);

void nc_moe_plan_build_resident(
    const int32_t* d_counts, const int32_t* d_bucket_off,
    const int32_t* d_bucket_tok, const float* d_bucket_wt,
    const int32_t* d_slot_map, int local_E, int spill_on,
    const uint8_t* d_expert_pool, size_t eb_total,
    size_t off_s1, size_t off_w2, size_t off_s2,
    int max_group, int p5_mode, int tile128_min_count, int adaptive,
    int32_t* d_task_tok, float* d_task_wt,
    GpuExpertGroup* d_groups, int cap_groups,
    int32_t* d_bucket_to_task, int32_t* d_meta, cudaStream_t stream);

void nc_moe_plan_build_batch(
    const int32_t* d_counts, const int32_t* d_bucket_off,
    const int32_t* d_bucket_tok, const float* d_bucket_wt,
    const int32_t* d_batch_experts, const int32_t* d_batch_slots,
    int n_exp, int stage_base_slot,
    const uint8_t* d_expert_pool, size_t eb_total,
    size_t off_s1, size_t off_w2, size_t off_s2,
    int max_group, int p5_mode, int tile128_min_count, int adaptive,
    int32_t* d_task_tok, float* d_task_wt,
    GpuExpertGroup* d_groups, int cap_groups,
    int32_t* d_bucket_to_task, cudaStream_t stream);

void nc_moe_plan_map_tokens_resident(
    const int32_t* d_topk_ids, const int32_t* d_route_pos,
    const int32_t* d_bucket_to_task, const int32_t* d_slot_map,
    int spill_on, int T, int K, int e0, int local_E,
    int32_t* d_token_task_ids, cudaStream_t stream);

void nc_moe_plan_map_tokens_batch(
    const int32_t* d_topk_ids, const int32_t* d_route_pos,
    const int32_t* d_bucket_to_task, const int32_t* d_batch_experts,
    int n_exp, int T, int K, int e0, int local_E,
    int32_t* d_token_task_ids, cudaStream_t stream);

void nc_mxfp4_w2_partial_reduce_external(
    const float* w2_partials, const int32_t* token_task_ids,
    int topk, float* latent_accum, int T, int L, cudaStream_t stream);

// 100%-VRAM-resident zero-host-sync GPU-direct MXFP4 MoE for T<=6 (CUDA-graph capturable, bit-exact, EP-ranged)
void nc_kv_topk_gather(const uint8_t* host_k, const uint8_t* host_v,
                       const int32_t* d_selected, uint8_t* stage_k, uint8_t* stage_v,
                       int topk, size_t row_b, int pos_start, cudaStream_t stream);

void nc_tp_spill_ring_stage_patch(int32_t* d_topk_ids, const int32_t* d_slot_map,
                                  const uint8_t* host_spill, uint8_t* expert_pool,
                                  size_t eb_total, int e0, int local_E, int keep, int stage,
                                  int K, int32_t* d_ring_expert, uint64_t* d_ring_last_use,
                                  uint64_t* d_ring_seq, uint64_t* d_ring_stats,
                                  int32_t* d_task_hs, cudaStream_t stream);

void nc_tp_phase_count(const int32_t* d_topk_ids, const int32_t* d_slot_map,
                       int e0, int local_E, int keep, int base_slots, int K,
                       unsigned long long* d_stats, cudaStream_t stream);
void nc_mxfp4_experts_gpu_direct_t1(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int E, int K, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int exp_start = 0, int exp_end = -1,
    const int32_t* d_local_map = nullptr, const uint8_t* host_spill = nullptr,
    uint64_t* policy_counts = nullptr, float* d_partials = nullptr,
    bool deterministic_w2 = false, bool w2_col = false);

void nc_mxfp4_experts_gpu_direct_small(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    GpuExpertGroup* d_groups, int32_t* d_group_tok_ids, float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int T, int E, int K, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, int exp_start = 0, int exp_end = -1,
    bool w2_col = false);

// Phase 11.3 opt-in multi-token verification MoE path. Resolves logical expert IDs
// through the real per-rank slot map (or ring planner) entirely on device, builds
// compact per-expert groups, copies only unique ring misses, and executes W1/W2
// with weight reuse and fixed-order per-token partial reduction. Scratch pointers
// are caller-owned, bounded for T<=6/K<=16/stage<=64 and sized per rank.
void nc_mxfp4_experts_gpu_verify_direct(
    const __nv_bfloat16* latent_in,
    const uint8_t* d_expert_pool,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    const int32_t* d_topk_ids, const float* d_topk_wts,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    const int32_t* d_slot_map, int exp_start, int local_E,
    int T, int K, int latent_dim, int inter_dim, float clamp_scale,
    int use_ring, int keep, int stage,
    int32_t* d_ring_expert, uint64_t* d_ring_last_use, uint64_t* d_ring_seq,
    uint64_t* d_ring_stats, const uint8_t* host_spill,
    GpuExpertGroup* d_groups, GpuExpertGroup* d_subgroups,
    int32_t* d_task_tok, float* d_task_wt, int32_t* d_task_slot,
    int32_t* d_copy_hs, int32_t* d_meta,
    float* d_partials, uint8_t* d_hq,
    uint64_t* policy_counts, bool w2_col, cudaStream_t stream);

// Standalone planner probe used by nc_verify_moe_test to compare the GPU
// planning state machine against an independent CPU mapping for edge cases.
void nc_verify_moe_plan_probe(
    const int32_t* topk_ids, const float* topk_wts, const int32_t* slot_map,
    int local_E, int e0, int T, int K,
    const uint8_t* expert_pool, const uint8_t* host_spill,
    size_t eb_total, size_t off_s1, size_t off_w2, size_t off_s2,
    int use_ring, int keep, int stage,
    int32_t* ring_expert, uint64_t* ring_last_use, uint64_t* ring_seq,
    uint64_t* ring_stats, GpuExpertGroup* groups, GpuExpertGroup* subgroups,
    int32_t* task_tok, float* task_wt, int32_t* task_slot,
    int32_t* copy_hs, int32_t* meta, uint64_t* policy_counts,
    int w2_col, cudaStream_t stream);

// Fast planar Q4/Q8 draft LM head for MTP speculative drafting (verify pass remains exact BF16)
void nc_quantize_draft_head_q4(const __nv_bfloat16* W_bf16, uint8_t* W_q4, __half* W_scale,
                               int N, int K, cudaStream_t stream);
void nc_quantize_draft_head_q8(const __nv_bfloat16* W_bf16, int8_t* W_q8, __half* W_scale,
                               int N, int K, cudaStream_t stream);
void nc_draft_head_q4_gemv_f32(const __nv_bfloat16* A_bf16, const uint8_t* W_q4, const __half* W_scale,
                               uint8_t* act_q8_scratch, float* C_f32, int N, int K, cudaStream_t stream);
void nc_draft_head_q8_gemv_f32(const __nv_bfloat16* A_bf16, const int8_t* W_q8, const __half* W_scale,
                               uint8_t* act_q8_scratch, float* C_f32, int N, int K, cudaStream_t stream);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream,
                   int32_t* mapped_id = nullptr, float* mapped_val = nullptr);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// MTP verify rollback: every descriptor copies `bytes` from `hist + accepted * bytes` to `dst` (one launch per GPU
// instead of four cudaMemcpyAsync per GDP block). Byte-exact.
struct NcRollbackDesc {
    void* dst;
    const void* hist;
    unsigned long long bytes;
};
void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

// sp-trunk: fused T == 1 kernels of the MoE routed branch (nc_trunk_fused.inc); bit-identical to the unfused chains
void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream);

}  // namespace strata::nemochonk
