// engine/src/nemochonk/nc_engine_tp.inc - Tensor + Expert Parallelism (TP=2/4 + EP=2/4)
// + Whole-Pass CUDA Graphs for Mistral 5 NemoChonk-Nano-95B-A7B.
// Included inside nc_engine.cu (namespace strata::nemochonk).

namespace {

static void nc_kv_poll_timing(GpuCtx& g, bool force_sync) {
    auto poll = [&](bool& pending, cudaEvent_t a, cudaEvent_t b, double& acc) {
        if (!pending || !a || !b) return;
        cudaError_t q = cudaEventQuery(b);
        if (q == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) acc += (double)ms;
            pending = false;
        } else if (force_sync && q == cudaErrorNotReady) {
            if (cudaEventSynchronize(b) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) acc += (double)ms;
            }
            pending = false;
        }
    };
    poll(g.kv_copy_timing_pending, g.ev_kv_copy_start, g.ev_kv_copy_end, g.kv_copy_ms);
    poll(g.kv_wait_timing_pending, g.ev_kv_wait_start, g.ev_kv_wait_end, g.kv_wait_ms);
    poll(g.kv_gather_timing_pending, g.ev_kv_gather_start, g.ev_kv_gather_end, g.kv_topk_gather_ms);
}

static std::vector<int> parse_ep_split_env(int tp, int E) {
    if (const char* env = std::getenv("STRATA_NC_EP_SPLIT"); env && *env) {
        std::vector<int> counts;
        const char* p = env;
        while (*p) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            counts.push_back((int)v);
            p = (*end == ',') ? (end + 1) : end;
        }
        int sum = 0;
        for (int c : counts) sum += c;
        if ((int)counts.size() == tp && sum == E) return counts;
    }
    // Even EP split (128x4 for 512 experts): all 4 RTX 2080 Ti cards have identical 68 SMs,
    // so equal expert counts eliminate per-MoE-layer straggler skew in both decode and TC prefill.
    std::vector<int> counts((size_t)tp, E / tp);
    int rem = E % tp;
    for (int r = 0; r < rem; ++r) counts[(size_t)(tp - 1 - r)]++;
    return counts;
}

// Diagnostic exporters are opt-in. Setting a capture/stats output path alone
// does not enable them; callers must explicitly request export with the flags.
static bool nc_export_logit_capture_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_ENABLE_LOGIT_CAPTURE");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}
static bool nc_export_spill_stats_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_ENABLE_SPILL_STATS");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

static bool nc_direct_w2_deterministic() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_DET_W2");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    return on;
}
static bool nc_validate_deterministic() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_DETERMINISTIC_VALIDATE");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

static bool nc_moe_gpu_plan_enabled(int T, int L, int I) {
    static const bool cfg_on = [] {
        const char* e = std::getenv("STRATA_NC_GPU_PLAN");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    // GPU planning amortizes over large chunks; below 1024 routed rows the
    // legacy CPU plan is cheaper and preserves small-chunk resident/chat speed.
    return cfg_on && !nc_validate_deterministic() && T >= 1024 &&
           nc_mxfp4_gfx11_wmma_available() && (L % 64) == 0 && (I % 64) == 0;
}

static bool nc_kv_host_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_KV_HOST");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

static bool nc_idx8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_IDX_INT8");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

// Phase 7 diagnostic control: force dense (all causal keys) MQA attention.
// Keeps the sparse indexer/top-k code compiled and selectable while allowing
// dense-vs-sparse parity checks without changing the default path.
static bool nc_dsa_dense_forced() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_NC_DSA_DENSE");
        return e && *e && std::atoi(e) != 0;
    }();
    return on;
}

} // anonymous namespace

bool NcEngine::tp_load(const NcEngineOpts& opts, int Tmax, int64_t t0_ns, std::string& err) {
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int V = cfg_.vocab_size;
    const int n_blocks = cfg_.num_blocks();

    // Validate exact divisibility of sharded axes
    if (!impl_->is_gguf) {
        err = "--tp " + std::to_string(TP) + " currently requires native GGUF model";
        return false;
    }
    if ((int)impl_->gpus.size() != TP) {
        err = "--tp " + std::to_string(TP) + " requires exactly " + std::to_string(TP) +
              " GPUs (got " + std::to_string(impl_->gpus.size()) + ")";
        return false;
    }
    if (cfg_.gdp_n_v_heads % TP != 0 || cfg_.n_heads % TP != 0 ||
        cfg_.hidden_dim % TP != 0 || I % TP != 0 || V % TP != 0) {
        err = "--tp " + std::to_string(TP) + " does not evenly divide model dimensions";
        return false;
    }

    const size_t max_ar_bytes = (size_t)Tmax * std::max((size_t)H * sizeof(__nv_bfloat16),
                                                       (size_t)L * sizeof(float));
    if (!impl_->tp_ar.init(opts.gpu_ids, err, max_ar_bytes)) return false;
    if (TP == 2) std::fprintf(stderr, "[nc-tp] allreduce staging per rank: %zu bytes\n",
                              impl_->tp_ar.large_buf_bytes);
    impl_->tp_pool.start(opts.gpu_ids);
    const bool kv_host_cfg = [] {
        const char* e = std::getenv("STRATA_NC_KV_HOST");
        return e && *e && std::atoi(e) != 0;
    }();
    const int l_gdp_h  = cfg_.gdp_n_v_heads / TP;
    const int l_dq     = l_gdp_h * cfg_.gdp_qk_head_dim;
    const int l_dk     = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim;
    const int l_dv     = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
    const int l_dg     = l_gdp_h * cfg_.gdp_v_head_dim;
    const int l_dd     = l_gdp_h;
    const int l_db     = l_gdp_h * cfg_.gdp_num_householder;
    const int l_dsa_h  = cfg_.n_heads / TP;
    const int l_q_dim  = l_dsa_h * cfg_.head_dim;
    const int kv_dim   = cfg_.n_kv_heads * cfg_.head_dim;
    const int idx_k_d  = cfg_.dsa_head_dim;
    const int idx_w_d  = cfg_.dsa_n_heads;
    const int l_dense_I = cfg_.hidden_dim / TP;
    const int l_sh_I    = I / TP;
    const int l_V       = V / TP;

    impl_->tp_local_gdp_h   = l_gdp_h;
    impl_->tp_local_dsa_h   = l_dsa_h;
    impl_->tp_local_dense_I = l_dense_I;
    impl_->tp_local_sh_I    = l_sh_I;
    impl_->tp_local_V       = l_V;

    // Bandwidth-balanced EP split across ranks
    std::vector<int> ep_counts = parse_ep_split_env(TP, E);
    impl_->tp_exp_start.resize((size_t)TP);
    impl_->tp_exp_end.resize((size_t)TP);
    int cur_e = 0;
    for (int r = 0; r < TP; ++r) {
        impl_->tp_exp_start[(size_t)r] = cur_e;
        cur_e += ep_counts[(size_t)r];
        impl_->tp_exp_end[(size_t)r] = cur_e;
    }

    // Clamp Tmax nicely if auto (default up to 4096 with plenty of headroom in TP=4)
    opts_.max_chunk = Tmax;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_spec_logits_pinned,
                                 (size_t)6 * (size_t)cfg_.vocab_size * sizeof(float)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_pos_ring, 32u * sizeof(int32_t)));
    std::memset(impl_->h_pos_ring, 0, 32u * sizeof(int32_t));
    impl_->pos_ring_cur = 0;

    placement_.block_start.assign((size_t)TP, 0);
    placement_.block_end.assign((size_t)TP, n_blocks);
    placement_.dense_gib.assign((size_t)TP, 0.0);
    placement_.kv_state_gib.assign((size_t)TP, 0.0);
    placement_.expert_vram_gib.assign((size_t)TP, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)TP, 0);

    // 1. Allocate per-rank scratch & activation buffers
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = l_dq + l_dk + l_dv + l_dg + l_dd + l_db;
        const int dsa_fused_dim = l_q_dim + 2 * kv_dim + idx_k_d + idx_w_d;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dq, err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dk, err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dv, err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dq, err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dk, err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dv, err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dd, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_db, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dg, err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_q_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * kv_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * kv_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_q_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_w_d * idx_k_d, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_k_d, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_k_d, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * idx_w_d, err))) return false;
        const size_t idx_tile_rows = (size_t)std::min(Tmax, GpuCtx::IDX_TILE);
        if (!(g.d_idx_scores       = g.dev_alloc<float>(idx_tile_rows * (size_t)opts.max_ctx, err))) return false;
        g.idx_scores_bytes = idx_tile_rows * (size_t)opts.max_ctx * sizeof(float);
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        if (!(g.d_idx8_threshold   = g.dev_alloc<float>((size_t)Tmax, err))) return false;
        if (!(g.d_idx_iota         = g.dev_alloc<int32_t>((size_t)cfg_.dsa_topk, err))) return false;
        if (!(g.d_idx_cand_count   = g.dev_alloc<uint64_t>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemsetAsync(g.d_idx_cand_count, 0, sizeof(uint64_t), g.stream));
        const char* bc = std::getenv("STRATA_NC_IDX_BATCH");
        const bool alloc_batch = bc && *bc && std::atoi(bc) != 0;
        if (alloc_batch) {
            if (!(g.d_idx_cand_ids = g.dev_alloc<int32_t>((size_t)GpuCtx::IDX_TILE * (size_t)g.idx_cand_cap, err))) return false;
            if (!(g.d_idx_cand_counts = g.dev_alloc<int32_t>((size_t)GpuCtx::IDX_TILE, err))) return false;
            if (!(g.d_idx_cand_overflow = g.dev_alloc<int32_t>((size_t)GpuCtx::IDX_TILE, err))) return false;
            if (!(g.d_idx_cand_bf16 = g.dev_alloc<__nv_bfloat16>((size_t)g.idx_cand_cap * 128u, err))) return false;
            g.idx_cand_vram_bytes = (size_t)GpuCtx::IDX_TILE * (size_t)g.idx_cand_cap * sizeof(int32_t)
                                  + 2u * (size_t)GpuCtx::IDX_TILE * sizeof(int32_t)
                                  + (size_t)g.idx_cand_cap * 128u * sizeof(__nv_bfloat16);
        }
        {
            std::vector<int32_t> iota((size_t)cfg_.dsa_topk);
            for (int i = 0; i < cfg_.dsa_topk; ++i) iota[(size_t)i] = i;
            NC_CUDA_CHECK(cudaMemcpy(g.d_idx_iota, iota.data(), (size_t)cfg_.dsa_topk * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        // Split-attention scratch is used only by small-T decode/verify shapes
        // (T*n_splits <= 256).  Dense prefill uses the WMMA/direct path without
        // partials; host-backed paged prefill reuses this buffer as an FP32
        // online-softmax accumulator over all T rows and keeps the Tmax size.
        const bool compact_split = cfg_.head_dim == 256 &&
            (l_dsa_h == 4 || l_dsa_h == 8 || (l_dsa_h >= 16 && (l_dsa_h % 16) == 0)) &&
            !nc_kv_host_enabled();
        const size_t max_split_slots = compact_split ? 256u : std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * l_dsa_h * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * l_dsa_h * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_dense_I, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * l_sh_I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * E, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_expert_partials = g.dev_alloc<float>((size_t)K * (size_t)L, err))) return false;
        // Phase 11.3 bounded verify MoE scratch: 6 positions, K<=10, stage<=64.
        // Fixed-size (not Tmax-scaled), one independent set per rank (~470 KiB).
        {
            const int verify_n = 6 * K;
            const size_t verify_hq_bytes = (size_t)verify_n * 128u * 36u;
            if (!(g.d_verify_groups = g.dev_alloc<GpuExpertGroup>((size_t)verify_n, err))) return false;
            if (!(g.d_verify_subgroups = g.dev_alloc<GpuExpertGroup>((size_t)verify_n, err))) return false;
            if (!(g.d_verify_task_tok = g.dev_alloc<int32_t>((size_t)verify_n, err))) return false;
            if (!(g.d_verify_task_wt = g.dev_alloc<float>((size_t)verify_n, err))) return false;
            if (!(g.d_verify_task_slot = g.dev_alloc<int32_t>((size_t)verify_n, err))) return false;
            if (!(g.d_verify_copy_hs = g.dev_alloc<int32_t>(64, err))) return false;
            if (!(g.d_verify_meta = g.dev_alloc<int32_t>(16, err))) return false;
            if (!(g.d_verify_partials = g.dev_alloc<float>((size_t)verify_n * (size_t)L, err))) return false;
            if (!(g.d_verify_hq = g.dev_alloc<uint8_t>(verify_hq_bytes, err))) return false;
        }
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        g.moe_inter_bytes = (size_t)Tmax * (size_t)K * (size_t)I * sizeof(__nv_bfloat16);

        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_token_task_ids[0] = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_token_task_ids[1] = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_token_task_ids[2] = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;

        // Phase 6 compact GPU plan metadata (device scratch is allocated after
        // expert pools so it cannot tip a tight resident load into OOM).
        g.plan_local_E = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
        g.plan_cap_groups = std::max(1, g.plan_local_E + (Tmax * K + 127) / 128 + 8);
        if (Tmax >= 1024) {
            for (int h = 0; h < 2; ++h) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_plan_spill[h], cudaEventDisableTiming));
            }
            NC_CUDA_CHECK(cudaMallocHost(&g.h_plan_counts, ((size_t)g.plan_local_E + 1) * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&g.h_plan_offsets, ((size_t)g.plan_local_E + 1) * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&g.h_plan_meta, 16 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&g.h_plan_batch_lists,
                (size_t)g.plan_local_E * (size_t)g.plan_local_E * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMallocHost(&g.h_plan_batch_slot_lists,
                (size_t)g.plan_local_E * (size_t)g.plan_local_E * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_plan_start, cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_plan_work_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_plan_work_end));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_plan_meta, cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_plan_res, cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_plan_reuse, cudaEventDisableTiming));
        }

        const char* eagle = std::getenv("STRATA_NC_EAGLE3");
        const bool three_taps = opts.load_mtp && eagle && std::atoi(eagle) != 0;
        const int max_act_k = std::max({(three_taps ? 3 : 2) * H, l_dense_I, l_sh_I, l_q_dim, l_dg, I});
        const size_t s8k_act_b = (size_t)6 * (size_t)max_act_k * 2u + (size_t)6 * (size_t)(max_act_k >> 7) * 4u + 256u;
        const size_t act_b = std::max((size_t)6 * nc_act_img_col_bytes(max_act_k), s8k_act_b);
        const size_t q4_pf_b = (size_t)Tmax * (size_t)max_act_k +
                               (size_t)Tmax * (size_t)(max_act_k >> 7) * 4u + 256u;
        if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(std::max(act_b, q4_pf_b), err))) return false;
        if (!(g.d_act_q8_aux = g.dev_alloc<uint8_t>(act_b, err))) return false;

        if (!(g.d_final_h      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_saved_last_h = g.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(g.d_logits       = g.dev_alloc<float>((size_t)6 * l_V, err))) return false;
        g.d_screen = nullptr;
        const char* screen = std::getenv("STRATA_NC_LOGIT_SCREEN");
        if (TP == 2 && screen && std::atoi(screen) == 1 &&
            (size_t)l_V * sizeof(float) >= sizeof(NcLogitPacket)) {
            if (!(g.d_screen = g.dev_alloc<NcLogitPacket>(6, err))) return false;
            std::fprintf(stderr, "[nc-tp] rank=%d min-p screen enabled, bytes/row=%zu\n",
                         r, sizeof(NcLogitPacket));
        }
        if (!(g.d_argmax_id    = g.dev_alloc<int32_t>(64, err))) return false;
        if (!(g.d_argmax_val   = g.dev_alloc<float>(64, err))) return false;
        if (!(g.d_pos          = g.dev_alloc<int32_t>(1, err))) return false;
        if (!(g.d_mtp_pos      = g.dev_alloc<int32_t>(1, err))) return false;

        NC_CUDA_CHECK(cudaMallocHost(&g.h_argmax_id,  64u * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_argmax_val, 64u * sizeof(float)));
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        const char* mapped = std::getenv("STRATA_NC_DRAFT_MAPPED_RESULT");
        if (TP == 2 && mapped && std::atoi(mapped) == 1) {
            if (cudaHostGetDevicePointer(&g.mapped_draft_id, g.h_argmax_id, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&g.mapped_draft_val, g.h_argmax_val, 0) != cudaSuccess) {
                (void)cudaGetLastError();
                g.mapped_draft_id = nullptr;
                g.mapped_draft_val = nullptr;
            }
            std::fprintf(stderr, "[nc-tp] rank=%d draft mapped result=%d\n", r, (int)(g.mapped_draft_id != nullptr));
        }
#endif
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt,  (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_token_task_ids[0], (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_token_task_ids[1], (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_token_task_ids[2], (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups,   (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_mtp_emb_read, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_handoff, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_aux_start, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_aux_read_done, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_routed_done, cudaEventDisableTiming));

        const bool spill_cfg = [] {
            const char* e = std::getenv("STRATA_NC_TP_SPILL");
            return e && std::atoi(e) > 0;
        }();
        if (spill_cfg) {
            for (int b = 0; b < 2; ++b) {
                if (!(g.d_spill_groups[b] = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
                if (!(g.d_spill_tok[b]   = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
                if (!(g.d_spill_wt[b]    = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
                NC_CUDA_CHECK(cudaMallocHost(&g.h_spill_groups[b], (size_t)Tmax * K * sizeof(GpuExpertGroup)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_spill_tok[b], (size_t)Tmax * K * sizeof(int32_t)));
                NC_CUDA_CHECK(cudaMallocHost(&g.h_spill_wt[b], (size_t)Tmax * K * sizeof(float)));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_spill_ready[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_spill_done[b], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_spill_desc[b], cudaEventDisableTiming));
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)r] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    // Helpers to upload BF16 host buffer (optionally S8_K / packed INT4 quantized) to a GPU
    const bool dense_q4 = [] {
        const char* e = std::getenv("STRATA_NC_DENSE_Q4");
        return e && *e && std::atoi(e) != 0;
    }();
    bool force_mtp_bf16 = false;
    auto upload_bf16_mat = [&](GpuCtx& g, const uint16_t* h_mat, int N, int K_in,
                               NcLinearWeight& out, bool track_deq, std::string& lerr,
                               bool allow_q4 = true) -> bool {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K_in;
        if (track_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K_in);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K_in));
        }
        if (!force_mtp_bf16 && dense_q4 && allow_q4 && (K_in & 255) == 0) {
            return impl_->quantize_bf16_host_to_q4(g, h_mat, N, K_in, out, lerr);
        }
        if (!force_mtp_bf16 && impl_->quant_cur_s8k && (K_in & 127) == 0) {
            return impl_->quantize_bf16_host_to_s8k(g, h_mat, N, K_in, out, lerr);
        }
        out.qtype = NcQuantType::BF16;
        out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K_in, lerr);
        if (!out.bf16) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.bf16, h_mat, (size_t)N * (size_t)K_in * 2u, cudaMemcpyHostToDevice));
        return true;
    };

    auto read_bf16_matrix = [&](const NcGgufDir& src, const std::string& name, int N, int K_in,
                                std::vector<uint16_t>& dst, std::string& lerr) -> bool {
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { lerr = "TP load: missing GGUF tensor " + name; return false; }
        if (ti->qtype == NcQuantType::BF16) {
            dst.resize((size_t)N * (size_t)K_in);
            return src.read_tensor(name, dst.data(), dst.size() * 2u, lerr);
        }
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, lerr)) return false;
        if (tmp.size() != (size_t)N * (size_t)K_in) {
            lerr = "TP load: size mismatch for " + name;
            return false;
        }
        dst.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) dst[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        return true;
    };

    auto col_slice_bf16 = [](const std::vector<uint16_t>& full, int N, int full_K,
                             int col0, int local_K, std::vector<uint16_t>& out) {
        out.resize((size_t)N * (size_t)local_K);
        for (int row = 0; row < N; ++row) {
            std::memcpy(out.data() + (size_t)row * local_K,
                        full.data() + (size_t)row * full_K + col0,
                        (size_t)local_K * 2u);
        }
    };

    auto load_dsa_tp_all = [&](const NcGgufDir& src, const std::string& bpref,
                               std::vector<DsaWeights*>& dst_ptrs, std::string& lerr) -> bool {
        const int full_q = cfg_.n_heads * cfg_.head_dim;
        std::vector<uint16_t> wq_all, wk_all, wv_all, wik_all, wiw_all, wo_all, wiqb_all;
        if (!read_bf16_matrix(src, bpref + ".attn_q.weight", full_q, H, wq_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_k.weight", kv_dim, H, wk_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_v.weight", kv_dim, H, wv_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.attn_k.weight", idx_k_d, H, wik_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.proj.weight", idx_w_d, H, wiw_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".attn_output.weight", H, full_q, wo_all, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".indexer.attn_q_b.weight", idx_w_d * idx_k_d, H, wiqb_all, lerr)) return false;

        std::vector<uint16_t> stacked, wo_s;
        const int fused_rows = l_q_dim + 2 * kv_dim + idx_k_d + idx_w_d;
        stacked.resize((size_t)fused_rows * (size_t)H);

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& d = *dst_ptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            uint16_t* sp = stacked.data();
            std::memcpy(sp, wq_all.data() + (size_t)r * l_q_dim * H, (size_t)l_q_dim * H * 2u); sp += (size_t)l_q_dim * H;
            std::memcpy(sp, wk_all.data(), (size_t)kv_dim * H * 2u); sp += (size_t)kv_dim * H;
            std::memcpy(sp, wv_all.data(), (size_t)kv_dim * H * 2u); sp += (size_t)kv_dim * H;
            std::memcpy(sp, wik_all.data(), (size_t)idx_k_d * H * 2u); sp += (size_t)idx_k_d * H;
            std::memcpy(sp, wiw_all.data(), (size_t)idx_w_d * H * 2u);
            d.fused_in_mode = 5;
            if (!upload_bf16_mat(g, stacked.data(), fused_rows, H, d.w_fused_in, true, lerr)) return false;

            col_slice_bf16(wo_all, H, full_q, r * l_q_dim, l_q_dim, wo_s);
            if (!upload_bf16_mat(g, wo_s.data(), H, l_q_dim, d.wo, true, lerr)) return false;
            if (!upload_bf16_mat(g, wiqb_all.data(), idx_w_d * idx_k_d, H, d.idx_wq_b, true, lerr)) return false;

            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_d, d.idx_k_norm_w, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_d, d.idx_k_norm_b, lerr)) return false;
        }
        return true;
    };

    auto load_moe_tp_all = [&](const NcGgufDir& src, const std::string& bpref,
                               std::vector<MoeLayerWeights*>& dst_ptrs, bool wide_shortcut, std::string& lerr) -> bool {
        std::vector<uint16_t> w_gate, w_down, w_up, w_sh1, w_sh2, sh2_s;
        if (!read_bf16_matrix(src, bpref + ".ffn_gate_inp.weight", E, H, w_gate, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_latent_down.weight", L, H, w_down, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_latent_up.weight", H, L, w_up, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_up_shexp.weight", I, H, w_sh1, lerr)) return false;
        if (!read_bf16_matrix(src, bpref + ".ffn_down_shexp.weight", H, I, w_sh2, lerr)) return false;

        const std::string up_exps_name = bpref + ".ffn_up_exps.weight";
        const std::string dn_exps_name = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(up_exps_name);
        const GgufTensorInfo* td = src.find(dn_exps_name);
        if (!tu || !td || tu->qtype != NcQuantType::MXFP4_BLK || td->qtype != NcQuantType::MXFP4_BLK) {
            lerr = "TP+EP load requires MXFP4_BLK routed experts for " + bpref;
            return false;
        }
        ExpertBytes layer_eb = impl_->eb;
        layer_eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(tu->qtype, L);
        layer_eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(td->qtype, I);
        impl_->max_eb_total = std::max(impl_->max_eb_total, layer_eb.total());

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *dst_ptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (wide_shortcut) {
                if (!impl_->gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)R, m.d_shortcut_read_logit, lerr)) return false;
            }
            if ((wide_shortcut || cfg_.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
                if (!impl_->gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, lerr)) return false;
            }
            if (!upload_bf16_mat(g, w_gate.data(), E, H, m.gate, true, lerr)) return false;
            if (!impl_->gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, lerr)) return false;
            if (!upload_bf16_mat(g, w_down.data(), L, H, m.down_proj, true, lerr)) return false;
            if (!impl_->gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, lerr)) return false;
            if (!upload_bf16_mat(g, w_up.data(), H, L, m.up_proj, true, lerr)) return false;

            // TP-sharded shared expert
            if (!upload_bf16_mat(g, w_sh1.data() + (size_t)r * l_sh_I * H, l_sh_I, H, m.shared_w1, true, lerr)) return false;
            col_slice_bf16(w_sh2, H, I, r * l_sh_I, l_sh_I, sh2_s);
            if (!upload_bf16_mat(g, sh2_s.data(), H, l_sh_I, m.shared_w2, true, lerr)) return false;

            m.gguf_src = &src;
            m.gguf_up_exps = up_exps_name;
            m.gguf_down_exps = dn_exps_name;
            m.is_kquant = false;
            m.w1_qtype = NcQuantType::MXFP4_OCP;
            m.w2_qtype = NcQuantType::MXFP4_OCP;
            const bool w2_col_env = [] {
                const char* e = std::getenv("STRATA_NC_W2_COL");
                return e && *e && std::atoi(e) != 0;
            }();
            m.w2_layout = (w2_col_env && L == 768 && I == 4096 &&
                           layer_eb.w2_packed + layer_eb.w2_scale ==
                               (size_t)(L / 128) * (size_t)(I / 32) * 2176u)
                              ? ExpertW2Layout::ColumnCell128x32
                              : ExpertW2Layout::RowMajorOcp;
            m.eb = layer_eb;
            m.pinned_mxfp4_no_host = true;
            m.all_vram_identity = true;

            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int e1 = impl_->tp_exp_end[(size_t)r];
            const int local_E = e1 - e0;
            m.vram_slots = local_E;
            m.expert_to_slot.assign((size_t)E, -1);
            m.slot_to_expert.assign((size_t)local_E, -1);
            for (int e = e0; e < e1; ++e) {
                m.expert_to_slot[(size_t)e] = e - e0;
                m.slot_to_expert[(size_t)(e - e0)] = e;
            }
            m.slices.assign((size_t)E, HostExpertSlice{});
            for (int e = 0; e < E; ++e) {
                m.slices[(size_t)e].fmt = ExpertFmt::MXFP4;
                m.slices[(size_t)e].nbytes = m.eb.total();
            }
        }
        return true;
    };

    // 2. Load all 40 trunk blocks sharded across TP ranks
    impl_->tp_blocks.clear();     impl_->tp_blocks.resize((size_t)TP);
    impl_->tp_gdp_states.clear(); impl_->tp_gdp_states.resize((size_t)TP);
    impl_->tp_dsa_caches.clear(); impl_->tp_dsa_caches.resize((size_t)TP);
    for (int r = 0; r < TP; ++r) {
        impl_->tp_blocks[(size_t)r].resize((size_t)n_blocks);
        impl_->tp_gdp_states[(size_t)r].resize((size_t)cfg_.num_gdp_layers);
        impl_->tp_dsa_caches[(size_t)r].resize((size_t)cfg_.num_dsa_layers);
    }

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        const std::string bpref = "blk." + std::to_string(b);

        std::vector<size_t> fb0_r((size_t)TP, 0);
        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            size_t tb = 0;
            cudaMemGetInfo(&fb0_r[(size_t)r], &tb);
            auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
            bw.gpu_slot = r;
            bw.spec = spec;
            if (!impl_->gguf_upload_bf16(impl_->gpus[(size_t)r], bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(impl_->gpus[(size_t)r], bpref, "attn", R, bw.attn_conn, err)) return false;
        }

        if (spec.mixer == MixerKind::GDP) {
            const int nh = cfg_.gdp_n_v_heads;
            const int hh = cfg_.gdp_num_householder;
            const int dk_h = cfg_.gdp_qk_head_dim;
            const int dv_h = cfg_.gdp_v_head_dim;
            const int fq = cfg_.gdp_q_dim();
            const int fk = cfg_.gdp_k_dim();
            const int fv = cfg_.gdp_v_dim();
            const int fg = cfg_.gdp_o_dim();
            const int fd = nh;
            const int fb_dim = nh * hh;

            std::vector<uint16_t> wq_a, wk_a, wv_a, wg_a, wd_a, wb_a, wo_a;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_q.weight", fq, H, wq_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_k.weight", fk, H, wk_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_v.weight", fv, H, wv_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_gate.weight", fg, H, wg_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ssm_alpha.weight", fd, H, wd_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ssm_beta.weight", fb_dim, H, wb_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".attn_output.weight", H, fg, wo_a, err)) return false;

            std::vector<float> conv_f32, a_log_f32, dt_bias_f32, o_norm_f32;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_a.weight", a_log_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_dt.bias", dt_bias_f32, err)) return false;
            if (!impl_->gguf.read_tensor_f32(bpref + ".ssm_norm.weight", o_norm_f32, err)) return false;

            const int fused_rows = l_dq + l_dk + l_dv + l_dg + l_dd + l_db;
            std::vector<uint16_t> stacked((size_t)fused_rows * (size_t)H), wo_s;
            std::vector<uint16_t> qc((size_t)l_dq * 4), kc((size_t)l_dk * 4), vc((size_t)l_dv * 4), onorm((size_t)l_dg);

            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& w = impl_->tp_blocks[(size_t)r][(size_t)b].gdp;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                const int h0 = r * l_gdp_h;

                uint16_t* sp = stacked.data();
                // Q: [nh, dk_h, H]
                std::memcpy(sp, wq_a.data() + (size_t)h0 * dk_h * H, (size_t)l_dq * H * 2u); sp += (size_t)l_dq * H;
                // K: [hh, nh, dk_h, H] if hh_outer else [nh, hh, dk_h, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * dk_h * H,
                                    wk_a.data() + (size_t)(u * nh + h0) * dk_h * H,
                                    (size_t)l_gdp_h * dk_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wk_a.data() + (size_t)h0 * hh * dk_h * H, (size_t)l_dk * H * 2u);
                }
                sp += (size_t)l_dk * H;
                // V: [hh, nh, dv_h, H] if hh_outer else [nh, hh, dv_h, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * dv_h * H,
                                    wv_a.data() + (size_t)(u * nh + h0) * dv_h * H,
                                    (size_t)l_gdp_h * dv_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wv_a.data() + (size_t)h0 * hh * dv_h * H, (size_t)l_dv * H * 2u);
                }
                sp += (size_t)l_dv * H;
                // Gate: [nh, dv_h, H]
                std::memcpy(sp, wg_a.data() + (size_t)h0 * dv_h * H, (size_t)l_dg * H * 2u); sp += (size_t)l_dg * H;
                // Decay alpha: [nh, H]
                std::memcpy(sp, wd_a.data() + (size_t)h0 * H, (size_t)l_dd * H * 2u); sp += (size_t)l_dd * H;
                // Beta: [hh, nh, H] if hh_outer else [nh, hh, H]
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        std::memcpy(sp + (size_t)u * l_gdp_h * H,
                                    wb_a.data() + (size_t)(u * nh + h0) * H,
                                    (size_t)l_gdp_h * H * 2u);
                    }
                } else {
                    std::memcpy(sp, wb_a.data() + (size_t)h0 * hh * H, (size_t)l_db * H * 2u);
                }

                w.fused_in_mode = 6;
                if (!upload_bf16_mat(g, stacked.data(), fused_rows, H, w.w_fused_in, true, err)) return false;

                // Conv1d slices (matching Q, K, V channel order)
                const float* qcf = conv_f32.data();
                const float* kcf = conv_f32.data() + (size_t)fq * 4;
                const float* vcf = conv_f32.data() + (size_t)(fq + fk) * 4;
                for (size_t i = 0; i < (size_t)l_dq * 4; ++i)
                    qc[i] = nc_dq::f32_to_bf16_rn(qcf[(size_t)h0 * dk_h * 4 + i]);
                if (cfg_.gdp_hh_outer) {
                    for (int u = 0; u < hh; ++u) {
                        for (size_t i = 0; i < (size_t)l_gdp_h * dk_h * 4; ++i)
                            kc[(size_t)u * l_gdp_h * dk_h * 4 + i] = nc_dq::f32_to_bf16_rn(kcf[(size_t)(u * nh + h0) * dk_h * 4 + i]);
                        for (size_t i = 0; i < (size_t)l_gdp_h * dv_h * 4; ++i)
                            vc[(size_t)u * l_gdp_h * dv_h * 4 + i] = nc_dq::f32_to_bf16_rn(vcf[(size_t)(u * nh + h0) * dv_h * 4 + i]);
                    }
                } else {
                    for (size_t i = 0; i < (size_t)l_dk * 4; ++i)
                        kc[i] = nc_dq::f32_to_bf16_rn(kcf[(size_t)h0 * hh * dk_h * 4 + i]);
                    for (size_t i = 0; i < (size_t)l_dv * 4; ++i)
                        vc[i] = nc_dq::f32_to_bf16_rn(vcf[(size_t)h0 * hh * dv_h * 4 + i]);
                }
                w.q_conv1d = g.dev_alloc<__nv_bfloat16>(qc.size(), err); if (!w.q_conv1d) return false;
                w.k_conv1d = g.dev_alloc<__nv_bfloat16>(kc.size(), err); if (!w.k_conv1d) return false;
                w.v_conv1d = g.dev_alloc<__nv_bfloat16>(vc.size(), err); if (!w.v_conv1d) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, qc.data(), qc.size() * 2u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, kc.data(), kc.size() * 2u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, vc.data(), vc.size() * 2u, cudaMemcpyHostToDevice));

                w.A_log   = g.dev_alloc<float>((size_t)l_gdp_h, err); if (!w.A_log) return false;
                w.dt_bias = g.dev_alloc<float>((size_t)l_gdp_h, err); if (!w.dt_bias) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.A_log,   a_log_f32.data() + h0,   (size_t)l_gdp_h * 4u, cudaMemcpyHostToDevice));
                NC_CUDA_CHECK(cudaMemcpy(w.dt_bias, dt_bias_f32.data() + h0, (size_t)l_gdp_h * 4u, cudaMemcpyHostToDevice));

                for (int i = 0; i < l_dg; ++i) onorm[(size_t)i] = nc_dq::f32_to_bf16_rn(o_norm_f32[(size_t)(h0 * dv_h + i)]);
                w.o_norm = g.dev_alloc<__nv_bfloat16>((size_t)l_dg, err); if (!w.o_norm) return false;
                NC_CUDA_CHECK(cudaMemcpy(w.o_norm, onorm.data(), (size_t)l_dg * 2u, cudaMemcpyHostToDevice));

                col_slice_bf16(wo_a, H, fg, h0 * dv_h, l_dg, wo_s);
                if (!upload_bf16_mat(g, wo_s.data(), H, l_dg, w.wo, true, err)) return false;

                // Sharded GDP state + MTP rollback history
                auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dq * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dk * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)l_dv * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)l_gdp_h * dv_h * dk_h, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dq * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dk * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * l_dv * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * l_gdp_h * dv_h * dk_h, err))) return false;
                }
            }
        } else {
            std::vector<DsaWeights*> dptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) dptrs[(size_t)r] = &impl_->tp_blocks[(size_t)r][(size_t)b].dsa;
            if (!load_dsa_tp_all(impl_->gguf, bpref, dptrs, err)) return false;
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t k0 = 0, k1 = 0, tb = 0;
                cudaMemGetInfo(&k0, &tb);
                if (!impl_->alloc_dsa_cache(g, impl_->tp_dsa_caches[(size_t)r][(size_t)spec.dsa_idx], cfg_, opts, err)) return false;
                cudaMemGetInfo(&k1, &tb);
                placement_.kv_state_gib[(size_t)r] += (double)(k0 > k1 ? k0 - k1 : 0) / (1024.0 * 1024.0 * 1024.0);
                fb0_r[(size_t)r] -= (k0 > k1 ? k0 - k1 : 0);
            }
        }

        if (spec.ffn == FfnKind::DENSE) {
            std::vector<uint16_t> w1_a, w2_a, w2_s;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, w1_a, err)) return false;
            if (!read_bf16_matrix(impl_->gguf, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, w2_a, err)) return false;
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!upload_bf16_mat(g, w1_a.data() + (size_t)r * l_dense_I * H, l_dense_I, H, bw.dense.w1, true, err)) return false;
                col_slice_bf16(w2_a, H, cfg_.hidden_dim, r * l_dense_I, l_dense_I, w2_s);
                if (!upload_bf16_mat(g, w2_s.data(), H, l_dense_I, bw.dense.w2, true, err)) return false;
            }
        } else if (spec.ffn == FfnKind::MOE) {
            std::vector<MoeLayerWeights*> mptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                mptrs[(size_t)r] = &bw.moe;
            }
            if (!load_moe_tp_all(impl_->gguf, bpref, mptrs, true, err)) return false;
        }

        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            size_t fb1 = 0, tb = 0;
            cudaMemGetInfo(&fb1, &tb);
            if (fb0_r[(size_t)r] > fb1) {
                placement_.dense_gib[(size_t)r] += (double)(fb0_r[(size_t)r] - fb1) / (1024.0 * 1024.0 * 1024.0);
            }
        }
    }

    // 3. Load 4-way vocab-sharded LM head + Q4/Q8 draft head + TP/EP-sharded MTP on all ranks!
    {
        std::vector<uint16_t> out_bf_all;
        if (!read_bf16_matrix(impl_->gguf, "output.weight", V, H, out_bf_all, err)) return false;

        const char* dhe = std::getenv("STRATA_NC_DRAFT_HEAD");
        int draft_mode = 0;
        if (dhe && *dhe) {
            if (std::strcmp(dhe, "q4") == 0 || std::strcmp(dhe, "4") == 0) draft_mode = 4;
            else if (std::strcmp(dhe, "q8") == 0 || std::strcmp(dhe, "8") == 0) draft_mode = 8;
        }

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool want_mtp = opts.load_mtp && cfg_.has_mtp && (impl_->has_mtp_gguf || embedded_mtp);

        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            size_t fb0 = 0, tb = 0;
            cudaMemGetInfo(&fb0, &tb);

            if (!impl_->gguf_upload_f32(g, "hc_head_read.weight", (size_t)R, g.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(g, "output_norm.weight", (size_t)H, g.d_final_norm_w, err)) return false;

            const uint16_t* shard_ptr = out_bf_all.data() + (size_t)r * l_V * H;
            impl_->quant_cur_s8k = impl_->lm_q8;
            if (!upload_bf16_mat(g, shard_ptr, l_V, H, g.output_w, false, err)) return false;

            if (want_mtp && (draft_mode == 4 || draft_mode == 8) && (H & 31) == 0) {
                __nv_bfloat16* d_tmp = nullptr;
                NC_CUDA_CHECK(cudaMalloc(&d_tmp, (size_t)l_V * H * 2u));
                NC_CUDA_CHECK(cudaMemcpy(d_tmp, shard_ptr, (size_t)l_V * H * 2u, cudaMemcpyHostToDevice));
                const size_t q_bytes = (size_t)l_V * (size_t)(draft_mode == 4 ? (H >> 1) : H);
                const size_t s_elems = (size_t)l_V * (size_t)(H >> 5);
                g.d_draft_head_q = g.dev_alloc<uint8_t>(q_bytes, err);
                g.d_draft_head_s = g.d_draft_head_q ? g.dev_alloc<__half>(s_elems, err) : nullptr;
                if (!g.d_draft_head_q || !g.d_draft_head_s) { cudaFree(d_tmp); return false; }
                if (draft_mode == 4) {
                    nc_quantize_draft_head_q4(d_tmp, g.d_draft_head_q, g.d_draft_head_s, l_V, H, g.stream);
                } else {
                    nc_quantize_draft_head_q8(d_tmp, reinterpret_cast<int8_t*>(g.d_draft_head_q), g.d_draft_head_s, l_V, H, g.stream);
                }
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                cudaFree(d_tmp);
                g.draft_head_mode = draft_mode;
            }

            size_t fb1 = 0;
            cudaMemGetInfo(&fb1, &tb);
            if (fb0 > fb1) placement_.dense_gib[(size_t)r] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
        }

        if (want_mtp) {
            const char* mtp_bf16_env = std::getenv("STRATA_NC_MTP_BF16");
            force_mtp_bf16 = mtp_bf16_env && *mtp_bf16_env && std::atoi(mtp_bf16_env) != 0;
            impl_->quant_cur_s8k = impl_->mtp_q8;
            impl_->tp_mtp.resize((size_t)TP);
            const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
            const std::string bp = impl_->has_mtp_gguf
                ? impl_->mtp_gguf_bpref
                : ("blk." + std::to_string(cfg_.gguf_mtp_block));

            std::vector<uint16_t> eh_all;
            if (!read_bf16_matrix(msrc, bp + ".nextn.eh_proj.weight", H, 2 * H, eh_all, err)) return false;

            const char* eagle = std::getenv("STRATA_NC_EAGLE3");
            const bool has_fuse_tensor = eagle && std::atoi(eagle) != 0;
            std::vector<uint16_t> fuse_all;
            if (has_fuse_tensor) {
                if (cfg_.num_blocks() != 40 || H != 3072 || !msrc.has(bp + ".nextn.fuse.weight")) {
                    err = "EAGLE-3 needs the 40-block NemoChonk model and a matching three-tap draft head";
                    return false;
                }
                if (!read_bf16_matrix(msrc, bp + ".nextn.fuse.weight", H, 3 * H, fuse_all, err)) return false;
            }

            std::vector<DsaWeights*> mtp_dptrs((size_t)TP);
            std::vector<MoeLayerWeights*> mtp_mptrs((size_t)TP);
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& m = impl_->tp_mtp[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                size_t fb0 = 0, tb = 0;
                cudaMemGetInfo(&fb0, &tb);

                m.gpu_slot = r;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!upload_bf16_mat(g, eh_all.data(), H, 2 * H, m.linear, true, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, g, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;

                if (!(g.d_mtp_concat = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
                if (!(g.d_mtp_x      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
                if (!(g.d_mtp_res    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
                if (has_fuse_tensor) {
                    if (!upload_bf16_mat(g, fuse_all.data(), H, 3 * H, m.fuse, true, err)) return false;
                    if (!(g.d_fuse_in = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * 3 * H, err))) return false;
                    if (!(g.d_fused_h = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
                    m.has_fuse = true;
                }

                size_t k0 = 0, k1 = 0;
                cudaMemGetInfo(&k0, &tb);
                if (!impl_->alloc_dsa_cache(g, m.cache, cfg_, opts, err)) return false;
                cudaMemGetInfo(&k1, &tb);
                placement_.kv_state_gib[(size_t)r] += (double)(k0 > k1 ? k0 - k1 : 0) / (1024.0 * 1024.0 * 1024.0);
                if (fb0 > k0) placement_.dense_gib[(size_t)r] += (double)(fb0 - k0) / (1024.0 * 1024.0 * 1024.0);

                mtp_dptrs[(size_t)r] = &m.dsa;
                mtp_mptrs[(size_t)r] = &m.moe;
                m.loaded = true;
            }
            if (!load_dsa_tp_all(msrc, bp, mtp_dptrs, err)) return false;
            if (!load_moe_tp_all(msrc, bp, mtp_mptrs, false, err)) return false;
            impl_->mtp.loaded = true; // flag used by caller checks
            placement_.mtp_loaded = true;
            force_mtp_bf16 = false;
            impl_->mtp_scratch_rows = Tmax;
            const char* defer_env = std::getenv("STRATA_NC_MTP_DEFER_OFF");
            if (defer_env && *defer_env && std::atoi(defer_env) != 0 && impl_->tp_mtp[0].has_fuse) {
                impl_->mtp_defer_off_enabled = true;
                const char* lim_env = std::getenv("STRATA_NC_MTP_DEFER_OFF_LIMIT");
                impl_->mtp_defer_limit = std::max(1, std::min(64, (lim_env && *lim_env) ? std::atoi(lim_env) : 16));
                std::fprintf(stderr, "[nc-tp][mtp-defer] enabled limit=%d capture_rows=%d\n",
                             impl_->mtp_defer_limit, impl_->mtp_scratch_rows);
            }
        }
        impl_->quant_cur_s8k = impl_->dense_q8;
    }

    // 4. Allocate reusable prefill dequant / S8_K / WY scratch on each GPU
    for (int r = 0; r < TP; ++r) {
        auto& dg = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(dg.dev_id));
        size_t dbg_free = 0, dbg_total = 0;
        cudaMemGetInfo(&dbg_free, &dbg_total);
        std::fprintf(stderr, "[nc-tp] pre-scratch rank %d GPU %d free %.2f / %.2f GiB dense_accounted %.2f GiB max_lin_elems=%zu max_lin_io=%zu\n",
                     r, dg.dev_id, dbg_free / 1073741824.0, dbg_total / 1073741824.0,
                     placement_.dense_gib[(size_t)r], dg.max_linear_elems, dg.max_linear_io);
    }
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        // All TP dense linears are quantized (S8_K or packed INT4): the BF16
        // dequant scratch is never read, so do not reserve ~60-80 MiB per GPU.
        if (!(impl_->dense_q8 || dense_q4)) {
            size_t need = std::max(g.max_linear_elems + (size_t)Tmax * g.max_linear_io,
                                   (size_t)2 * (size_t)Tmax * g.max_linear_io);
            if (need > 0) {
                if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
                g.fp8_deq_elems = need;
            }
        }
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, l_gdp_h);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, l_gdp_h);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            g.gdp_wy_owner = 0;
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
                g.gdp_wy_owner = 1;
            } else if (g.d_moe_inter != nullptr &&
                       (size_t)Tmax * (size_t)K * (size_t)I * sizeof(__nv_bfloat16) >= wy_min) {
                // Routed-expert intermediates are live only in the FFN stage; the mixer GDP
                // WY workspace can reuse the same VRAM on the same stream (no extra allocation).
                // Prefer this large scratch over the smaller indexer score tile so the WY
                // path keeps large sub_T chunks after IDX_TILE grew to 128 rows.
                // d_moe_inter is resized by tp_phase_resize_scratch: owner=3 must rebind there.
                g.d_gdp_wy = g.d_moe_inter;
                g.gdp_wy_bytes = (size_t)Tmax * (size_t)K * (size_t)I * sizeof(__nv_bfloat16);
                g.gdp_wy_owner = 3;
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
                g.gdp_wy_owner = 2;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
                g.gdp_wy_owner = 4;
            } else {
                err.clear();
            }
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr && Tmax >= 2048) {
                nc_gdp_wy_warmup(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes, l_gdp_h, g.stream);
            }
        }
    }

    for (int r = 0; r < TP; ++r) {
        auto& dg = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(dg.dev_id));
        size_t dbg_free = 0, dbg_total = 0;
        cudaMemGetInfo(&dbg_free, &dbg_total);
        std::fprintf(stderr, "[nc-tp] post-scratch rank %d free %.2f GiB Tmax=%d\n",
                     r, dbg_free / 1073741824.0, Tmax);
    }
    // 4b. Experimental host-backed DSA KV: shared double-buffered full-layer VRAM staging per rank.
    if (kv_host_cfg) {
        const size_t row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t per_rank = (size_t)opts.max_ctx * row_b * 2u;
        const int lnh_alloc = impl_->tp_local_dsa_h;
        const bool nh_page_ok = (lnh_alloc == 4 || lnh_alloc == 8 || (lnh_alloc >= 16 && (lnh_alloc % 16) == 0));
        const bool paged_cfg = [] {
            const char* e = std::getenv("STRATA_NC_KV_PAGED");
            return !(e && *e) || std::atoi(e) != 0;
        }() && (opts.kv_type == NcKvType::Q8_0 || opts.kv_type == NcKvType::Q4_0) &&
             cfg_.head_dim == 256 && Tmax > 1 && nh_page_ok && opts.max_ctx > 0;
        const int page_rows_cfg = [&] {
            const char* e = std::getenv("STRATA_NC_KV_PAGE_ROWS");
            int v = (e && *e) ? std::atoi(e) : 8192;
            v = std::max(256, std::min(v, Tmax));
            v = std::min(v, opts.max_ctx);
            return std::max(1, v);
        }();
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            g.kv_host_paged = paged_cfg;
            if (paged_cfg) {
                // Paged prefill: one small K+V page buffer plus append buffer for the new T rows.
                // Unnormalized online-softmax accumulators reuse existing d_attn_split_o/ml.
                const size_t page_stage = (size_t)page_rows_cfg * row_b * 2u;
                const size_t append_bytes = (size_t)Tmax * row_b * 2u;
                g.kv_host_page_rows = page_rows_cfg;
                g.kv_host_append_rows = Tmax;
                g.kv_host_page_stage_bytes = page_stage;
                g.kv_host_append_bytes = append_bytes;
                g.kv_host_stage_bytes = page_stage;
                if (!(g.kv_host_stage[0] = g.dev_alloc<uint8_t>(page_stage, err))) return false;
                g.kv_host_stage[1] = nullptr;
                if (!(g.kv_host_append = g.dev_alloc<uint8_t>(append_bytes, err))) return false;
            } else {
                g.kv_host_stage_bytes = per_rank;
                if (!(g.kv_host_stage[0] = g.dev_alloc<uint8_t>(per_rank, err))) return false;
                if (!(g.kv_host_stage[1] = g.dev_alloc<uint8_t>(per_rank, err))) return false;
            }
            {
                const size_t drow = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
                g.kv_decode_ring_slot_bytes = 2u * (size_t)cfg_.dsa_topk * drow;
                if (!(g.kv_decode_ring[0] = g.dev_alloc<uint8_t>(g.kv_decode_ring_slot_bytes, err))) return false;
                if (!(g.kv_decode_ring[1] = g.dev_alloc<uint8_t>(g.kv_decode_ring_slot_bytes, err))) return false;
            }
            for (int i = 0; i < 2; ++i) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_kv_prefetch[i], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_kv_stage_free[i], cudaEventDisableTiming));
            }
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_copy_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_copy_end));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_wait_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_wait_end));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_gather_start));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_kv_gather_end));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_idx_s));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_idx_e));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_attn_s));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_attn_e));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_d2h_s));
            NC_CUDA_CHECK(cudaEventCreate(&g.ev_ph_d2h_e));
            g.kv_host_stage_cur = 0;
        }
    }
    // 5. Load EP-sharded MXFP4 routed experts. Default: all in VRAM. STRATA_NC_TP_SPILL=N keeps
    // N tail experts per rank in pinned host memory and stages selected ones into K VRAM slots.
    const int tp_spill_req = [] { const char* e = std::getenv("STRATA_NC_TP_SPILL"); return e ? std::max(0, std::atoi(e)) : 0; }();
    impl_->tp_phase_requested = [] {
        const char* e = std::getenv("STRATA_NC_TP_PHASE_RESIDENT");
        return e && *e && std::atoi(e) != 0;
    }();
    if (impl_->tp_phase_requested && tp_spill_req == 0) {
        err = "phase residency needs STRATA_NC_TP_SPILL > 0";
        return false;
    }
    impl_->tp_phase_krater_requested = [] {
        // Phase mode stays opt-in. Inside opt-in phase mode, the measured Krater
        // online decayed-LFU/admission/layer-weight policy is the default;
        // explicit off/0/none/static restores static phase placement for A/B
        // and rollback without touching the phase-off ring/default path.
        const char* r = std::getenv("STRATA_NC_TP_PHASE_RESIDENT");
        const bool phase_on = r && *r && std::atoi(r) != 0;
        if (!phase_on) return false;
        const char* e = std::getenv("STRATA_NC_TP_PHASE_POLICY");
        if (!e || !*e) return true;
        return std::strcmp(e, "krater") == 0 || std::strcmp(e, "on") == 0 ||
               std::strcmp(e, "1") == 0;
    }();
    auto env_int = [](const char* name, int def) {
        const char* e = std::getenv(name);
        return e && *e ? std::atoi(e) : def;
    };
    impl_->tp_phase_krater_interval = std::max(1, env_int("STRATA_NC_TP_KRATER_INTERVAL", 64));
    impl_->tp_phase_krater_look_cap = std::max(1, env_int("STRATA_NC_TP_KRATER_LOOK_CAP", 15));
    impl_->tp_phase_krater_half_life = std::max(1, env_int("STRATA_NC_TP_KRATER_HALF_LIFE", 256));
    impl_->tp_phase_krater_admit_uses = std::max(1, env_int("STRATA_NC_TP_KRATER_ADMIT_USES", 2));
    impl_->tp_phase_krater_admit_margin = std::max(0, env_int("STRATA_NC_TP_KRATER_ADMIT_MARGIN", 2));
    impl_->tp_phase_krater_claims_per_row = std::max(1, env_int("STRATA_NC_TP_KRATER_CLAIMS", 128));
    impl_->tp_phase_krater_layer_weights = env_int("STRATA_NC_TP_KRATER_LAYER_WEIGHTS", 1) != 0;
    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    const bool tp_eprof_ok = (tp_spill_req > 0) &&
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);
    if (tp_spill_req > 0) {
        // A replay would bypass host routing and reuse stale expert slots.
        if (impl_->seg_graphs_on) {
            impl_->seg_graphs_on = false;
            std::fprintf(stderr, "[nc-tp] disabling graph replay for expert spill\n");
        }
        std::fprintf(stderr, "[nc-tp] spill tier: profile=%s (%s), geometries requested spill=%d stage=%s\n",
                     impl_->eprof_path.c_str(), tp_eprof_ok ? "loaded" : "missing; hashed fallback",
                     tp_spill_req, std::getenv("STRATA_NC_TP_SPILL_STAGE") ? std::getenv("STRATA_NC_TP_SPILL_STAGE") : "default");
    }
    auto upload_moe_experts_ep = [&](std::vector<MoeLayerWeights*>& mptrs, int layer_mi, bool is_mtp,
                                     std::string& lerr) -> bool {
        const ExpertBytes& leb = mptrs[0]->eb;
        const size_t e_bytes = leb.total();
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *mptrs[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            // MTP has no staging path; only base trunk layers are ranked/offloaded.
            const int spill_req = is_mtp ? 0 : tp_spill_req;
            if (spill_req >= local_E && spill_req > 0) {
                lerr = "STRATA_NC_TP_SPILL must be smaller than local experts per rank (" + std::to_string(local_E) + ")";
                return false;
            }
            const char* stage_env = std::getenv("STRATA_NC_TP_SPILL_STAGE");
            const int stage_req = (stage_env && *stage_env) ? std::max(1, std::atoi(stage_env)) : cfg_.num_experts_per_tok;
            const int stage_slots = spill_req > 0 ? stage_req : 0;
            if (spill_req > 0 && impl_->tp_phase_requested &&
                (stage_slots < cfg_.num_experts_per_tok || stage_slots > spill_req)) {
                lerr = "phase residency requires top-k <= STRATA_NC_TP_SPILL_STAGE <= spill";
                return false;
            }
            const int keep = local_E - spill_req;
            const int pool_slots = keep + stage_slots;
            m.tp_spill_count = spill_req;
            m.tp_spill_keep = keep;
            m.tp_spill_stage = stage_slots;
            m.tp_moe_index = layer_mi;
            if (impl_->tp_phase_requested && !is_mtp && spill_req > 0) {
                // Reserve E slots virtually; physically map only the validated
                // prefill pool (keep + ring stage). Decode later extends the same
                // contiguous VA range by the missing cold slots.
                const size_t base_b = (size_t)pool_slots * e_bytes;
                const size_t cap_b = (size_t)local_E * e_bytes;
                if (!m.tp_phase_pool.create(g.dev_id, base_b, cap_b, lerr)) {
                    lerr = "phase expert pool layer " + std::to_string(layer_mi) + " rank " + std::to_string(r) + ": " + lerr;
                    return false;
                }
                m.d_expert_pool = m.tp_phase_pool.ptr();
                m.tp_phase_enabled = true;
                m.tp_phase_base_slots = pool_slots;
                m.tp_phase_ext_slots = local_E - pool_slots;
                m.tp_phase_ext_bytes = (size_t)m.tp_phase_ext_slots * e_bytes;
                m.tp_phase_stats_enabled = [] {
                    const char* e = std::getenv("STRATA_NC_TP_PHASE_STATS");
                    return e && *e && std::atoi(e) != 0;
                }();
                if (m.tp_phase_stats_enabled) {
                    if (cudaMallocHost((void**)&m.h_phase_stats, 5 * sizeof(uint64_t)) != cudaSuccess) {
                        lerr = "phase stats pinned allocation failed"; return false;
                    }
                    for (int i = 0; i < 5; ++i) m.h_phase_stats[i] = 0;
                    if (!(m.d_phase_stats = g.dev_alloc<uint64_t>(5, lerr))) return false;
                    NC_CUDA_CHECK(cudaMemsetAsync(m.d_phase_stats, 0, 5 * sizeof(uint64_t), g.stream));
                }
                m.tp_phase_policy_enabled = impl_->tp_phase_krater_requested;
                if (m.tp_phase_policy_enabled) {
                    if (!(m.d_policy_counts = g.dev_alloc<uint64_t>((size_t)local_E, lerr))) return false;
                    NC_CUDA_CHECK(cudaMemsetAsync(m.d_policy_counts, 0, (size_t)local_E * sizeof(uint64_t), g.stream));
                }
            } else {
                m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)pool_slots * e_bytes, lerr);
                if (!m.d_expert_pool) return false;
            }
            m.tp_expert_slot.assign((size_t)local_E, -1);
            m.tp_spill_slot.assign((size_t)local_E, -1);
            m.tp_route_counts.assign((size_t)local_E, 0);
            if (spill_req > 0) {
                if (cudaMallocHost((void**)&m.tp_host_spill, (size_t)spill_req * e_bytes) != cudaSuccess) {
                    lerr = "TP spill pinned host allocation failed";
                    return false;
                }
                m.tp_stage_expert.assign((size_t)stage_slots, -1);
                m.tp_prefill_stage_expert.assign((size_t)stage_slots, -1);
                m.tp_stage_last_use.assign((size_t)stage_slots, 0);
                m.tp_stage_next = 0;
                m.tp_stage_seq = 0;
                std::vector<int> order((size_t)local_E);
                for (int i = 0; i < local_E; ++i) order[(size_t)i] = i;
                const bool have_heat = tp_eprof_ok && layer_mi >= 0 && layer_mi < cfg_.num_moe_layers &&
                    impl_->eprof_counts.size() >= (size_t)(layer_mi + 1) * (size_t)cfg_.num_experts;
                auto heat_of = [&](int idx) -> uint64_t {
                    if (have_heat) return impl_->eprof_counts[(size_t)layer_mi * cfg_.num_experts + (size_t)(e0 + idx)];
                    uint64_t x = ((uint64_t)(layer_mi + 1) << 32) ^ (uint64_t)(e0 + idx) * 0x9E3779B97F4A7C15ull;
                    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 27; x *= 0x94D049BB133111EBull; x ^= x >> 31;
                    return x;
                };
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    const uint64_t ha = heat_of(a), hb = heat_of(b);
                    return ha != hb ? ha > hb : a < b;
                });
                m.tp_slot_expert.assign((size_t)keep, -1);
                m.tp_host_expert.assign((size_t)spill_req, -1);
                uint64_t kept_heat = 0, total_heat = 0;
                for (int i = 0; i < keep; ++i) {
                    const int idx = order[(size_t)i];
                    m.tp_expert_slot[(size_t)idx] = i;
                    m.tp_slot_expert[(size_t)i] = idx;
                    kept_heat += heat_of(idx);
                }
                for (int i = keep; i < local_E; ++i) {
                    const int idx = order[(size_t)i];
                    const int hs = i - keep;
                    m.tp_spill_slot[(size_t)idx] = hs;
                    m.tp_host_expert[(size_t)hs] = idx;
                }
                for (int i = 0; i < local_E; ++i) {
                    const uint64_t h = have_heat ? impl_->eprof_counts[(size_t)layer_mi * cfg_.num_experts + (size_t)(e0 + i)] : 0;
                    total_heat += h;
                }
                std::vector<int32_t> hmap((size_t)local_E, 0);
                for (int i = 0; i < local_E; ++i) {
                    if (m.tp_expert_slot[(size_t)i] >= 0) hmap[(size_t)i] = m.tp_expert_slot[(size_t)i];
                    else hmap[(size_t)i] = -(m.tp_spill_slot[(size_t)i] + 1);
                }
                if (!(m.d_tp_slot_map = g.dev_alloc<int32_t>((size_t)local_E, lerr))) return false;
                NC_CUDA_CHECK(cudaMemcpy(m.d_tp_slot_map, hmap.data(), (size_t)local_E * sizeof(int32_t), cudaMemcpyHostToDevice));
                if (!(m.d_tp_ring_expert = g.dev_alloc<int32_t>((size_t)stage_slots, lerr))) return false;
                if (!(m.d_tp_ring_last_use = g.dev_alloc<uint64_t>((size_t)stage_slots, lerr))) return false;
                if (!(m.d_tp_ring_seq = g.dev_alloc<uint64_t>(1, lerr))) return false;
                if (!(m.d_tp_ring_stats = g.dev_alloc<uint64_t>(4, lerr))) return false;
                if (!(m.d_tp_ring_task_hs = g.dev_alloc<int32_t>(16, lerr))) return false;
                if (cudaMallocHost((void**)&m.h_tp_ring_stats, 4 * sizeof(uint64_t)) != cudaSuccess) {
                    lerr = "TP ring pinned stats allocation failed";
                    return false;
                }
                for (int i = 0; i < 4; ++i) m.h_tp_ring_stats[i] = 0;
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_tp_ring_expert, 0xFF, (size_t)stage_slots * sizeof(int32_t), g.stream));
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_tp_ring_last_use, 0, (size_t)stage_slots * sizeof(uint64_t), g.stream));
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_tp_ring_seq, 0, sizeof(uint64_t), g.stream));
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_tp_ring_stats, 0, 4 * sizeof(uint64_t), g.stream));
                std::fprintf(stderr, "[nc-tp] spill map layer=%d rank=%d profile_cov=%llu/%llu %.3f keep=%d spill=%d stage=%d\n",
                             layer_mi, r, (unsigned long long)kept_heat, (unsigned long long)total_heat,
                             total_heat ? (double)kept_heat / (double)total_heat : 0.0,
                             keep, spill_req, stage_slots);
                m.ev_spill_copy_start = nullptr; m.ev_spill_copy_end = nullptr;
                m.ev_spill_wait_start = nullptr; m.ev_spill_wait_end = nullptr;
                if (cudaEventCreate(&m.ev_spill_copy_start) == cudaSuccess &&
                    cudaEventCreate(&m.ev_spill_copy_end) == cudaSuccess &&
                    cudaEventCreate(&m.ev_spill_wait_start) == cudaSuccess &&
                    cudaEventCreate(&m.ev_spill_wait_end) == cudaSuccess &&
                    cudaEventCreate(&m.ev_ring_copy_start) == cudaSuccess &&
                    cudaEventCreate(&m.ev_ring_copy_end) == cudaSuccess) {
                    // timing events created lazily per layer for decode copy/wait/ring stats
                } else {
                    lerr = "spill timing event creation failed";
                    return false;
                }
            }
            placement_.expert_vram_gib[(size_t)r] += (double)((size_t)pool_slots * e_bytes) / (1024.0 * 1024.0 * 1024.0);
        }

        // Convert all E experts in parallel across CPU threads into a single reusable staging buffer, then scatter.
        constexpr int BATCH = 32;
        std::vector<uint8_t> stage((size_t)BATCH * e_bytes);
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = *mptrs[(size_t)r];
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for (int s0 = 0; s0 < local_E; s0 += BATCH) {
                const int cnt = std::min(BATCH, local_E - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        std::string terr;
                        if (!impl_->gguf_read_one_expert(m, e0 + s0 + j, cfg_, stage.data() + (size_t)j * e_bytes, terr)) {
                            berrs[(size_t)j] = terr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { lerr = be; return false; }
                for (int j = 0; j < cnt; ++j) {
                    const int idx = s0 + j;
                    uint8_t* src = stage.data() + (size_t)j * e_bytes;
                    if (m.tp_spill_count == 0) {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(idx, m.eb), src, e_bytes, cudaMemcpyHostToDevice));
                    } else if (m.tp_expert_slot[(size_t)idx] >= 0) {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(m.tp_expert_slot[(size_t)idx], m.eb), src, e_bytes, cudaMemcpyHostToDevice));
                    } else {
                        std::memcpy(m.tp_host_spill + (size_t)m.tp_spill_slot[(size_t)idx] * e_bytes, src, e_bytes);
                    }
                }
            }
        }
        return true;
    };

    // Release the bounded on-load quantization staging buffer before allocating the
    // resident expert pools; keeping it pinned here reduced headroom by up to 64 MiB.
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (g.quant_tmp) {
            cudaFree(g.quant_tmp);
            g.quant_tmp = nullptr;
            g.quant_tmp_bytes = 0;
        }
    }
    int n_moe_total_layers = 0;
    for (int b = 0; b < n_blocks; ++b) {
        if (cfg_.blocks[(size_t)b].ffn != FfnKind::MOE) continue;
        std::vector<MoeLayerWeights*> mptrs((size_t)TP);
        for (int r = 0; r < TP; ++r) mptrs[(size_t)r] = &impl_->tp_blocks[(size_t)r][(size_t)b].moe;
        if (!upload_moe_experts_ep(mptrs, n_moe_total_layers, false, err)) return false;
        n_moe_total_layers++;
    }
    if (impl_->mtp.loaded) {
        std::vector<MoeLayerWeights*> mptrs((size_t)TP);
        for (int r = 0; r < TP; ++r) mptrs[(size_t)r] = &impl_->tp_mtp[(size_t)r].moe;
        if (!upload_moe_experts_ep(mptrs, -1, true, err)) return false;
        n_moe_total_layers++;
    }

    // Allocate the small GPU routing-plan scratch only after expert pools have
    // been committed. Resident (spill=0) loads leave <40 MiB of headroom, and
    // an earlier pre-pool allocation tipped GPU1 into 816 MiB cudaMalloc OOM.
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (Tmax < 1024) continue;
        if (!g.plan_stream) NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.plan_stream, cudaStreamNonBlocking));
        const int plan_chunks = ((int)Tmax * K + 255) / 256;
        if (!(g.d_plan_counts = g.dev_alloc<int32_t>((size_t)g.plan_local_E + 1, err))) return false;
        if (!(g.d_plan_offsets = g.dev_alloc<int32_t>((size_t)g.plan_local_E + 1, err))) return false;
        if (!(g.d_plan_bucket_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_plan_bucket_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_plan_chunk_hist = g.dev_alloc<int32_t>(
                (size_t)plan_chunks * (size_t)g.plan_local_E, err))) return false;
        if (!(g.d_plan_route_pos = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_plan_bucket_to_task = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_plan_meta = g.dev_alloc<int32_t>(16, err))) return false;
        if (!(g.d_plan_groups_res = g.dev_alloc<GpuExpertGroup>((size_t)4 * g.plan_cap_groups, err))) return false;
        for (int h = 0; h < 2; ++h) {
            if (!(g.d_plan_batch_experts[h] = g.dev_alloc<int32_t>((size_t)g.plan_local_E, err))) return false;
            if (!(g.d_plan_batch_slots[h] = g.dev_alloc<int32_t>((size_t)g.plan_local_E, err))) return false;
        }
        if (tp_spill_req > 0) {
            for (int h = 0; h < 2; ++h) {
                if (!(g.d_plan_groups_spill[h] = g.dev_alloc<GpuExpertGroup>(
                        (size_t)4 * g.plan_cap_groups, err))) return false;
            }
        }
    }
    for (int r = 0; r < TP; ++r) {
        placement_.vram_slots_per_moe[(size_t)r] = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
    }
    placement_.total_vram_experts = n_moe_total_layers * E;
    placement_.total_moe_experts  = n_moe_total_layers * E;
    placement_.expert_ram_gib     = 0.0;

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();
    if (opts.mtp_policy == "auto") {
        const char* direct = std::getenv("STRATA_NC_VERIFY_DIRECT");
        const char* cost = std::getenv("STRATA_NC_VERIFY_COST");
        impl_->mtp_controller.set_direct_verify_cost(
            TP == 2 && direct && std::atoi(direct) != 0 && cost && std::atoi(cost) == 1);
        const char* force = std::getenv("STRATA_NC_MTP_POLICY_FORCE");
        if (force && *force) {
            std::string ferr;
            if (!impl_->mtp_controller.set_forced_schedule(force, ferr)) {
                err = "STRATA_NC_MTP_POLICY_FORCE: " + ferr;
                return false;
            }
            std::fprintf(stderr, "[nc-tp][mtp-policy] forced_schedule=%s\n", force);
        }
        std::fprintf(stderr,
                     "[nc-tp][mtp-policy] mode=auto loaded=%d three_taps=%d max_depth=%d lookup_min_match=%d lookup_max_t=%d mtp_sample=%d "
                     "note=loaded-zero keeps target maintenance; legacy flags unchanged when policy absent\n",
                     (int)(impl_->mtp.loaded && !impl_->tp_mtp.empty()),
                     (int)(!impl_->tp_mtp.empty() && impl_->tp_mtp[0].has_fuse),
                     opts_.mtp_depth, opts_.lookup_min_match, opts_.lookup_max_t, (int)opts_.mtp_sample);
    }

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    double load_s = (double)(now_ns - t0_ns) * 1e-9;
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded TP=%d+EP=%d in %.2fs | S8_K(trunk=%d,lm=%d,mtp=%d) | DraftHead=Q%d | WholeGraph=%d | MTP=%d | kv=%s | chunk=%d\n",
                     TP, TP, load_s, (int)impl_->dense_q8, (int)impl_->lm_q8, (int)impl_->mtp_q8,
                     impl_->gpus[0].draft_head_mode, (int)impl_->seg_graphs_on, (int)impl_->mtp.loaded,
                     nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int r = 0; r < TP; ++r) {
            const auto& g = impl_->gpus[(size_t)r];
            std::fprintf(stderr, "[nc]   Rank %d GPU %d (%s, sm_%d): dense=%.2f GiB, kv+scratch=%.2f GiB, EP=[%d..%d) %.2f GiB (100%% VRAM)\n",
                         r, g.dev_id, g.dev_name.c_str(), g.sm_version,
                         placement_.dense_gib[(size_t)r], placement_.kv_state_gib[(size_t)r],
                         impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                         placement_.expert_vram_gib[(size_t)r]);
        }
        const char* target_kv = (cfg_.num_dsa_layers > 0 && TP > 0 && !impl_->tp_dsa_caches[0].empty())
            ? nc_kv_type_name(impl_->tp_dsa_caches[0][0].kv_type) : nc_kv_type_name(opts.kv_type);
        const bool draft_loaded = impl_->mtp.loaded && !impl_->tp_mtp.empty();
        const char* draft_kv = draft_loaded ? nc_kv_type_name(impl_->tp_mtp[0].cache.kv_type) : "n/a";
        bool target_col = false;
        if (TP > 0) {
            for (const auto& bw : impl_->tp_blocks[0]) {
                if (bw.spec.ffn == FfnKind::MOE &&
                    bw.moe.w2_layout == ExpertW2Layout::ColumnCell128x32) { target_col = true; break; }
            }
        }
        const char* target_w2 = target_col ? "column-cell128x32" : "row-major-ocp";
        const char* draft_w2 = (draft_loaded && impl_->tp_mtp[0].moe.w2_layout == ExpertW2Layout::ColumnCell128x32)
            ? "column-cell128x32" : "row-major-ocp";
        const char* draft_kind = !draft_loaded ? "off" : (impl_->tp_mtp[0].has_fuse ? "eagle3-3tap" : "plain-mtp");
        const bool draft_dense_bf16 = draft_loaded && impl_->tp_mtp[0].linear.bf16 != nullptr &&
            !impl_->tp_mtp[0].linear.is_q4 && !impl_->tp_mtp[0].linear.is_s8k;
        std::fprintf(stderr,
                     "[nc][cache] target_kv=%s target_dsa_layers=%d draft_kv=%s draft_layers=%d "
                     "draft_kind=%s draft_dense=%s target_w2_layout=%s draft_w2_layout=%s\n",
                     target_kv, cfg_.num_dsa_layers, draft_kv, draft_loaded ? 1 : 0,
                     draft_kind, draft_dense_bf16 ? "bf16" : "q4/s8k", target_w2, draft_w2);
        if (kv_host_cfg) {
            uint64_t total_host = 0;
            for (const auto& g : impl_->gpus) total_host += g.kv_host_bytes;
            std::fprintf(stderr, "[nc-tp] host-KV tier: kv=%s layers=%d ranks=%d pinned_host_total=%llu B (%.3f GiB) "
                                 "stage_double_per_rank=%zu B (%.3f GiB) paged=%d page_rows=%d page_stage=%zu append=%zu explicit=hipMemcpyAsync\n",
                         nc_kv_type_name(opts.kv_type), cfg_.num_dsa_layers, TP,
                         (unsigned long long)total_host, (double)total_host / 1073741824.0,
                         (size_t)(impl_->gpus[0].kv_host_paged
                                  ? impl_->gpus[0].kv_host_page_stage_bytes + impl_->gpus[0].kv_host_append_bytes
                                  : 2u * impl_->gpus[0].kv_host_stage_bytes),
                         (double)(impl_->gpus[0].kv_host_paged
                                  ? impl_->gpus[0].kv_host_page_stage_bytes + impl_->gpus[0].kv_host_append_bytes
                                  : 2u * impl_->gpus[0].kv_host_stage_bytes) / 1073741824.0,
                         (int)impl_->gpus[0].kv_host_paged, impl_->gpus[0].kv_host_page_rows,
                         impl_->gpus[0].kv_host_page_stage_bytes, impl_->gpus[0].kv_host_append_bytes);
        }
        uint64_t idx8_total = 0;
        for (int r = 0; r < TP; ++r) {
            for (const auto& dc : impl_->tp_dsa_caches[(size_t)r]) idx8_total += dc.idx8_bytes;
        }
        if (idx8_total > 0) {
            std::fprintf(stderr, "[nc-tp] compact indexer: int8 keys + fp32 scale + L1, %zu B/row, resident=%llu B/rank (%.3f GiB/card), total=%llu B\n",
                         NC_IDX8_ROW_BYTES, (unsigned long long)(idx8_total / (uint64_t)TP),
                         (double)idx8_total / (double)TP / 1073741824.0, (unsigned long long)idx8_total);
        }
    }
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if (g.quant_tmp) {
            cudaFree(g.quant_tmp);
            g.quant_tmp = nullptr;
            g.quant_tmp_bytes = 0;
        }
    }
    return true;
}

void NcEngine::tp_reset_state() {
    impl_->mtp_defer_capture = false;
    impl_->mtp_deferred_tokens.clear();
    for (auto& hv : impl_->mtp_deferred_h) hv.clear();
    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        cudaSetDevice(g.dev_id);
        for (auto& gs : impl_->tp_gdp_states[(size_t)r]) {
            if (gs.q_conv) cudaMemsetAsync(gs.q_conv, 0, q_b, g.stream);
            if (gs.k_conv) cudaMemsetAsync(gs.k_conv, 0, k_b, g.stream);
            if (gs.v_conv) cudaMemsetAsync(gs.v_conv, 0, v_b, g.stream);
            if (gs.ssm)    cudaMemsetAsync(gs.ssm,    0, s_b, g.stream);
        }
        // Request boundaries must also invalidate persistent decode spill-ring
        // residency state; otherwise an independent request can inherit expert
        // slot metadata from the previous request.
        for (int b = 0; b < cfg_.num_blocks(); ++b) {
            auto& m = impl_->tp_blocks[(size_t)r][(size_t)b].moe;
            if (m.d_tp_ring_expert && m.tp_spill_stage > 0) {
                const size_t stage_slots = (size_t)m.tp_spill_stage;
                cudaMemsetAsync(m.d_tp_ring_expert, 0xFF, stage_slots * sizeof(int32_t), g.stream);
                cudaMemsetAsync(m.d_tp_ring_last_use, 0, stage_slots * sizeof(uint64_t), g.stream);
                cudaMemsetAsync(m.d_tp_ring_seq, 0, sizeof(uint64_t), g.stream);
                cudaMemsetAsync(m.d_tp_ring_stats, 0, 4 * sizeof(uint64_t), g.stream);
            }
        }
        if (impl_->mtp.loaded) impl_->tp_mtp[(size_t)r].pos = 0;
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    for (int r = 0; r < TP; ++r) {
        cudaSetDevice(impl_->gpus[(size_t)r].dev_id);
        cudaStreamSynchronize(impl_->gpus[(size_t)r].stream);
    }
}

bool NcEngine::tp_save_prefix_checkpoint() {
    std::string err;
    if (!impl_->mtp_deferred_tokens.empty()) {
        if (!tp_flush_deferred_mtp(err)) return false;
    }
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false;
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }
    cp.tp_gdp.assign((size_t)TP, std::vector<Impl::GdpLayerSnap>((size_t)cfg_.num_gdp_layers));
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            const auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
            auto& snap = cp.tp_gdp[(size_t)r][(size_t)gi];
            snap.q_conv.resize(q_b); snap.k_conv.resize(k_b); snap.v_conv.resize(v_b); snap.ssm.resize(s_b);
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_b, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_b, cudaMemcpyDeviceToHost, g.stream));
        }
    }
    auto& g0 = impl_->gpus[0];
    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), g0.d_saved_last_h, (size_t)cfg_.dim * 2u, cudaMemcpyDeviceToHost, g0.stream));

    for (int r = 0; r < TP; ++r) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) { existing = std::move(cp); return true; }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) impl_->checkpoints.erase(impl_->checkpoints.begin());
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::tp_reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    if (!token_ids || prompt_len <= 1) { reset_state(); return 0; }
    if (!impl_->mtp_deferred_tokens.empty()) {
        if (!tp_flush_deferred_mtp(err)) { reset_state(); return -1; }
    }
    // Each request starts with fresh controller evidence/cooldowns; prefix
    // reuse only touches KV/GDP/MTP state, not the policy statistics.
    impl_->mtp_controller.reset();
    impl_->mtp_output_budget = -1;
    const int max_match = prompt_len - 1;
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 || active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) { match = false; break; }
        }
        if (match) return cur_pos_;
    }

    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;
    if (!best || (int)best->tp_gdp.size() != impl_->tp_size) { reset_state(); return 0; }

    const int TP = impl_->tp_size;
    const int l_gdp_h = impl_->tp_local_gdp_h;
    const size_t q_b = (size_t)l_gdp_h * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t k_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3 * 2;
    const size_t v_b = (size_t)l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3 * 2;
    const size_t s_b = (size_t)l_gdp_h * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { reset_state(); return -1; }
        for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
            auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
            const auto& snap = best->tp_gdp[(size_t)r][(size_t)gi];
            cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_b, cudaMemcpyHostToDevice, g.stream);
            cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_b, cudaMemcpyHostToDevice, g.stream);
        }
        cudaMemcpyAsync(g.d_saved_last_h, best->saved_last_h.data(), (size_t)cfg_.dim * 2u, cudaMemcpyHostToDevice, g.stream);
    }
    for (int r = 0; r < TP; ++r) {
        cudaSetDevice(impl_->gpus[(size_t)r].dev_id);
        if (cudaStreamSynchronize(impl_->gpus[(size_t)r].stream) != cudaSuccess) {
            err = "tp_reuse_prefix CUDA error";
            reset_state();
            return -1;
        }
    }
    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) {
        impl_->mtp.pos = best->mtp_pos;
        for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = best->mtp_pos;
    }
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) { impl_->suffix_drafter->reset(); impl_->suffix_synced_len = 0; }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    impl_->mtp_controller.reset();
    impl_->mtp_output_budget = -1;
    return best->pos;
}

// ---- Per-rank mixer helpers for TP mode ----
void NcEngine::tp_enqueue_gdp_rank(int r, int b, const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                                   const NcTpProducerAr* ar_out, bool input_act_ready) {
    auto& g = impl_->gpus[(size_t)r];
    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
    const auto& w = bw.gdp;
    auto& st = impl_->tp_gdp_states[(size_t)r][(size_t)bw.spec.gdp_idx];
    const int lh = impl_->tp_local_gdp_h;
    const int dq = lh * cfg_.gdp_qk_head_dim;
    const int dk = lh * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim;
    const int dv = lh * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
    const int dg = lh * cfg_.gdp_v_head_dim;
    const int dd = lh;
    const int db = lh * cfg_.gdp_num_householder;

    const __nv_bfloat16* p_q = g.d_gdp_q;
    const __nv_bfloat16* p_k = g.d_gdp_k;
    const __nv_bfloat16* p_v = g.d_gdp_v;
    const __nv_bfloat16* p_g = g.d_gdp_gate;
    const __nv_bfloat16* p_d = g.d_gdp_decay;
    const __nv_bfloat16* p_b = g.d_gdp_beta;

    nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
              nullptr, input_act_ready);
    if (T == 1) {
        p_q = g.d_gdp_fused;
        p_k = p_q + dq;
        p_v = p_k + dk;
        p_g = p_v + dv;
        p_d = p_g + dg;
        p_b = p_d + dd;
    } else {
        nc_split_6_bf16(g.d_gdp_fused,
                        g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                        g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
    }

    const bool rec = impl_->record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
    static const bool gdp_t1_consistent = [] {
        const char* e = std::getenv("STRATA_NC_T1_CONSISTENT");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool gdp_t1_fused_ok =
        (T == 1) && !rec && !gdp_t1_consistent && !cfg_.gdp_hh_outer &&
        cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3;
    if (gdp_t1_fused_ok) {
        nc_gdp_t1_fused(p_q, g.d_gdp_q_c, w.q_conv1d,
                        p_k, g.d_gdp_k_c, w.k_conv1d,
                        p_v, g.d_gdp_v_c, w.v_conv1d,
                        p_d, p_b, w.A_log, w.dt_bias, st.ssm,
                        p_g, w.o_norm, g.d_gdp_onorm,
                        lh, cfg_.gdp_decay_lower_bound, cfg_.norm_eps, g.stream);
    } else {
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : 2048;
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 &&
                             cfg_.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, lh, cfg_.gdp_decay_lower_bound, g.stream,
                               cfg_.is_gguf, cfg_.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, lh, cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim,
                              cfg_.gdp_num_householder, cfg_.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg_.is_gguf, cfg_.gdp_hh_outer);
        }

        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, lh, cfg_.gdp_v_head_dim, cfg_.norm_eps, g.stream, nullptr);
    }
    nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems, ar_out);
}

void NcEngine::tp_enqueue_dsa_rank(int r, int b, bool is_mtp,
                                   const __nv_bfloat16* x_in, __nv_bfloat16* x_out,
                                   int pos_start, int T,
                                   const int32_t* d_pos, bool force_sparse, int seq_bucket,
                                   const NcTpProducerAr* ar_out, bool input_act_ready, bool cache_only) {
    auto& g = impl_->gpus[(size_t)r];
    const auto& d = is_mtp ? impl_->tp_mtp[(size_t)r].dsa : impl_->tp_blocks[(size_t)r][(size_t)b].dsa;
    auto& c = is_mtp ? impl_->tp_mtp[(size_t)r].cache
                     : impl_->tp_dsa_caches[(size_t)r][(size_t)impl_->tp_blocks[(size_t)r][(size_t)b].spec.dsa_idx];
    const int l_nh    = impl_->tp_local_dsa_h;
    const int q_dim   = l_nh * cfg_.head_dim;
    const int kv_dim  = cfg_.n_kv_heads * cfg_.head_dim;
    const int idx_k_d = cfg_.dsa_head_dim;
    const int idx_w_d = cfg_.dsa_n_heads;

    const __nv_bfloat16* p_q  = g.d_dsa_q;
    const __nv_bfloat16* p_k  = g.d_dsa_k;
    const __nv_bfloat16* p_v  = g.d_dsa_v;
    const __nv_bfloat16* p_ik = g.d_idx_k;
    const __nv_bfloat16* p_iw = g.d_idx_w;

    const bool host_kv = c.host_kv;
    const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, c.kv_type);
    const bool kv_topk_env = [] {
        const char* e = std::getenv("STRATA_NC_KV_TOPK");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    const bool kv_topk = host_kv && !d_pos && T == 1 &&
                         (pos_start + 1 > cfg_.dsa_topk) && kv_topk_env;
    const bool kv_sync_prefetch = [] {
        const char* e = std::getenv("STRATA_NC_KV_SYNC_PREFETCH");
        return e && *e && std::atoi(e) != 0;
    }();
    static const bool progress_env = [] {
        const char* e = std::getenv("STRATA_NC_PROGRESS");
        return e && *e && std::atoi(e) != 0;
    }();
    static const bool kv_time_env = [] {
        const char* e = std::getenv("STRATA_NC_KV_TIME");
        return e && *e && std::atoi(e) != 0;
    }();
    if (kv_time_env) nc_kv_poll_timing(g, true);
    // Relaxed (non-blocking) phase timing: never cudaEventSynchronize here. A pending
    // event pair is polled with cudaEventQuery at later layer boundaries; if still busy the
    // new span is skipped and counted, so progress instrumentation does not serialize streams.
    auto phase_begin = [&](cudaEvent_t s, cudaEvent_t e, bool& pend, double& acc, uint64_t& skipped) -> bool {
        if (pend) {
            if (cudaEventQuery(e) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, s, e) == cudaSuccess) acc += (double)ms;
                pend = false;
            }
        }
        if (!progress_env) return false;
        if (pend) { skipped++; return false; }
        (void)cudaEventRecord(s, g.stream);
        return true;
    };
    auto phase_end = [&](cudaEvent_t e, bool& pend, bool started) {
        if (progress_env && started) { (void)cudaEventRecord(e, g.stream); pend = true; }
    };
    auto phase_poll = [&](cudaEvent_t s, cudaEvent_t e, bool& pend, double& acc) {
        if (pend && cudaEventQuery(e) == cudaSuccess) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, s, e) == cudaSuccess) acc += (double)ms;
            pend = false;
        }
    };
    cudaStream_t kv_copy_stream = kv_sync_prefetch ? g.stream : g.copy_stream;
    void* kv_k_ptr = c.k_cache;
    void* kv_v_ptr = c.v_cache;
    int kv_stg = -1;
    int ring_stg = -1;
    const bool kv_decode = host_kv && T == 1;
    const bool kv_paged_prefill = host_kv && !d_pos && T > 1 && g.kv_host_paged &&
                                  !nc_dsa_dense_forced() &&
                                  (pos_start + T > cfg_.dsa_topk);
    const bool ring_eligible = host_kv && g.kv_decode_ring[0] != nullptr && !kv_paged_prefill &&
                               ((T == 1 && (kv_topk || (pos_start + 1 <= cfg_.dsa_topk))) ||
                                (T > 1 && !kv_topk && (pos_start + T <= cfg_.dsa_topk)));
    if (host_kv) {
        if (ring_eligible) {
            // Sparse/early decode uses a small K+V ring sized dsa_topk rows (2.125 MiB/card Q8),
            // not the full-layer prefill stage. All operations are ordered on g.stream.
            ring_stg = g.kv_decode_ring_cur & 1;
            g.kv_decode_ring_cur++;
            uint8_t* slot = g.kv_decode_ring[ring_stg];
            uint8_t* ks = slot;
            uint8_t* vs = slot + (size_t)cfg_.dsa_topk * kv_row_b;
            if (kv_decode) g.decode_kv_calls++;
            if (!kv_topk && pos_start > 0) {
                const int tile_rows_env = [] {
                    const char* e = std::getenv("STRATA_NC_KV_TILE_ROWS");
                    return (e && *e) ? std::max(1, std::atoi(e)) : 2048;
                }();
                uint64_t add_calls = 0;
                if (kv_time_env) (void)cudaEventRecord(g.ev_kv_copy_start, g.stream);
                for (int r0 = 0; r0 < pos_start; r0 += tile_rows_env) {
                    const int rows = std::min(tile_rows_env, pos_start - r0);
                    const size_t off = (size_t)r0 * kv_row_b;
                    const size_t bytes = (size_t)rows * kv_row_b;
                    (void)cudaMemcpyAsync(ks + off, c.h_k_cache + off, bytes,
                                          cudaMemcpyHostToDevice, g.stream);
                    (void)cudaMemcpyAsync(vs + off, c.h_v_cache + off, bytes,
                                          cudaMemcpyHostToDevice, g.stream);
                    add_calls += 2;
                }
                const uint64_t add_bytes = 2u * (uint64_t)pos_start * (uint64_t)kv_row_b;
                g.kv_h2d_calls += add_calls;
                g.kv_h2d_bytes += add_bytes;
                if (kv_decode) { g.decode_h2d_calls += add_calls; g.decode_h2d_bytes += add_bytes; }
                else           { g.prefill_h2d_calls += add_calls; g.prefill_h2d_bytes += add_bytes; }
                if (kv_time_env) {
                    (void)cudaEventRecord(g.ev_kv_copy_end, g.stream);
                    g.kv_copy_timing_pending = true;
                }
            }
            kv_k_ptr = ks;
            kv_v_ptr = vs;
        } else if (kv_paged_prefill) {
            // Paged prefill: new T rows are appended into the small append buffer, D2H'd to
            // pinned host, then each ascending KV window is staged on demand after top-k.
            kv_k_ptr = g.kv_host_append;
            kv_v_ptr = g.kv_host_append + (size_t)g.kv_host_append_rows * kv_row_b;
        } else {
            kv_stg = g.kv_host_stage_cur & 1;
            g.kv_host_stage_cur++;
            uint8_t* ks = g.kv_host_stage[kv_stg];
            uint8_t* vs = ks + (size_t)opts_.max_ctx * kv_row_b;
            if (!kv_topk) {
                if (!kv_sync_prefetch && g.kv_host_stage_used[kv_stg]) {
                    (void)cudaStreamWaitEvent(kv_copy_stream, g.ev_kv_stage_free[kv_stg], 0);
                    g.kv_prefetch_waits++;
                }
                if (!kv_sync_prefetch && c.ev_kv_written)
                    (void)cudaStreamWaitEvent(kv_copy_stream, c.ev_kv_written, 0);
                // Explicit tiled hipMemcpyAsync full-layer prefetch on copy_stream overlaps the
                // DSA input projection below. Tile size is rows; default 2048 rows (~0.56 MB at Q8).
                if (pos_start > 0) {
                    const int tile_rows_env = [] {
                        const char* e = std::getenv("STRATA_NC_KV_TILE_ROWS");
                        return (e && *e) ? std::max(1, std::atoi(e)) : 2048;
                    }();
                    uint64_t add_calls = 0;
                    if (kv_time_env) (void)cudaEventRecord(g.ev_kv_copy_start, kv_copy_stream);
                    for (int r0 = 0; r0 < pos_start; r0 += tile_rows_env) {
                        const int rows = std::min(tile_rows_env, pos_start - r0);
                        const size_t off = (size_t)r0 * kv_row_b;
                        const size_t bytes = (size_t)rows * kv_row_b;
                        (void)cudaMemcpyAsync(ks + off, c.h_k_cache + off, bytes,
                                              cudaMemcpyHostToDevice, kv_copy_stream);
                        (void)cudaMemcpyAsync(vs + off, c.h_v_cache + off, bytes,
                                              cudaMemcpyHostToDevice, kv_copy_stream);
                        add_calls += 2;
                    }
                    const uint64_t add_bytes = 2u * (uint64_t)pos_start * (uint64_t)kv_row_b;
                    g.kv_h2d_calls += add_calls;
                    g.kv_h2d_bytes += add_bytes;
                    if (kv_decode) { g.decode_h2d_calls += add_calls; g.decode_h2d_bytes += add_bytes; }
                    else           { g.prefill_h2d_calls += add_calls; g.prefill_h2d_bytes += add_bytes; }
                    if (kv_time_env) {
                        (void)cudaEventRecord(g.ev_kv_copy_end, kv_copy_stream);
                        g.kv_copy_timing_pending = true;
                    }
                }
                (void)cudaEventRecord(g.ev_kv_prefetch[kv_stg], kv_copy_stream);
            }
            kv_k_ptr = ks;
            kv_v_ptr = vs;
        }
    }

    nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
              nullptr, input_act_ready);
    if (T == 1) {
        p_q  = g.d_dsa_fused;
        p_k  = p_q  + q_dim;
        p_v  = p_k  + kv_dim;
        p_ik = p_v  + kv_dim;
        p_iw = p_ik + idx_k_d;
    } else {
        nc_split_5_bf16(g.d_dsa_fused,
                        g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                        g.d_idx_k, idx_k_d, g.d_idx_w, idx_w_d, T, g.stream);
    }

    if (host_kv && !kv_topk && ring_stg < 0 && !kv_paged_prefill) {
        if (kv_time_env) (void)cudaEventRecord(g.ev_kv_wait_start, g.stream);
        (void)cudaStreamWaitEvent(g.stream, g.ev_kv_prefetch[kv_stg], 0);
        if (kv_time_env) {
            (void)cudaEventRecord(g.ev_kv_wait_end, g.stream);
            g.kv_wait_timing_pending = true;
        }
    }
    int kv_append_pos = kv_topk ? 0 : pos_start;
    if (kv_paged_prefill) kv_append_pos = 0;
    nc_kv_cache_append(p_k, p_v, kv_k_ptr, kv_v_ptr, kv_append_pos, T, cfg_.head_dim, g.stream, c.kv_type, d_pos);
    if (host_kv) {
        // The appended rows are the only new authoritative bytes; write them back once (quantize once on write).
        uint8_t* ks = static_cast<uint8_t*>(kv_k_ptr) + (size_t)kv_append_pos * kv_row_b;
        uint8_t* vs = static_cast<uint8_t*>(kv_v_ptr) + (size_t)kv_append_pos * kv_row_b;
        const size_t new_bytes = (size_t)T * kv_row_b;
        const bool d2h_t = phase_begin(g.ev_ph_d2h_s, g.ev_ph_d2h_e, g.ph_d2h_pend, g.ph_d2h_ms, g.ph_d2h_skipped);
        (void)cudaMemcpyAsync(c.h_k_cache + (size_t)pos_start * kv_row_b, ks, new_bytes,
                              cudaMemcpyDeviceToHost, g.stream);
        (void)cudaMemcpyAsync(c.h_v_cache + (size_t)pos_start * kv_row_b, vs, new_bytes,
                              cudaMemcpyDeviceToHost, g.stream);
        phase_end(g.ev_ph_d2h_e, g.ph_d2h_pend, d2h_t);
        g.kv_d2h_calls += 2;
        g.kv_d2h_bytes += 2u * (uint64_t)new_bytes;
        if (T == 1) { g.decode_d2h_calls += 2; g.decode_d2h_bytes += 2u * (uint64_t)new_bytes; }
        else        { g.prefill_d2h_calls += 2; g.prefill_d2h_bytes += 2u * (uint64_t)new_bytes; }
        (void)cudaEventRecord(c.ev_kv_written, g.stream);
    }
    nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_d, cfg_.dsa_norm_eps, g.stream);
    if (c.idx_int8) {
        if (c.h_idx_bf16 && !d_pos) {
            const size_t kbytes = (size_t)T * (size_t)idx_k_d * sizeof(__nv_bfloat16);
            (void)cudaMemcpyAsync(c.h_idx_bf16 + (size_t)pos_start * idx_k_d, g.d_idx_kn,
                                  kbytes, cudaMemcpyDeviceToHost, g.stream);
            g.idx_bf16_d2h_bytes += kbytes;
            g.idx_bf16_rows += (size_t)T;
        }
        nc_idx8_k_cache_append(g.d_idx_kn, c.idx8_k_cache, pos_start, T, idx_k_d, g.stream, d_pos);
    } else {
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_d, g.stream, d_pos);
    }

    // A one-layer drafter has no downstream KV consumers during catch-up.
    // Both the attention cache and the DSA key index must be current first.
    if (cache_only) return;

    const bool is_sparse = !nc_dsa_dense_forced() &&
                           (d_pos ? force_sparse : (pos_start + T > cfg_.dsa_topk));
    const int32_t* sparse_ptr = nullptr;
    if (is_sparse) {
        const bool idx_t = phase_begin(g.ev_ph_idx_s, g.ev_ph_idx_e, g.ph_idx_pend, g.ph_idx_ms, g.ph_idx_skipped);
        nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg_.dim, cfg_.dsa_norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        const int idx_q_stride = idx_w_d * idx_k_d;
        static const bool idx_time_env = [] {
            const char* e = std::getenv("STRATA_NC_IDX_TIME");
            return e && *e && std::atoi(e) != 0;
        }();
        static const bool idx_batch_env = [] {
            const char* e = std::getenv("STRATA_NC_IDX_BATCH");
            return e && *e && std::atoi(e) != 0;
        }();
        auto idx_timing_pre = [&]() {
            if (!idx_time_env) return;
            if (!g.ev_idx_start) {
                (void)cudaEventCreate(&g.ev_idx_start);
                (void)cudaEventCreate(&g.ev_idx_end);
            }
            (void)cudaEventRecord(g.ev_idx_start, g.stream);
        };
        auto idx_timing_post = [&](int nq) {
            if (!idx_time_env) return;
            (void)cudaEventRecord(g.ev_idx_end, g.stream);
            (void)cudaStreamSynchronize(g.stream);
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g.ev_idx_start, g.ev_idx_end) == cudaSuccess)
                g.idx_engine_ms += (double)ms;
            g.idx_engine_calls++;
            g.idx_engine_queries += (uint64_t)nq;
        };
        if (d_pos) {
            if (c.idx_int8) {
                idx_timing_pre();
                nc_dsa_indexer_topk_i8(g.d_idx_q, p_iw, c.idx8_k_cache, c.h_idx_bf16, g.d_idx_scores, g.d_idx_topk,
                                       g.d_idx8_threshold, pos_start, T, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                       g.stream, g.d_idx_topk_scratch, false, d_pos, seq_bucket,
                                       idx_time_env ? g.d_idx_cand_count : nullptr,
                                       idx_batch_env ? g.d_idx_cand_ids : nullptr,
                                       idx_batch_env ? g.d_idx_cand_counts : nullptr,
                                       idx_batch_env ? g.d_idx_cand_overflow : nullptr,
                                       idx_batch_env ? g.d_idx_cand_bf16 : nullptr,
                                       idx_batch_env ? g.idx_cand_cap : 0);
                idx_timing_post(T);
            } else {
                nc_dsa_indexer_topk(g.d_idx_q, p_iw, c.idx_k_cache, g.d_idx_scores, g.d_idx_topk,
                                    pos_start, T, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, false, false, d_pos, seq_bucket);
            }
        } else {
            for (int t0 = 0; t0 < T; t0 += GpuCtx::IDX_TILE) {
                const int tc = std::min(GpuCtx::IDX_TILE, T - t0);
                if (c.idx_int8) {
                    idx_timing_pre();
                    nc_dsa_indexer_topk_i8(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                           p_iw + (size_t)t0 * idx_w_d,
                                           c.idx8_k_cache, c.h_idx_bf16, g.d_idx_scores,
                                           g.d_idx_topk + (size_t)t0 * cfg_.dsa_topk,
                                           g.d_idx8_threshold + t0,
                                           pos_start + t0, tc, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                           g.stream, g.d_idx_topk_scratch, false, nullptr, 0,
                                           idx_time_env ? g.d_idx_cand_count : nullptr,
                                           idx_batch_env ? g.d_idx_cand_ids : nullptr,
                                           idx_batch_env ? g.d_idx_cand_counts : nullptr,
                                           idx_batch_env ? g.d_idx_cand_overflow : nullptr,
                                           idx_batch_env ? g.d_idx_cand_bf16 : nullptr,
                                           idx_batch_env ? g.idx_cand_cap : 0);
                    idx_timing_post(tc);
                } else {
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                        p_iw + (size_t)t0 * idx_w_d,
                                        c.idx_k_cache, g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg_.dsa_topk,
                                        pos_start + t0, tc, idx_w_d, idx_k_d, cfg_.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch, nc_wmma_tc_ok(g.sm_version));
                }
            }
        }
        sparse_ptr = g.d_idx_topk;
        phase_end(g.ev_ph_idx_e, g.ph_idx_pend, idx_t);
        g.ph_idx_calls++;
    }

    if (kv_paged_prefill) {
        // Windowed/paged sparse prefill: stage each ascending KV window (default 8192 rows)
        // in the small page buffer, accumulate online softmax in existing FP32 scratch.
        const int total_kv = pos_start + T;
        const int page_rows = g.kv_host_page_rows;
        const int nwin = (total_kv + page_rows - 1) / page_rows;
        uint8_t* ks = g.kv_host_stage[0];
        uint8_t* vs = ks + (size_t)page_rows * kv_row_b;
        const bool attn_t = phase_begin(g.ev_ph_attn_s, g.ev_ph_attn_e, g.ph_attn_pend, g.ph_attn_ms, g.ph_attn_skipped);
        for (int w = 0; w < nwin; ++w) {
            const int lo = w * page_rows;
            const int rows = std::min(page_rows, total_kv - lo);
            const size_t off = (size_t)lo * kv_row_b;
            const size_t bytes = (size_t)rows * kv_row_b;
            if (kv_time_env) (void)cudaEventRecord(g.ev_kv_copy_start, g.stream);
            (void)cudaMemcpyAsync(ks, c.h_k_cache + off, bytes, cudaMemcpyHostToDevice, g.stream);
            (void)cudaMemcpyAsync(vs, c.h_v_cache + off, bytes, cudaMemcpyHostToDevice, g.stream);
            if (kv_time_env) {
                (void)cudaEventRecord(g.ev_kv_copy_end, g.stream);
                if (cudaEventSynchronize(g.ev_kv_copy_end) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, g.ev_kv_copy_start, g.ev_kv_copy_end) == cudaSuccess)
                        g.kv_copy_ms += (double)ms;
                }
            }
            g.kv_h2d_calls += 2;
            g.kv_h2d_bytes += 2ull * (uint64_t)bytes;
            g.prefill_h2d_calls += 2;
            g.prefill_h2d_bytes += 2ull * (uint64_t)bytes;
            (void)nc_mqa_attention_page_update(
                p_q, ks, vs, sparse_ptr, cfg_.dsa_topk, g.d_dsa_o,
                g.d_attn_split_o, g.d_attn_split_ml, T, l_nh, cfg_.head_dim,
                lo, rows, (w == 0) ? 1 : 0, (w == nwin - 1) ? 1 : 0, c.kv_type, g.stream);
        }
        phase_end(g.ev_ph_attn_e, g.ph_attn_pend, attn_t);
        g.ph_attn_calls++;
        g.prefill_paged_windows += (uint64_t)nwin;
    } else {
        const bool attn_t = phase_begin(g.ev_ph_attn_s, g.ev_ph_attn_e, g.ph_attn_pend, g.ph_attn_ms, g.ph_attn_skipped);
        if (kv_topk && sparse_ptr) {
            // Sparse decode: stage only the top-k selected K/V rows from mapped pinned host,
            // in top-k list order, and feed sequential ids (iota) to the existing MQA kernel.
            // One GPU gather kernel replaces thousands of tiny per-row host copies/syncs.
            const int nt = cfg_.dsa_topk;
            uint8_t* sk = static_cast<uint8_t*>(kv_k_ptr);
            uint8_t* sv = static_cast<uint8_t*>(kv_v_ptr);
            if (kv_time_env) (void)cudaEventRecord(g.ev_kv_gather_start, g.stream);
            nc_kv_topk_gather(c.h_k_cache, c.h_v_cache, sparse_ptr, sk, sv,
                              nt, kv_row_b, pos_start, g.stream);
            if (kv_time_env) {
                (void)cudaEventRecord(g.ev_kv_gather_end, g.stream);
                g.kv_gather_timing_pending = true;
            }
            g.kv_h2d_calls += 2ull * (uint64_t)nt;
            g.kv_h2d_bytes += 2ull * (uint64_t)nt * (uint64_t)kv_row_b;
            g.decode_h2d_calls += 2ull * (uint64_t)nt;
            g.decode_h2d_bytes += 2ull * (uint64_t)nt * (uint64_t)kv_row_b;
            g.decode_topk_gather_calls += 1;
            g.decode_topk_gather_rows += (uint64_t)nt;
            sparse_ptr = g.d_idx_iota;
        }

        nc_mqa_attention(p_q, kv_k_ptr, kv_v_ptr, sparse_ptr, cfg_.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, l_nh, cfg_.head_dim, g.stream, nullptr, c.kv_type,
                         nc_wmma_tc_ok(g.sm_version), d_pos);
        phase_end(g.ev_ph_attn_e, g.ph_attn_pend, attn_t);
        g.ph_attn_calls++;
    }
    if (host_kv && ring_stg < 0 && !kv_paged_prefill) {
        (void)cudaEventRecord(g.ev_kv_stage_free[kv_stg], g.stream);
        g.kv_host_stage_used[kv_stg] = true;
    }
    nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems, ar_out);
}

// Enqueue the entire 40-layer trunk + final norm + optional LM head on rank `r` (used for Whole-Pass CUDA Graph capture!)
void NcEngine::tp_enqueue_whole_trunk_rank(int r, int T, bool is_sparse, int seq_bucket, int lm_mode) {
    auto& g = impl_->gpus[(size_t)r];
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int l_dense_I = impl_->tp_local_dense_I;
    const int l_sh_I    = impl_->tp_local_sh_I;
    const int l_V       = impl_->tp_local_V;
    const int e0        = impl_->tp_exp_start[(size_t)r];
    const int e1        = impl_->tp_exp_end[(size_t)r];
    const bool pb       = cfg_.is_gguf;

    nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, T, H, R, g.stream);

    const int n_blocks = cfg_.num_blocks();
    for (int b = 0; b < n_blocks; ++b) {
        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
        const auto& spec = bw.spec;

        if (spec.ffn == FfnKind::MOE) {
            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, T, nullptr);
        }

        nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                             bw.attn_norm, g.d_normed,
                             T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
        if (spec.mixer == MixerKind::GDP) {
            tp_enqueue_gdp_rank(r, b, g.d_normed, g.d_mixer_out, T);
        } else {
            tp_enqueue_dsa_rank(r, b, false, g.d_normed, g.d_mixer_out, 0, T, g.d_pos, is_sparse, seq_bucket);
        }
        impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
        nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                      cfg_.wide_max_forget, T, H, R, g.stream, pb);

        if (spec.ffn == FfnKind::DENSE) {
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)T * l_dense_I, cfg_.clamp_scale, g.stream, nullptr, l_dense_I);
            nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            impl_->tp_ar.launch_fast_bf16(r, g.d_ffn_out, (int64_t)T * H, g.stream);
            nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T, H, R, g.stream, pb);
        } else if (spec.ffn == FfnKind::MOE) {
            auto& m = bw.moe;
            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                 bw.ffn_norm, g.d_ffn_in,
                                 T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
            nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);

            const size_t eb_total = m.eb.total();
            const size_t off_s1   = m.eb.w1_packed;
            const size_t off_w2   = off_s1 + m.eb.w1_scale;
            const size_t off_s2   = off_w2 + m.eb.w2_packed;
            if (T == 1) {
                nc_mxfp4_experts_gpu_direct_t1(
                    g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                    g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                    E, K, L, I, cfg_.clamp_scale, g.stream, e0, e1,
                    nullptr, nullptr, nullptr, g.d_expert_partials, nc_direct_w2_deterministic(),
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
            } else {
                nc_mxfp4_experts_gpu_direct_small(
                    g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                    g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                    g.d_moe_inter, g.d_latent_accum,
                    T, E, K, L, I, cfg_.clamp_scale, g.stream, e0, e1,
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
            }
            // ONE fused AllReduce for [latent_accum (T*768 f32) | shared_out (T*3072 bf16)]!
            impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L,
                                              g.d_shared_out, (int64_t)T * H, g.stream);
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                          cfg_.wide_max_forget, T, H, R, g.stream, pb);
        }
    }

    nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit, g.d_final_norm_w, g.d_final_h,
                         T, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(T - 1) * H;

    if (lm_mode == 1) {
        nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
    } else if (lm_mode == 2) {
        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        for (int i = 0; i < T; ++i) {
            nc_argmax_f32(g.d_logits + (size_t)i * l_V, l_V, g.d_argmax_id + i, g.d_argmax_val + i, g.stream);
        }
    } else if (lm_mode == 3) {
        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
    }
}

// Helper: build EP=4 prefill GpuExpertGroup lists on host from GPU 0's router output and run TC MXFP4 in parallel on all GPUs
void NcEngine::tp_dispatch_and_run_moe_prefill(int b, bool is_mtp, int T) {
    const int TP = impl_->tp_size;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    // Default on: private per-task FP32 rows + fixed-order combine make prefill
    // deterministic and preserve the original per-task arithmetic exactly.
    // STRATA_NC_PREFILL_W2_PARTIALS=0 restores the atomic accumulation path.
    static const bool pref_w2_partials = [] {
        const char* e = std::getenv("STRATA_NC_PREFILL_W2_PARTIALS");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    // Phase 5 experimental prefill selectors.  Mode 0 is the unchanged Phase 4
    // BF16 reference.  1/2: native FP16 tile64 with BF16/unrounded-FP16 W1->W2
    // intermediate.  3/4: Krater-style 128x128 FP16 tile with BF16/FP16
    // intermediate.  Tile128 falls back to the reference for small expert
    // groups unless STRATA_NC_MOE_TILE128_MIN_COUNT is lowered (0 forces it).
    static const int p5_mode = [] {
        const char* k = std::getenv("STRATA_NC_PREFILL_KERNEL");
        if (k && *k) {
            if (!std::strcmp(k, "bf16") || !std::strcmp(k, "reference")) return 0;
            if (!std::strcmp(k, "fp16") || !std::strcmp(k, "fp16_tile64")) return 1;
            if (!std::strcmp(k, "fp16_unrounded") || !std::strcmp(k, "fp16_tile64_unrounded")) return 2;
            if (!std::strcmp(k, "fp16_tile128")) return 3;
            if (!std::strcmp(k, "fp16_tile128_unrounded")) return 4;
            const int v = std::atoi(k);
            if (v >= 0 && v <= 4) return v;
        }
        const bool fp16 = [] {
            const char* e = std::getenv("STRATA_NC_PREFILL_FP16");
            return e && *e && std::atoi(e) != 0;
        }();
        if (!fp16) return 0;
        const bool tile128 = [] {
            const char* e = std::getenv("STRATA_NC_MOE_TILE128");
            return e && *e && std::atoi(e) != 0;
        }();
        const bool inter_fp16 = [] {
            const char* e = std::getenv("STRATA_NC_PREFILL_FP16_INTER");
            return e && *e && std::atoi(e) != 0;
        }();
        if (tile128) return inter_fp16 ? 4 : 3;
        return inter_fp16 ? 2 : 1;
    }();
    static const int p5_tile128_min_count = [] {
        const char* e = std::getenv("STRATA_NC_MOE_TILE128_MIN_COUNT");
        return e && *e ? std::max(0, std::atoi(e)) : 64;
    }();
    static const bool adaptive_dispatch = [] {
        const char* e = std::getenv("STRATA_NC_ADAPTIVE_DISPATCH");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    static const bool prefill_stage_cache = [] {
        const char* e = std::getenv("STRATA_NC_PREFILL_STAGE_CACHE");
        return !(e && *e) || std::atoi(e) != 0;
    }();
    static bool p5_announced = false;
    if (p5_mode > 0 && !p5_announced) {
        std::fprintf(stderr, "[nc-tp][prefill] expert FP16 selector mode=%d tile=%d inter_fp16=%d tile128_min_count=%d\n",
                     p5_mode, p5_mode >= 3 ? 128 : 64, (int)(p5_mode == 2 || p5_mode == 4), p5_tile128_min_count);
        p5_announced = true;
    }

    // Optional host scheduling breakdown (POSIX steady_clock at API/submission
    // boundaries). Default off; prints one compact line per MoE dispatch.
    static const bool plan_prof = [] {
        const char* e = std::getenv("STRATA_NC_PLAN_PROFILE");
        return e && *e && std::atoi(e) != 0;
    }();
    const auto pp_epoch = std::chrono::steady_clock::time_point{};
    auto pp_now = [&]() {
        return plan_prof ? std::chrono::steady_clock::now() : pp_epoch;
    };
    auto pp_add = [&](double& acc, const std::chrono::steady_clock::time_point& t0) {
        if (plan_prof) {
            acc += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
    };
    const auto pp_start = pp_now();
    double pp_wait_ms = 0.0, pp_clear_ms = 0.0, pp_bucket_ms = 0.0;
    double pp_prep_ms = 0.0, pp_res_plan_ms = 0.0, pp_res_upload_ms = 0.0, pp_res_launch_ms = 0.0;
    double pp_spill_plan_ms = 0.0, pp_spill_prefetch_ms = 0.0, pp_spill_sync_ms = 0.0;
    double pp_spill_upload_ms = 0.0, pp_spill_launch_ms = 0.0;
    double pp_plan_gpu_ms = 0.0;
    size_t pp_res_tasks = 0, pp_spill_tasks = 0;
    int pp_res_groups = 0, pp_spill_groups = 0;
    size_t pp_upload_bytes = 0;
    int pp_upload_calls = 0;

    const bool use_gpu_plan = nc_moe_gpu_plan_enabled(T, L, I) &&
                              TP >= 1 && TP <= 4 && (L % 64) == 0 && (I % 64) == 0 &&
                              !(p5_mode >= 3 && ((L % 128) != 0 || (I % 128) != 0));
    if (use_gpu_plan) {
        const bool dims128 = (L % 128) == 0 && (I % 128) == 0;
        auto cat_of = [&](int cnt) -> int {
            if (p5_mode == 4) return 3;
            if (!adaptive_dispatch) return p5_mode >= 3 ? 3 : 2;
            if (p5_mode >= 3 && dims128 && (p5_tile128_min_count <= 0 || cnt >= p5_tile128_min_count)) return 3;
            if (cnt <= 16) return 0;
            if (cnt <= 64) return 1;
            return 2;
        };
        auto cat_mode = [&](int cat) -> int {
            if (p5_mode >= 3) return cat == 3 ? p5_mode : 0;
            return p5_mode;
        };
        // W1/W2 geometry may differ: for very small BF16 groups the shared
        // activation tile of the MT8 W2 kernel beats the warp-private MT1 one.
        auto cat_mt = [&](int cat, int stage) -> int {
            if (cat == 0) return stage == 2 ? 8 : 1;
            return cat == 1 ? 4 : 8;
        };
        const int max_g = 128;
        const size_t nslots = (size_t)T * (size_t)K;
        auto& g0 = impl_->gpus[0];

        // Stage A: enqueue GPU plan on every rank's lightweight plan stream.
        // ev_plan_start is recorded right after the router kernel on the main
        // stream, so planning overlaps attention/shared-FFN work.
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = is_mtp ? impl_->tp_mtp[(size_t)r].moe : impl_->tp_blocks[(size_t)r][(size_t)b].moe;
            cudaSetDevice(g.dev_id);
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            const bool spill_on = m.tp_spill_count > 0;
            // Previous layer's W1/W2/reduction still reads plan descriptors,
            // compact tasks and token maps on the main stream. Do not let the
            // next layer's async plan_stream overwrite those buffers early.
            if (g.plan_inflight && g.ev_plan_reuse)
                cudaStreamWaitEvent(g.plan_stream, g.ev_plan_reuse, 0);
            cudaStreamWaitEvent(g.plan_stream, g.ev_plan_start, 0);
            if (r > 0) {
                // TP routing must use rank0's router ids/weights exactly like
                // the legacy CPU plan. Rank-local routers can diverge on long
                // prefill near-ties; reading rank1's own top-k produces a
                // different expert assignment than rank0 expects and corrupts
                // the combined output. Broadcast rank0 top-k via peer memory
                // on the private plan stream after rank0's router event.
                // HIP cross-device stream waits are not relied on here: host
                // observes rank0's router event complete before enqueuing the
                // peer copy on this rank's plan stream. This matches the legacy
                // CPU plan's rank0 g0.ev_router synchronization semantics.
                (void)cudaSetDevice(g0.dev_id);
                cudaError_t we = cudaEventSynchronize(g0.ev_plan_start);
                if (we != cudaSuccess) { (void)cudaGetLastError(); }
                (void)cudaSetDevice(g.dev_id);
                cudaError_t ce = cudaMemcpyPeerAsync(g.d_topk_ids, g.dev_id, g0.d_topk_ids, g0.dev_id,
                                                     nslots * sizeof(int32_t), g.plan_stream);
                if (ce == cudaSuccess)
                    ce = cudaMemcpyPeerAsync(g.d_topk_wts, g.dev_id, g0.d_topk_wts, g0.dev_id,
                                             nslots * sizeof(float), g.plan_stream);
                if (ce != cudaSuccess) {
                    // Rare fallback without peer copy: stage rank0 top-k through host.
                    (void)cudaGetLastError();
                    (void)cudaSetDevice(g0.dev_id);
                    (void)cudaDeviceSynchronize();
                    (void)cudaMemcpy(g0.h_topk_ids, g0.d_topk_ids, nslots * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    (void)cudaMemcpy(g0.h_topk_wts, g0.d_topk_wts, nslots * sizeof(float), cudaMemcpyDeviceToHost);
                    (void)cudaSetDevice(g.dev_id);
                    (void)cudaStreamSynchronize(g.plan_stream);
                    (void)cudaMemcpy(g.d_topk_ids, g0.h_topk_ids, nslots * sizeof(int32_t), cudaMemcpyHostToDevice);
                    (void)cudaMemcpy(g.d_topk_wts, g0.h_topk_wts, nslots * sizeof(float), cudaMemcpyHostToDevice);
                }
            }
            if (plan_prof) cudaEventRecord(g.ev_plan_work_start, g.plan_stream);
            nc_moe_plan_prepare(g.d_topk_ids, g.d_topk_wts, T, K, e0, local_E,
                                g.d_plan_counts, g.d_plan_offsets,
                                g.d_plan_bucket_tok, g.d_plan_bucket_wt,
                                g.d_plan_chunk_hist, g.d_plan_route_pos, g.plan_stream);
            cudaMemsetAsync(g.d_token_task_ids[2], 0xFF, nslots * sizeof(int32_t), g.plan_stream);
            nc_moe_plan_build_resident(
                g.d_plan_counts, g.d_plan_offsets, g.d_plan_bucket_tok, g.d_plan_bucket_wt,
                spill_on ? m.d_tp_slot_map : nullptr, local_E, spill_on ? 1 : 0,
                m.d_expert_pool, m.eb.total(), m.eb.w1_packed,
                m.eb.w1_packed + m.eb.w1_scale,
                m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                max_g, p5_mode, p5_tile128_min_count, adaptive_dispatch ? 1 : 0,
                g.d_task_tok, g.d_task_wt, g.d_plan_groups_res, g.plan_cap_groups,
                g.d_plan_bucket_to_task, g.d_plan_meta, g.plan_stream);
            nc_moe_plan_map_tokens_resident(
                g.d_topk_ids, g.d_plan_route_pos, g.d_plan_bucket_to_task,
                spill_on ? m.d_tp_slot_map : nullptr, spill_on ? 1 : 0,
                T, K, e0, local_E, g.d_token_task_ids[2], g.plan_stream);
            if (plan_prof) cudaEventRecord(g.ev_plan_work_end, g.plan_stream);
            cudaEventRecord(g.ev_plan_res, g.plan_stream);
            cudaMemcpyAsync(g.h_plan_counts, g.d_plan_counts,
                            ((size_t)local_E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, g.plan_stream);
            cudaMemcpyAsync(g.h_plan_offsets, g.d_plan_offsets,
                            ((size_t)local_E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, g.plan_stream);
            cudaMemcpyAsync(g.h_plan_meta, g.d_plan_meta, 16 * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, g.plan_stream);
            cudaEventRecord(g.ev_plan_meta, g.plan_stream);
        }
        stats_.total_expert_lookups += (uint64_t)T * (uint64_t)K;
        stats_.vram_expert_hits     += (uint64_t)T * (uint64_t)K;

        // Stage B: per-rank resident + spilled execution from GPU-built plan.
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            auto& m = is_mtp ? impl_->tp_mtp[(size_t)r].moe : impl_->tp_blocks[(size_t)r][(size_t)b].moe;
            cudaSetDevice(g.dev_id);
            const int e0 = impl_->tp_exp_start[(size_t)r];
            const int local_E = impl_->tp_exp_end[(size_t)r] - e0;
            const bool spill_on = m.tp_spill_count > 0;
            {
                auto tw = pp_now();
                cudaEventSynchronize(g.ev_plan_meta);
                pp_add(pp_wait_ms, tw);
                if (plan_prof) {
                    float pms = 0.0f;
                    if (cudaEventElapsedTime(&pms, g.ev_plan_work_start, g.ev_plan_work_end) == cudaSuccess)
                        pp_plan_gpu_ms += (double)pms;
                }
            }
            auto tp = pp_now();
            const int ng_res[4] = { g.h_plan_meta[0], g.h_plan_meta[1], g.h_plan_meta[2], g.h_plan_meta[3] };
            const int tok_off = g.h_plan_meta[4];
            pp_res_tasks += (size_t)std::max(0, tok_off);
            for (int c = 0; c < 4; ++c) pp_res_groups += ng_res[c];
            if (m.tp_route_counts.size() >= (size_t)local_E) {
                for (int idx = 0; idx < local_E; ++idx) {
                    const int c = g.h_plan_counts[idx];
                    if (c <= 0) continue;
                    m.tp_route_counts[(size_t)idx] += (size_t)c;
                    if (spill_on && m.tp_expert_slot[(size_t)idx] >= 0) m.tp_sel_resident += (size_t)c;
                }
            }
            static const char* route_stats_path = []() -> const char* {
                const char* e = std::getenv("STRATA_NC_ROUTE_STATS_PATH");
                return (e && *e) ? e : nullptr;
            }();
            if (route_stats_path) {
                std::vector<int> bs;
                bs.reserve((size_t)local_E);
                int hist[6] = {0, 0, 0, 0, 0, 0};
                int gc[4] = {0, 0, 0, 0};
                int padded = 0, useful = 0;
                static const int pad_rows[4] = {16, 64, 128, 128};
                for (int idx = 0; idx < local_E; ++idx) {
                    const int c = g.h_plan_counts[idx];
                    if (c <= 0) continue;
                    bs.push_back(c);
                    useful += c;
                    hist[c <= 8 ? 0 : (c <= 16 ? 1 : (c <= 32 ? 2 : (c <= 64 ? 3 : (c <= 128 ? 4 : 5))))]++;
                    for (int off = 0; off < c; off += max_g) {
                        const int cnt = std::min(max_g, c - off);
                        const int cat = cat_of(cnt);
                        gc[cat]++;
                        padded += ((cnt + pad_rows[cat] - 1) / pad_rows[cat]) * pad_rows[cat];
                    }
                }
                std::sort(bs.begin(), bs.end());
                const int active = (int)bs.size();
                const int total = active ? useful : 0;
                const int median = active ? bs[(size_t)(active / 2)] : 0;
                std::FILE* f = std::fopen(route_stats_path, "a");
                if (f) {
                    if (std::ftell(f) == 0)
                        std::fprintf(f, "block,T,rank,local_E,active,tasks,min,max,median,h1_8,h9_16,h17_32,h33_64,h65_128,hgt128,gcat0,gcat1,gcat2,gcat3,useful,padded\n");
                    std::fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                                 b, T, r, local_E, active, total,
                                 active ? bs[0] : 0, active ? bs.back() : 0, median,
                                 hist[0], hist[1], hist[2], hist[3], hist[4], hist[5],
                                 gc[0], gc[1], gc[2], gc[3], useful, padded);
                    std::fclose(f);
                }
            }
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.stream);
            cudaStreamWaitEvent(g.stream, g.ev_plan_res, 0);
            const bool partial_res = pref_w2_partials && tok_off > 0 &&
                (size_t)tok_off * ((size_t)I * 2u + (size_t)L * 4u) <= g.moe_inter_bytes;
            float* w2p_res = partial_res
                ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(g.d_moe_inter) + (size_t)tok_off * (size_t)I * 2u)
                : nullptr;
            pp_add(pp_res_plan_ms, tp);

            for (int cat = 0; cat < 4; ++cat) {
                if (ng_res[cat] <= 0) continue;
                auto tl = pp_now();
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_plan_groups_res + (size_t)cat * g.plan_cap_groups,
                    ng_res[cat], g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg_.clamp_scale, g.stream, false, false, cat_mt(cat, 1),
                    nullptr, nullptr, 0, 0, cat_mode(cat), 1,
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                pp_add(pp_res_launch_ms, tl);
                pp_res_groups += 0;
            }
            for (int cat = 0; cat < 4; ++cat) {
                if (ng_res[cat] <= 0) continue;
                auto tl = pp_now();
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_plan_groups_res + (size_t)cat * g.plan_cap_groups,
                    ng_res[cat], g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg_.clamp_scale, g.stream, false, false, cat_mt(cat, 2),
                    w2p_res, nullptr, 0, 0, cat_mode(cat), 2,
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                pp_add(pp_res_launch_ms, tl);
            }
            if (partial_res) {
                auto tl = pp_now();
                nc_mxfp4_w2_partial_reduce_external(
                    w2p_res, g.d_token_task_ids[2], K, g.d_latent_accum, T, L, g.stream);
                pp_add(pp_res_launch_ms, tl);
            }

            if (spill_on) {
                const int keep = m.tp_spill_keep;
                const int stage = std::max(1, m.tp_spill_stage);
                const size_t eb_total = m.eb.total();
                std::vector<int> sp_list;
                {
                    auto tsp = pp_now();
                    for (int idx = 0; idx < local_E; ++idx) {
                        if (m.tp_expert_slot[(size_t)idx] >= 0) continue;
                        const int c = g.h_plan_counts[idx];
                        if (c <= 0) continue;
                        m.tp_sel_spilled += (size_t)c;
                        sp_list.push_back(idx);
                    }
                    std::sort(sp_list.begin(), sp_list.end(), [&](int a, int c) {
                        const int ba = g.h_plan_counts[a], bc = g.h_plan_counts[c];
                        return ba != bc ? ba > bc : a < c;
                    });
                    pp_add(pp_spill_plan_ms, tsp);
                }
                if (!sp_list.empty()) {
                    const int half = std::max(1, stage / 2);
                    const int nb = (int)((sp_list.size() + (size_t)half - 1) / (size_t)half);
                    std::vector<int> batch_slot_map[2];
                    batch_slot_map[0].assign((size_t)half, 0);
                    batch_slot_map[1].assign((size_t)half, 0);
                    auto enqueue_prefetch = [&](int bi, int h) {
                        const int s0 = bi * half;
                        const int cn = std::min(half, (int)sp_list.size() - s0);
                        std::vector<char> used((size_t)half, 0);
                        for (int j = 0; j < cn; ++j) {
                            const int idx = sp_list[(size_t)(s0 + j)];
                            const int hs = m.tp_spill_slot[(size_t)idx];
                            int slot_rel = j;
                            if (prefill_stage_cache) {
                                int hit = -1;
                                for (int s = 0; s < half; ++s) {
                                    const int cs = h * half + s;
                                    if (!used[(size_t)s] && cs < (int)m.tp_prefill_stage_expert.size() &&
                                        m.tp_prefill_stage_expert[(size_t)cs] == idx) {
                                        hit = s; break;
                                    }
                                }
                                if (hit >= 0) {
                                    slot_rel = hit;
                                    m.tp_prefill_cache_hits++;
                                    m.tp_prefill_cache_bytes_saved += eb_total;
                                } else {
                                    for (int s = 0; s < half; ++s)
                                        if (!used[(size_t)s]) { slot_rel = s; break; }
                                    const int cs = h * half + slot_rel;
                                    if (cs < (int)m.tp_prefill_stage_expert.size())
                                        m.tp_prefill_stage_expert[(size_t)cs] = idx;
                                    (void)(cudaMemcpyAsync(m.gpu_slot_base(keep + cs, m.eb),
                                                           m.tp_host_spill + (size_t)hs * eb_total,
                                                           eb_total, cudaMemcpyHostToDevice, g.copy_stream));
                                    m.tp_h2d_calls++;
                                    m.tp_h2d_bytes += eb_total;
                                    m.tp_prefill_copies++;
                                }
                                if (hit >= 0) { /* copied above only on miss */ }
                            } else {
                                (void)(cudaMemcpyAsync(m.gpu_slot_base(keep + h * half + j, m.eb),
                                                       m.tp_host_spill + (size_t)hs * eb_total,
                                                       eb_total, cudaMemcpyHostToDevice, g.copy_stream));
                                m.tp_h2d_calls++;
                                m.tp_h2d_bytes += eb_total;
                                m.tp_prefill_copies++;
                            }
                            used[(size_t)slot_rel] = 1;
                            batch_slot_map[h][(size_t)j] = slot_rel;
                        }
                        (void)(cudaEventRecord(g.ev_spill_ready[h], g.copy_stream));
                    };
                    if (m.tp_timing_pending && m.ev_spill_copy_end && cudaEventQuery(m.ev_spill_copy_end) == cudaSuccess) {
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, m.ev_spill_copy_start, m.ev_spill_copy_end) == cudaSuccess) {
                            if (m.tp_prefill_span_active) m.tp_prefill_span_ms += (double)ms;
                            else m.tp_copy_ms += (double)ms;
                        }
                        if (!m.tp_prefill_span_active && m.ev_spill_wait_end && cudaEventQuery(m.ev_spill_wait_end) == cudaSuccess) {
                            float ws = 0.0f;
                            if (cudaEventElapsedTime(&ws, m.ev_spill_wait_start, m.ev_spill_wait_end) == cudaSuccess) m.tp_wait_ms += (double)ws;
                        }
                        m.tp_timing_pending = false;
                    }
                    {
                        auto tf = pp_now();
                        if (m.ev_spill_copy_start) (void)(cudaEventRecord(m.ev_spill_copy_start, g.copy_stream));
                        enqueue_prefetch(0, 0);
                        if (nb > 1) enqueue_prefetch(1, 1);
                        pp_add(pp_spill_prefetch_ms, tf);
                    }
                    for (int i = 0; i < nb; ++i) {
                        const int h = i & 1;
                        const int s0 = i * half;
                        const int cn = std::min(half, (int)sp_list.size() - s0);
                        int ng_b[4] = {0, 0, 0, 0};
                        int off = 0;
                        {
                            auto tsp = pp_now();
                            for (int j = 0; j < cn; ++j) {
                                const int idx = sp_list[(size_t)(s0 + j)];
                                const int c = g.h_plan_counts[idx];
                                off += c;
                                for (int o = 0; o < c; o += max_g) {
                                    const int cnt = std::min(max_g, c - o);
                                    ++ng_b[cat_of(cnt)];
                                }
                            }
                            int32_t* row = g.h_plan_batch_lists + (size_t)i * (size_t)g.plan_local_E;
                            int32_t* srow = g.h_plan_batch_slot_lists + (size_t)i * (size_t)g.plan_local_E;
                            for (int j = 0; j < cn; ++j) {
                                row[j] = sp_list[(size_t)(s0 + j)];
                                srow[j] = batch_slot_map[h][(size_t)j];
                            }
                            pp_add(pp_spill_plan_ms, tsp);
                            pp_spill_tasks += (size_t)off;
                            for (int c = 0; c < 4; ++c) pp_spill_groups += ng_b[c];
                        }
                        const bool partial_b = pref_w2_partials && off > 0 &&
                            (size_t)off * ((size_t)I * 2u + (size_t)L * 4u) <= g.moe_inter_bytes;
                        {
                            auto tu = pp_now();
                            if (i >= 2) cudaStreamWaitEvent(g.plan_stream, g.ev_spill_done[h], 0);
                            const int32_t* src_row = g.h_plan_batch_lists + (size_t)i * (size_t)g.plan_local_E;
                            const int32_t* slot_row = g.h_plan_batch_slot_lists + (size_t)i * (size_t)g.plan_local_E;
                            cudaMemcpyAsync(g.d_plan_batch_experts[h], src_row,
                                            (size_t)cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.plan_stream);
                            cudaMemcpyAsync(g.d_plan_batch_slots[h], slot_row,
                                            (size_t)cn * sizeof(int32_t), cudaMemcpyHostToDevice, g.plan_stream);
                            if (partial_b)
                                cudaMemsetAsync(g.d_token_task_ids[h], 0xFF, nslots * sizeof(int32_t), g.plan_stream);
                            nc_moe_plan_build_batch(
                                g.d_plan_counts, g.d_plan_offsets, g.d_plan_bucket_tok, g.d_plan_bucket_wt,
                                g.d_plan_batch_experts[h], g.d_plan_batch_slots[h], cn, keep + h * half,
                                m.d_expert_pool, eb_total, m.eb.w1_packed,
                                m.eb.w1_packed + m.eb.w1_scale,
                                m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                max_g, p5_mode, p5_tile128_min_count, adaptive_dispatch ? 1 : 0,
                                g.d_spill_tok[h], g.d_spill_wt[h],
                                g.d_plan_groups_spill[h], g.plan_cap_groups,
                                g.d_plan_bucket_to_task, g.plan_stream);
                            if (partial_b) {
                                nc_moe_plan_map_tokens_batch(
                                    g.d_topk_ids, g.d_plan_route_pos, g.d_plan_bucket_to_task,
                                    g.d_plan_batch_experts[h], cn, T, K, e0, local_E,
                                    g.d_token_task_ids[h], g.plan_stream);
                            }
                            cudaEventRecord(g.ev_plan_spill[h], g.plan_stream);
                            pp_add(pp_spill_upload_ms, tu);
                        }
                        float* w2p_b = partial_b
                            ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(g.d_moe_inter) + (size_t)off * (size_t)I * 2u)
                            : nullptr;
                        cudaStreamWaitEvent(g.stream, g.ev_plan_spill[h], 0);
                        cudaStreamWaitEvent(g.stream, g.ev_spill_ready[h], 0);
                        for (int cat = 0; cat < 4; ++cat) {
                            if (ng_b[cat] <= 0) continue;
                            auto tl = pp_now();
                            nc_mxfp4_experts_gpu_grouped(
                                g.d_latent_in, g.d_plan_groups_spill[h] + (size_t)cat * g.plan_cap_groups,
                                ng_b[cat], g.d_spill_tok[h], g.d_spill_wt[h], g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg_.clamp_scale, g.stream, false, false, cat_mt(cat, 1),
                                nullptr, nullptr, 0, 0, cat_mode(cat), 1,
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                            pp_add(pp_spill_launch_ms, tl);
                        }
                        for (int cat = 0; cat < 4; ++cat) {
                            if (ng_b[cat] <= 0) continue;
                            auto tl = pp_now();
                            nc_mxfp4_experts_gpu_grouped(
                                g.d_latent_in, g.d_plan_groups_spill[h] + (size_t)cat * g.plan_cap_groups,
                                ng_b[cat], g.d_spill_tok[h], g.d_spill_wt[h], g.d_moe_inter, g.d_latent_accum,
                                L, I, cfg_.clamp_scale, g.stream, false, false, cat_mt(cat, 2),
                                w2p_b, nullptr, 0, 0, cat_mode(cat), 2,
                                m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                            pp_add(pp_spill_launch_ms, tl);
                        }
                        if (partial_b) {
                            auto tl = pp_now();
                            nc_mxfp4_w2_partial_reduce_external(
                                w2p_b, g.d_token_task_ids[h], K, g.d_latent_accum, T, L, g.stream);
                            pp_add(pp_spill_launch_ms, tl);
                        }
                        cudaEventRecord(g.ev_spill_done[h], g.stream);
                        m.tp_prefill_batches++;
                        if (i + 2 < nb) {
                            auto tf = pp_now();
                            cudaStreamWaitEvent(g.copy_stream, g.ev_spill_done[h], 0);
                            enqueue_prefetch(i + 2, h);
                            pp_add(pp_spill_prefetch_ms, tf);
                        }
                    }
                    if (m.ev_spill_copy_end) {
                        (void)(cudaEventRecord(m.ev_spill_copy_end, g.copy_stream));
                        m.tp_timing_pending = true;
                        m.tp_prefill_span_active = 1;
                    }
                }
                std::fill(m.tp_stage_expert.begin(), m.tp_stage_expert.end(), -1);
                m.tp_stage_next = 0;
            }
            cudaEventRecord(g.ev_plan_reuse, g.stream);
            g.plan_inflight = true;
        }
    } else {
    auto& g0 = impl_->gpus[0];
    cudaSetDevice(g0.dev_id);
    {
        auto tw = pp_now();
        if (nc_validate_deterministic()) {
            // Validation mode: wait for the router stream so the top-k id/weight D2H copies are
            // definitely complete (the same event is recorded before and after the copies).
            (void)cudaStreamSynchronize(g0.stream);
        } else {
            cudaEventSynchronize(g0.ev_router);
        }
        pp_add(pp_wait_ms, tw);
    }

    {
        auto tc = pp_now();
        for (int e = 0; e < E; ++e) impl_->gpu_buckets[(size_t)e].clear();
        pp_add(pp_clear_ms, tc);
    }
    {
        auto tb = pp_now();
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = g0.h_topk_ids[t * K + k];
                if (e >= 0 && e < E) {
                    impl_->gpu_buckets[(size_t)e].push_back({t, g0.h_topk_wts[t * K + k]});
                    stats_.total_expert_lookups++;
                    stats_.vram_expert_hits++;
                }
            }
        }
        pp_add(pp_bucket_ms, tb);
    }

    // Small T=128 groups average ~2.5 tokens; the scalar grouped kernel is faster there.
    const bool gfx11_mxfp4_wmma = !nc_validate_deterministic() && nc_mxfp4_gfx11_wmma_available() && T >= 192;
    const int wmma_mtiles = gfx11_mxfp4_wmma ? ((T >= 1024) ? 8 : ((T > 256) ? 4 : 1)) : 0;
    const size_t max_g = gfx11_mxfp4_wmma
        ? (size_t)(wmma_mtiles * 16)
        : ((T >= 32 && nc_wmma_tc_ok(g0.sm_version)) ? 64u : 8u);
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = is_mtp ? impl_->tp_mtp[(size_t)r].moe : impl_->tp_blocks[(size_t)r][(size_t)b].moe;
        const int e0 = impl_->tp_exp_start[(size_t)r];
        const int e1 = impl_->tp_exp_end[(size_t)r];
        const int local_E = e1 - e0;
        int rank_mode = 0;
        int rank_mtiles = wmma_mtiles;
        size_t rank_max_g = max_g;
        if (gfx11_mxfp4_wmma && p5_mode > 0) {
            const bool dims64 = (L % 64) == 0 && (I % 64) == 0;
            const bool dims128 = dims64 && (L % 128) == 0 && (I % 128) == 0;
            if (p5_mode >= 3) {
                int max_bucket = 0;
                for (int idx = 0; idx < local_E; ++idx) {
                    const size_t bs = impl_->gpu_buckets[(size_t)(e0 + idx)].size();
                    if ((int)bs > max_bucket) max_bucket = (int)bs;
                }
                if (dims128 && max_bucket >= p5_tile128_min_count) {
                    rank_mode = p5_mode;
                    rank_mtiles = 8;
                    rank_max_g = 128;
                }
            } else if (dims64) {
                rank_mode = p5_mode;
            }
            static int p5_logged_rank[2] = {-1, -1};
            if (r >= 0 && r < 2 && p5_logged_rank[r] != rank_mode) {
                std::fprintf(stderr, "[nc-tp][prefill] rank %d expert kernel=%s groups_max=%zu mtiles=%d\n",
                             r, rank_mode == 0 ? "bf16_reference" : (rank_mode >= 3 ? "fp16_tile128" : "fp16_tile64"),
                             rank_max_g, rank_mtiles);
                p5_logged_rank[r] = rank_mode;
            }
        }

        cudaSetDevice(g.dev_id);
        {
            auto tp = pp_now();
            if (g.h2d_groups_pending) {
                cudaEventSynchronize(g.ev_h2d_groups);
                g.h2d_groups_pending = false;
            }
            cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * (size_t)L * sizeof(float), g.stream);
            pp_add(pp_prep_ms, tp);
        }
        if (nc_validate_deterministic()) {
            std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
            // Slow validation path: every local expert is visited in ascending expert-ID order,
            // one group at a time, and the W2 accumulator is a plain ordered add (no atomicAdd).
            // Resident and host-spilled experts therefore use identical arithmetic order.
            const size_t eb_total = m.eb.total();
            int ng = 0, toff = 0;
            for (int idx = 0; idx < local_E; ++idx) {
                const auto& bk = impl_->gpu_buckets[(size_t)(e0 + idx)];
                if (bk.empty()) continue;
                int slot = idx;
                if (m.tp_spill_count > 0) {
                    if ((size_t)idx < m.tp_route_counts.size()) m.tp_route_counts[(size_t)idx] += bk.size();
                    if (m.tp_expert_slot[(size_t)idx] >= 0) {
                        slot = m.tp_expert_slot[(size_t)idx];
                        m.tp_sel_resident += bk.size();
                    } else if (m.tp_phase_decode_resident) {
                        const int hs = m.tp_spill_slot[(size_t)idx];
                        bool cold_resident = false;
                        int cold_gpu_slot = -1;
                        if (m.tp_phase_policy_enabled && m.tp_online_policy) {
                            if (m.tp_online_policy->is_resident(0, hs)) {
                                const int sl = m.tp_online_policy->slot_of(0, hs);
                                if (sl >= 0) {
                                    cold_resident = true;
                                    cold_gpu_slot = m.tp_spill_keep + sl;
                                }
                            }
                        } else if (hs < m.tp_phase_resident_cold) {
                            cold_resident = true;
                            cold_gpu_slot = m.tp_spill_keep + hs;
                        }
                        if (cold_resident) {
                            // Reloaded cold expert is resident at its mapped GPU cold slot.
                            slot = cold_gpu_slot;
                            m.tp_sel_resident += bk.size();
                        } else {
                            // Validation-only ordered GPU path for the low-heat mapped-host tail:
                            // stage into the dedicated mapped scratch slot (never shown to the
                            // decode fast path). Arithmetic order stays ascending expert ID.
                            slot = m.tp_phase_scratch_slot;
                            (void)cudaMemcpyAsync(m.gpu_slot_base(slot, m.eb),
                                                  m.tp_host_spill + (size_t)hs * eb_total,
                                                  eb_total, cudaMemcpyHostToDevice, g.stream);
                            m.tp_h2d_calls++;
                            m.tp_h2d_bytes += eb_total;
                            m.tp_sel_spilled += bk.size();
                        }
                    } else {
                        // Stage each spilled expert into the first spill slot; stream order
                        // guarantees the next weight copy runs after this expert's compute.
                        slot = m.tp_spill_keep;
                        const int hs = m.tp_spill_slot[(size_t)idx];
                        (void)cudaMemcpyAsync(m.gpu_slot_base(slot, m.eb),
                                              m.tp_host_spill + (size_t)hs * eb_total,
                                              eb_total, cudaMemcpyHostToDevice, g.stream);
                        m.tp_h2d_calls++;
                        m.tp_h2d_bytes += eb_total;
                        m.tp_sel_spilled += bk.size();
                    }
                }
                for (size_t off = 0; off < bk.size(); off += 8u) {
                    const int cnt = (int)std::min<size_t>(8u, bk.size() - off);
                    GpuExpertGroup& grp = g.h_groups[ng];
                    grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                    grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                    grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                    grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                    // The grouped kernels index group_tok_ids[grp.tok_offset + m]; the
                    // descriptor/task pointers are already sliced at `toff`, so keep the
                    // intra-group offset local (0..cnt-1) to avoid double-offsetting.
                    grp.tok_offset = 0;
                    grp.count      = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        g.h_task_tok[toff + j] = bk[off + (size_t)j].first;
                        g.h_task_wt[toff + j]  = bk[off + (size_t)j].second;
                    }
                    (void)cudaMemcpyAsync(g.d_groups + ng, g.h_groups + ng,
                                          sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    (void)cudaMemcpyAsync(g.d_task_tok + toff, g.h_task_tok + toff,
                                          (size_t)cnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    (void)cudaMemcpyAsync(g.d_task_wt + toff, g.h_task_wt + toff,
                                          (size_t)cnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_groups + ng, 1, g.d_task_tok + toff, g.d_task_wt + toff,
                        g.d_moe_inter, g.d_latent_accum, L, I, cfg_.clamp_scale,
                        g.stream, false, true, 0, nullptr, nullptr, 0, 0, 0, 3,
                        m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                    toff += cnt;
                    ng++;
                }
            }
            // Slow validation mode: wait for this layer's pinned descriptor/task copies to
            // finish before the host reuses g.h_groups / h_task_* for the next layer.
            (void)cudaStreamSynchronize(g.stream);
            continue;
        }
        int n_groups = 0, tok_off = 0;
        {
            auto tplan = pp_now();
            for (int idx = 0; idx < local_E; ++idx) {
                const int slot = m.tp_spill_count > 0 ? m.tp_expert_slot[(size_t)idx] : idx;
                if (slot < 0) continue;
                const auto& bk = impl_->gpu_buckets[(size_t)(e0 + idx)];
                if (bk.empty()) continue;
                if (m.tp_spill_count > 0) m.tp_sel_resident += bk.size();
                if ((size_t)idx < m.tp_route_counts.size()) m.tp_route_counts[(size_t)idx] += bk.size();
                for (size_t off = 0; off < bk.size(); off += rank_max_g) {
                    const int cnt = (int)std::min(rank_max_g, bk.size() - off);
                    GpuExpertGroup& grp = g.h_groups[n_groups++];
                    grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                    grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                    grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                    grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                    grp.tok_offset = tok_off;
                    grp.count      = cnt;
                    for (int j = 0; j < cnt; ++j) {
                        g.h_task_tok[tok_off + j] = bk[off + (size_t)j].first;
                        g.h_task_wt[tok_off + j]  = bk[off + (size_t)j].second;
                    }
                    tok_off += cnt;
                }
            }
            pp_add(pp_res_plan_ms, tplan);
        }
        pp_res_tasks += (size_t)tok_off;
        pp_res_groups += n_groups;
        if (n_groups > 0) {
            // Optional private W2 rows use the unused tail of the inter buffer:
            // task rows occupy tok_off*I*2 bytes, partial rows need tok_off*L*4.
            float* w2_partials = nullptr;
            if (pref_w2_partials && tok_off > 0 && (size_t)tok_off * (size_t)I * 2u + (size_t)tok_off * (size_t)L * 4u <= g.moe_inter_bytes) {
                auto tu = pp_now();
                const size_t inter_bytes = (size_t)tok_off * (size_t)I * 2u;
                w2_partials = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(g.d_moe_inter) + inter_bytes);
                const size_t nslots = (size_t)T * (size_t)K;
                std::fill(g.h_token_task_ids[2], g.h_token_task_ids[2] + nslots, (int32_t)-1);
                for (int task = 0; task < tok_off; ++task) {
                    const int t = g.h_task_tok[task];
                    int32_t* slots = g.h_token_task_ids[2] + (size_t)t * (size_t)K;
                    int s = 0;
                    while (s < K && slots[s] >= 0) ++s;
                    if (s < K) slots[s] = task;
                }
                cudaMemcpyAsync(g.d_token_task_ids[2], g.h_token_task_ids[2], nslots * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                pp_add(pp_res_upload_ms, tu);
                pp_upload_calls++;
                pp_upload_bytes += nslots * sizeof(int32_t);
            }
            {
                auto tu = pp_now();
                cudaMemcpyAsync(g.d_groups,   g.h_groups,   (size_t)n_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off  * sizeof(int32_t),        cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_wt,  g.h_task_wt,  (size_t)tok_off  * sizeof(float),          cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.ev_h2d_groups, g.stream);
                pp_add(pp_res_upload_ms, tu);
                pp_upload_calls += 3;
                pp_upload_bytes += (size_t)n_groups * sizeof(GpuExpertGroup) +
                                   (size_t)tok_off * (sizeof(int32_t) + sizeof(float));
            }
            g.h2d_groups_pending = true;
            {
                auto tl = pp_now();
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_groups, n_groups, g.d_task_tok, g.d_task_wt,
                    g.d_moe_inter, g.d_latent_accum, L, I, cfg_.clamp_scale,
                    g.stream, nc_wmma_tc_ok(g.sm_version), false, rank_mtiles,
                    w2_partials, w2_partials ? g.d_token_task_ids[2] : nullptr, K, T, rank_mode, 3,
                    m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                pp_add(pp_res_launch_ms, tl);
            }
        }
        if (m.tp_spill_count > 0) {
            const size_t eb_total = m.eb.total();
            const int stage = std::max(1, m.tp_spill_stage);
            std::vector<int> sp_list;
            {
                auto tsp = pp_now();
                for (int idx = 0; idx < local_E; ++idx) {
                    if (m.tp_expert_slot[(size_t)idx] >= 0) continue;
                    const auto& bk = impl_->gpu_buckets[(size_t)(e0 + idx)];
                    if (bk.empty()) continue;
                    m.tp_route_counts[(size_t)idx] += bk.size();
                    m.tp_sel_spilled += bk.size();
                    sp_list.push_back(idx);
                }
                pp_add(pp_spill_plan_ms, tsp);
            }
            if (!sp_list.empty()) {
                // Prefetch hottest-by-token-count spilled experts first; ring is split into
                // two halves, each with `half` exclusive VRAM staging slots (double buffering).
                {
                    auto tsp = pp_now();
                    std::sort(sp_list.begin(), sp_list.end(), [&](int a, int c) {
                        const size_t ba = impl_->gpu_buckets[(size_t)(e0 + a)].size();
                        const size_t bc = impl_->gpu_buckets[(size_t)(e0 + c)].size();
                        return ba != bc ? ba > bc : a < c;
                    });
                    pp_add(pp_spill_plan_ms, tsp);
                }
                const int half = std::max(1, stage / 2);
                const int nb = (int)((sp_list.size() + (size_t)half - 1) / (size_t)half);
                auto enqueue_prefetch = [&](int bi, int h) {
                    const int s0 = bi * half;
                    const int cn = std::min(half, (int)sp_list.size() - s0);
                    for (int j = 0; j < cn; ++j) {
                        const int idx = sp_list[(size_t)(s0 + j)];
                        const int hs = m.tp_spill_slot[(size_t)idx];
                        const int cache_slot = h * half + j;
                        const int dst_slot = m.tp_spill_keep + cache_slot;
                        if (prefill_stage_cache &&
                            cache_slot < (int)m.tp_prefill_stage_expert.size() &&
                            m.tp_prefill_stage_expert[(size_t)cache_slot] == idx) {
                            m.tp_prefill_cache_hits++;
                            m.tp_prefill_cache_bytes_saved += eb_total;
                        } else {
                            (void)(cudaMemcpyAsync(m.gpu_slot_base(dst_slot, m.eb),
                                                          m.tp_host_spill + (size_t)hs * eb_total,
                                                          eb_total, cudaMemcpyHostToDevice, g.copy_stream));
                            m.tp_h2d_calls++;
                            m.tp_h2d_bytes += eb_total;
                            m.tp_prefill_copies++;
                            if (prefill_stage_cache && cache_slot < (int)m.tp_prefill_stage_expert.size())
                                m.tp_prefill_stage_expert[(size_t)cache_slot] = idx;
                        }
                    }
                    (void)(cudaEventRecord(g.ev_spill_ready[h], g.copy_stream));
                };
                auto build_desc = [&](int bi, int h, int& out_ng, int& out_off) {
                    const int s0 = bi * half;
                    const int cn = std::min(half, (int)sp_list.size() - s0);
                    int ng = 0, off = 0;
                    for (int j = 0; j < cn; ++j) {
                        const int idx = sp_list[(size_t)(s0 + j)];
                        const int slot = m.tp_spill_keep + h * half + j;
                        const auto& bk = impl_->gpu_buckets[(size_t)(e0 + idx)];
                        for (size_t o = 0; o < bk.size(); o += rank_max_g) {
                            const int cnt = (int)std::min(rank_max_g, bk.size() - o);
                            GpuExpertGroup& grp = g.h_spill_groups[h][ng++];
                            grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                            grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                            grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                            grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                            grp.tok_offset = off;
                            grp.count      = cnt;
                            for (int q = 0; q < cnt; ++q) {
                                g.h_spill_tok[h][off + q] = bk[o + (size_t)q].first;
                                g.h_spill_wt[h][off + q]  = bk[o + (size_t)q].second;
                            }
                            off += cnt;
                        }
                    }
                    out_ng = ng;
                    out_off = off;
                };
                if (m.tp_timing_pending && m.ev_spill_copy_end && cudaEventQuery(m.ev_spill_copy_end) == cudaSuccess) {
                    float ms = 0.0f;
                    if (cudaEventElapsedTime(&ms, m.ev_spill_copy_start, m.ev_spill_copy_end) == cudaSuccess) {
                        if (m.tp_prefill_span_active) m.tp_prefill_span_ms += (double)ms;
                        else m.tp_copy_ms += (double)ms;
                    }
                    if (!m.tp_prefill_span_active && m.ev_spill_wait_end && cudaEventQuery(m.ev_spill_wait_end) == cudaSuccess) {
                        float ws = 0.0f;
                        if (cudaEventElapsedTime(&ws, m.ev_spill_wait_start, m.ev_spill_wait_end) == cudaSuccess) m.tp_wait_ms += (double)ws;
                    }
                    m.tp_timing_pending = false;
                }
                {
                    auto tf = pp_now();
                    if (m.ev_spill_copy_start) (void)(cudaEventRecord(m.ev_spill_copy_start, g.copy_stream));
                    enqueue_prefetch(0, 0);
                    if (nb > 1) enqueue_prefetch(1, 1);
                    pp_add(pp_spill_prefetch_ms, tf);
                }
                for (int i = 0; i < nb; ++i) {
                    const int h = i & 1;
                    {
                        auto ts = pp_now();
                        if (i >= 2) (void)(cudaEventSynchronize(g.ev_spill_desc[h]));
                        pp_add(pp_spill_sync_ms, ts);
                    }
                    int ng = 0, off = 0;
                    {
                        auto tsp = pp_now();
                        build_desc(i, h, ng, off);
                        pp_add(pp_spill_plan_ms, tsp);
                    }
                    pp_spill_tasks += (size_t)off;
                    pp_spill_groups += ng;
                    float* w2_partials = nullptr;
                    if (pref_w2_partials && off > 0 && (size_t)off * (size_t)I * 2u + (size_t)off * (size_t)L * 4u <= g.moe_inter_bytes) {
                        auto tu = pp_now();
                        const size_t inter_bytes = (size_t)off * (size_t)I * 2u;
                        w2_partials = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(g.d_moe_inter) + inter_bytes);
                        const size_t nslots = (size_t)T * (size_t)K;
                        std::fill(g.h_token_task_ids[h], g.h_token_task_ids[h] + nslots, (int32_t)-1);
                        for (int task = 0; task < off; ++task) {
                            const int t = g.h_spill_tok[h][task];
                            int32_t* slots = g.h_token_task_ids[h] + (size_t)t * (size_t)K;
                            int s = 0;
                            while (s < K && slots[s] >= 0) ++s;
                            if (s < K) slots[s] = task;
                        }
                        (void)(cudaMemcpyAsync(g.d_token_task_ids[h], g.h_token_task_ids[h], nslots * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
                        pp_add(pp_spill_upload_ms, tu);
                        pp_upload_calls++;
                        pp_upload_bytes += nslots * sizeof(int32_t);
                    }
                    {
                        auto tu = pp_now();
                        (void)(cudaMemcpyAsync(g.d_spill_groups[h], g.h_spill_groups[h], (size_t)ng * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream));
                        (void)(cudaMemcpyAsync(g.d_spill_tok[h], g.h_spill_tok[h], (size_t)off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream));
                        (void)(cudaMemcpyAsync(g.d_spill_wt[h], g.h_spill_wt[h], (size_t)off * sizeof(float), cudaMemcpyHostToDevice, g.stream));
                        (void)(cudaEventRecord(g.ev_spill_desc[h], g.stream));
                        pp_add(pp_spill_upload_ms, tu);
                        pp_upload_calls += 3;
                        pp_upload_bytes += (size_t)ng * sizeof(GpuExpertGroup) +
                                           (size_t)off * (sizeof(int32_t) + sizeof(float));
                    }
                    {
                        auto tl = pp_now();
                        (void)(cudaStreamWaitEvent(g.stream, g.ev_spill_ready[h], 0));
                        nc_mxfp4_experts_gpu_grouped(
                            g.d_latent_in, g.d_spill_groups[h], ng, g.d_spill_tok[h], g.d_spill_wt[h],
                            g.d_moe_inter, g.d_latent_accum, L, I, cfg_.clamp_scale,
                            g.stream, false, false, rank_mtiles,
                            w2_partials, w2_partials ? g.d_token_task_ids[h] : nullptr, K, T, rank_mode, 3,
                            m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                        (void)(cudaEventRecord(g.ev_spill_done[h], g.stream));
                        pp_add(pp_spill_launch_ms, tl);
                    }
                    m.tp_prefill_batches++;
                    if (i + 2 < nb) {
                        auto tf = pp_now();
                        (void)(cudaStreamWaitEvent(g.copy_stream, g.ev_spill_done[h], 0));
                        enqueue_prefetch(i + 2, h);
                        pp_add(pp_spill_prefetch_ms, tf);
                    }
                }
                if (m.ev_spill_copy_end) {
                    (void)(cudaEventRecord(m.ev_spill_copy_end, g.copy_stream));
                    m.tp_timing_pending = true;
                    m.tp_prefill_span_active = 1;
                }
            }
            std::fill(m.tp_stage_expert.begin(), m.tp_stage_expert.end(), -1);
            m.tp_stage_next = 0;
        }
    }
    }
    if (plan_prof) {
        const double pp_total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - pp_start).count();
        std::fprintf(stderr,
            "[nc-tp][plan] b=%d T=%d total_ms=%.3f wait=%.3f plan_gpu=%.3f clear=%.3f bucket=%.3f prep=%.3f "
            "res_plan=%.3f res_upload=%.3f res_launch=%.3f spill_plan=%.3f spill_prefetch=%.3f "
            "spill_sync=%.3f spill_upload=%.3f spill_launch=%.3f res_groups=%d res_tasks=%zu "
            "spill_groups=%d spill_tasks=%zu upload_calls=%d upload_bytes=%zu\n",
            b, T, pp_total_ms, pp_wait_ms, pp_plan_gpu_ms, pp_clear_ms, pp_bucket_ms, pp_prep_ms,
            pp_res_plan_ms, pp_res_upload_ms, pp_res_launch_ms, pp_spill_plan_ms,
            pp_spill_prefetch_ms, pp_spill_sync_ms, pp_spill_upload_ms, pp_spill_launch_ms,
            pp_res_groups, pp_res_tasks, pp_spill_groups, pp_spill_tasks,
            pp_upload_calls, pp_upload_bytes);
    }
}

// ---- Batched MTP forward across all TP ranks (T=1 drafting in CUDA graph, or T>=1 prefill KV catchup!) ----
bool NcEngine::tp_run_mtp_batch(const int* tok_ids, int prev_h_mode, int T,
                                bool run_draft_argmax, int* out_pred_id,
                                bool is_speculative_draft, std::string& err,
                                int prev_h_row_offset) {
    if (T <= 0) return true;
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    const int l_sh_I = impl_->tp_local_sh_I;
    const int l_V    = impl_->tp_local_V;
    const int mtp_pos = impl_->mtp.pos;
    const bool has_sc = (impl_->tp_mtp[0].moe.shortcut_pre_norm != nullptr) && cfg_.mtp_shortcut_moe;

    impl_->prefix_kv.on_mtp_write(mtp_pos, tok_ids, T, is_speculative_draft, impl_->checkpoints);
    const int pslot = impl_->pos_ring_cur;
    const int emb_slots = (opts_.max_chunk >= 48) ? 8 : ((opts_.max_chunk >= 24) ? 4 : 1);
    uint16_t* emb_dst = (T <= 6 && emb_slots > 1)
        ? (impl_->h_emb_stage + (size_t)(pslot & (emb_slots - 1)) * 6u * (size_t)H)
        : impl_->h_emb_stage;
    impl_->stage_token_embeddings(tok_ids, T, H, cfg_.vocab_size, emb_dst);

    // Phase 11.12: opt-in draft segment graphs independent of --cuda-graph,
    // including EAGLE-3 three-tap drafts (prev_h_mode 3 reads d_fused_h rows).
    static const bool draft_seg_graph_env = [] {
        const char* e = std::getenv("STRATA_NC_DRAFT_SEG_GRAPH");
        return e && *e && std::atoi(e) != 0;
    }();
    static const int draft_tp_mode_env = [] {
        const char* e = std::getenv("STRATA_NC_DRAFT_TP");
        return e ? std::atoi(e) : 0;
    }();
    const bool draft_graph_eligible = TP == 2 &&
        !impl_->tp_mtp[0].cache.host_kv && !impl_->tp_mtp[1].cache.host_kv;
    // With --cuda-graph the historical behavior is preserved exactly: segment
    // graphs only for non-fused drafts. The opt-in env additionally enables
    // fused drafts. Cache-only KV catch-up calls keep the eager path because
    // the captured graph would run the full expert/head body.
    const bool draft_graph_use = impl_->seg_graphs_on
        ? !impl_->tp_mtp[0].has_fuse
        : (draft_seg_graph_env && draft_graph_eligible);
    const bool draft_graph_cache_only = !run_draft_argmax && draft_graph_eligible &&
                                        (draft_tp_mode_env & 1);
    // Fast path: T <= 5 MTP draft / catchup inside ONE Whole-Step CUDA Graph per GPU!
    if (T <= 5 && draft_graph_use && prev_h_row_offset <= 5 && !draft_graph_cache_only) {
        const bool is_sparse = !nc_dsa_dense_forced() && (mtp_pos + T > cfg_.dsa_topk);
        const int seq_bucket = is_sparse ? std::min(opts_.max_ctx, ((mtp_pos + T + 4095) / 4096) * 4096) : 0;
        const uint64_t key = (2ULL << 60)
                           | ((uint64_t)prev_h_mode << 0)
                           | ((uint64_t)(run_draft_argmax ? 1 : 0) << 3)
                           | ((uint64_t)(is_sparse ? 1 : 0) << 4)
                           | ((uint64_t)T << 5)
                           | ((uint64_t)prev_h_row_offset << 8)
                           | ((uint64_t)(seq_bucket >> 12) << 16);

        bool need_capture = (impl_->gpus[0].seg_graphs.find(key) == impl_->gpus[0].seg_graphs.end());
        if (need_capture) {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                auto& m = impl_->tp_mtp[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                const __nv_bfloat16* prev_h = (prev_h_mode == 0) ? g.d_saved_last_h
                                            : ((prev_h_mode == 1) ? (g.d_final_h + (size_t)prev_h_row_offset * H)
                                            : ((prev_h_mode == 3) ? (g.d_fused_h + (size_t)prev_h_row_offset * H)
                                                                   : g.d_mtp_x));
                nc_rmsnorm_bf16(g.d_emb_in, m.norm_e, g.d_normed, T, H, cfg_.norm_eps, g.stream);
                nc_rmsnorm_bf16(prev_h, m.norm_h, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
                nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, g.stream);
                nc_linear(g.cublas, g.d_mtp_concat, m.linear, g.d_mtp_x, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t)T * H * 2u, cudaMemcpyDeviceToDevice, g.stream);
                nc_rmsnorm_bf16(g.d_mtp_x, m.attn_norm, g.d_normed, T, H, cfg_.norm_eps, g.stream);
                if (has_sc) {
                    nc_rmsnorm_bf16(g.d_mtp_res, m.moe.shortcut_pre_norm, g.d_shortcut, T, H, cfg_.norm_eps, g.stream);
                    impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_shortcut, T, nullptr);
                }
                tp_enqueue_dsa_rank(r, 0, true, g.d_normed, g.d_mixer_out, 0, T, g.d_mtp_pos, is_sparse, seq_bucket);
                impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
                nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t)T * H, g.stream);
                nc_rmsnorm_bf16(g.d_mtp_res, m.ffn_norm, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
                if (!has_sc) impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_ffn_in, T, nullptr);
                nc_linear(g.cublas, g.d_ffn_in, m.moe.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
                nc_linear(g.cublas, g.d_shared_inter, m.moe.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                const size_t eb_total = m.moe.eb.total(), off_s1 = m.moe.eb.w1_packed, off_w2 = off_s1 + m.moe.eb.w1_scale, off_s2 = off_w2 + m.moe.eb.w2_packed;
                if (T == 1) {
                    nc_mxfp4_experts_gpu_direct_t1(
                        g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                        g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                        E, K, L, I, cfg_.clamp_scale, g.stream,
                        impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                        nullptr, nullptr, nullptr, g.d_expert_partials, nc_direct_w2_deterministic(),
                        m.moe.w2_layout == ExpertW2Layout::ColumnCell128x32);
                } else {
                    nc_mxfp4_experts_gpu_direct_small(
                        g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                        g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                        g.d_moe_inter, g.d_latent_accum, T, E, K, L, I, cfg_.clamp_scale, g.stream,
                        impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                        m.moe.w2_layout == ExpertW2Layout::ColumnCell128x32);
                }
                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
                nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
                nc_linear(g.cublas, g.d_latent_normed, m.moe.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t)T * H, g.stream);
                nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t)T * H, g.stream);
                if (run_draft_argmax) {
                    nc_rmsnorm_bf16(g.d_mtp_res + (size_t)(T - 1) * H, m.final_norm, g.d_final_h, 1, H, cfg_.norm_eps, g.stream);
                    if (g.draft_head_mode == 4 && g.d_draft_head_q != nullptr) {
                        nc_draft_head_q4_gemv_f32(g.d_final_h, g.d_draft_head_q, g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
                    } else if (g.draft_head_mode == 8 && g.d_draft_head_q != nullptr) {
                        nc_draft_head_q8_gemv_f32(g.d_final_h, reinterpret_cast<const int8_t*>(g.d_draft_head_q), g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
                    } else {
                        nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream,
                                  g.mapped_draft_id, g.mapped_draft_val);
                }
                NC_CUDA_CHECK(cudaStreamEndCapture(g.stream, &graph));
                NC_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
                cudaGraphDestroy(graph);
                g.seg_graphs.emplace(key, exec);
            }
        }

        impl_->pos_ring_cur = (pslot + 1) & 31;
        impl_->h_pos_ring[pslot] = mtp_pos;

        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            cudaError_t ce = cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)T * H * 2u, cudaMemcpyHostToDevice, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.d_mtp_pos, impl_->h_pos_ring + pslot, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
            if (ce == cudaSuccess) ce = cudaGraphLaunch(g.seg_graphs[key], g.stream);
            if (ce == cudaSuccess && run_draft_argmax && !g.mapped_draft_id) {
                ce = cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            }
            r_errs[r] = ce;
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
        impl_->mtp.pos += T;
        for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
        stats_.total_expert_lookups += (uint64_t)T * (uint64_t)K;
        stats_.vram_expert_hits     += (uint64_t)T * (uint64_t)K;

        if (run_draft_argmax && out_pred_id) {
            impl_->tp_pool.run([&](int r) {
                r_errs[r] = cudaStreamSynchronize(impl_->gpus[(size_t)r].stream);
            });
            int best_id = 0;
            float best_val = -1e38f;
            for (int r = 0; r < TP; ++r) {
                NC_CUDA_CHECK(r_errs[r]);
                auto& g = impl_->gpus[(size_t)r];
                if (g.h_argmax_val[0] > best_val) {
                    best_val = g.h_argmax_val[0];
                    best_id  = r * l_V + g.h_argmax_id[0];
                }
            }
            *out_pred_id = best_id;
        }
        return true;
    }

    // Eager / batched path (prefill KV catchup T >= 1 or non-graph drafting)
    cudaStream_t streams[4] = {};
    __nv_bfloat16* mix_ptrs[4] = {};
    __nv_bfloat16* sh_ptrs[4] = {};
    float* lat_ptrs[4] = {};
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        streams[r]  = g.stream;
        mix_ptrs[r] = g.d_mixer_out;
        sh_ptrs[r]  = g.d_shared_out;
        lat_ptrs[r] = g.d_latent_accum;
    }
    const bool use_fast_ar = (T <= 16) && (NcTpAllReduce::packed_fast_bytes((int64_t)T * L, (int64_t)T * H) <= NcTpAllReduce::FAST_MAX_BYTES);
    const bool direct_moe  = (T <= 6);

    // Keep host-paged KV, graph capture, and other TP sizes on the general path.
    const bool eligible = TP == 2 && !impl_->seg_graphs_on &&
                          !impl_->tp_mtp[0].cache.host_kv && !impl_->tp_mtp[1].cache.host_kv;
    const bool cache_only = eligible && !run_draft_argmax && (draft_tp_mode_env & 1);
    const bool parallel = eligible && T == 1 && use_fast_ar && (draft_tp_mode_env & 2);

    auto enqueue_attention = [&](int r) -> cudaError_t {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        const size_t row = (size_t)prev_h_row_offset * H;
        const __nv_bfloat16* prev_h = prev_h_mode == 0 ? g.d_saved_last_h :
                                      prev_h_mode == 1 ? g.d_final_h + row :
                                      prev_h_mode == 3 ? g.d_fused_h + row : g.d_mtp_x;
        cudaError_t ce = cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)T * H * 2u, cudaMemcpyHostToDevice, g.stream);
        if (ce != cudaSuccess) return ce;
        if (!run_draft_argmax) {
            ce = cudaEventRecord(g.ev_mtp_emb_read, g.stream);
            if (ce != cudaSuccess) return ce;
        }
        nc_rmsnorm_bf16(g.d_emb_in, m.norm_e, g.d_normed, T, H, cfg_.norm_eps, g.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
        nc_concat_bf16(g.d_normed, g.d_ffn_in, g.d_mtp_concat, T, H, g.stream);
        nc_linear(g.cublas, g.d_mtp_concat, m.linear, g.d_mtp_x, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        if (!cache_only) {
            ce = cudaMemcpyAsync(g.d_mtp_res, g.d_mtp_x, (size_t)T * H * 2u, cudaMemcpyDeviceToDevice, g.stream);
            if (ce != cudaSuccess) return ce;
        }
        nc_rmsnorm_bf16(g.d_mtp_x, m.attn_norm, g.d_normed, T, H, cfg_.norm_eps, g.stream);
        if (has_sc && !cache_only) {
            nc_rmsnorm_bf16(g.d_mtp_res, m.moe.shortcut_pre_norm, g.d_shortcut, T, H, cfg_.norm_eps, g.stream);
            impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_shortcut, T, nullptr);
            if (!direct_moe) {
                if (nc_moe_gpu_plan_enabled(T, L, I)) {
                    cudaEventRecord(g.ev_plan_start, g.stream);
                } else if (r == 0) {
                    cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                    cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                    cudaEventRecord(g.ev_router, g.stream);
                }
            }
        }
        tp_enqueue_dsa_rank(r, 0, true, g.d_normed, g.d_mixer_out, mtp_pos, T, nullptr, false, 0, nullptr, false, cache_only);
        if (cache_only) return cudaSuccess;
        if (use_fast_ar) impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)T * H, g.stream);
        return cudaSuccess;
    };

    auto enqueue_experts = [&](int r) -> cudaError_t {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        nc_add_bf16(g.d_mtp_res, g.d_mixer_out, g.d_mtp_res, (int64_t)T * H, g.stream);
        nc_rmsnorm_bf16(g.d_mtp_res, m.ffn_norm, g.d_ffn_in, T, H, cfg_.norm_eps, g.stream);
        if (!has_sc) {
            impl_->queue_moe_router_direct(g, m.moe, cfg_, g.d_ffn_in, T, nullptr);
            if (!direct_moe) {
                if (nc_moe_gpu_plan_enabled(T, L, I)) {
                    cudaEventRecord(g.ev_plan_start, g.stream);
                } else if (r == 0) {
                    cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                    cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                    cudaEventRecord(g.ev_router, g.stream);
                }
            }
        }
        nc_linear(g.cublas, g.d_ffn_in, m.moe.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
        nc_linear(g.cublas, g.d_shared_inter, m.moe.shared_w2, g.d_shared_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        if (direct_moe) {
            const size_t eb_total = m.moe.eb.total(), off_s1 = m.moe.eb.w1_packed, off_w2 = off_s1 + m.moe.eb.w1_scale, off_s2 = off_w2 + m.moe.eb.w2_packed;
            if (T == 1) {
                nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                               g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                               E, K, L, I, cfg_.clamp_scale, g.stream,
                                               impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                                               nullptr, nullptr, nullptr, g.d_expert_partials, nc_direct_w2_deterministic(),
                                               m.moe.w2_layout == ExpertW2Layout::ColumnCell128x32);
            } else {
                nc_mxfp4_experts_gpu_direct_small(g.d_latent_in, m.moe.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                  g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                                                  g.d_moe_inter, g.d_latent_accum, T, E, K, L, I, cfg_.clamp_scale, g.stream,
                                                  impl_->tp_exp_start[(size_t)r], impl_->tp_exp_end[(size_t)r],
                                                  m.moe.w2_layout == ExpertW2Layout::ColumnCell128x32);
            }
            if (use_fast_ar) impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
        }
        return cudaSuccess;
    };

    auto enqueue_head = [&](int r) -> cudaError_t {
        auto& g = impl_->gpus[(size_t)r];
        auto& m = impl_->tp_mtp[(size_t)r];
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.moe.latent_norm, g.d_latent_normed, T, L, cfg_.norm_eps, g.stream, nullptr);
        nc_linear(g.cublas, g.d_latent_normed, m.moe.up_proj, g.d_routed_out, T, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
        nc_add_bf16(g.d_routed_out, g.d_shared_out, g.d_ffn_out, (int64_t)T * H, g.stream);
        nc_add_bf16(g.d_mtp_res, g.d_ffn_out, g.d_mtp_res, (int64_t)T * H, g.stream);
        if (run_draft_argmax) {
            nc_rmsnorm_bf16(g.d_mtp_res, m.final_norm, g.d_final_h, 1, H, cfg_.norm_eps, g.stream);
            if (g.draft_head_mode == 4 && g.d_draft_head_q != nullptr) {
                nc_draft_head_q4_gemv_f32(g.d_final_h, g.d_draft_head_q, g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
            } else if (g.draft_head_mode == 8 && g.d_draft_head_q != nullptr) {
                nc_draft_head_q8_gemv_f32(g.d_final_h, reinterpret_cast<const int8_t*>(g.d_draft_head_q), g.d_draft_head_s, g.d_act_q8, g.d_logits, l_V, H, g.stream);
            } else {
                nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
            }
            nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
            cudaError_t ce = cudaMemcpyAsync(g.h_argmax_id, g.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            if (ce != cudaSuccess) return ce;
            return cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        return cudaSuccess;
    };

    // Both workers enqueue the same pair of stream-ordered reductions. There
    // is no host rendezvous between the attention and expert collectives.
    if (parallel) {
        cudaError_t status[2] = {};
        impl_->tp_pool.run([&](int r) {
            cudaError_t ce = enqueue_attention(r);
            if (!cache_only && ce == cudaSuccess) ce = enqueue_experts(r);
            if (!cache_only && ce == cudaSuccess) ce = enqueue_head(r);
            if (run_draft_argmax && out_pred_id && ce == cudaSuccess)
                ce = cudaStreamSynchronize(streams[r]);
            status[r] = ce;
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(status[r]); }
    } else {
        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            NC_CUDA_CHECK(enqueue_attention(r));
        }
        if (!cache_only) {
            if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(mix_ptrs, (int64_t)T * H, streams);
            for (int r = 0; r < TP; ++r) {
                NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                NC_CUDA_CHECK(enqueue_experts(r));
            }
            if (!direct_moe) {
                tp_dispatch_and_run_moe_prefill(0, true, T);
                if (use_fast_ar) {
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)T * L, g.d_shared_out, (int64_t)T * H, g.stream);
                    }
                }
            }
            if (!use_fast_ar) impl_->tp_ar.allreduce_large_f32_bf16(lat_ptrs, (int64_t)T * L, sh_ptrs, (int64_t)T * H, streams);
            for (int r = 0; r < TP; ++r) {
                NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                NC_CUDA_CHECK(enqueue_head(r));
            }
        }
    }
    // Eager catch-up does not consume an argmax. Its asynchronous H2D
    // reads still own emb_dst until BOTH copies finish. The next draft
    // can reuse that host slot immediately (especially with fixed depth).
    // Only wait through the uploads, allowing the rest to remain in flight.
    if (!run_draft_argmax) {
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaEventSynchronize(g.ev_mtp_emb_read));
        }
    }
    impl_->mtp.pos += T;
    for (int r = 0; r < TP; ++r) impl_->tp_mtp[(size_t)r].pos = impl_->mtp.pos;
    if (direct_moe && !cache_only) {
        stats_.total_expert_lookups += (uint64_t)T * (uint64_t)K;
        stats_.vram_expert_hits     += (uint64_t)T * (uint64_t)K;
    }

    if (run_draft_argmax && out_pred_id) {
        int best_id = 0;
        float best_val = -1e38f;
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            if (!parallel) {
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            }
            if (g.h_argmax_val[0] > best_val) {
                best_val = g.h_argmax_val[0];
                best_id  = r * l_V + g.h_argmax_id[0];
            }
        }
        *out_pred_id = best_id;
    }
    return true;
}

// ---- Main TP=2/4 Forward Pass (Whole-Pass CUDA Graphs for T<=6, Parallel DMA Prefill for T>6!) ----
// Phase-aware scratch resize: every Tmax-scaled activation/scratch tensor is
// freed and reallocated at the requested token capacity (1 for decode,
// opts_.max_chunk when returning to prefill). KV caches and weights are not
// touched. Streams on every rank are drained before any free.
bool NcEngine::tp_phase_resize_scratch(int target_T, std::string& err) {
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int E = cfg_.num_experts;
    const int K = cfg_.num_experts_per_tok;
    if (target_T < 1) target_T = 1;
    // Verification needs up to 6 rows (anchor + depth 1..5) plus MTP catch-up.
    const int verify_cap = std::max(1, std::min(6, std::min(opts_.max_chunk, opts_.max_ctx)));
    // MTP verify temporarily clears impl_->mtp.loaded so the target forward does
    // not recurse into catch-up; presence of the loaded per-rank MTP weights is
    // the durable condition for reserving verify rows and MTP scratch.
    const bool mtp_scratch = !impl_->tp_mtp.empty();
    const int eff_T = (mtp_scratch && target_T < verify_cap) ? verify_cap : target_T;
    impl_->mtp_scratch_rows = eff_T;
    const int l_gdp_h = cfg_.gdp_n_v_heads / TP;
    const int l_dq = l_gdp_h * cfg_.gdp_qk_head_dim;
    const int l_dk = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim;
    const int l_dv = l_gdp_h * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim;
    const int l_dg = l_gdp_h * cfg_.gdp_v_head_dim;
    const int l_dd = l_gdp_h;
    const int l_db = l_gdp_h * cfg_.gdp_num_householder;
    const int l_dsa_h = cfg_.n_heads / TP;
    const int l_q_dim = l_dsa_h * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    const int idx_k_d = cfg_.dsa_head_dim;
    const int idx_w_d = cfg_.dsa_n_heads;
    const int l_dense_I = cfg_.hidden_dim / TP;
    const int l_sh_I = I / TP;
    const int gdp_fused_dim = l_dq + l_dk + l_dv + l_dg + l_dd + l_db;
    const int dsa_fused_dim = l_q_dim + 2 * kv_dim + idx_k_d + idx_w_d;
    const int max_act_k = std::max({2 * H, l_dense_I, l_sh_I, l_q_dim, l_dg, I});
    const size_t s8k_act_b = (size_t)6 * (size_t)max_act_k * 2u + (size_t)6 * (size_t)(max_act_k >> 7) * 4u + 256u;
    const size_t act_b = std::max((size_t)6 * nc_act_img_col_bytes(max_act_k), s8k_act_b);
    const size_t q4_pf_b = (size_t)eff_T * (size_t)max_act_k +
                           (size_t)eff_T * (size_t)(max_act_k >> 7) * 4u + 256u;
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaDeviceSynchronize());
        size_t pf0 = 0, pt0 = 0;
        cudaMemGetInfo(&pf0, &pt0);
        g.phase_freed_bytes = 0;
        g.phase_new_bytes = 0;
        // Two-pass resize: free every old scratch block first, then allocate all
        // replacement blocks. Interleaving free/alloc retained fragmented blocks
        // in the HIP allocator and made rank1 reclaim only 0.65 GiB.
        std::vector<std::function<bool()>> pending_allocs;
        pending_allocs.reserve(80);
        auto rp = [&](auto*& ptr, size_t count) -> bool {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            if (!g.phase_free(ptr, err)) return false;
            pending_allocs.emplace_back([&ptr, &g, &err, count]() -> bool {
                ptr = g.dev_alloc<T>(count, err);
                return ptr != nullptr;
            });
            return true;
        };
        // Wide residual / stream / token staging
        if (!rp(g.d_streams, (size_t)eff_T * R * H)) return false;
        if (!rp(g.d_emb_in, (size_t)eff_T * H)) return false;
        if (!rp(g.d_normed, (size_t)eff_T * H)) return false;
        if (!rp(g.d_shortcut, (size_t)eff_T * H)) return false;
        if (!rp(g.d_mixer_out, (size_t)eff_T * H)) return false;
        if (!rp(g.d_ffn_in, (size_t)eff_T * H)) return false;
        if (!rp(g.d_ffn_out, (size_t)eff_T * H)) return false;
        if (!rp(g.d_shared_out, (size_t)eff_T * H)) return false;
        if (!rp(g.d_routed_out, (size_t)eff_T * H)) return false;
        // GDP per-token activation/scratch
        if (!rp(g.d_gdp_fused, (size_t)eff_T * gdp_fused_dim)) return false;
        if (!rp(g.d_gdp_q, (size_t)eff_T * l_dq)) return false;
        if (!rp(g.d_gdp_k, (size_t)eff_T * l_dk)) return false;
        if (!rp(g.d_gdp_v, (size_t)eff_T * l_dv)) return false;
        if (!rp(g.d_gdp_q_c, (size_t)eff_T * l_dq)) return false;
        if (!rp(g.d_gdp_k_c, (size_t)eff_T * l_dk)) return false;
        if (!rp(g.d_gdp_v_c, (size_t)eff_T * l_dv)) return false;
        if (!rp(g.d_gdp_gate, (size_t)eff_T * l_dg)) return false;
        if (!rp(g.d_gdp_decay, (size_t)eff_T * l_dg)) return false;
        if (!rp(g.d_gdp_beta, (size_t)eff_T * l_db)) return false;
        if (!rp(g.d_gdp_o, (size_t)eff_T * l_dg)) return false;
        if (!rp(g.d_gdp_onorm, (size_t)eff_T * l_dg)) return false;
        // DSA per-token projections / indexer scratch
        if (!rp(g.d_dsa_fused, (size_t)eff_T * dsa_fused_dim)) return false;
        if (!rp(g.d_dsa_q, (size_t)eff_T * l_q_dim)) return false;
        if (!rp(g.d_dsa_k, (size_t)eff_T * kv_dim)) return false;
        if (!rp(g.d_dsa_v, (size_t)eff_T * kv_dim)) return false;
        if (!rp(g.d_dsa_o, (size_t)eff_T * l_q_dim)) return false;
        if (!rp(g.d_idx_qin, (size_t)eff_T * H)) return false;
        if (!rp(g.d_idx_q, (size_t)eff_T * idx_w_d * idx_k_d)) return false;
        if (!rp(g.d_idx_k, (size_t)eff_T * idx_k_d)) return false;
        if (!rp(g.d_idx_kn, (size_t)eff_T * idx_k_d)) return false;
        if (!rp(g.d_idx_w, (size_t)eff_T * idx_w_d)) return false;
        const bool compact_split = cfg_.head_dim == 256 &&
            (l_dsa_h == 4 || l_dsa_h == 8 || (l_dsa_h >= 16 && (l_dsa_h % 16) == 0)) &&
            !nc_kv_host_enabled();
        const size_t max_split_slots = compact_split ? 256u : std::max<size_t>((size_t)eff_T, 256u);
        if (!rp(g.d_attn_split_o, max_split_slots * l_dsa_h * cfg_.head_dim)) return false;
        if (!rp(g.d_attn_split_ml, max_split_slots * l_dsa_h * 2)) return false;
        // FFN / MoE per-token buffers
        if (!rp(g.d_dense_inter, (size_t)eff_T * l_dense_I)) return false;
        if (!rp(g.d_shared_inter, (size_t)eff_T * l_sh_I)) return false;
        if (!rp(g.d_router_logits, (size_t)eff_T * E)) return false;
        if (!rp(g.d_topk_ids, (size_t)eff_T * K)) return false;
        if (!rp(g.d_topk_wts, (size_t)eff_T * K)) return false;
        if (!rp(g.d_latent_in, (size_t)eff_T * L)) return false;
        if (!rp(g.d_latent_accum, (size_t)eff_T * L)) return false;
        if (!rp(g.d_latent_normed, (size_t)eff_T * L)) return false;
        if (!rp(g.d_moe_inter, (size_t)eff_T * K * I)) return false;
        if (!rp(g.d_task_tok, (size_t)eff_T * K)) return false;
        if (!rp(g.d_task_wt, (size_t)eff_T * K)) return false;
        if (!rp(g.d_groups, (size_t)eff_T * K)) return false;
        if (!rp(g.d_act_q8, std::max(act_b, q4_pf_b))) return false;
        if (!rp(g.d_final_h, (size_t)eff_T * H)) return false;
        if (mtp_scratch) {
            if (!rp(g.d_mtp_concat, (size_t)eff_T * 2 * H)) return false;
            if (!rp(g.d_mtp_x, (size_t)eff_T * H)) return false;
            if (!rp(g.d_mtp_res, (size_t)eff_T * H)) return false;
            if (g.d_fuse_in) {
                if (!rp(g.d_fuse_in, (size_t)eff_T * 3 * H)) return false;
                if (!rp(g.d_fused_h, (size_t)eff_T * H)) return false;
            }
        }
        const bool phase_has_spill_groups = g.d_spill_groups[0] != nullptr;
        if (phase_has_spill_groups) {
            for (int b = 0; b < 2; ++b) {
                if (!rp(g.d_spill_groups[b], (size_t)eff_T * K)) return false;
                if (!rp(g.d_spill_tok[b], (size_t)eff_T * K)) return false;
                if (!rp(g.d_spill_wt[b], (size_t)eff_T * K)) return false;
            }
        }
        // Phase 6 routing-plan scratch exists only for prefill chunks. Drop it
        // before the decode VMM extension (VRAM headroom is <1 slot), and
        // restore it when returning to prefill.
        if (eff_T < 1024) {
            auto drop = [&](auto*& p) -> bool {
                if (!p) return true;
                return g.phase_free(p, err);
            };
            if (!drop(g.d_plan_counts) || !drop(g.d_plan_offsets) ||
                !drop(g.d_plan_bucket_tok) || !drop(g.d_plan_bucket_wt) ||
                !drop(g.d_plan_chunk_hist) || !drop(g.d_plan_route_pos) ||
                !drop(g.d_plan_bucket_to_task) || !drop(g.d_plan_meta) ||
                !drop(g.d_plan_groups_res) ||
                !drop(g.d_plan_batch_experts[0]) || !drop(g.d_plan_batch_experts[1]) ||
                !drop(g.d_plan_batch_slots[0]) || !drop(g.d_plan_batch_slots[1]) ||
                !drop(g.d_plan_groups_spill[0]) || !drop(g.d_plan_groups_spill[1]))
                return false;
        } else if (!g.d_plan_counts && eff_T >= 1024) {
            pending_allocs.emplace_back([&]() -> bool {
                const int local_E = g.plan_local_E;
                const int chunks = ((int)eff_T * K + 255) / 256;
                if (!(g.d_plan_counts = g.dev_alloc<int32_t>((size_t)local_E + 1, err))) return false;
                if (!(g.d_plan_offsets = g.dev_alloc<int32_t>((size_t)local_E + 1, err))) return false;
                if (!(g.d_plan_bucket_tok = g.dev_alloc<int32_t>((size_t)eff_T * K, err))) return false;
                if (!(g.d_plan_bucket_wt = g.dev_alloc<float>((size_t)eff_T * K, err))) return false;
                if (!(g.d_plan_chunk_hist = g.dev_alloc<int32_t>(
                        (size_t)chunks * (size_t)local_E, err))) return false;
                if (!(g.d_plan_route_pos = g.dev_alloc<int32_t>((size_t)eff_T * K, err))) return false;
                if (!(g.d_plan_bucket_to_task = g.dev_alloc<int32_t>((size_t)eff_T * K, err))) return false;
                if (!(g.d_plan_meta = g.dev_alloc<int32_t>(16, err))) return false;
                if (!(g.d_plan_groups_res = g.dev_alloc<GpuExpertGroup>(
                        (size_t)4 * g.plan_cap_groups, err))) return false;
                for (int h = 0; h < 2; ++h) {
                    if (!(g.d_plan_batch_experts[h] = g.dev_alloc<int32_t>(
                            (size_t)local_E, err))) return false;
                    if (!(g.d_plan_batch_slots[h] = g.dev_alloc<int32_t>(
                            (size_t)local_E, err))) return false;
                }
                if (phase_has_spill_groups) {
                    for (int h = 0; h < 2; ++h) {
                        if (!(g.d_plan_groups_spill[h] = g.dev_alloc<GpuExpertGroup>(
                                (size_t)4 * g.plan_cap_groups, err))) return false;
                    }
                }
                return true;
            });
        }
        size_t pf_mid = 0, pt_mid = 0;
        cudaMemGetInfo(&pf_mid, &pt_mid);
        for (auto& fn : pending_allocs) if (!fn()) return false;
        // Capacity/alias rebinding MUST run after every scratch reallocation.
        // d_moe_inter changes pointer AND byte capacity; d_gdp_wy may alias it.
        g.moe_inter_bytes = (size_t)eff_T * (size_t)K * (size_t)I * sizeof(__nv_bfloat16);
        if (g.gdp_wy_owner == 1) {
            g.d_gdp_wy = g.d_fp8_deq;
            g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
        } else if (g.gdp_wy_owner == 2) {
            g.d_gdp_wy = g.d_idx_scores;
            g.gdp_wy_bytes = g.idx_scores_bytes;
        } else if (g.gdp_wy_owner == 3) {
            g.d_gdp_wy = g.d_moe_inter;
            g.gdp_wy_bytes = g.moe_inter_bytes;
        }
        size_t pf1 = 0, pt1 = 0;
        cudaMemGetInfo(&pf1, &pt1);
        std::fprintf(stderr, "[nc-tp][phase] resize rank=%d dev=%d eff_T=%d free %.3f -> free_all %.3f -> new %.3f GiB (reclaimed %.3f, new %.3f, net_expected %.3f)\n",
                     r, g.dev_id, eff_T, pf0 / 1073741824.0, pf_mid / 1073741824.0, pf1 / 1073741824.0,
                     ((double)pf_mid - (double)pf0) / 1073741824.0,
                     ((double)pf_mid - (double)pf1) / 1073741824.0,
                     (double)((int64_t)g.phase_freed_bytes - (int64_t)g.phase_new_bytes) / 1073741824.0);
    }
    return true;
}

// Prefill → decode switch: shrink Tmax scratch, map the contiguous expert-pool
// extension, reload every missing cold expert once from pinned host, build the
// all-resident slot map, then enable the resident direct fast path.
bool NcEngine::tp_phase_enter_decode(std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const int TP = impl_->tp_size;
    size_t free_before = 0, total_vram = 0, free_after = 0;
    std::vector<size_t> free_before_rank((size_t)TP, 0);
    for (int r = 0; r < TP; ++r) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        size_t fb = 0, tt = 0;
        cudaMemGetInfo(&fb, &tt);
        free_before_rank[(size_t)r] = fb;
        if (r == 0) { free_before = fb; total_vram = tt; }
    }
    const size_t eb = [&]() -> size_t {
        for (int r = 0; r < TP; ++r)
            for (const auto& bw : impl_->tp_blocks[(size_t)r])
                if (bw.moe.tp_phase_enabled) return bw.moe.eb.total();
        return 0;
    }();
    const char* fast_env = std::getenv("STRATA_NC_TP_FAST_RELOAD");
    const bool fast_reload = fast_env && std::atoi(fast_env) != 0;
    if (!tp_phase_resize_scratch(1, err)) return false;
    std::vector<size_t> expected_growth((size_t)TP, 0);
    for (int r = 0; r < TP; ++r) {
        const auto& g = impl_->gpus[(size_t)r];
        expected_growth[(size_t)r] = g.phase_freed_bytes > g.phase_new_bytes
            ? g.phase_freed_bytes - g.phase_new_bytes : 0;
    }
    const auto t_shrink = std::chrono::steady_clock::now();
    for (int r = 0; r < TP; ++r) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        NC_CUDA_CHECK(cudaDeviceSynchronize());
    }
    // ROCm can still report pre-shrink free memory on the second rank after
    // device sync.  Phase 9 used a fixed 100 ms settle sleep, which dominated
    // the short transition.  Phase 10 polls each rank only until its reported
    // free memory reflects the reclaimed scratch (bounded by the old 100 ms
    // ceiling), so the extension budget is still computed from fresh numbers.
    const auto t_wait0 = std::chrono::steady_clock::now();
    const auto wait_deadline = t_wait0 + std::chrono::milliseconds(100);
    double fresh_wait_ms = 0.0;
    size_t free_min = static_cast<size_t>(-1);
    for (;;) {
        free_min = static_cast<size_t>(-1);
        bool fresh = true;
        for (int r = 0; r < TP; ++r) {
            size_t fr = 0, tt = 0;
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
            NC_CUDA_CHECK(cudaMemGetInfo(&fr, &tt));
            const size_t before = free_before_rank[(size_t)r];
            // cudaMemGetInfo can expose only part of a large scratch release for
            // several milliseconds after cudaFree.  Wait for the tracked net
            // scratch bytes (within 16 MiB allocator rounding) rather than any
            // tiny increase, so the extension sees the same free VRAM as the
            // old fixed-100 ms settle path.
            const size_t target = before + expected_growth[(size_t)r];
            const bool can_grow = expected_growth[(size_t)r] > (16ull << 20);
            const size_t tolerance = 16ull << 20;
            if (can_grow && (fr + tolerance < target)) fresh = false;
            if (r == 0) { free_after = fr; total_vram = tt; }
            if (fr < free_min) free_min = fr;
        }
        const auto now = std::chrono::steady_clock::now();
        if (fresh || now >= wait_deadline) {
            fresh_wait_ms = std::chrono::duration<double, std::milli>(now - t_wait0).count();
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (int r = 0; r < TP; ++r) {
        size_t fr = 0, tt = 0;
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        NC_CUDA_CHECK(cudaMemGetInfo(&fr, &tt));
        std::fprintf(stderr, "[nc-tp][phase] post-shrink rank=%d dev=%d free=%.3f GiB total=%.3f GiB wait_ms=%.3f expected_growth_MiB=%.1f\n",
                     r, impl_->gpus[(size_t)r].dev_id, fr / 1073741824.0, tt / 1073741824.0, fresh_wait_ms,
                     (double)expected_growth[(size_t)r] / 1048576.0);
    }
    int enabled_layers = 0, max_ext_slots = 0;
    for (const auto& bw : impl_->tp_blocks[0]) {
        if (bw.moe.tp_phase_enabled) {
            enabled_layers++;
            max_ext_slots = std::max(max_ext_slots, bw.moe.tp_phase_ext_slots);
        }
    }
    const size_t per_slot_all_layers = (size_t)enabled_layers * eb;
    // Keep enough headroom for per-layer hipMemCreate granularity rounding
    // and driver bookkeeping: 64 MiB occasionally let the cumulative extension
    // run out at layer 27 on the rank with less free VRAM.
    const size_t decode_safety = 256ull << 20;
    int ext_total = max_ext_slots;
    if (per_slot_all_layers > 0) {
        const size_t usable = free_min > decode_safety ? free_min - decode_safety : 0;
        const int fit = (int)(usable / per_slot_all_layers);
        ext_total = std::min(max_ext_slots, std::max(0, fit));
        if (max_ext_slots > 0 && ext_total == 0) ext_total = 1; // map one scratch slot, no extra residents
    }
    const int full_resident_cold = [&]() -> int {
        for (const auto& bw : impl_->tp_blocks[0]) if (bw.moe.tp_phase_enabled) return bw.moe.tp_spill_count;
        return 0;
    }();
    const bool all_cold_fit = (ext_total >= max_ext_slots);
    // Optional Krater layer-weight allocation: distribute the same total
    // extension slot budget across trunk MoE layers from live prefill routing
    // counters. Empty/zero weights fall back to equal shares in the helper.
    std::vector<int> ext_plan;
    if (impl_->tp_phase_krater_requested && impl_->tp_phase_krater_layer_weights && enabled_layers > 0) {
        if ((int)impl_->tp_phase_krater_ext_plan.size() == enabled_layers) {
            // Keep the first request's live layer-weight plan stable across
            // decode reverse/re-entry and request boundaries in this process.
            ext_plan = impl_->tp_phase_krater_ext_plan;
        } else {
        std::vector<double> layer_weights((size_t)enabled_layers, 0.0);
        std::vector<uint64_t> trace_counts((size_t)enabled_layers * (size_t)cfg_.num_experts, 0);
        int li = 0;
        for (const auto& bw : impl_->tp_blocks[0]) {
            const auto& m = bw.moe;
            if (!m.tp_phase_enabled) continue;
            uint64_t sum = 0;
            for (uint64_t c : m.tp_route_counts) sum += c;
            if (li < (int)trace_counts.size() / std::max(1, cfg_.num_experts))
                trace_counts[(size_t)li * (size_t)cfg_.num_experts] = sum;
            ++li;
        }
        layer_weights = tier_policy::layer_weights_from_counts(
            trace_counts, enabled_layers, cfg_.num_experts);
        ext_plan = tier_policy::allocate_layer_slots(
            ext_total * enabled_layers, layer_weights, 1, std::max(1, max_ext_slots));
        impl_->tp_phase_krater_ext_plan = ext_plan;
        int pmin = ext_total, pmax = ext_total;
        for (int v : ext_plan) { pmin = std::min(pmin, v); pmax = std::max(pmax, v); }
        std::fprintf(stderr, "[nc-tp][krater] layer weights: ext_total_per_layer=%d total=%d plan_min=%d plan_max=%d\n",
                     ext_total, ext_total * enabled_layers, pmin, pmax);
        }
    }
    std::fprintf(stderr, "[nc-tp][phase] scratch shrink rank0: free_before=%.3f GiB free_after=%.3f GiB reclaimed=%.3f GiB "
                         "free_min=%.3f GiB max_ext_slots=%d chosen_ext_slots=%d all_cold_fit=%d safety_MiB=%zu Tmax=%d\n",
                 free_before / 1073741824.0, free_after / 1073741824.0,
                 ((double)free_after - (double)free_before) / 1073741824.0,
                 free_min / 1073741824.0, max_ext_slots, ext_total, (int)all_cold_fit,
                 (size_t)(decode_safety >> 20), opts_.max_chunk);
    uint64_t reload_bytes = 0, extend_bytes = 0;
    // Map the largest reliable contiguous extension set (includes one scratch
    // slot for the deterministic fallback when the tail does not fit).
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        int plan_li = 0;
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled) continue;
            const int ext_layer = ext_plan.empty() ? ext_total
                                                   : ext_plan[(size_t)std::min(plan_li, (int)ext_plan.size() - 1)];
            ++plan_li;
            const int local_E = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
            const int spill = m.tp_spill_count;
            int resident_cold = all_cold_fit ? spill
                                             : std::min(spill, std::max(0, m.tp_spill_stage + ext_layer - 1));
            const int missing_cold = std::max(0, spill - resident_cold);
            m.tp_phase_ext_map_slots = ext_layer;
            m.tp_phase_resident_cold = resident_cold;
            m.tp_phase_missing_cold = missing_cold;
            m.tp_phase_scratch_slot = m.tp_spill_keep + resident_cold;
            if (m.tp_phase_policy_enabled) {
                if (!m.tp_online_policy) {
                    tier_policy::Params pp;
                    pp.n_layers = 1;
                    pp.n_experts = spill;
                    pp.look_cap = (uint16_t)impl_->tp_phase_krater_look_cap;
                    pp.victim_half_life = (uint32_t)impl_->tp_phase_krater_half_life;
                    pp.admit_uses = (uint16_t)impl_->tp_phase_krater_admit_uses;
                    pp.admit_margin = (uint16_t)impl_->tp_phase_krater_admit_margin;
                    pp.claims_per_row = impl_->tp_phase_krater_claims_per_row;
                    pp.dynamic = true;
                    std::vector<int> prof((size_t)spill);
                    for (int hs = 0; hs < spill; ++hs) prof[(size_t)hs] = hs;
                    m.tp_online_policy = std::make_unique<tier_policy::TierPolicy>();
                    m.tp_online_policy->init(pp, {resident_cold}, prof);
                    // Seed decayed-LFU/admission from live prefill route counters.
                    // No training/profile retraining: these are this request's counters.
                    m.tp_online_policy->begin_token(1);
                    for (int hs = 0; hs < spill; ++hs) {
                        if (hs >= (int)m.tp_host_expert.size()) break;
                        const int local = m.tp_host_expert[(size_t)hs];
                        if (local < 0 || (size_t)local >= m.tp_route_counts.size()) continue;
                        const uint64_t c = m.tp_route_counts[(size_t)local];
                        for (uint64_t u = 0; u < c; ++u) {
                            const auto lk = m.tp_online_policy->lookup(0, hs);
                            if (lk.admitted_use) {
                                const int victim = m.tp_online_policy->consider_admission(0, hs, true);
                                if (victim >= 0) {
                                    m.tp_policy_promotions++;
                                    impl_->tp_phase_policy_promotions++;
                                }
                            }
                        }
                    }
                    m.tp_online_slot_hs.assign((size_t)resident_cold, -1);
                    for (int hs = 0; hs < spill; ++hs) {
                        if (!m.tp_online_policy->is_resident(0, hs)) continue;
                        const int sl = m.tp_online_policy->slot_of(0, hs);
                        if (sl >= 0 && sl < resident_cold) m.tp_online_slot_hs[(size_t)sl] = hs;
                    }
                }
                if (m.d_policy_counts) {
                    NC_CUDA_CHECK(cudaMemsetAsync(m.d_policy_counts, 0,
                                                  (size_t)local_E * sizeof(uint64_t), g.stream));
                }
            }
            if (ext_layer > 0) {
                const size_t ext_b = (size_t)ext_layer * eb;
                if (!m.tp_phase_pool.extend(ext_b, err)) {
                    err = "phase decode rank " + std::to_string(r) + " layer " + std::to_string(m.tp_moe_index) + ": " + err;
                    return false;
                }
                extend_bytes += ext_b;
            }
        }
    }
    // Phase 9: keep cold experts that are already in a prefill ring stage slot
    // where the decode slot plan can place them, and permute the destination
    // slot assignment to maximise those hits.  The stage cache is exact and
    // tracked per slot across chunks; every retained slot is verified against
    // tp_host_expert before its H2D copy is skipped.  This shortens the
    // prefill->decode transition without changing the resident expert set.
    for (int r = 0; r < TP; ++r) {
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled || !m.tp_phase_policy_enabled) continue;
            const int R = m.tp_phase_resident_cold;
            const int spill = m.tp_spill_count;
            if (R <= 0 || (int)m.tp_online_slot_hs.size() != R || spill <= 0 ||
                (int)m.tp_host_expert.size() < spill || m.tp_prefill_stage_expert.empty())
                continue;
            // Keep the resident set chosen by the policy, but assign it to
            // physical cold slots so cached stage experts stay put.  Remaining
            // host-spill indices are sorted ascending into the extension slots,
            // giving one contiguous DMA run where possible.
            std::vector<char> resident((size_t)spill, 0), placed((size_t)spill, 0);
            for (int j = 0; j < R; ++j) {
                const int hs = m.tp_online_slot_hs[(size_t)j];
                if (hs >= 0 && hs < spill) resident[(size_t)hs] = 1;
            }
            std::vector<int> new_slots((size_t)R, -1);
            const int stage_n = std::min((int)m.tp_prefill_stage_expert.size(), R);
            for (int s = 0; s < stage_n; ++s) {
                const int idx = m.tp_prefill_stage_expert[(size_t)s];
                if (idx < 0 || (size_t)idx >= m.tp_spill_slot.size()) continue;
                const int hs = m.tp_spill_slot[(size_t)idx];
                if (hs < 0 || hs >= spill || !resident[(size_t)hs] || placed[(size_t)hs] ||
                    m.tp_host_expert[(size_t)hs] != idx) continue;
                new_slots[(size_t)s] = hs;
                placed[(size_t)hs] = 1;
            }
            int fill = 0;
            for (int hs = 0; hs < spill; ++hs) {
                if (!resident[(size_t)hs] || placed[(size_t)hs]) continue;
                while (fill < R && new_slots[(size_t)fill] >= 0) ++fill;
                if (fill >= R) break;
                new_slots[(size_t)fill] = hs;
                placed[(size_t)hs] = 1;
            }
            for (int j = 0; j < R; ++j) m.tp_online_slot_hs[(size_t)j] = new_slots[(size_t)j];
        }
    }
    // Validate the entire plan before queuing DMA on either rank.
    for (const auto& blocks : impl_->tp_blocks) {
        for (const auto& bw : blocks) {
            const auto& m = bw.moe;
            if (!m.tp_phase_enabled || !m.tp_phase_policy_enabled) continue;
            const auto& slots = m.tp_online_slot_hs;
            if ((int)slots.size() != m.tp_phase_resident_cold ||
                std::any_of(slots.begin(), slots.end(),
                            [&](int hs) { return hs < 0 || hs >= m.tp_spill_count; })) {
                err = "invalid Krater slot plan at phase decode entry";
                return false;
            }
        }
    }
    // Each rank has its own pinned storage and copy stream. Submit both
    // transfers before waiting, then publish the maps only after completion.
    int reload_copies = 0;
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled) continue;
            const int resident_cold = m.tp_phase_resident_cold;
            if (resident_cold <= 0) continue;
            const size_t bytes = (size_t)resident_cold * eb;
            size_t layer_copy_bytes = 0;
            if (m.tp_phase_policy_enabled) {
                const auto& slots = m.tp_online_slot_hs;
                auto cached_stage = [&](int j) -> bool {
                    if (!fast_reload || j < 0 || (size_t)j >= m.tp_prefill_stage_expert.size()) return false;
                    const int idx = m.tp_prefill_stage_expert[(size_t)j];
                    const int hs = slots[(size_t)j];
                    return idx >= 0 && hs >= 0 && (size_t)hs < m.tp_host_expert.size() &&
                           m.tp_host_expert[(size_t)hs] == idx;
                };
                for (int j = 0; j < resident_cold;) {
                    if (cached_stage(j)) {
                        // Already resident in this exact physical slot from prefill.
                        ++j;
                        continue;
                    }
                    int max_run = 1;
                    while (j + max_run < resident_cold && !cached_stage(j + max_run)) ++max_run;
                    int run = fast_reload ? phase_policy::reload_run(slots, j, m.tp_spill_stage) : 1;
                    if (run > max_run) run = max_run;
                    NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(m.tp_spill_keep + j, m.eb),
                                                  m.tp_host_spill + (size_t)slots[j] * eb, (size_t)run * eb,
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    ++reload_copies;
                    layer_copy_bytes += (size_t)run * eb;
                    j += run;
                }
            } else {
                ++reload_copies;
                NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(m.tp_spill_keep, m.eb),
                                              m.tp_host_spill, bytes,
                                              cudaMemcpyHostToDevice, g.copy_stream));
                layer_copy_bytes = bytes;
            }
            reload_bytes += layer_copy_bytes;
        }
        if (!fast_reload) NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
    }
    if (fast_reload) {
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
        }
    }
    std::fprintf(stderr, "[nc-tp][phase] fast_reload=%d copies=%d\n", (int)fast_reload, reload_copies);
    // Build all-resident decode slot map: hot keeps its existing slot; cold at
    // keep + host_spill_index, contiguous over ring-stage slots + extension.
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled) continue;
            const int local_E = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
            std::vector<int32_t> hmap((size_t)local_E, -1);
            std::vector<int> hs_phys_slot((size_t)m.tp_spill_count, -1);
            if (m.tp_phase_policy_enabled) {
                for (int j = 0; j < (int)m.tp_online_slot_hs.size(); ++j) {
                    const int hs = m.tp_online_slot_hs[(size_t)j];
                    if (hs >= 0 && hs < (int)hs_phys_slot.size()) hs_phys_slot[(size_t)hs] = j;
                }
            }
            for (int le = 0; le < local_E; ++le) {
                if (m.tp_expert_slot[(size_t)le] >= 0) {
                    hmap[(size_t)le] = m.tp_expert_slot[(size_t)le];
                } else {
                    const int hs = m.tp_spill_slot[(size_t)le];
                    if (m.tp_phase_policy_enabled && m.tp_online_policy) {
                        if (m.tp_online_policy->is_resident(0, hs)) {
                            const int sl = (hs >= 0 && hs < (int)hs_phys_slot.size())
                                               ? hs_phys_slot[(size_t)hs] : -1;
                            hmap[(size_t)le] = (sl >= 0) ? (m.tp_spill_keep + sl) : -(hs + 1);
                        } else {
                            hmap[(size_t)le] = -(hs + 1);
                        }
                    } else {
                        // Resident prefix maps to keep+hs; missing low-heat tail keeps
                        // negative mapped-host spill encoding for direct GPU fallback.
                        hmap[(size_t)le] = (hs < m.tp_phase_resident_cold)
                                               ? (m.tp_spill_keep + hs)
                                               : -(hs + 1);
                    }
                }
            }
            NC_CUDA_CHECK(cudaMemcpyAsync(m.d_tp_slot_map, hmap.data(),
                                          (size_t)local_E * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, g.stream));
            if (m.tp_phase_policy_enabled && m.d_policy_counts) {
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_policy_counts, 0,
                                              (size_t)local_E * sizeof(uint64_t), g.stream));
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if (m.tp_phase_stats_enabled && m.d_phase_stats != nullptr) {
                NC_CUDA_CHECK(cudaMemsetAsync(m.d_phase_stats, 0, 5 * sizeof(uint64_t), g.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                if (m.h_phase_stats) for (int i = 0; i < 5; ++i) m.h_phase_stats[i] = 0;
            }
            std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
            m.tp_phase_decode_resident = true;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    impl_->tp_phase_decode_active = true;
    impl_->tp_phase_reload_calls++;
    impl_->tp_phase_reload_bytes += reload_bytes;
    impl_->tp_phase_extend_bytes += extend_bytes;
    const double reload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double shrink_ms = std::chrono::duration<double, std::milli>(t_shrink - t0).count();
    impl_->tp_phase_reload_ms += reload_ms;
    impl_->tp_phase_shrink_ms += shrink_ms;
    stats_.tp_phase_transitions++;
    stats_.tp_phase_transition_ms += reload_ms;
    int resident_cold = 0, missing_cold = 0;
    for (const auto& bw : impl_->tp_blocks[0]) if (bw.moe.tp_phase_enabled) {
        resident_cold = bw.moe.tp_phase_resident_cold;
        missing_cold = bw.moe.tp_phase_missing_cold;
        break;
    }
    std::fprintf(stderr, "[nc-tp][phase] prefill->decode resident: total_ms=%.3f shrink_ms=%.3f "
                         "extend_bytes=%llu reload_bytes=%llu cold_H2D_bytes=%.3f GiB ranks=%d "
                         "resident_cold=%d/%d missing_tail=%d mapped_host_fallback=%d\n",
                 reload_ms, shrink_ms, (unsigned long long)extend_bytes, (unsigned long long)reload_bytes,
                 (double)reload_bytes / 1073741824.0, TP,
                 resident_cold, full_resident_cold, missing_cold, missing_cold);
    if (impl_->tp_phase_krater_requested) {
        std::fprintf(stderr, "[nc-tp][krater] policy decayed-LFU online look_cap=%d half_life=%d admit_uses=%d margin=%d claims_per_row=%d interval=%d layer_weights=%d\n",
                     impl_->tp_phase_krater_look_cap, impl_->tp_phase_krater_half_life,
                     impl_->tp_phase_krater_admit_uses, impl_->tp_phase_krater_admit_margin,
                     impl_->tp_phase_krater_claims_per_row, impl_->tp_phase_krater_interval,
                     (int)impl_->tp_phase_krater_layer_weights);
    }
    return true;
}

// Decode → next prefill/request switch: unmap/release only the contiguous pool
// extension, restore the profile prefill slot map, and reallocate Tmax scratch.
bool NcEngine::tp_phase_enter_prefill(std::string& err) {
    const int TP = impl_->tp_size;
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaDeviceSynchronize());
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled) continue;
            m.tp_phase_pool.unextend();
            const int local_E = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
            std::vector<int32_t> hmap((size_t)local_E, -1);
            for (int le = 0; le < local_E; ++le) {
                if (m.tp_expert_slot[(size_t)le] >= 0) hmap[(size_t)le] = m.tp_expert_slot[(size_t)le];
                else hmap[(size_t)le] = -(m.tp_spill_slot[(size_t)le] + 1);
            }
            NC_CUDA_CHECK(cudaMemcpy(m.d_tp_slot_map, hmap.data(),
                                     (size_t)local_E * sizeof(int32_t), cudaMemcpyHostToDevice));
            std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
            m.tp_phase_decode_resident = false;
        }
    }
    // Release extension physical memory first, then restore Tmax scratch.
    if (!tp_phase_resize_scratch(opts_.max_chunk, err)) return false;
    impl_->tp_phase_decode_active = false;
    impl_->tp_phase_decode_tokens = 0;
    std::fprintf(stderr, "[nc-tp][phase] decode->prefill restored Tmax=%d scratch; pool extensions released\n",
                 opts_.max_chunk);
    return true;
}

// Online Krater decayed-LFU / admission update over the spilled cold set.
// Called only at explicit token checkpoints when policy is enabled. Device
// counters are collected by the existing direct W1 kernel (no extra launches),
// then host policy decides promotions/evictions and copies only changed slots.
bool NcEngine::tp_phase_policy_step(std::string& err) {
    (void)err;
    if (!impl_->tp_phase_decode_active || !impl_->tp_phase_krater_requested) return true;
    const int TP = impl_->tp_size;
    for (int r = 0; r < TP; ++r) {
        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
        NC_CUDA_CHECK(cudaDeviceSynchronize());
    }
    const int interval = std::max(1, impl_->tp_phase_krater_interval);
    int step_swaps = 0;
    bool any = false;
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        for (auto& bw : impl_->tp_blocks[(size_t)r]) {
            auto& m = bw.moe;
            if (!m.tp_phase_enabled || !m.tp_phase_policy_enabled || !m.tp_online_policy) continue;
            any = true;
            const int local_E = impl_->tp_exp_end[(size_t)r] - impl_->tp_exp_start[(size_t)r];
            std::vector<uint64_t> counts((size_t)local_E, 0);
            NC_CUDA_CHECK(cudaMemcpy(counts.data(), m.d_policy_counts,
                                     (size_t)local_E * sizeof(uint64_t), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemsetAsync(m.d_policy_counts, 0,
                                          (size_t)local_E * sizeof(uint64_t), g.copy_stream));
            auto& pol = *m.tp_online_policy;
            pol.begin_token(interval);
            const int spill = m.tp_spill_count;
            int layer_swaps = 0;
            for (int hs = 0; hs < spill; ++hs) {
                if (hs >= (int)m.tp_host_expert.size()) break;
                const int local = m.tp_host_expert[(size_t)hs];
                if (local < 0 || local >= local_E) continue;
                const uint64_t c = counts[(size_t)local];
                for (uint64_t u = 0; u < c; ++u) {
                    const auto lk = pol.lookup(0, hs);
                    if (!lk.admitted_use) continue;
                    const int victim = pol.consider_admission(0, hs, true);
                    if (victim >= 0) {
                        ++layer_swaps;
                        ++m.tp_policy_promotions;
                        ++impl_->tp_phase_policy_promotions;
                    }
                }
            }
            if (layer_swaps > 0) {
                const int R = m.tp_phase_resident_cold;
                std::vector<int> desired((size_t)R, -1);
                for (int hs = 0; hs < spill; ++hs) {
                    if (!pol.is_resident(0, hs)) continue;
                    const int sl = pol.slot_of(0, hs);
                    if (sl >= 0 && sl < R) desired[(size_t)sl] = hs;
                }
                const size_t eb = m.eb.total();
                for (int j = 0; j < R; ++j) {
                    if (desired[(size_t)j] == m.tp_online_slot_hs[(size_t)j]) continue;
                    if (desired[(size_t)j] < 0) {
                        err = "krater online policy produced empty resident slot";
                        return false;
                    }
                    NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(m.tp_spill_keep + j, m.eb),
                                                  m.tp_host_spill + (size_t)desired[(size_t)j] * eb, eb,
                                                  cudaMemcpyHostToDevice, g.copy_stream));
                    m.tp_online_slot_hs[(size_t)j] = desired[(size_t)j];
                }
                std::vector<int32_t> hmap((size_t)local_E, -1);
                for (int le = 0; le < local_E; ++le) {
                    if (m.tp_expert_slot[(size_t)le] >= 0) {
                        hmap[(size_t)le] = m.tp_expert_slot[(size_t)le];
                    } else {
                        const int hs = m.tp_spill_slot[(size_t)le];
                        if (pol.is_resident(0, hs)) {
                            const int sl = pol.slot_of(0, hs);
                            hmap[(size_t)le] = (sl >= 0) ? (m.tp_spill_keep + sl) : -(hs + 1);
                        } else {
                            hmap[(size_t)le] = -(hs + 1);
                        }
                    }
                }
                NC_CUDA_CHECK(cudaMemcpyAsync(m.d_tp_slot_map, hmap.data(),
                                              (size_t)local_E * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, g.copy_stream));
                ++step_swaps;
            }
            ++m.tp_policy_checkpoints;
            NC_CUDA_CHECK(cudaStreamSynchronize(g.copy_stream));
        }
    }
    if (any) {
        std::fprintf(stderr, "[nc-tp][krater] checkpoint tokens=%d interval=%d layers_with_swaps=%d promotions_total=%llu\n",
                     impl_->tp_phase_decode_tokens, interval, step_swaps,
                     (unsigned long long)impl_->tp_phase_policy_promotions);
    }
    return true;
}

bool NcEngine::tp_forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                     bool need_full_logits,
                                     std::vector<float>* out_last_logits,
                                     int* out_greedy_id,
                                     int verify_lm_mode,
                                     std::string& err, const NcSamplingParams* sampling,
                                     NcSamplingDist* sampled_dist) {
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) { err = "tp_forward_input_impl: null input"; return false; }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const bool three_taps = !impl_->tp_mtp.empty() && impl_->tp_mtp[0].has_fuse;
    const int TP = impl_->tp_size;
    const int H  = cfg_.dim;
    const int R  = cfg_.num_residuals;
    const int L  = cfg_.expert_latent_dim;
    const int I  = cfg_.expert_hidden_dim;
    const int E  = cfg_.num_experts;
    const int K  = cfg_.num_experts_per_tok;
    const int l_dense_I = impl_->tp_local_dense_I;
    const int l_sh_I    = impl_->tp_local_sh_I;
    const int l_V       = impl_->tp_local_V;
    const bool pb       = cfg_.is_gguf;

    if (impl_->tp_phase_requested) {
        // Verification is a decode-phase operation even though it batches
        // T=2..6 target rows. Ordinary T>1 calls remain true prefill and still
        // trigger the reverse transition.
        const bool phase_verify = verify_lm_mode >= 2;
        const bool phase_decode_op = (T == 1) || phase_verify;
        static const int reverse_test_after = [] {
            const char* e = std::getenv("STRATA_NC_TP_PHASE_TEST_REVERSE_AFTER");
            return e && *e ? std::atoi(e) : 0;
        }();
        if (T == 1 && impl_->tp_phase_decode_active && reverse_test_after > 0 &&
            impl_->tp_phase_decode_tokens >= reverse_test_after) {
            if (!tp_phase_enter_prefill(err)) return false;
        }
        if (phase_decode_op && impl_->tp_phase_decode_active && impl_->tp_phase_krater_requested &&
            impl_->tp_phase_decode_tokens > 0) {
            const int iv = std::max(1, impl_->tp_phase_krater_interval);
            const int before = impl_->tp_phase_decode_tokens / iv;
            const int after = (impl_->tp_phase_decode_tokens + T - 1) / iv;
            const bool bucket_hit = T == 1
                ? (impl_->tp_phase_decode_tokens % iv) == 0
                : after > before;
            if (bucket_hit && !tp_phase_policy_step(err)) return false;
        }
        if (phase_decode_op && !impl_->tp_phase_decode_active) {
            if (!tp_phase_enter_decode(err)) return false;
        } else if (!phase_decode_op && T > 1 && impl_->tp_phase_decode_active) {
            if (!tp_phase_enter_prefill(err)) return false;
        }
        if (phase_decode_op && impl_->tp_phase_decode_active)
            impl_->tp_phase_decode_tokens += T;
    }

    cudaStream_t streams[4] = {};
    __nv_bfloat16* mix_ptrs[4] = {};
    __nv_bfloat16* ffn_ptrs[4] = {};
    __nv_bfloat16* sh_ptrs[4]  = {};
    float* lat_ptrs[4]         = {};
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        streams[r]  = g.stream;
        mix_ptrs[r] = g.d_mixer_out;
        ffn_ptrs[r] = g.d_ffn_out;
        sh_ptrs[r]  = g.d_shared_out;
        lat_ptrs[r] = g.d_latent_accum;
    }

    static const bool prog_on = [] {
        const char* e = std::getenv("STRATA_NC_PROGRESS");
        return e && *e && std::atoi(e) != 0;
    }();
    const double prog_interval = [] {
        const char* e = std::getenv("STRATA_NC_PROGRESS_SEC");
        return (e && *e) ? std::max(1.0, std::atof(e)) : 20.0;
    }();
    auto prog_now = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double prog_t0 = prog_now();
    double prog_last = prog_t0;
    const int prog_chunks_total = (T + opts_.max_chunk - 1) / opts_.max_chunk;
    const int prog_nblocks = cfg_.num_blocks();
    auto progress_beat = [&](const char* stage, int chunk_idx, int layer_done, bool force) {
        if (!prog_on) return;
        const double now = prog_now();
        if (!force && (now - prog_last) < prog_interval) return;
        prog_last = now;
        auto& g0 = impl_->gpus[0];
        // Relaxed poll of pending phase events (non-blocking); never sync a stream here.
        auto poll0 = [](cudaEvent_t s, cudaEvent_t e, bool& pend, double& acc) {
            if (pend && cudaEventQuery(e) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, s, e) == cudaSuccess) acc += (double)ms;
                pend = false;
            }
        };
        poll0(g0.ev_ph_idx_s, g0.ev_ph_idx_e, g0.ph_idx_pend, g0.ph_idx_ms);
        poll0(g0.ev_ph_attn_s, g0.ev_ph_attn_e, g0.ph_attn_pend, g0.ph_attn_ms);
        poll0(g0.ev_ph_d2h_s, g0.ev_ph_d2h_e, g0.ph_d2h_pend, g0.ph_d2h_ms);
        int cur_dev = -1; cudaGetDevice(&cur_dev);
        cudaSetDevice(g0.dev_id);
        size_t vfree = 0, vtot = 0; cudaMemGetInfo(&vfree, &vtot);
        cudaSetDevice(cur_dev);
        double rss_gib = 0.0;
        if (FILE* f = std::fopen("/proc/self/statm", "r")) {
            long sz = 0, res = 0;
            if (std::fscanf(f, "%ld %ld", &sz, &res) == 2) rss_gib = (double)res * 4096.0 / 1073741824.0;
            std::fclose(f);
        }
        const int tokens_done = chunk_idx * opts_.max_chunk;
        const double elapsed = now - prog_t0;
        const double frac = (prog_chunks_total > 0) ? ((double)chunk_idx + (double)layer_done / std::max(1, prog_nblocks)) / (double)prog_chunks_total : 0.0;
        const double eta = (frac > 0.001) ? elapsed * (1.0 - frac) / frac : -1.0;
        const double accounted_ms = g0.ph_idx_ms + g0.ph_attn_ms + g0.ph_d2h_ms;
        const double other_ms = (elapsed * 1000.0 > accounted_ms) ? (elapsed * 1000.0 - accounted_ms) : 0.0;
        std::fprintf(stderr,
            "[nc-progress] stage=%s chunk=%d/%d layer=%d/%d prompt_done=%d/%d elapsed_s=%.1f eta_s=%.1f "
            "idx_ms=%.1f attn_paged_span_ms=%.1f d2h_ms=%.1f other_unmeasured_ms=%.1f "
            "kv_copy_ms=%.1f kv_wait_ms=%.1f gather_ms=%.1f "
            "idx_calls=%llu attn_calls=%llu skipped=%llu/%llu/%llu paged_windows=%llu kv_paged=%d "
            "rss_gib=%.2f vram_free_mib=%.1f relaxed=1\n",
            stage, chunk_idx + 1, prog_chunks_total, layer_done, prog_nblocks, tokens_done, T, elapsed, eta,
            g0.ph_idx_ms, g0.ph_attn_ms, g0.ph_d2h_ms, other_ms,
            g0.kv_copy_ms, g0.kv_wait_ms, g0.kv_topk_gather_ms,
            (unsigned long long)g0.ph_idx_calls, (unsigned long long)g0.ph_attn_calls,
            (unsigned long long)g0.ph_idx_skipped, (unsigned long long)g0.ph_attn_skipped,
            (unsigned long long)g0.ph_d2h_skipped,
            (unsigned long long)g0.prefill_paged_windows, (int)g0.kv_host_paged,
            rss_gib, (double)vfree / 1048576.0);
        std::fflush(stderr);
    };

    int done = 0;
    while (done < T) {
        const int chunk = std::min(T - done, opts_.max_chunk);
        progress_beat("chunk_begin", done / opts_.max_chunk, 0, true);
        const bool is_last_chunk = (done + chunk == T);
        const bool had_prev = (cur_pos_ > 0);

        const int pslot = impl_->pos_ring_cur;
        const int emb_slots = (opts_.max_chunk >= 48) ? 8 : ((opts_.max_chunk >= 24) ? 4 : 1);
        uint16_t* emb_dst = (chunk <= 6 && emb_slots > 1)
            ? (impl_->h_emb_stage + (size_t)(pslot & (emb_slots - 1)) * 6u * (size_t)H)
            : impl_->h_emb_stage;
        impl_->prefix_kv.on_trunk_write(cur_pos_, token_ids ? (token_ids + done) : nullptr, chunk, impl_->checkpoints);
        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, emb_dst);
        } else {
            std::memcpy(emb_dst, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }

        // Determine if LM head should be folded into Whole-Pass CUDA Graph
        int lm_mode = 0;
        if (is_last_chunk) {
            if (verify_lm_mode > 0) lm_mode = verify_lm_mode; // 2 = Vlen greedy argmax, 3 = Vlen logits
            else if (out_greedy_id != nullptr && !need_full_logits) lm_mode = 1;
        }

        const bool det_validate = nc_validate_deterministic();
        // Fast path: Whole-Pass CUDA Graph per GPU for T <= 6 (ALL 40 layers + 72 AllReduces + LM head in 1 launch/GPU!)
        if (chunk <= 6 && impl_->seg_graphs_on && !three_taps && !det_validate && !nc_kv_host_enabled() && !nc_idx8_enabled()) {
            const bool is_sparse = !nc_dsa_dense_forced() && (cur_pos_ + chunk > cfg_.dsa_topk);
            const int seq_bucket = is_sparse ? std::min(opts_.max_ctx, ((cur_pos_ + chunk + 4095) / 4096) * 4096) : 0;
            const uint64_t key = (1ULL << 60) | ((uint64_t)chunk << 0)
                               | ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 4)
                               | ((uint64_t)(is_sparse ? 1 : 0) << 5)
                               | ((uint64_t)lm_mode << 6)
                               | ((uint64_t)(seq_bucket >> 12) << 16);

            if (impl_->gpus[0].seg_graphs.find(key) == impl_->gpus[0].seg_graphs.end()) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    NC_CUDA_CHECK(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
                    tp_enqueue_whole_trunk_rank(r, chunk, is_sparse, seq_bucket, lm_mode);
                    NC_CUDA_CHECK(cudaStreamEndCapture(g.stream, &graph));
                    NC_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
                    cudaGraphDestroy(graph);
                    g.seg_graphs.emplace(key, exec);
                }
            }

            impl_->pos_ring_cur = (pslot + 1) & 31;
            impl_->h_pos_ring[pslot] = cur_pos_;

            cudaError_t r_errs[4] = {};
            impl_->tp_pool.run([&](int r) {
                auto& g = impl_->gpus[(size_t)r];
                cudaError_t ce = cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)chunk * H * 2u, cudaMemcpyHostToDevice, g.stream);
                if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.d_pos, impl_->h_pos_ring + pslot, sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                if (ce == cudaSuccess) ce = cudaGraphLaunch(g.seg_graphs[key], g.stream);
                r_errs[r] = ce;
            });
            for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
            stats_.total_expert_lookups += (uint64_t)cfg_.num_moe_layers * (uint64_t)chunk * (uint64_t)K;
            stats_.vram_expert_hits     += (uint64_t)cfg_.num_moe_layers * (uint64_t)chunk * (uint64_t)K;
        } else {
            // Eager decode (T<=6 without graphs) OR High-Throughput 4-GPU Parallel Prefill (T>6)
            const bool use_fast_ar = (chunk <= 16) && (NcTpAllReduce::packed_fast_bytes((int64_t)chunk * L, (int64_t)chunk * H) <= NcTpAllReduce::FAST_MAX_BYTES);
            const bool spill_on = [] { const char* e = std::getenv("STRATA_NC_TP_SPILL"); return e && std::atoi(e) > 0; }();
            // Match the loader's default to avoid silently falling back to
            // grouped prefill when the router selects more than ten experts.
            const char* stage_env = std::getenv("STRATA_NC_TP_SPILL_STAGE");
            const int spill_stage_cfg = stage_env && *stage_env ? std::max(1, std::atoi(stage_env)) : K;
            const bool spill_zc = spill_on && [] {
                const char* e = std::getenv("STRATA_NC_SPILL_DECODE_ZC");
                return e && std::atoi(e) != 0;
            }();
            const bool spill_ring_env = [] {
                const char* e = std::getenv("STRATA_NC_SPILL_DECODE_RING");
                return !(e && *e) || std::atoi(e) != 0;
            }();
            const bool spill_ring = spill_on && !spill_zc && spill_ring_env;
            static const bool t1_consistent = [] {
                const char* e = std::getenv("STRATA_NC_T1_CONSISTENT");
                return e && *e && std::atoi(e) != 0;
            }();
            static const bool verify_direct_env = [] {
                const char* e = std::getenv("STRATA_NC_VERIFY_DIRECT");
                return e && *e && std::atoi(e) != 0;
            }();
            const bool verify_direct_req = verify_direct_env && verify_lm_mode >= 2 &&
                                           chunk >= 2 && chunk <= 6 && !det_validate &&
                                           !t1_consistent && nc_direct_w2_deterministic() &&
                                           spill_on && spill_ring && spill_stage_cfg <= 64 &&
                                           K <= 10 && L == 768 && I == 4096 &&
                                           (!impl_->tp_phase_requested || impl_->tp_phase_decode_active);
            const bool direct_moe  = !det_validate && (chunk <= 6) &&
                                     !(t1_consistent && chunk == 1) &&
                                     (!spill_on || (chunk == 1 && K <= spill_stage_cfg) ||
                                      verify_direct_req);
            auto verify_direct_for = [&](const MoeLayerWeights& m) -> bool {
                return verify_direct_req && m.tp_spill_count > 0 && m.tp_spill_stage <= 64 &&
                       (m.tp_phase_decode_resident || !impl_->tp_phase_requested);
            };
            if (verify_direct_env && verify_lm_mode >= 2 && chunk >= 2 && chunk <= 6 && !t1_consistent) {
                static std::atomic<int> direct_logged{0};
                static std::atomic<int> fallback_logged{0};
                if (verify_direct_req) {
                    int expected = 0;
                    if (direct_logged.compare_exchange_strong(expected, 1)) {
                        std::fprintf(stderr, "[nc-tp][verify] dispatch=verify_direct T=%d profile=%s spill_ring=%d stage_cfg=%d phase=%d\n",
                                     chunk, nc_direct_w2_deterministic() ? "deterministic" : "non_det_w2",
                                     (int)spill_ring, spill_stage_cfg, (int)impl_->tp_phase_requested);
                    }
                } else {
                    const char* why = !nc_direct_w2_deterministic() ? "det_w2_off" :
                                      !spill_on ? "spill_off" :
                                      !spill_ring ? "spill_ring_off" :
                                      spill_stage_cfg > 64 ? "stage_gt64" :
                                      K > 10 ? "K_gt10" :
                                      (L != 768 || I != 4096) ? "geometry" :
                                      (impl_->tp_phase_requested && !impl_->tp_phase_decode_active) ? "phase_not_decode" :
                                      "conditions";
                    int expected = 0;
                    if (fallback_logged.compare_exchange_strong(expected, 1)) {
                        std::fprintf(stderr, "[nc-tp][verify] dispatch=fallback reason=%s T=%d spill_ring=%d stage_cfg=%d\n",
                                     why, chunk, (int)spill_ring, spill_stage_cfg);
                    }
                }
            }
            const bool fused_ar_t1 = !t1_consistent && !det_validate && (chunk == 1) &&
                                     use_fast_ar && direct_moe && impl_->tp_ar.producer_supported();
            // Optional Phase 11.9 experiment: enable producer-fused AR for
            // T=2..6 direct verification as well as the established T=1 path.
            // Default off keeps the Phase 11.8 execution byte-identical.
            static const bool fused_ar_verify_env = [] {
                const char* e = std::getenv("STRATA_NC_FUSED_AR_VERIFY");
                return e && *e && std::atoi(e) != 0;
            }();
            const char* q4w_env = std::getenv("STRATA_NC_Q4_WMMA_DECODE");
            const bool q4w_decode_on = q4w_env != nullptr && std::atoi(q4w_env) != 0;
            auto producer_q4 = [](const NcLinearWeight& w) -> bool {
                return w.is_q4 && w.q4_q != nullptr && w.q4_sc != nullptr &&
                       w.N > 0 && w.K > 0 && (w.K & 255) == 0;
            };
            bool fused_ar_verify = false;
            if (fused_ar_verify_env && verify_direct_req && direct_moe && use_fast_ar &&
                chunk >= 2 && chunk <= 6 && !q4w_decode_on &&
                cfg_.num_residuals == 3 && H <= 6144 && (H & 127) == 0 &&
                impl_->tp_ar.producer_supported() &&
                ((int64_t)chunk * L & 3) == 0 && ((int64_t)chunk * H & 7) == 0 &&
                NcTpAllReduce::packed_fast_bytes(0, (int64_t)chunk * H) <= NcTpAllReduce::FAST_MAX_BYTES &&
                NcTpAllReduce::packed_fast_bytes((int64_t)chunk * L, (int64_t)chunk * H) <= NcTpAllReduce::FAST_MAX_BYTES) {
                fused_ar_verify = true;
                for (int rr = 0; rr < TP && fused_ar_verify; ++rr) {
                    for (int bb = 0; bb < cfg_.num_blocks(); ++bb) {
                        const auto& sp = cfg_.blocks[(size_t)bb];
                        const auto& bw = impl_->tp_blocks[(size_t)rr][(size_t)bb];
                        const NcLinearWeight& wo = (sp.mixer == MixerKind::GDP) ? bw.gdp.wo : bw.dsa.wo;
                        if (!producer_q4(wo)) { fused_ar_verify = false; break; }
                        if (sp.ffn == FfnKind::DENSE) {
                            if (!producer_q4(bw.dense.w2)) { fused_ar_verify = false; break; }
                        } else if (sp.ffn == FfnKind::MOE) {
                            const auto& mm = bw.moe;
                            if (!producer_q4(mm.shared_w2) || !verify_direct_for(mm) ||
                                !(mm.tp_spill_count == 0 || spill_zc || spill_ring)) {
                                fused_ar_verify = false; break;
                            }
                        }
                    }
                }
            }
            const bool fused_ar_on = fused_ar_t1 || fused_ar_verify;
            // Both producer epilogues can emit the same [T,K] signed bytes and
            // trailing [T,K/128] scales as k_s8k_act_prep for direct verify.
            // The producer and its Q4 consumer share g.stream and d_act_q8.
            // Only T=1 uses the producer all-reduce.
            const bool verify_prep = verify_direct_req;
            const bool norm_prep = fused_ar_on ||
                (verify_prep && R == 3 && H <= 6144 && (H & 127) == 0);
            static const bool wide_fuse_wr_on = [] {
                const char* e = std::getenv("STRATA_NC_WIDE_FUSE_WR");
                return !(e && *e) || std::atoi(e) != 0;
            }();
            const bool overlap_sh_ar = (TP == 2) && !direct_moe && !use_fast_ar && !fused_ar_on && !det_validate;
            static const bool prefill_overlap = [] {
                const char* e = std::getenv("STRATA_NC_TP_PREFILL_OVERLAP");
                return e && std::atoi(e) == 1;
            }();
            const bool overlap_tp2 = overlap_sh_ar && prefill_overlap && chunk >= 128;
            if (overlap_tp2 && done == 0)
                std::fprintf(stderr, "[nc-tp] prefill overlap=mixer+latent+shared chunk=%d\n", chunk);

            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaMemcpyAsync(g.d_emb_in, emb_dst, (size_t)chunk * H * 2u, cudaMemcpyHostToDevice, g.stream));
                nc_embed_to_wide_streams(g.d_emb_in, g.d_streams, chunk, H, R, g.stream);
            }

            const int n_blocks = cfg_.num_blocks();
            // Optional parity diagnostic: dump rank0 wide-residual streams after
            // every block of the first T1 decode forward (default off).
            const char* t1_tap_path = std::getenv("STRATA_NC_T1_TAP");
            static bool t1_tap_done = false;
            static int t1_tap_calls = 0;
            const char* t1_tap_at_env = std::getenv("STRATA_NC_T1_TAP_AT");
            const int t1_tap_at = (t1_tap_at_env && *t1_tap_at_env) ? std::atoi(t1_tap_at_env) : 0;
            int t1_tap_step = -1;
            if (chunk == 1) t1_tap_step = t1_tap_calls++;
            const char* t1_tap_all_env = std::getenv("STRATA_NC_T1_TAP_ALL");
            const bool t1_tap_all = t1_tap_all_env && *t1_tap_all_env && std::atoi(t1_tap_all_env) != 0;
            const bool t1_tap_on = t1_tap_path && *t1_tap_path && chunk == 1 &&
                (t1_tap_all || (t1_tap_step == t1_tap_at && !t1_tap_done)) && TP >= 1;
            FILE* t1_tap_fp = nullptr;
            if (t1_tap_on) {
                t1_tap_fp = std::fopen(t1_tap_path, t1_tap_all ? "ab" : "wb");
                if (!t1_tap_fp) std::fprintf(stderr, "[nc] WARN: cannot open T1 tap file %s\n", t1_tap_path);
            }
            static const bool chain_verify = [] {
                const char* e = std::getenv("STRATA_NC_VERIFY_SHORTCUT");
                return e && std::atoi(e) == 1;
            }();
            bool gate_ready[4] = {};
            // Finish the current FFN and prepare the next MoE shortcut while
            // the new FP32 residual is still in registers. The previous aux
            // work has joined the main stream before the FFN result is used.
            auto finish_ffn = [&](int b, int r, const __nv_bfloat16* update,
                                  const __nv_bfloat16* extra) {
                auto& g = impl_->gpus[(size_t)r];
                const auto& blocks = impl_->tp_blocks[(size_t)r];
                const auto& conn = blocks[b].ffn_conn;
                gate_ready[r] = false;
                if (chain_verify && fused_ar_verify && b+1 < n_blocks &&
                    cfg_.blocks[b+1].ffn == FfnKind::MOE) {
                    const auto& m = blocks[b+1].moe;
                    if (producer_q4(m.gate) && m.gate.K == H && producer_q4(m.down_proj) &&
                        m.down_proj.K == H && g.d_act_q8_aux) {
                        nc_wide_write_read_norm(g.d_streams, update, conn.d_write_logit, conn.d_ret_logit,
                            cfg_.wide_max_forget, m.d_shortcut_read_logit, m.shortcut_pre_norm,
                            g.d_shortcut, H, cfg_.norm_eps, g.stream, pb, g.d_act_q8_aux, chunk, extra);
                        gate_ready[r] = true;
                        return;
                    }
                }
                nc_wide_write(g.d_streams, update, extra, conn.d_write_logit, conn.d_ret_logit,
                              cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
            };
            for (int b = 0; b < n_blocks; ++b) {
                progress_beat("layer", done / opts_.max_chunk, b, false);
                const auto& spec = cfg_.blocks[(size_t)b];

                // Mixer stage across all TP ranks simultaneously
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

                    if (spec.ffn == FfnKind::MOE) {
                        if (fused_ar_t1 && (bw.moe.tp_spill_count == 0 || spill_zc || spill_ring)) {
                            // T=1 decode: run shortcut router + routed experts on the auxiliary
                            // stream while the main stream runs attention/mixer, then shared FFN.
                            // For spill_ring the GPU stages selected spilled experts into tagged
                            // VRAM ring slots and patches top-k ids without any router D2H sync.
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_start, g.stream));
                            NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_aux_start, 0));
                            nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                 bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                 chunk, H, R, cfg_.norm_eps, g.copy_stream, pb, nullptr);
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_read_done, g.copy_stream));
                            impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, chunk, nullptr,
                                                           g.copy_stream, g.d_act_q8_aux);
                            auto& m = bw.moe;
                            const size_t eb_total = m.eb.total(), off_s1 = m.eb.w1_packed,
                                         off_w2 = off_s1 + m.eb.w1_scale, off_s2 = off_w2 + m.eb.w2_packed;
                            const bool phase_resident = m.tp_phase_decode_resident;
                            const bool ring_stage = spill_ring && !phase_resident && m.tp_spill_count > 0;
                            const int d_e0 = impl_->tp_exp_start[(size_t)r];
                            const int d_e1 = ring_stage ? (d_e0 + m.tp_spill_keep + m.tp_spill_stage)
                                                        : impl_->tp_exp_end[(size_t)r];
                            if (ring_stage) {
                                std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
                                if (m.ring_timing_pending && m.ev_ring_copy_end &&
                                    cudaEventQuery(m.ev_ring_copy_end) == cudaSuccess) {
                                    float ms = 0.0f;
                                    if (cudaEventElapsedTime(&ms, m.ev_ring_copy_start, m.ev_ring_copy_end) == cudaSuccess)
                                        m.ring_copy_ms += (double)ms;
                                    m.ring_timing_pending = false;
                                }
                                if (m.ev_ring_copy_start)
                                    (void)cudaEventRecord(m.ev_ring_copy_start, g.copy_stream);
                                nc_tp_spill_ring_stage_patch(
                                    g.d_topk_ids, m.d_tp_slot_map, m.tp_host_spill, m.d_expert_pool,
                                    eb_total, d_e0, impl_->tp_exp_end[(size_t)r] - d_e0,
                                    m.tp_spill_keep, m.tp_spill_stage, K,
                                    m.d_tp_ring_expert, m.d_tp_ring_last_use, m.d_tp_ring_seq,
                                    m.d_tp_ring_stats, m.d_tp_ring_task_hs, g.copy_stream);
                                if (m.ev_ring_copy_end) {
                                    (void)cudaEventRecord(m.ev_ring_copy_end, g.copy_stream);
                                    m.ring_timing_pending = true;
                                }
                                if (m.h_tp_ring_stats && nc_export_spill_stats_enabled()) {
                                    (void)cudaMemcpyAsync(m.h_tp_ring_stats, m.d_tp_ring_stats,
                                                          4 * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                                          g.copy_stream);
                                }
                            }
                            nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                           g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                                           E, K, L, I, cfg_.clamp_scale, g.copy_stream,
                                                           d_e0, d_e1,
                                                           (spill_zc || phase_resident) ? m.d_tp_slot_map : nullptr,
                                                           (spill_zc || phase_resident) ? m.tp_host_spill : nullptr,
                                                           (phase_resident && m.tp_phase_policy_enabled) ? m.d_policy_counts : nullptr,
                                                           g.d_expert_partials, nc_direct_w2_deterministic(),
                                                           m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                            NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, g.copy_stream));
                            if (phase_resident && m.tp_phase_stats_enabled &&
                                m.d_phase_stats != nullptr && m.h_phase_stats != nullptr) {
                                nc_tp_phase_count(g.d_topk_ids, m.d_tp_slot_map, d_e0,
                                                  impl_->tp_exp_end[(size_t)r] - d_e0, m.tp_spill_keep,
                                                  m.tp_phase_base_slots, K,
                                                  reinterpret_cast<unsigned long long*>(m.d_phase_stats), g.copy_stream);
                                NC_CUDA_CHECK(cudaMemcpyAsync(m.h_phase_stats, m.d_phase_stats,
                                                              5 * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                                              g.copy_stream));
                            }
                        } else {
                            if (!gate_ready[r])
                                nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                                     bw.moe.shortcut_pre_norm, g.d_shortcut,
                                                     chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                            const bool direct = verify_direct_for(bw.moe);
                            // Q4 gate/down use only the auxiliary activation image.
                            // Record after the shortcut read so the mixer may update
                            // streams without a second event or a shared scratch race.
                            const bool aux = direct && bw.moe.gate.is_q4 && bw.moe.down_proj.is_q4;
                            if (aux) {
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_router, g.stream));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_router, 0));
                            }
                            auto route = [&] {
                                impl_->queue_moe_router_direct(g, bw.moe, cfg_, g.d_shortcut, chunk,
                                    nullptr, aux ? g.copy_stream : nullptr,
                                    aux ? g.d_act_q8_aux : nullptr, direct, gate_ready[r]);
                            };
                            if (!aux) route();
                            if (direct) {
                                // Actual speculative verify window: route and run routed
                                // experts on the aux stream with no router D2H copy.
                                auto& m = bw.moe;
                                if (!aux) {
                                    NC_CUDA_CHECK(cudaEventRecord(g.ev_router, g.stream));
                                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_router, 0));
                                }
                                const size_t eb_total = m.eb.total();
                                const size_t off_s1 = m.eb.w1_packed;
                                const size_t off_w2 = off_s1 + m.eb.w1_scale;
                                const size_t off_s2 = off_w2 + m.eb.w2_packed;
                                const int d_e0 = impl_->tp_exp_start[(size_t)r];
                                const int d_local_E = impl_->tp_exp_end[(size_t)r] - d_e0;
                                const bool use_ring = !m.tp_phase_decode_resident;
                                // The verify ring writes the same physical slots as prefill.
                                // Invalidate the host tags even if no T=1 round follows.
                                if (use_ring)
                                    std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
                                auto run_experts = [&] {
                                    if (aux) route();
                                    nc_mxfp4_experts_gpu_verify_direct(
                                        g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                        g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                        m.d_tp_slot_map, d_e0, d_local_E, chunk, K, L, I, cfg_.clamp_scale,
                                        use_ring ? 1 : 0, m.tp_spill_keep, m.tp_spill_stage,
                                        m.d_tp_ring_expert, m.d_tp_ring_last_use, m.d_tp_ring_seq,
                                        m.d_tp_ring_stats, m.tp_host_spill,
                                        g.d_verify_groups, g.d_verify_subgroups,
                                        g.d_verify_task_tok, g.d_verify_task_wt, g.d_verify_task_slot,
                                        g.d_verify_copy_hs, g.d_verify_meta,
                                        g.d_verify_partials, g.d_verify_hq,
                                        (m.tp_phase_decode_resident && m.tp_phase_policy_enabled)
                                            ? m.d_policy_counts : nullptr,
                                        m.w2_layout == ExpertW2Layout::ColumnCell128x32,
                                        g.copy_stream);
                                };
                                // Capture only the single-stream body. Host slot invalidation
                                // and the per-round producer/consumer events stay outside.
                                // Phase residency can rebind scratch, so it must run eagerly.
                                static const bool verify_graph = [] {
                                    const char* e = std::getenv("STRATA_NC_VERIFY_MOE_GRAPH");
                                    return e && std::atoi(e) == 1;
                                }();
                                if (verify_graph && aux && TP == 2 && use_ring && !impl_->tp_phase_requested) {
                                    const uint64_t key = (3ULL << 60) | ((uint64_t)b << 4)
                                        | ((uint64_t)gate_ready[r] << 3) | (uint64_t)chunk;
                                    if (!impl_->run_segment(g, key, run_experts, err, g.copy_stream)) return false;
                                } else {
                                    run_experts();
                                }
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, g.copy_stream));
                            } else if (nc_moe_gpu_plan_enabled(chunk, L, I)) {
                                cudaEventRecord(g.ev_plan_start, g.stream);
                            } else {
                                if (spill_on) cudaEventRecord(g.ev_router, g.stream);
                                if (!direct_moe && r == 0) {
                                    cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)chunk * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
                                    cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)chunk * K * sizeof(float),   cudaMemcpyDeviceToHost, g.stream);
                                    cudaEventRecord(g.ev_router, g.stream);
                                }
                            }
                        }
                    }

                    const bool mix_act_prep = norm_prep &&
                        ((spec.mixer == MixerKind::GDP) ? bw.gdp.w_fused_in.is_q4 : bw.dsa.w_fused_in.is_q4);
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                         mix_act_prep ? g.d_act_q8 : nullptr);
                    if (three_taps && (b == 3 || b == 21)) {
                        nc_tap_store_bf16(g.d_normed, g.d_fuse_in + (b == 3 ? 0 : H),
                                          chunk, H, cfg_.norm_eps, g.stream);
                    }
                    NcTpProducerAr mix_ar{};
                    if (fused_ar_on) mix_ar = impl_->tp_ar.producer_ar(r, nullptr, 0, g.d_mixer_out, (int64_t)chunk * H);
                    if (spec.mixer == MixerKind::GDP) {
                        tp_enqueue_gdp_rank(r, b, g.d_normed, g.d_mixer_out, chunk, fused_ar_on ? &mix_ar : nullptr, mix_act_prep);
                    } else {
                        tp_enqueue_dsa_rank(r, b, false, g.d_normed, g.d_mixer_out, cur_pos_, chunk, nullptr, false, 0,
                                            fused_ar_on ? &mix_ar : nullptr, mix_act_prep);
                    }
                    if (use_fast_ar && !fused_ar_on) impl_->tp_ar.launch_fast_bf16(r, g.d_mixer_out, (int64_t)chunk * H, g.stream);
                }

                // Shortcut routing reads the pre-mixer state. The routed experts
                // can run before the shared FFN without changing either reduction.
                if (!use_fast_ar && !direct_moe && spec.ffn == FfnKind::MOE && (TP == 4 || overlap_tp2)) {
                    // TP4 has dedicated DMA streams. TP2 enqueues both peer pulls,
                    // the peer-read fences and the adds on the supplied streams.
                    // Join each result before consuming it or reusing d_large_peer.
                    auto start_ar = [&](bool latent, __nv_bfloat16** bf16) -> bool {
                        cudaStream_t aux[2] = {};
                        if (overlap_tp2) {
                            for (int r = 0; r < 2; ++r) {
                                auto& g = impl_->gpus[r];
                                aux[r] = g.copy_stream;
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_start, g.stream));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(aux[r], g.ev_aux_start, 0));
                            }
                        }
                        auto ar_streams = overlap_tp2 ? aux : streams;
                        if (latent)
                            impl_->tp_ar.allreduce_large_f32_begin(lat_ptrs, (int64_t)chunk * L, ar_streams);
                        else
                            impl_->tp_ar.allreduce_large_bf16_begin(bf16, (int64_t)chunk * H, ar_streams);
                        if (overlap_tp2) {
                            for (int r = 0; r < 2; ++r) {
                                auto& g = impl_->gpus[r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, aux[r]));
                            }
                        }
                        return true;
                    };
                    auto join_ar = [&]() -> bool {
                        if (overlap_tp2) {
                            for (int r = 0; r < 2; ++r) {
                                auto& g = impl_->gpus[r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                            }
                        } else {
                            impl_->tp_ar.allreduce_large_wait(streams);
                        }
                        return true;
                    };
                    if (!start_ar(false, mix_ptrs)) return false;
                    tp_dispatch_and_run_moe_prefill(b, false, chunk);
                    if (!join_ar()) return false;

                    // 2. Kick off latent_accum AllReduce (12 MiB f32) asynchronously while SMs run wide_write + shared_w1/w2!
                    if (!start_ar(true, nullptr)) return false;
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        auto& m = bw.moe;
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                        nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)chunk * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I);
                        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    if (!join_ar()) return false;

                    // 3. Kick off shared_out AllReduce (24 MiB bf16) asynchronously while SMs run latent_norm + up_proj!
                    if (!start_ar(false, sh_ptrs)) return false;
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, chunk, L, cfg_.norm_eps, g.stream, nullptr);
                        nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    }
                    if (!join_ar()) return false;

                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                    continue;
                }

                if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(mix_ptrs, (int64_t)chunk * H, streams);

                // FFN stage across all TP ranks simultaneously
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    if (fused_ar_t1 && spec.ffn == FfnKind::MOE && (bw.moe.tp_spill_count == 0 || spill_zc || spill_ring))
                        NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_aux_read_done, 0));
                    const bool wide_fuse_here = wide_fuse_wr_on && (fused_ar_on || verify_prep) &&
                        R == 3 && (H & 3) == 0 && H <= 6144 &&
                        (spec.ffn == FfnKind::DENSE || spec.ffn == FfnKind::MOE);
                    if (!wide_fuse_here) {
                        nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                      bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                    if (spec.ffn == FfnKind::DENSE) {
                        const bool dense_prep = norm_prep && bw.dense.w1.is_q4;
                        if (wide_fuse_here) {
                            nc_wide_write_read_norm(g.d_streams, g.d_mixer_out,
                                bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                cfg_.wide_max_forget, bw.ffn_conn.d_read_logit, bw.ffn_norm,
                                g.d_ffn_in, H, cfg_.norm_eps, g.stream, pb,
                                dense_prep ? g.d_act_q8 : nullptr, chunk);
                        } else {
                            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                                 bw.ffn_norm, g.d_ffn_in,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                                 dense_prep ? g.d_act_q8 : nullptr);
                        }
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  nullptr, dense_prep);
                        const bool dense_act_prep = bw.dense.w2.is_q4 &&
                            (fused_ar_on || (verify_prep && (l_dense_I & 255) == 0));
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * l_dense_I, cfg_.clamp_scale, g.stream, nullptr, l_dense_I,
                                                 dense_act_prep ? g.d_act_q8 : nullptr);
                        NcTpProducerAr dense_ar{};
                        if (fused_ar_on) dense_ar = impl_->tp_ar.producer_ar(r, nullptr, 0, g.d_ffn_out, (int64_t)chunk * H);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  fused_ar_on ? &dense_ar : nullptr, dense_act_prep);
                        if (use_fast_ar && !fused_ar_on) impl_->tp_ar.launch_fast_bf16(r, g.d_ffn_out, (int64_t)chunk * H, g.stream);
                    } else if (spec.ffn == FfnKind::MOE) {
                        auto& m = bw.moe;
                        const bool shared_prep = norm_prep && m.shared_w1.is_q4;
                        if (wide_fuse_here) {
                            nc_wide_write_read_norm(g.d_streams, g.d_mixer_out,
                                bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                cfg_.wide_max_forget, bw.ffn_conn.d_read_logit, bw.ffn_norm,
                                g.d_ffn_in, H, cfg_.norm_eps, g.stream, pb,
                                shared_prep ? g.d_act_q8 : nullptr, chunk);
                        } else {
                            nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                                 bw.ffn_norm, g.d_ffn_in,
                                                 chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr,
                                                 shared_prep ? g.d_act_q8 : nullptr);
                        }
                        nc_linear(g.cublas, g.d_ffn_in, m.shared_w1, g.d_shared_inter, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems,
                                  nullptr, shared_prep);
                        const bool shared_act_prep = m.shared_w2.is_q4 &&
                            (fused_ar_on || (verify_prep && (l_sh_I & 255) == 0));
                        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)chunk * l_sh_I, cfg_.clamp_scale, g.stream, nullptr, l_sh_I,
                                                 shared_act_prep ? g.d_act_q8 : nullptr);
                        // When the routed-output all-reduce is fused into shared_w2's producer
                        // epilogue, run shared_w2 after the routed expert accumulation so both
                        // local partials are ready before the last CTA exchanges them.
                        if (!fused_ar_on)
                            nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream,
                                      nullptr, g.d_act_q8, g.fp8_deq_elems, nullptr, shared_act_prep);
                        if (direct_moe) {
                            const bool aux_routed = fused_ar_on && (m.tp_spill_count == 0 || spill_zc || spill_ring);
                            const size_t eb_total = m.eb.total(), off_s1 = m.eb.w1_packed, off_w2 = off_s1 + m.eb.w1_scale, off_s2 = off_w2 + m.eb.w2_packed;
                            const int e0_rank = impl_->tp_exp_start[(size_t)r];
                            int e1_rank = impl_->tp_exp_end[(size_t)r];
                            if (m.tp_spill_count > 0 && !spill_zc && !spill_ring) {
                                if (chunk != 1) {
                                    err = "TP spill decode requires T=1";
                                    return false;
                                }
                                const size_t n_sel = (size_t)chunk * (size_t)K;
                                // Router was queued before the mixer/shared FFN. Wait only for router-ready,
                                // then issue cold-expert H2D prefetches on the copy stream while the GPU
                                // finishes mixer + shared FFN on the main stream.
                                NC_CUDA_CHECK(cudaEventSynchronize(g.ev_router));
                                NC_CUDA_CHECK(cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, n_sel * sizeof(int32_t),
                                                              cudaMemcpyDeviceToHost, g.copy_stream));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_router, g.copy_stream));
                                NC_CUDA_CHECK(cudaEventSynchronize(g.ev_router));
                                std::fill(m.tp_prefill_stage_expert.begin(), m.tp_prefill_stage_expert.end(), -1);
                                bool patched = false, any_copy = false;
                                size_t spilled_sel = 0;
                                for (size_t kk = 0; kk < n_sel; ++kk) {
                                    const int e = g.h_topk_ids[kk];
                                    if (e < e0_rank || e >= e1_rank) continue;
                                    const int idx = e - e0_rank;
                                    if ((size_t)idx < m.tp_route_counts.size()) m.tp_route_counts[(size_t)idx]++;
                                    const int rslot = m.tp_expert_slot[(size_t)idx];
                                    if (rslot >= 0) {
                                        m.tp_sel_resident++;
                                        g.h_topk_ids[kk] = e0_rank + rslot;
                                        patched = true;
                                        continue;
                                    }
                                    spilled_sel++;
                                    m.tp_sel_spilled++;
                                    int slot = -1;
                                    for (int s = 0; s < m.tp_spill_stage; ++s) {
                                        if (m.tp_stage_expert[(size_t)s] == idx) { slot = s; break; }
                                    }
                                    if (slot >= 0) {
                                        m.tp_ring_hits++;
                                        m.tp_stage_last_use[(size_t)slot] = ++m.tp_stage_seq;
                                    } else {
                                        m.tp_ring_misses++;
                                        for (int s = 0; s < m.tp_spill_stage; ++s) {
                                            if (m.tp_stage_expert[(size_t)s] < 0) { slot = s; break; }
                                        }
                                        if (slot < 0) {
                                            slot = 0;
                                            for (int s = 1; s < m.tp_spill_stage; ++s) {
                                                if (m.tp_stage_last_use[(size_t)s] < m.tp_stage_last_use[(size_t)slot]) slot = s;
                                            }
                                        }
                                        if (!any_copy && m.tp_timing_pending && m.ev_spill_copy_end &&
                                            cudaEventQuery(m.ev_spill_copy_end) == cudaSuccess) {
                                            float ms = 0.0f;
                                            if (cudaEventElapsedTime(&ms, m.ev_spill_copy_start, m.ev_spill_copy_end) == cudaSuccess) {
                                                if (!m.tp_prefill_span_active) m.tp_copy_ms += (double)ms;
                                            }
                                            if (!m.tp_prefill_span_active && m.ev_spill_wait_end &&
                                                cudaEventQuery(m.ev_spill_wait_end) == cudaSuccess) {
                                                float ws = 0.0f;
                                                if (cudaEventElapsedTime(&ws, m.ev_spill_wait_start, m.ev_spill_wait_end) == cudaSuccess)
                                                    m.tp_wait_ms += (double)ws;
                                            }
                                            m.tp_timing_pending = false;
                                        }
                                        if (m.ev_spill_copy_start && !any_copy)
                                            NC_CUDA_CHECK(cudaEventRecord(m.ev_spill_copy_start, g.copy_stream));
                                        const int hs = m.tp_spill_slot[(size_t)idx];
                                        NC_CUDA_CHECK(cudaMemcpyAsync(m.gpu_slot_base(m.tp_spill_keep + slot, m.eb),
                                                                      m.tp_host_spill + (size_t)hs * eb_total,
                                                                      eb_total, cudaMemcpyHostToDevice, g.copy_stream));
                                        m.tp_h2d_calls++;
                                        m.tp_h2d_bytes += eb_total;
                                        m.tp_stage_expert[(size_t)slot] = idx;
                                        m.tp_stage_last_use[(size_t)slot] = ++m.tp_stage_seq;
                                        any_copy = true;
                                    }
                                    g.h_topk_ids[kk] = e0_rank + m.tp_spill_keep + slot;
                                    patched = true;
                                }
                                if (patched) {
                                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_topk_ids, g.h_topk_ids, n_sel * sizeof(int32_t),
                                                                  cudaMemcpyHostToDevice, g.stream));
                                }
                                if (any_copy) {
                                    NC_CUDA_CHECK(cudaEventRecord(g.ev_spill_ready[0], g.copy_stream));
                                    if (m.ev_spill_copy_end) NC_CUDA_CHECK(cudaEventRecord(m.ev_spill_copy_end, g.copy_stream));
                                    if (m.ev_spill_wait_start) NC_CUDA_CHECK(cudaEventRecord(m.ev_spill_wait_start, g.stream));
                                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_spill_ready[0], 0));
                                    if (m.ev_spill_wait_end) NC_CUDA_CHECK(cudaEventRecord(m.ev_spill_wait_end, g.stream));
                                    m.tp_wait_count++;
                                    m.tp_timing_pending = true;
                                    m.tp_prefill_span_active = 0;
                                }
                                (void)spilled_sel;
                                e1_rank = e0_rank + m.tp_spill_keep + m.tp_spill_stage;
                            }
                            if (!aux_routed) {
                                if (verify_direct_for(m)) {
                                    // Routed verify experts were launched on copy_stream in
                                    // the mixer stage and overlap attention + shared FFN.
                                    NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                                } else if (chunk == 1) {
                                    nc_mxfp4_experts_gpu_direct_t1(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                                   g.d_topk_ids, g.d_topk_wts, g.d_moe_inter, g.d_latent_accum,
                                                                   E, K, L, I, cfg_.clamp_scale, g.stream,
                                                                   e0_rank, e1_rank,
                                                                   (spill_zc || m.tp_phase_decode_resident) ? m.d_tp_slot_map : nullptr,
                                                                   (spill_zc || m.tp_phase_decode_resident) ? m.tp_host_spill : nullptr,
                                                                   nullptr, g.d_expert_partials, nc_direct_w2_deterministic(),
                                                                   m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                                } else {
                                    nc_mxfp4_experts_gpu_direct_small(g.d_latent_in, m.d_expert_pool, eb_total, off_s1, off_w2, off_s2,
                                                                      g.d_topk_ids, g.d_topk_wts, g.d_groups, g.d_task_tok, g.d_task_wt,
                                                                      g.d_moe_inter, g.d_latent_accum, chunk, E, K, L, I, cfg_.clamp_scale, g.stream,
                                                                      e0_rank, e1_rank,
                                                                      m.w2_layout == ExpertW2Layout::ColumnCell128x32);
                                }
                            } else {
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                            }
                            if (fused_ar_on) {
                                NcTpProducerAr moe_ar = impl_->tp_ar.producer_ar(r, g.d_latent_accum, (int64_t)chunk * L,
                                                                                g.d_shared_out, (int64_t)chunk * H);
                                nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, g.d_shared_out, chunk, g.d_fp8_deq, g.stream,
                                          nullptr, g.d_act_q8, g.fp8_deq_elems, &moe_ar, shared_act_prep);
                            } else if (use_fast_ar) {
                                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)chunk * L, g.d_shared_out, (int64_t)chunk * H, g.stream);
                            }
                        }
                    }
                }

                if (spec.ffn == FfnKind::DENSE) {
                    if (!use_fast_ar) impl_->tp_ar.allreduce_large_bf16(ffn_ptrs, (int64_t)chunk * H, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        finish_ffn(b, r, g.d_ffn_out, nullptr);
                    }
                } else if (spec.ffn == FfnKind::MOE) {
                    if (direct_moe) {
                        stats_.total_expert_lookups += (uint64_t)chunk * (uint64_t)K;
                        stats_.vram_expert_hits     += (uint64_t)chunk * (uint64_t)K;
                    } else {
                        if (overlap_sh_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_aux_start, g.stream));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.copy_stream, g.ev_aux_start, 0));
                            }
                            cudaStream_t sh_streams[4] = {};
                            for (int r = 0; r < TP; ++r) sh_streams[r] = impl_->gpus[(size_t)r].copy_stream;
                            impl_->tp_ar.allreduce_large_bf16(sh_ptrs, (int64_t)chunk * H, sh_streams);
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaEventRecord(g.ev_routed_done, g.copy_stream));
                            }
                        }
                        tp_dispatch_and_run_moe_prefill(b, false, chunk);
                        if (overlap_sh_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                NC_CUDA_CHECK(cudaStreamWaitEvent(g.stream, g.ev_routed_done, 0));
                            }
                            impl_->tp_ar.allreduce_large_f32(lat_ptrs, (int64_t)chunk * L, streams);
                        } else if (use_fast_ar) {
                            for (int r = 0; r < TP; ++r) {
                                auto& g = impl_->gpus[(size_t)r];
                                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                                impl_->tp_ar.launch_fast_f32_bf16(r, g.d_latent_accum, (int64_t)chunk * L, g.d_shared_out, (int64_t)chunk * H, g.stream);
                            }
                        }
                    }
                    if (!use_fast_ar && !overlap_sh_ar) impl_->tp_ar.allreduce_large_f32_bf16(lat_ptrs, (int64_t)chunk * L, sh_ptrs, (int64_t)chunk * H, streams);
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        auto& bw = impl_->tp_blocks[(size_t)r][(size_t)b];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, chunk, L, cfg_.norm_eps, g.stream, nullptr);
                        nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                        finish_ffn(b, r, g.d_routed_out, g.d_shared_out);
                    }
                }
                if (t1_tap_fp) {
                    auto& g0 = impl_->gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
                    std::vector<float> t1_tap_buf((size_t)chunk * (size_t)H * (size_t)R);
                    NC_CUDA_CHECK(cudaMemcpyAsync(t1_tap_buf.data(), g0.d_streams,
                                                  t1_tap_buf.size() * sizeof(float),
                                                  cudaMemcpyDeviceToHost, g0.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g0.stream));
                    std::fwrite(t1_tap_buf.data(), sizeof(float), t1_tap_buf.size(), t1_tap_fp);
                    std::fflush(t1_tap_fp);
                    std::fprintf(stderr, "[nc] T1 tap layer %d ffn=%d mixer=%d\n", b,
                                 (int)spec.ffn, (int)spec.mixer);
                }
            }
            if (t1_tap_fp) {
                std::fclose(t1_tap_fp);
                t1_tap_done = true;
            }

            // Final norm + save last hidden state on all TP ranks
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                nc_wide_read_rmsnorm(g.d_streams, g.d_readout_logit, g.d_final_norm_w, g.d_final_h,
                                     chunk, H, R, cfg_.norm_eps, g.stream, pb, nullptr);
                if (lm_mode == 1) {
                    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                    nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    nc_argmax_f32(g.d_logits, l_V, g.d_argmax_id, g.d_argmax_val, g.stream);
                } else if (lm_mode == 2) {
                    nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    for (int i = 0; i < chunk; ++i) {
                        nc_argmax_f32(g.d_logits + (size_t)i * l_V, l_V, g.d_argmax_id + i, g.d_argmax_val + i, g.stream);
                    }
                } else if (lm_mode == 3) {
                    nc_linear_f32(g.cublas, g.d_final_h, g.output_w, g.d_logits, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
                if (three_taps) {
                    // Reuse draft scratch on the same stream before the next MTP step.
                    // Preserve the target's hidden state and logits for verification.
                    nc_tap_store_bf16(g.d_final_h, g.d_fuse_in + 2 * H, chunk, H, cfg_.norm_eps, g.stream);
                    nc_linear(g.cublas, g.d_fuse_in, impl_->tp_mtp[(size_t)r].fuse,
                              g.d_mtp_res, chunk, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                    nc_add_bf16(g.d_final_h, g.d_mtp_res, g.d_fused_h, (int64_t)chunk * H, g.stream);
                }
            }
        }

        progress_beat("chunk_end", done / opts_.max_chunk, cfg_.num_blocks(), true);
        cur_pos_ += chunk;

        // MTP KV cache catchup during prefill / plain forward (when MTP is loaded & not inside verify!)
        if (token_ids && impl_->mtp.loaded && !impl_->mtp_defer_capture) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                if (!tp_run_mtp_batch(token_ids + done, 0 /*d_saved_last_h*/, 1, false, nullptr, false, err)) return false;
            }
            if (chunk > 1) {
                const int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    if (!tp_run_mtp_batch(token_ids + done + 1, three_taps ? 3 : 1, mtp_batch, false, nullptr, false, err)) return false;
                }
            }
        }

        // Always save last trunk hidden state after MTP boundary step (safe for both graph and eager!)
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const __nv_bfloat16* last_h = (three_taps ? g.d_fused_h : g.d_final_h) + (size_t)(chunk - 1) * H;
            cudaMemcpyAsync(g.d_saved_last_h, last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        }

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) active_tokens_.push_back(token_ids ? token_ids[done - chunk + ci] : -1);

        if (is_last_chunk) {
            if (need_full_logits) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    const __nv_bfloat16* last_h = g.d_final_h + (size_t)(chunk - 1) * H;
                    nc_linear_f32(g.cublas, last_h, g.output_w, g.d_logits, 1, g.d_fp8_deq, g.stream, nullptr, g.d_act_q8, g.fp8_deq_elems);
                }
                NcLogitPacket* packets = nullptr;
                if (sampling && sampled_dist && !out_greedy_id) {
                    NC_CUDA_CHECK(impl_->tp_screen_logits(1, *sampling, packets));
                }
                if (packets) {
                    nc_screen_dist(packets[0], packets[6], l_V, *sampling, *sampled_dist);
                } else if (out_last_logits) {
                    out_last_logits->resize((size_t)cfg_.vocab_size);
                    NC_CUDA_CHECK(impl_->tp_read_logit_row(0, out_last_logits->data()));
                    if (out_greedy_id) {
                        int best = 0; float bv = (*out_last_logits)[0];
                        for (int i = 1; i < cfg_.vocab_size; ++i) {
                            if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                        }
                        *out_greedy_id = best;
                    }
                } else {
                    for (int r = 0; r < TP; ++r) {
                        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                        NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
                    }
                }
            } else if (out_greedy_id) {
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, sizeof(float),   cudaMemcpyDeviceToHost, g.stream));
                }
                int best_id = 0; float best_val = -1e38f;
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    if (g.h_argmax_val[0] > best_val) {
                        best_val = g.h_argmax_val[0];
                        best_id  = r * l_V + g.h_argmax_id[0];
                    }
                }
                *out_greedy_id = best_id;
            } else if (!impl_->defer_final_sync) {
                for (int r = 0; r < TP; ++r) {
                    NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[(size_t)r].dev_id));
                    NC_CUDA_CHECK(cudaStreamSynchronize(impl_->gpus[(size_t)r].stream));
                }
            }
            // Optional engine-side full-vocabulary logit capture (off by default).
            // Records are [step, rank, l_V, pos, chunk, float[l_V]] in rank-major vocab order.
            const char* cap_path = std::getenv("STRATA_NC_LOGIT_CAPTURE_PATH");
            if (cap_path && *cap_path && nc_export_logit_capture_enabled() && (need_full_logits || lm_mode == 1)) {
                static FILE* cap_f = nullptr;
                static std::string cap_cur;
                static std::vector<float*> cap_host;
                static uint32_t cap_step = 0;
                if (!cap_f || cap_cur != cap_path) {
                    if (cap_f) std::fclose(cap_f);
                    cap_f = std::fopen(cap_path, "wb");
                    cap_cur = cap_path;
                    cap_step = 0;
                    if (cap_f) { const char magic[8] = {'N','C','L','O','G','I','T','1'}; std::fwrite(magic, 1, 8, cap_f); }
                    for (float*& p : cap_host) { if (p) { cudaFreeHost(p); p = nullptr; } }
                    cap_host.assign((size_t)TP, nullptr);
                    for (int r = 0; r < TP; ++r) NC_CUDA_CHECK(cudaMallocHost(&cap_host[(size_t)r], (size_t)l_V * sizeof(float)));
                }
                if (cap_f) {
                    for (int r = 0; r < TP; ++r) {
                        auto& g = impl_->gpus[(size_t)r];
                        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                        NC_CUDA_CHECK(cudaMemcpyAsync(cap_host[(size_t)r], g.d_logits,
                                                      (size_t)l_V * sizeof(float), cudaMemcpyDeviceToHost, g.stream));
                        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
                    }
                    const int32_t pos = cur_pos_ - 1;
                    for (int r = 0; r < TP; ++r) {
                        const uint32_t fields[5] = {cap_step, (uint32_t)r, (uint32_t)l_V, (uint32_t)pos, (uint32_t)chunk};
                        std::fwrite(fields, sizeof(uint32_t), 5, cap_f);
                        std::fwrite(cap_host[(size_t)r], sizeof(float), (size_t)l_V, cap_f);
                    }
                    std::fflush(cap_f);
                    cap_step++;
                }
            }
        }
    }

    // Flush per-layer spill timing and optionally snapshot all tier counters (experimental branch only).
    {
        for (int r = 0; r < impl_->tp_size; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            for (int b = 0; b < cfg_.num_blocks(); ++b) {
                auto& m = impl_->tp_blocks[(size_t)r][(size_t)b].moe;
                if (m.tp_spill_count <= 0 || !m.tp_timing_pending) continue;
                if (m.ev_spill_copy_end && cudaEventQuery(m.ev_spill_copy_end) != cudaSuccess) continue;
                float ms = 0.0f;
                if (m.ev_spill_copy_start && m.ev_spill_copy_end &&
                    cudaEventElapsedTime(&ms, m.ev_spill_copy_start, m.ev_spill_copy_end) == cudaSuccess) {
                    if (m.tp_prefill_span_active) m.tp_prefill_span_ms += (double)ms;
                    else m.tp_copy_ms += (double)ms;
                }
                if (!m.tp_prefill_span_active && m.ev_spill_wait_end &&
                    cudaEventQuery(m.ev_spill_wait_end) == cudaSuccess) {
                    float ws = 0.0f;
                    if (cudaEventElapsedTime(&ws, m.ev_spill_wait_start, m.ev_spill_wait_end) == cudaSuccess)
                        m.tp_wait_ms += (double)ws;
                }
                m.tp_timing_pending = false;
            }
        }
        const char* kvstat_path = std::getenv("STRATA_NC_KV_STATS_PATH");
        if (kvstat_path && *kvstat_path && (nc_kv_host_enabled() || nc_idx8_enabled())) {
            long long vm_lck_kb = -1, vm_hwm_kb = -1, vm_rss_kb = -1;
            if (std::FILE* sf = std::fopen("/proc/self/status", "r")) {
                char line[256];
                while (std::fgets(line, sizeof(line), sf)) {
                    if (std::strncmp(line, "VmLck:", 6) == 0) vm_lck_kb = std::atoll(line + 6);
                    else if (std::strncmp(line, "VmHWM:", 6) == 0) vm_hwm_kb = std::atoll(line + 6);
                    else if (std::strncmp(line, "VmRSS:", 6) == 0) vm_rss_kb = std::atoll(line + 6);
                }
                std::fclose(sf);
            }
            uint64_t rlim_memlock_cur = 0, rlim_memlock_max = 0;
            if (struct rlimit rl{}; getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
                rlim_memlock_cur = (uint64_t)rl.rlim_cur;
                rlim_memlock_max = (uint64_t)rl.rlim_max;
            }
            if (std::FILE* f = std::fopen(kvstat_path, "w")) {
                std::fprintf(f, "{\"kv\":\"%s\",\"ctx\":%d,\"pos\":%d,\"vmlck_kb\":%lld,\"vmhwm_kb\":%lld,\"vmrss_kb\":%lld,"
                                "\"rlimit_memlock_cur\":%llu,\"rlimit_memlock_max\":%llu,\"ranks\":[",
                             nc_kv_type_name(opts_.kv_type), opts_.max_ctx, cur_pos_, vm_lck_kb, vm_hwm_kb, vm_rss_kb,
                             (unsigned long long)rlim_memlock_cur, (unsigned long long)rlim_memlock_max);
                for (int r = 0; r < impl_->tp_size; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    if (g.kv_copy_timing_pending || g.kv_wait_timing_pending || g.kv_gather_timing_pending)
                        nc_kv_poll_timing(g, true);
                    cudaSetDevice(g.dev_id);
                    unsigned long long idx_cands = 0;
                    if (g.d_idx_cand_count)
                        (void)cudaMemcpy(&idx_cands, g.d_idx_cand_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                    size_t vram_free = 0, vram_total = 0;
                    cudaMemGetInfo(&vram_free, &vram_total);
                    uint64_t idx8_b = 0, idx_bf16_host_b = 0;
                    for (const auto& dc : impl_->tp_dsa_caches[(size_t)r]) {
                        idx8_b += dc.idx8_bytes;
                        idx_bf16_host_b += dc.idx_bf16_host_bytes;
                    }
                    if (r) std::fprintf(f, ",");
                    std::fprintf(f, "{\"rank\":%d,\"host_pinned_bytes\":%llu,\"stage_per_buffer_bytes\":%zu,"
                                    "\"stage_double_bytes\":%zu,\"decode_ring_slot_bytes\":%zu,\"decode_ring_double_bytes\":%zu,"
                                    "\"kv_host_paged\":%d,\"kv_page_rows\":%d,\"kv_page_stage_bytes\":%zu,"
                                    "\"kv_append_bytes\":%zu,\"prefill_paged_windows\":%llu,"
                                    "\"h2d_bytes\":%llu,\"d2h_bytes\":%llu,"
                                    "\"prefill_h2d_bytes\":%llu,\"prefill_h2d_calls\":%llu,"
                                    "\"decode_h2d_bytes\":%llu,\"decode_h2d_calls\":%llu,"
                                    "\"prefill_d2h_bytes\":%llu,\"prefill_d2h_calls\":%llu,"
                                    "\"decode_d2h_bytes\":%llu,\"decode_d2h_calls\":%llu,"
                                    "\"decode_kv_calls\":%llu,\"decode_topk_gather_calls\":%llu,\"decode_topk_gather_rows\":%llu,"
                                    "\"h2d_calls\":%llu,\"d2h_calls\":%llu,\"prefetch_waits\":%llu,\"idx8_bytes\":%llu,"
                                    "\"idx_bf16_host_bytes\":%llu,\"idx_bf16_d2h_bytes\":%llu,\"idx_bf16_rows\":%llu,"
                                    "\"copy_ms\":%.6f,\"wait_ms\":%.6f,\"topk_gather_ms\":%.6f,"
                                    "\"idx_engine_ms\":%.6f,\"idx_engine_calls\":%llu,\"idx_engine_queries\":%llu,\"idx_engine_candidates\":%llu,"
                                    "\"idx_cand_cap\":%d,\"idx_cand_vram_bytes\":%zu,"
                                    "\"vram_free_bytes\":%zu,\"vram_total_bytes\":%zu}",
                                 r, (unsigned long long)g.kv_host_bytes, g.kv_host_stage_bytes,
                                 g.kv_host_paged ? (g.kv_host_page_stage_bytes + g.kv_host_append_bytes)
                                                 : 2u * g.kv_host_stage_bytes,
                                 g.kv_decode_ring_slot_bytes, 2u * g.kv_decode_ring_slot_bytes,
                                 (int)g.kv_host_paged, g.kv_host_page_rows, g.kv_host_page_stage_bytes,
                                 g.kv_host_append_bytes, (unsigned long long)g.prefill_paged_windows,
                                 (unsigned long long)g.kv_h2d_bytes, (unsigned long long)g.kv_d2h_bytes,
                                 (unsigned long long)g.prefill_h2d_bytes, (unsigned long long)g.prefill_h2d_calls,
                                 (unsigned long long)g.decode_h2d_bytes, (unsigned long long)g.decode_h2d_calls,
                                 (unsigned long long)g.prefill_d2h_bytes, (unsigned long long)g.prefill_d2h_calls,
                                 (unsigned long long)g.decode_d2h_bytes, (unsigned long long)g.decode_d2h_calls,
                                 (unsigned long long)g.decode_kv_calls, (unsigned long long)g.decode_topk_gather_calls,
                                 (unsigned long long)g.decode_topk_gather_rows,
                                 (unsigned long long)g.kv_h2d_calls, (unsigned long long)g.kv_d2h_calls,
                                 (unsigned long long)g.kv_prefetch_waits, (unsigned long long)idx8_b,
                                 (unsigned long long)idx_bf16_host_b, (unsigned long long)g.idx_bf16_d2h_bytes,
                                 (unsigned long long)g.idx_bf16_rows,
                                 g.kv_copy_ms, g.kv_wait_ms, g.kv_topk_gather_ms,
                                 g.idx_engine_ms, (unsigned long long)g.idx_engine_calls,
                                 (unsigned long long)g.idx_engine_queries, idx_cands,
                                 g.idx_cand_cap, g.idx_cand_vram_bytes,
                                 vram_free, vram_total);
                }
                std::fprintf(f, "]}\n");
                std::fclose(f);
            }
        }
        const char* spath = std::getenv("STRATA_NC_SPILL_STATS_PATH");
        const char* severy_s = std::getenv("STRATA_NC_SPILL_STATS_EVERY");
        const uint64_t every = (severy_s && *severy_s) ? (uint64_t)std::max(1, std::atoi(severy_s)) : 0;
        static uint64_t spill_stat_call = 0;
        spill_stat_call++;
        if (spath && *spath && every > 0 && (spill_stat_call % every) == 0 &&
            nc_export_spill_stats_enabled()) {
            std::FILE* f = std::fopen(spath, "w");
            if (f) {
                std::fprintf(f, "{\"calls\":%llu,\"phase_requested\":%d,\"phase_decode_active\":%d,"
                                "\"phase_reload_calls\":%llu,\"phase_reload_ms\":%.6f,"
                                "\"phase_shrink_ms\":%.6f,\"phase_reload_bytes\":%llu,"
                                "\"phase_extend_bytes\":%llu,\"entries\":[\n",
                             (unsigned long long)spill_stat_call,
                             (int)impl_->tp_phase_requested, (int)impl_->tp_phase_decode_active,
                             (unsigned long long)impl_->tp_phase_reload_calls,
                             impl_->tp_phase_reload_ms, impl_->tp_phase_shrink_ms,
                             (unsigned long long)impl_->tp_phase_reload_bytes,
                             (unsigned long long)impl_->tp_phase_extend_bytes);
                bool first = true;
                int mi = 0;
                for (int b = 0; b < cfg_.num_blocks(); ++b) {
                    if (cfg_.blocks[(size_t)b].ffn != FfnKind::MOE) continue;
                    for (int r = 0; r < impl_->tp_size; ++r) {
                        auto& m = impl_->tp_blocks[(size_t)r][(size_t)b].moe;
                        if (m.tp_spill_count <= 0) continue;
                        const int e0 = impl_->tp_exp_start[(size_t)r];
                        if (!first) std::fprintf(f, ",\n");
                        first = false;
                        uint64_t gpu_ring[4] = {0, 0, 0, 0};
                        if (m.h_tp_ring_stats) std::memcpy(gpu_ring, m.h_tp_ring_stats, sizeof(gpu_ring));
                        if (m.ring_timing_pending && m.ev_ring_copy_end &&
                            cudaEventQuery(m.ev_ring_copy_end) == cudaSuccess) {
                            float ms = 0.0f;
                            if (cudaEventElapsedTime(&ms, m.ev_ring_copy_start, m.ev_ring_copy_end) == cudaSuccess)
                                m.ring_copy_ms += (double)ms;
                            m.ring_timing_pending = false;
                        }
                        std::fprintf(f, "{\"layer\":%d,\"rank\":%d,\"keep\":%d,\"spill\":%d,\"stage\":%d,\"spill_bytes\":%llu,"
                                        "\"sel_resident\":%llu,\"sel_spilled\":%llu,\"ring_hits\":%llu,\"ring_misses\":%llu,"
                                        "\"ring_gpu_hits\":%llu,\"ring_gpu_misses\":%llu,\"ring_gpu_copies\":%llu,\"ring_gpu_bytes\":%llu,"
                                        "\"ring_copy_ms\":%.6f,"
                                        "\"h2d_calls\":%llu,\"h2d_bytes\":%llu,\"wait_count\":%llu,"
                                        "\"copy_ms\":%.6f,\"wait_ms\":%.6f,\"prefill_span_ms\":%.6f,"
                                        "\"prefill_copies\":%llu,\"prefill_batches\":%llu,"
                                        "\"prefill_cache_hits\":%llu,\"prefill_cache_bytes_saved\":%llu,"
                                        "\"phase_hot_hits\":%llu,\"phase_base_cold_hits\":%llu,"
                                        "\"phase_ext_cold_hits\":%llu,\"phase_missing_host_hits\":%llu,"
                                        "\"phase_local_lookups\":%llu",
                                     mi, r, m.tp_spill_keep, m.tp_spill_count, m.tp_spill_stage,
                                     (unsigned long long)m.tp_spill_count * (unsigned long long)m.eb.total(),
                                     (unsigned long long)m.tp_sel_resident, (unsigned long long)m.tp_sel_spilled,
                                     (unsigned long long)m.tp_ring_hits, (unsigned long long)m.tp_ring_misses,
                                     (unsigned long long)gpu_ring[0], (unsigned long long)gpu_ring[1],
                                     (unsigned long long)gpu_ring[2], (unsigned long long)gpu_ring[3],
                                     m.ring_copy_ms,
                                     (unsigned long long)m.tp_h2d_calls, (unsigned long long)m.tp_h2d_bytes,
                                     (unsigned long long)m.tp_wait_count,
                                     m.tp_copy_ms, m.tp_wait_ms, m.tp_prefill_span_ms,
                                     (unsigned long long)m.tp_prefill_copies, (unsigned long long)m.tp_prefill_batches,
                                     (unsigned long long)m.tp_prefill_cache_hits,
                                     (unsigned long long)m.tp_prefill_cache_bytes_saved,
                                     (unsigned long long)(m.h_phase_stats ? m.h_phase_stats[0] : 0),
                                     (unsigned long long)(m.h_phase_stats ? m.h_phase_stats[1] : 0),
                                     (unsigned long long)(m.h_phase_stats ? m.h_phase_stats[2] : 0),
                                     (unsigned long long)(m.h_phase_stats ? m.h_phase_stats[3] : 0),
                                     (unsigned long long)(m.h_phase_stats ? m.h_phase_stats[4] : 0));
                        std::fprintf(f, ",\"routes\":[");
                        for (size_t q = 0; q < m.tp_route_counts.size(); ++q) {
                            if (q) std::fprintf(f, ",");
                            std::fprintf(f, "%llu", (unsigned long long)m.tp_route_counts[q]);
                        }
                        std::fprintf(f, "],\"offloaded\":[");
                        bool f2 = true;
                        for (int hs = 0; hs < m.tp_spill_count; ++hs) {
                            if (hs < (int)m.tp_host_expert.size() && m.tp_host_expert[(size_t)hs] >= 0) {
                                if (!f2) std::fprintf(f, ",");
                                f2 = false;
                                std::fprintf(f, "%d", e0 + m.tp_host_expert[(size_t)hs]);
                            }
                        }
                        std::fprintf(f, "]}");
                    }
                    mi++;
                }
                std::fprintf(f, "\n]}\n");
                std::fclose(f);
            }
        }
    }
    return true;
}

bool NcEngine::mtp_probe_sequence(const std::vector<int>& token_ids, int max_depth,
                                  const std::string& csv_path, std::string& err) {
    if (!impl_->mtp.loaded || impl_->tp_mtp.empty()) {
        err = "mtp_probe_sequence requires a loaded MTP/EAGLE-3 head";
        return false;
    }
    const int L = (int)token_ids.size();
    if (L < 3) { err = "mtp_probe_sequence needs at least 3 tokens"; return false; }
    max_depth = std::clamp(max_depth, 1, 5);
    const int TP = impl_->tp_size;
    const int V = cfg_.vocab_size;
    const int l_V = impl_->tp_local_V;
    const int H = cfg_.dim;
    const int K = cfg_.num_experts_per_tok;
    const bool three_taps = impl_->tp_mtp[0].has_fuse;

    // Per prefix position p (token p is the anchor, target state holds 0..p-1):
    // draft 0 predicts token p+1 and is compared with target logits at p.
    // Draft d predicts p+d+1 and is compared with target logits at p+d.
    std::vector<std::vector<float>> target_logits((size_t)L);
    std::vector<std::vector<float>> draft_logits((size_t)L * (size_t)max_depth);
    std::vector<int> draft_pred((size_t)L * (size_t)max_depth, -1);

    reset_state();
    for (int p = 0; p <= L - 2; ++p) {
        if (p >= 2 && p < L - 1) {
            const int saved_mtp_pos = impl_->mtp.pos;
            if (saved_mtp_pos < 0) { err = "unexpected negative MTP position in probe"; return false; }
            int cur_tok = token_ids[(size_t)p];
            for (int d = 0; d < max_depth; ++d) {
                int pred = 0;
                if (!tp_run_mtp_batch(&cur_tok, (d == 0) ? 0 : 1, 1, true, &pred, d > 0, err))
                    return false;
                std::vector<float> full((size_t)V, 0.0f);
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    cudaError_t ce = cudaMemcpy(full.data() + (size_t)r * l_V, g.d_logits,
                                                (size_t)l_V * sizeof(float), cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess) { err = std::string("probe draft logits copy: ") + cudaGetErrorString(ce); return false; }
                }
                draft_logits[(size_t)p * (size_t)max_depth + (size_t)d] = std::move(full);
                draft_pred[(size_t)p * (size_t)max_depth + (size_t)d] = pred;
                const char* dd_env = std::getenv("STRATA_NC_MTP_DUMP_DRAFT_DIR");
                static const int dd_pos = [] { const char* e = std::getenv("STRATA_NC_MTP_DUMP_DRAFT_POS"); return (e && *e) ? std::atoi(e) : 2; }();
                static const int dd_depth = [] { const char* e = std::getenv("STRATA_NC_MTP_DUMP_DRAFT_DEPTH"); return (e && *e) ? std::atoi(e) : 1; }();
                if (dd_env && *dd_env && p == dd_pos && d == dd_depth - 1) {
                    auto& g = impl_->gpus[0];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    auto dumpv = [&](const char* name, const void* src, size_t bytes) -> bool {
                        if (bytes > 3u * 3072u * 2u) return true;
                        uint8_t host[3u * 3072u * 2u];
                        NC_CUDA_CHECK(cudaMemcpy(host, src, bytes, cudaMemcpyDeviceToHost));
                        std::string path = std::string(dd_env) + "/" + name;
                        std::FILE* df = std::fopen(path.c_str(), "wb");
                        if (df) { std::fwrite(host, 1u, bytes, df); std::fclose(df); }
                        return true;
                    };
                    dumpv("draft_emb.bin", g.d_emb_in, (size_t)H * 2u);
                    dumpv("draft_attn_norm_in.bin", g.d_normed, (size_t)H * 2u);
                    dumpv("draft_ffn_norm_in.bin", g.d_ffn_in, (size_t)H * 2u);
                    dumpv("draft_concat.bin", g.d_mtp_concat, (size_t)2 * H * 2u);
                    dumpv("draft_x.bin", g.d_mtp_x, (size_t)H * 2u);
                    dumpv("draft_res.bin", g.d_mtp_res, (size_t)H * 2u);
                    dumpv("draft_mixer_out.bin", g.d_mixer_out, (size_t)H * 2u);
                    dumpv("draft_shortcut.bin", g.d_shortcut, (size_t)H * 2u);
                    dumpv("draft_shared_inter.bin", g.d_shared_inter, (size_t)impl_->tp_local_sh_I * 2u);
                    dumpv("draft_shared_out.bin", g.d_shared_out, (size_t)H * 2u);
                    dumpv("draft_routed_out.bin", g.d_routed_out, (size_t)H * 2u);
                    dumpv("draft_latent_accum.bin", g.d_latent_accum, (size_t)cfg_.expert_latent_dim * 4u);
                    dumpv("draft_final_h.bin", g.d_final_h, (size_t)H * 2u);
                    dumpv("draft_topk_ids.bin", g.d_topk_ids, (size_t)K * 4u);
                    dumpv("draft_topk_wts.bin", g.d_topk_wts, (size_t)K * 4u);
                    std::vector<float> lg0((size_t)l_V);
                    NC_CUDA_CHECK(cudaMemcpy(lg0.data(), g.d_logits, (size_t)l_V * 4u, cudaMemcpyDeviceToHost));
                    std::FILE* df = std::fopen((std::string(dd_env) + "/draft_logits_rank0.bin").c_str(), "wb");
                    if (df) { std::fwrite(lg0.data(), 4u, lg0.size(), df); std::fclose(df); }
                    std::FILE* mf = std::fopen((std::string(dd_env) + "/draft_meta.txt").c_str(), "w");
                    if (mf) { std::fprintf(mf, "pos=%d depth=%d pred=%d requested_depth=%d three_taps=%d\n", p, d + 1, pred, max_depth, (int)three_taps); std::fclose(mf); }
                }
                cur_tok = pred;
            }
            impl_->mtp.pos = saved_mtp_pos;
            for (auto& m : impl_->tp_mtp) m.pos = saved_mtp_pos;
            if ((int)impl_->prefix_kv.mtp_kv_tokens.size() > saved_mtp_pos)
                impl_->prefix_kv.mtp_kv_tokens.resize((size_t)saved_mtp_pos);
        } else if (p == 1) {
            const int saved_mtp_pos = impl_->mtp.pos;
            int cur_tok = token_ids[(size_t)p];
            for (int d = 0; d < max_depth; ++d) {
                int pred = 0;
                if (!tp_run_mtp_batch(&cur_tok, (d == 0) ? 0 : 1, 1, true, &pred, d > 0, err))
                    return false;
                std::vector<float> full((size_t)V, 0.0f);
                for (int r = 0; r < TP; ++r) {
                    auto& g = impl_->gpus[(size_t)r];
                    NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                    cudaError_t ce = cudaMemcpy(full.data() + (size_t)r * l_V, g.d_logits,
                                                (size_t)l_V * sizeof(float), cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess) { err = std::string("probe draft logits copy: ") + cudaGetErrorString(ce); return false; }
                }
                draft_logits[(size_t)p * (size_t)max_depth + (size_t)d] = std::move(full);
                draft_pred[(size_t)p * (size_t)max_depth + (size_t)d] = pred;
                cur_tok = pred;
            }
            impl_->mtp.pos = saved_mtp_pos;
            for (auto& m : impl_->tp_mtp) m.pos = saved_mtp_pos;
            if ((int)impl_->prefix_kv.mtp_kv_tokens.size() > saved_mtp_pos)
                impl_->prefix_kv.mtp_kv_tokens.resize((size_t)saved_mtp_pos);
        }
        std::vector<float> lg;
        if (!tp_forward_input_impl(&token_ids[(size_t)p], nullptr, 1, true, &lg, nullptr, 0, err))
            return false;
        target_logits[(size_t)p] = std::move(lg);

        const char* dump_dir = std::getenv("STRATA_NC_MTP_DUMP_DIR");
        if (dump_dir && *dump_dir) {
            auto& g = impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto dump_vec = [&](const std::string& suffix, const void* src, size_t bytes) -> bool {
                if (bytes > 3u * 3072u * 2u) return true;
                uint8_t host[3u * 3072u * 2u];
                NC_CUDA_CHECK(cudaMemcpy(host, src, bytes, cudaMemcpyDeviceToHost));
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/p%03d_%s.bin", dump_dir, p, suffix.c_str());
                std::FILE* df = std::fopen(path, "wb");
                if (df) { std::fwrite(host, 1u, bytes, df); std::fclose(df); }
                return true;
            };
            dump_vec("final_h", g.d_final_h, (size_t)H * 2u);
            if (three_taps) {
                dump_vec("fused_h", g.d_fused_h, (size_t)H * 2u);
                dump_vec("taps", g.d_fuse_in, (size_t)3 * H * 2u);
            }
        }
    }

    auto topn = [&](const std::vector<float>& x, int n) {
        std::vector<int> idx((size_t)x.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
        std::partial_sort(idx.begin(), idx.begin() + std::min<int>(n, (int)idx.size()), idx.end(),
                          [&](int a, int b) { return x[(size_t)a] != x[(size_t)b] ? x[(size_t)a] > x[(size_t)b] : a < b; });
        idx.resize((size_t)std::min<int>(n, (int)idx.size()));
        return idx;
    };
    auto logsumexp = [&](const std::vector<float>& x) -> double {
        double mx = -1e300;
        for (float v : x) if (v > mx) mx = v;
        double s = 0.0;
        for (float v : x) s += std::exp((double)v - mx);
        return mx + std::log(s);
    };
    std::FILE* f = std::fopen(csv_path.c_str(), "w");
    if (!f) { err = "cannot write mtp probe CSV: " + csv_path; return false; }
    std::fprintf(f, "pos,depth,target_top1,target_top2,target_margin,target_top1_logit,draft_top1,draft_top2,draft_margin,draft_top1_logit,actual_token,target_eq_actual,draft_eq_actual,draft_eq_target,top5_overlap,top10_overlap,kl_t_d,kl_d_t,logit_mae,logit_maxabs,target_top5,draft_top5\n");
    for (int p = 2; p <= L - 2; ++p) {
        if (target_logits[(size_t)p].empty()) continue;
        for (int d = 0; d < max_depth; ++d) {
            const int tpos = p + d;
            if (tpos + 1 >= L || target_logits[(size_t)tpos].empty()) continue;
            const auto& tl = target_logits[(size_t)tpos];
            const auto& dl = draft_logits[(size_t)p * (size_t)max_depth + (size_t)d];
            const auto tt = topn(tl, 10), dt = topn(dl, 10);
            const int actual = token_ids[(size_t)tpos + 1];
            const double lse_t = logsumexp(tl), lse_d = logsumexp(dl);
            double kld_td = 0.0, kld_dt = 0.0, mae = 0.0, mx = 0.0;
            for (int v = 0; v < V; ++v) {
                const double t = (double)tl[(size_t)v], dd = (double)dl[(size_t)v];
                const double pt = std::exp(t - lse_t), pd = std::exp(dd - lse_d);
                if (pt > 0.0) kld_td += pt * (t - lse_t - (dd - lse_d));
                if (pd > 0.0) kld_dt += pd * (dd - lse_d - (t - lse_t));
                const double a = std::fabs(t - dd);
                mae += a; if (a > mx) mx = a;
            }
            mae /= (double)V;
            auto overlap = [&](int n) { int c = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (tt[(size_t)i] == dt[(size_t)j]) ++c; return c; };
            auto ids_str = [&](const std::vector<int>& v, int n) {
                std::string s;
                for (int i = 0; i < n; ++i) { if (i) s += "|"; s += std::to_string(v[(size_t)i]); }
                return s;
            };
            std::fprintf(f,
                "%d,%d,%d,%d,%.6g,%.6g,%d,%d,%.6g,%.6g,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%s,%s\n",
                p, d + 1, tt[0], tt[1], tl[(size_t)tt[0]] - tl[(size_t)tt[1]], tl[(size_t)tt[0]],
                dt[0], dt[1], dl[(size_t)dt[0]] - dl[(size_t)dt[1]], dl[(size_t)dt[0]], actual,
                (int)(tt[0] == actual), (int)(dt[0] == actual), (int)(dt[0] == tt[0]),
                overlap(5), overlap(10), kld_td, kld_dt, mae, mx,
                ids_str(tt, 5).c_str(), ids_str(dt, 5).c_str());
        }
    }
    std::fclose(f);
    int rows = 0;
    for (int p = 2; p <= L - 2; ++p) for (int d = 0; d < max_depth; ++d) if (p + d + 1 < L) ++rows;
    std::fprintf(stderr, "[nc][mtp-probe] tokens=%d depth=%d rows=%d mode=%s csv=%s\n",
                 L, max_depth, rows, three_taps ? "eagle3-3tap" : "plain-mtp", csv_path.c_str());
    return true;
}

bool NcEngine::tp_forward_off_deferred(int token, bool need_logits, std::vector<float>* logits,
                                       int* out_greedy, std::string& err) {
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    // The draft KV catch-up for this target token pairs it with the hidden state
    // from BEFORE this forward (d_saved_last_h), exactly like the normal T=1
    // boundary catch-up. Capture that previous hidden first, then skip catch-up.
    if ((int)impl_->mtp_deferred_h.size() < TP) impl_->mtp_deferred_h.resize((size_t)TP);
    for (int r = 0; r < TP; ++r) {
        auto& g = impl_->gpus[(size_t)r];
        if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "defer capture cudaSetDevice"; return false; }
        if (cudaStreamSynchronize(g.stream) != cudaSuccess) { err = "defer capture stream sync"; return false; }
        auto& hv = impl_->mtp_deferred_h[(size_t)r];
        const size_t old = hv.size();
        hv.resize(old + (size_t)H);
        if (cudaMemcpy(hv.data() + old, g.d_saved_last_h, (size_t)H * 2u, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "defer capture saved_last_h copy failed";
            return false;
        }
    }
    impl_->mtp_defer_capture = true;
    const bool ok = tp_forward_input_impl(&token, nullptr, 1, need_logits, logits, out_greedy, 0, err);
    impl_->mtp_defer_capture = false;
    if (!ok) return false;
    impl_->mtp_deferred_tokens.push_back(token);
    return true;
}

bool NcEngine::tp_flush_deferred_mtp(std::string& err) {
    const size_t n = impl_->mtp_deferred_tokens.size();
    if (n == 0) return true;
    if (!impl_->mtp.loaded || impl_->tp_mtp.empty() || !impl_->tp_mtp[0].has_fuse) {
        impl_->mtp_deferred_tokens.clear();
        for (auto& hv : impl_->mtp_deferred_h) hv.clear();
        return true;
    }
    const int TP = impl_->tp_size;
    const int H = cfg_.dim;
    const int cap = std::max(1, std::min(6, impl_->mtp_scratch_rows > 0 ? impl_->mtp_scratch_rows : 1));
    size_t off = 0;
    while (off < n) {
        const int chunk = (int)std::min<size_t>(n - off, (size_t)cap);
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            if (cudaSetDevice(g.dev_id) != cudaSuccess) { err = "defer flush cudaSetDevice"; return false; }
            auto& hv = impl_->mtp_deferred_h[(size_t)r];
            if (cudaMemcpyAsync(g.d_fused_h, hv.data() + off * (size_t)H,
                                (size_t)chunk * (size_t)H * 2u, cudaMemcpyHostToDevice, g.stream) != cudaSuccess) {
                err = "defer flush fused_h upload failed";
                return false;
            }
        }
        if (!tp_run_mtp_batch(impl_->mtp_deferred_tokens.data() + off, 3, chunk, false, nullptr, false, err))
            return false;
        off += (size_t)chunk;
    }
    impl_->mtp_deferred_tokens.clear();
    for (auto& hv : impl_->mtp_deferred_h) hv.clear();
    return true;
}

bool NcEngine::tp_step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                                std::vector<int>& out_tokens, std::string& err) {
    using RoundClock = std::chrono::steady_clock;
    auto elapsed_ms = [](RoundClock::time_point a, RoundClock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t_round0 = RoundClock::now();
    out_tokens.clear();
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - cur_pos_ - 1)));
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);
    const bool auto_policy = (opts_.mtp_policy == "auto");
    const bool three_taps = impl_->mtp.loaded && !impl_->tp_mtp.empty() && impl_->tp_mtp[0].has_fuse;
    const bool lookup_cfg = (impl_->suffix_drafter && opts_.lookup_min_match > 0 &&
                             nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk) >= 1);
    const bool have_lookup = !auto_policy && !three_taps && lookup_cfg;
    const int TP = impl_->tp_size;
    const int H  = cfg_.dim;
    const int l_V = impl_->tp_local_V;
    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = impl_->mtp.pos;
    static const bool round_timing = [] {
        const char* e = std::getenv("STRATA_NC_MTP_ROUND_TIMING");
        return e && *e && std::atoi(e) != 0;
    }();
    static const bool policy_trace = [] {
        const char* e = std::getenv("STRATA_NC_MTP_POLICY_TRACE");
        return e && *e && std::atoi(e) != 0;
    }();

    int req_depth = depth;
    if (!auto_policy && opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) { impl_->mtp_cooldown = 0; req_depth = 1; }
        }
    }

    int32_t lbuf[5] = {};
    int suffix_ln = 0;
    int suffix_match = 0;
    int suffix_source = 0;
    bool used_lookup = false;
    std::vector<int> draft_ids;
    NcMtpPolicyDecision auto_dec{};
    double auto_controller_ms = 0.0;
    std::string auto_fallback_reason;

    if (auto_policy) {
        NcMtpPolicyCandidate cand;
        if (impl_->mtp.loaded && lookup_cfg && depth > 0) {
            impl_->sync_suffix_and_append(active_tokens_, last_token);
            int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
            max_l = std::min(max_l, depth);
            if (max_l > 0) {
                suffix_ln = impl_->suffix_drafter->propose(max_l, lbuf);
                suffix_match = impl_->suffix_drafter->last_match();
                suffix_source = impl_->suffix_drafter->last_source();
            }
            if (suffix_ln >= 1 && suffix_match >= 3) {
                cand.available = true;
                cand.length = suffix_ln;
                cand.match = suffix_match;
                cand.source = suffix_source;
            }
        }
        const auto ctl0 = RoundClock::now();
        auto_dec = impl_->mtp_controller.choose(impl_->mtp_controller.rounds(), saved_pos, opts_.max_ctx,
                                                impl_->mtp_output_budget, sp ? 1 : 0,
                                                impl_->mtp.loaded ? depth : 0, cand);
        auto_controller_ms = elapsed_ms(ctl0, RoundClock::now());
        impl_->mtp_controller.add_controller_ms(auto_controller_ms);

        if (auto_dec.action == NcMtpPolicyDecision::Action::Neural &&
            (!impl_->mtp.loaded || auto_dec.planned_depth <= 0 || auto_dec.planned_depth > depth)) {
            auto_fallback_reason = !impl_->mtp.loaded ? "neural_not_loaded" : "neural_depth_cap";
        } else if (auto_dec.action == NcMtpPolicyDecision::Action::Suffix) {
            if (!impl_->mtp.loaded || !cand.available || impl_->suffix_drafter == nullptr) {
                auto_fallback_reason = "suffix_unavailable";
            } else if (auto_dec.planned_depth <= 0 || auto_dec.planned_depth > suffix_ln || suffix_match < 3) {
                auto_fallback_reason = "suffix_invalid_candidate";
            } else if (saved_pos + 1 + auto_dec.planned_depth > opts_.max_ctx) {
                auto_fallback_reason = "suffix_context_cap";
            }
        }
        if (!auto_fallback_reason.empty()) {
            auto_dec.action = NcMtpPolicyDecision::Action::Off;
            auto_dec.source = 0;
            auto_dec.planned_depth = 0;
            auto_dec.probe = false;
            auto_dec.fallback = true;
            auto_dec.predicted_tokens = 1.0;
            auto_dec.predicted_ms = 1.0 / std::max(1e-6, auto_dec.off_rate);
            auto_dec.predicted_rate = auto_dec.off_rate;
        }
        if (auto_dec.fallback) {
            std::fprintf(stderr, "[nc-tp][mtp-policy] fallback round=%u reason=%s requested_depth=%d\n",
                         auto_dec.round,
                         auto_fallback_reason.empty() ? "forced_schedule_unavailable" : auto_fallback_reason.c_str(),
                         auto_dec.requested_depth);
        }

        if (auto_dec.action == NcMtpPolicyDecision::Action::Neural) {
            if (!impl_->mtp_deferred_tokens.empty() && !tp_flush_deferred_mtp(err)) return false;
            req_depth = auto_dec.planned_depth;
        } else if (auto_dec.action == NcMtpPolicyDecision::Action::Suffix) {
            if (!impl_->mtp_deferred_tokens.empty() && !tp_flush_deferred_mtp(err)) return false;
            draft_ids.reserve((size_t)auto_dec.planned_depth);
            for (int i = 0; i < auto_dec.planned_depth; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
            req_depth = 0;
        } else {
            // Loaded-zero action: one ordinary target token, keeping the loaded drafter's
            // hidden taps / KV catch-up current so a later switch back is valid.
            const bool defer_off = impl_->mtp_defer_off_enabled && impl_->mtp.loaded &&
                                   !impl_->tp_mtp.empty() && impl_->tp_mtp[0].has_fuse;
            if (defer_off && (int)impl_->mtp_deferred_tokens.size() >= impl_->mtp_defer_limit &&
                !tp_flush_deferred_mtp(err)) return false;
            int nxt = 0;
            if (sp) {
                auto& lg = impl_->h_spec_logits;
                NcSamplingDist dist;
                if (defer_off) {
                    if (!tp_forward_off_deferred(last_token, true, &lg, nullptr, err)) return false;
                } else if (!tp_forward_input_impl(&last_token, nullptr, 1, true, &lg, nullptr, 0, err, sp, &dist)) return false;
                nxt = dist.ids.empty() ? nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng) : nc_sample_dist(dist, *rng);
            } else {
                if (defer_off) {
                    if (!tp_forward_off_deferred(last_token, false, nullptr, &nxt, err)) return false;
                } else if (!tp_forward_input_impl(&last_token, nullptr, 1, false, nullptr, &nxt, 0, err)) return false;
            }
            if (!defer_off) for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            }
            out_tokens.push_back(nxt);
            const auto t_round1 = RoundClock::now();
            NcMtpPolicyOutcome o;
            o.actual_depth = 0;
            o.accepted = 0;
            o.committed = 1;
            o.round_ms = elapsed_ms(t_round0, t_round1);
            o.fallback = auto_dec.fallback;
            o.fallback_reason = auto_fallback_reason.empty()
                ? (auto_dec.fallback ? "forced_schedule_unavailable" : "") : auto_fallback_reason.c_str();
            impl_->mtp_controller.observe(auto_dec, o);
            if (policy_trace) {
                const auto& ld = impl_->mtp_controller.last_decision();
                std::fprintf(stderr,
                    "[nc-tp][mtp-policy-trace] round=%u action=%s source=%d requested_depth=%d actual_depth=%d "
                    "predicted_tokens=%.3f predicted_ms=%.3f predicted_tok_ms=%.4f baseline_off_tok_ms=%.4f "
                    "accepted=%d committed=%d round_ms=%.3f cooldown=%d probe=%d fallback=%d fallback_reason=%s "
                    "regime=%d mode=%d match=%d avail=%d controller_ms=%.4f\n",
                    ld.round, NcMtpPolicy::action_name(ld.source), ld.source, ld.requested_depth, 0,
                    ld.predicted_tokens, ld.predicted_ms, ld.predicted_rate,
                    impl_->mtp_controller.off_ms_for(saved_pos, sp ? 1 : 0),
                    0, 1, o.round_ms, ld.cooldown_after, (int)ld.probe, (int)ld.fallback,
                    impl_->mtp_controller.fallback_reason()[0] ? impl_->mtp_controller.fallback_reason() : "none",
                    ld.regime, ld.mode, 0, 0, auto_controller_ms);
            }
            return true;
        }
    }

    // Legacy historical behavior (policy flag absent) is preserved exactly here.
    if (!auto_policy && req_depth > 0 && !impl_->mtp_deferred_tokens.empty() && !tp_flush_deferred_mtp(err))
        return false;
    if (!auto_policy && (!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        const bool defer_off = impl_->mtp_defer_off_enabled && impl_->mtp.loaded &&
                               !impl_->tp_mtp.empty() && impl_->tp_mtp[0].has_fuse;
        if (defer_off && (int)impl_->mtp_deferred_tokens.size() >= impl_->mtp_defer_limit &&
            !tp_flush_deferred_mtp(err)) return false;
        int nxt = 0;
        if (sp) {
            auto& lg = impl_->h_spec_logits;
            NcSamplingDist dist;
            if (defer_off) {
                if (!tp_forward_off_deferred(last_token, true, &lg, nullptr, err)) return false;
            } else if (!tp_forward_input_impl(&last_token, nullptr, 1, true, &lg, nullptr, 0, err, sp, &dist)) return false;
            nxt = dist.ids.empty() ? nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng) : nc_sample_dist(dist, *rng);
        } else {
            if (defer_off) {
                if (!tp_forward_off_deferred(last_token, false, nullptr, &nxt, err)) return false;
            } else if (!tp_forward_input_impl(&last_token, nullptr, 1, false, nullptr, &nxt, 0, err)) return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    auto t_draft0 = RoundClock::now();
    auto t_draft1 = t_draft0;
    auto t_verify0 = t_draft0;
    auto t_submit1 = t_draft0;

    // Oracle-drafter diagnostic: replay prerecorded target tokens as proposals.
    struct OracleState {
        bool enabled = false;
        bool full = false;
        int pct = 100;
        std::vector<int> toks;
        std::mt19937_64 rng{4242};
    };
    static OracleState oracle_state = [] {
        OracleState o;
        const char* path = std::getenv("STRATA_NC_SPEC_ORACLE_FILE");
        if (!path || !*path) return o;
        std::ifstream f(path);
        if (!f) return o;
        int tok = 0;
        while (f >> tok) o.toks.push_back(tok);
        if (o.toks.empty()) return o;
        o.enabled = true;
        const char* mode = std::getenv("STRATA_NC_SPEC_ORACLE_MODE");
        o.full = mode && std::string(mode) == "full";
        const char* pct = std::getenv("STRATA_NC_SPEC_ORACLE_ACCEPT_PCT");
        if (pct && *pct) o.pct = std::clamp(std::atoi(pct), 0, 100);
        const char* seed = std::getenv("STRATA_NC_SPEC_ORACLE_SEED");
        if (seed && *seed) o.rng.seed((uint64_t)std::strtoull(seed, nullptr, 10));
        return o;
    }();

    if (!auto_policy && have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk), 1, 5);
        suffix_ln = impl_->suffix_drafter->propose(max_l, lbuf);
        suffix_match = impl_->suffix_drafter->last_match();
        suffix_source = impl_->suffix_drafter->last_source();
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (suffix_ln >= min_accept_len && saved_pos + 1 + suffix_ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)suffix_ln);
            for (int i = 0; i < suffix_ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                auto& lg = impl_->h_spec_logits;
                NcSamplingDist dist;
                if (!tp_forward_input_impl(&last_token, nullptr, 1, true, &lg, nullptr, 0, err, sp, &dist)) return false;
                nxt = dist.ids.empty() ? nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng) : nc_sample_dist(dist, *rng);
            } else if (!tp_forward_input_impl(&last_token, nullptr, 1, false, nullptr, &nxt, 0, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        draft_ids.reserve((size_t)req_depth);
        const bool oracle_can = oracle_state.enabled && (size_t)(cur_pos_ + 1) < oracle_state.toks.size();
        if (!(oracle_can && !oracle_state.full)) {
            int cur_tok = last_token;
            for (int d = 0; d < req_depth; ++d) {
                if (impl_->mtp.pos >= opts_.max_ctx) break;
                int pred = 0;
                if (!tp_run_mtp_batch(&cur_tok, (d == 0) ? 0 : 1, 1, true, &pred, d > 0, err)) return false;
                draft_ids.push_back(pred);
                cur_tok = pred;
            }
        }
        if (oracle_can) {
            draft_ids.clear();
            const int start = cur_pos_ + 1;
            const int n = std::min(req_depth, (int)oracle_state.toks.size() - start);
            for (int d = 0; d < n; ++d) {
                int tok = oracle_state.toks[(size_t)start + (size_t)d];
                if (oracle_state.pct < 100) {
                    std::uniform_int_distribution<int> roll(0, 99);
                    if (roll(oracle_state.rng) >= oracle_state.pct) tok = (tok + 1) % cfg_.vocab_size;
                }
                draft_ids.push_back(tok);
            }
        }
    }
    const bool oracle_active = oracle_state.enabled && !used_lookup && (size_t)(cur_pos_ + 1) < oracle_state.toks.size();
    const bool oracle_skip_mtp_state = oracle_active && !oracle_state.full;

    // Save d_saved_last_h into d_mtp_x on all ranks before lookup verify overwrites it.
    if (used_lookup && impl_->mtp.loaded) {
        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            r_errs[r] = cudaMemcpyAsync(g.d_mtp_x, g.d_saved_last_h, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(r_errs[r]); }
    }

    t_draft1 = RoundClock::now();
    t_verify0 = t_draft1;
    // 2. SINGLE Whole-Pass CUDA Graph verify of [last_token, draft_0..k-1] + sharded LM head (+ argmax if greedy)!
    bool old_mtp_flag = impl_->mtp.loaded;
    impl_->mtp.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    impl_->defer_final_sync = true;
    bool ok = tp_forward_input_impl(verify_in.data(), nullptr, Vlen, false, nullptr, nullptr, sp ? 3 : 2, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    impl_->mtp.loaded = old_mtp_flag;
    if (!ok) return false;
    t_submit1 = RoundClock::now();

    // 3. Exact greedy or speculative sampling verification across sharded vocab
    int accepted = 0;
    if (!sp) {
        cudaError_t r_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            cudaError_t ce = cudaMemcpyAsync(g.h_argmax_id,  g.d_argmax_id,  (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(g.h_argmax_val, g.d_argmax_val, (size_t)Vlen * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(g.stream);
            r_errs[r] = ce;
        });
        std::vector<int> target_ids((size_t)Vlen, 0);
        std::vector<float> best_vals((size_t)Vlen, -1e38f);
        for (int r = 0; r < TP; ++r) {
            NC_CUDA_CHECK(r_errs[r]);
            auto& g = impl_->gpus[(size_t)r];
            for (int i = 0; i < Vlen; ++i) {
                if (g.h_argmax_val[i] > best_vals[(size_t)i]) {
                    best_vals[(size_t)i]  = g.h_argmax_val[i];
                    target_ids[(size_t)i] = r * l_V + g.h_argmax_id[i];
                }
            }
        }
        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
    } else {
        // The complete bounded verify window is copied once per rank into pinned
        // staging, then each row reached by the sampler is consumed on the host.
        const int V = cfg_.vocab_size;
        float* const pinned = impl_->h_spec_logits_pinned;
        const int nrows = (int)draft_ids.size() + 1;
        if (!pinned) { err = "TP MTP speculative sampling: pinned logit buffer missing"; return false; }
        NcLogitPacket* packets = nullptr;
        NC_CUDA_CHECK(impl_->tp_screen_logits(nrows, *sp, packets));
        if (packets) {
            accepted = nc_spec_verify_distributions(draft_ids, [&](int i, NcSamplingDist& d) {
                nc_screen_dist(packets[i], packets[6+i], l_V, *sp, d);
                return true;
            }, *rng, out_tokens);
        } else {
            NC_CUDA_CHECK(impl_->tp_read_logit_rows(nrows, pinned));
            auto target_logits = [&](int i) -> const float* {
                return pinned + (size_t)i * (size_t)V;
            };
            accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        }
        if (accepted < 0) {
            err = "TP MTP speculative sampling failed";
            return false;
        }
    }

    const auto t_accept1 = RoundClock::now();
    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (!auto_policy && opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) impl_->mtp_eff_depth = depth;
            else if (impl_->mtp_accept_ema >= 0.45) impl_->mtp_eff_depth = std::min(depth, 2);
            else impl_->mtp_eff_depth = 1;
        }
    }

    // Save the last committed target hidden before any MTP catch-up overwrites
    // g.d_final_h. Full acceptance already left the target's last row here.
    if (accepted < (int)draft_ids.size()) {
        cudaError_t sh_errs[4] = {};
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            sh_errs[r] = cudaMemcpyAsync(g.d_saved_last_h, (three_taps ? g.d_fused_h : g.d_final_h) + (size_t)accepted * H, (size_t)H * 2u, cudaMemcpyDeviceToDevice, g.stream);
        });
        for (int r = 0; r < TP; ++r) { NC_CUDA_CHECK(sh_errs[r]); }
    }

    // 4. Zero-replay on-device GDP state rollback on ALL TP ranks
    if (accepted < (int)draft_ids.size()) {
        const int lh = impl_->tp_local_gdp_h;
        const size_t q_sz = (size_t)lh * cfg_.gdp_qk_head_dim * 3;
        const size_t k_sz = (size_t)lh * cfg_.gdp_num_householder * cfg_.gdp_qk_head_dim * 3;
        const size_t v_sz = (size_t)lh * cfg_.gdp_num_householder * cfg_.gdp_v_head_dim * 3;
        const size_t s_sz = (size_t)lh * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;

        bool need_rb_init = false;
        for (int r = 0; r < TP; ++r) {
            if (impl_->gpus[(size_t)r].d_rb_desc == nullptr) { need_rb_init = true; break; }
        }
        if (need_rb_init) {
            for (int r = 0; r < TP; ++r) {
                auto& g = impl_->gpus[(size_t)r];
                if (g.d_rb_desc != nullptr) continue;
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                std::vector<NcRollbackDesc> descs;
                for (int gi = 0; gi < cfg_.num_gdp_layers; ++gi) {
                    auto& gs = impl_->tp_gdp_states[(size_t)r][(size_t)gi];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (!descs.empty()) {
                    NcRollbackDesc* d_tmp = nullptr;
                    NC_CUDA_CHECK(cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc)));
                    NC_CUDA_CHECK(cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice));
                    g.d_rb_desc = d_tmp;
                    g.n_rb_desc = (int)descs.size();
                    g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
                }
            }
        }
        impl_->tp_pool.run([&](int r) {
            auto& g = impl_->gpus[(size_t)r];
            if (g.n_rb_desc > 0) nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
        });
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
    }

    // Suffix proposals skip neural drafting, so their committed MTP cache slots are
    // reconstructed from verified target rows: anchor first (saved previous target
    // hidden lives in d_mtp_x), then accepted draft tokens. EAGLE-3 three-tap uses
    // d_fused_h rows for both the anchor and accepted draft refresh; plain MTP uses
    // d_final_h rows for accepted drafts. Rejected proposals are never committed.
    if (impl_->mtp.loaded && used_lookup) {
        if (impl_->mtp.pos < opts_.max_ctx) {
            if (!tp_run_mtp_batch(&last_token, 2 /*d_mtp_x*/, 1, false, nullptr, false, err)) return false;
        }
        if (accepted > 0 && impl_->mtp.pos < opts_.max_ctx) {
            const int catchup = std::min(accepted, opts_.max_ctx - impl_->mtp.pos);
            if (!tp_run_mtp_batch(draft_ids.data(), three_taps ? 3 /*d_fused_h*/ : 1 /*d_final_h*/,
                                  catchup, false, nullptr, false, err)) return false;
        }
    }

    // Refresh every committed MTP cache slot from the verified target rows.
    // The draft chain computes later slots from draft-side hidden states; those
    // are valid only for this proposal and must be replaced before the next
    // round. Position saved_mtp_pos+1 pairs target row 0 (anchor) with draft 0.
    // Both fused EAGLE-3 taps and plain MTP need the full accepted-length batch.
    if (impl_->mtp.loaded && !used_lookup && !oracle_skip_mtp_state) {
        impl_->mtp.pos = saved_mtp_pos + 1;
        for (auto& m : impl_->tp_mtp) m.pos = impl_->mtp.pos;
        if (accepted > 0) {
            if (!tp_run_mtp_batch(draft_ids.data(), three_taps ? 3 : 1, accepted,
                                  false, nullptr, false, err))
                return false;
        }
    }

    const auto t_rollback_submit = RoundClock::now();
    if (round_timing || auto_policy) {
        for (int r = 0; r < TP; ++r) {
            auto& g = impl_->gpus[(size_t)r];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
    }
    const auto t_round1 = RoundClock::now();
    const double round_ms = elapsed_ms(t_round0, t_round1);
    if (auto_policy) {
        NcMtpPolicyOutcome o;
        o.actual_depth = (int)draft_ids.size();
        o.accepted = accepted;
        o.committed = (int)out_tokens.size();
        o.round_ms = round_ms;
        o.match = used_lookup ? suffix_match : 0;
        o.available_len = used_lookup ? suffix_ln : 0;
        o.fallback = auto_dec.fallback;
        o.fallback_reason = auto_fallback_reason.empty()
            ? (auto_dec.fallback ? "forced_schedule_unavailable" : "") : auto_fallback_reason.c_str();
        impl_->mtp_controller.observe(auto_dec, o);
        if (policy_trace) {
            const auto& ld = impl_->mtp_controller.last_decision();
            const int ld_depth = (ld.action == NcMtpPolicyDecision::Action::Off) ? 0 : o.actual_depth;
            std::fprintf(stderr,
                "[nc-tp][mtp-policy-trace] round=%u action=%s source=%d requested_depth=%d actual_depth=%d "
                "predicted_tokens=%.3f predicted_ms=%.3f predicted_tok_ms=%.4f baseline_off_tok_ms=%.4f "
                "accepted=%d committed=%d round_ms=%.3f cooldown=%d probe=%d fallback=%d fallback_reason=%s "
                "regime=%d mode=%d match=%d avail=%d controller_ms=%.4f\n",
                ld.round, NcMtpPolicy::action_name(ld.source), ld.source, ld.requested_depth, ld_depth,
                ld.predicted_tokens, ld.predicted_ms, ld.predicted_rate,
                impl_->mtp_controller.off_ms_for(saved_pos, sp ? 1 : 0),
                accepted, o.committed, round_ms, ld.cooldown_after, (int)ld.probe, (int)ld.fallback,
                impl_->mtp_controller.fallback_reason()[0] ? impl_->mtp_controller.fallback_reason() : "none",
                ld.regime, ld.mode, o.match, o.available_len, auto_controller_ms);
        }
    }
    if (round_timing) {
        std::fprintf(stderr,
                     "[nc-tp][mtp-time] vlen=%d accepted=%d lookup=%d depth=%d draft_ms=%.3f target_submit_ms=%.3f verify_wait_ms=%.3f rollback_refresh_ms=%.3f round_ms=%.3f\n",
                     Vlen, accepted, (int)used_lookup, (int)draft_ids.size(),
                     elapsed_ms(t_draft0, t_draft1), elapsed_ms(t_verify0, t_submit1),
                     elapsed_ms(t_submit1, t_accept1), elapsed_ms(t_accept1, t_round1),
                     round_ms);
    }
    static const bool mtp_trace = [] {
        const char* e = std::getenv("STRATA_NC_MTP_TRACE");
        return e && *e && std::atoi(e) != 0;
    }();
    if (mtp_trace) {
        std::fprintf(stderr, "[nc-tp][mtp-trace] saved_pos=%d saved_mtp_pos=%d depth=%d req_depth=%d vlen=%d accepted=%d lookup=%d oracle=%d drafts=",
                     saved_pos, saved_mtp_pos, depth, req_depth, (int)draft_ids.size() + 1, accepted,
                     (int)used_lookup, (int)oracle_active);
        for (size_t i = 0; i < draft_ids.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", draft_ids[i]);
        std::fprintf(stderr, " out=");
        for (size_t i = 0; i < out_tokens.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", out_tokens[i]);
        std::fprintf(stderr, "\n");
    }
    return true;
}
