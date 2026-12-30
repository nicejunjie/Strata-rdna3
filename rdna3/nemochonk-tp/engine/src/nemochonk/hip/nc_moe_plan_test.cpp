// Regression test for the Phase 6 GPU routing plan against the legacy CPU plan.
// Covers uniform/skewed/empty/single-token routing, maximum chunk, adaptive
// group categories, compact resident/spill batches and token->task mapping.
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static int ref_cat(int cnt, int p5_mode, int tile128_min) {
    if (p5_mode == 4) return 3;
    if (p5_mode >= 3 && (tile128_min <= 0 || cnt >= tile128_min)) return 3;
    if (cnt <= 16) return 0;
    if (cnt <= 64) return 1;
    return 2;
}

struct RefGroup {
    int cat;
    int count;
    int task_off;
    int expert;
    size_t weight_row_off;
    bool operator==(const RefGroup& o) const {
        return cat == o.cat && count == o.count && task_off == o.task_off &&
               expert == o.expert && weight_row_off == o.weight_row_off;
    }
};

struct RefPlan {
    std::vector<int32_t> tok;
    std::vector<float> wt;
    std::vector<RefGroup> groups[4];
    std::vector<int32_t> token_task;
};

static RefPlan make_ref(const int32_t* ids, const float* wts, int T, int K,
                        int e0, int local_E, const std::vector<int>& slot_map,
                        bool spill_on, int p5_mode, int tile128_min,
                        const std::vector<int>& batch_experts, int stage_base,
                        int max_group) {
    RefPlan out;
    const size_t nslots = (size_t)T * (size_t)K;
    out.token_task.assign(nslots, -1);
    if (batch_experts.empty()) {
        std::vector<std::vector<std::pair<int, float>>> buckets((size_t)local_E);
        for (int i = 0; i < T * K; ++i) {
            int loc = ids[i] - e0;
            if ((unsigned)loc < (unsigned)local_E)
                buckets[(size_t)loc].push_back({i / K, wts[i]});
        }
        for (int e = 0; e < local_E; ++e) {
            int slot = spill_on ? slot_map[(size_t)e] : e;
            if (spill_on && slot < 0) continue;
            const auto& bk = buckets[(size_t)e];
            if (bk.empty()) continue;
            int task0 = (int)out.tok.size();
            for (const auto& p : bk) { out.tok.push_back(p.first); out.wt.push_back(p.second); }
            for (int off = 0; off < (int)bk.size(); off += max_group) {
                int cnt = std::min(max_group, (int)bk.size() - off);
                int cat = ref_cat(cnt, p5_mode, tile128_min);
                out.groups[cat].push_back({cat, cnt, task0 + off, slot, (size_t)slot});
            }
        }
    } else {
        for (int j = 0; j < (int)batch_experts.size(); ++j) {
            int e = batch_experts[(size_t)j];
            std::vector<std::pair<int, float>> bk;
            for (int i = 0; i < T * K; ++i) {
                if (ids[i] - e0 == e) bk.push_back({i / K, wts[i]});
            }
            int task0 = (int)out.tok.size();
            for (const auto& p : bk) { out.tok.push_back(p.first); out.wt.push_back(p.second); }
            for (int off = 0; off < (int)bk.size(); off += max_group) {
                int cnt = std::min(max_group, (int)bk.size() - off);
                int cat = ref_cat(cnt, p5_mode, tile128_min);
                out.groups[cat].push_back({cat, cnt, task0 + off, stage_base + j, (size_t)(stage_base + j)});
            }
        }
    }
    for (int task = 0; task < (int)out.tok.size(); ++task) {
        int t = out.tok[(size_t)task];
        int s = 0;
        int32_t* slots = out.token_task.data() + (size_t)t * K;
        while (s < K && slots[s] >= 0) ++s;
        if (s < K) slots[s] = task;
    }
    return out;
}

static int run_case(const char* name, int T, int K, int E, int e0, int local_E,
                    int pattern, int p5_mode, int tile128_min, bool spill_on,
                    bool batch_mode) {
    const int max_group = 128;
    const int cap_groups = local_E + (T * K + max_group - 1) / max_group + 8;
    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    uint32_t rng = 0x1234567u ^ (uint32_t)(T * 131 + pattern * 17);
    auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    for (int t = 0; t < T; ++t) {
        // unique top-k expert ids per token, deterministic total order
        std::vector<int> cand((size_t)E);
        for (int e = 0; e < E; ++e) cand[(size_t)e] = e;
        for (int k = 0; k < K; ++k) {
            int pick = 0;
            if (pattern == 0) pick = (t * K + k) % E; // uniform round robin
            else if (pattern == 1) pick = (k < 4 ? (k * 37) % 8 : (E - 1 - (k - 4))) % E; // skewed
            else if (pattern == 2) pick = k; // all tokens identical experts
            else pick = (int)(next() % (uint32_t)(E - k));
            int e = cand[(size_t)std::min(pick, E - 1 - k)];
            // swap-remove preserves uniqueness
            std::swap(cand[(size_t)std::min(pick, E - 1 - k)], cand.back());
            cand.pop_back();
            h_ids[(size_t)t * K + k] = e;
            h_wts[(size_t)t * K + k] = (float)((t * 13 + k * 7) % 251 + 1) / 128.0f;
        }
    }
    std::vector<int> slot_map((size_t)local_E, -1);
    std::vector<int> batch_experts;
    if (spill_on) {
        for (int e = 0; e < local_E; ++e) slot_map[(size_t)e] = (e % 5 == 0) ? -1 : (e / 5 * 4 + (e % 5) - 1);
        if (batch_mode) {
            for (int e = 0; e < local_E; e += 5) {
                int bucket = 0;
                for (int i = 0; i < T * K; ++i) if (h_ids[(size_t)i] - e0 == e) ++bucket;
                if (bucket > 0) batch_experts.push_back(e);
            }
            std::reverse(batch_experts.begin(), batch_experts.end()); // hottest/high-id order
        }
    }
    int32_t *d_ids = nullptr, *d_wts_i = nullptr, *d_counts = nullptr, *d_off = nullptr;
    int32_t *d_btok = nullptr, *d_tok = nullptr, *d_token = nullptr, *d_meta = nullptr;
    int32_t* d_chunk_hist = nullptr;
    int32_t* d_route_pos = nullptr;
    int32_t* d_bucket_to_task = nullptr;
    float *d_wts = nullptr, *d_bwt = nullptr, *d_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    uint8_t* d_pool = nullptr;
    int32_t* d_batch_experts = nullptr;
    int32_t* d_slot_map = nullptr;
    const size_t eb_total = 4096;
    ck(cudaMalloc(&d_ids, h_ids.size() * 4), "ids");
    ck(cudaMalloc(&d_wts_i, h_wts.size() * 4), "wts_i");
    ck(cudaMalloc(&d_wts, h_wts.size() * 4), "wts");
    ck(cudaMalloc(&d_counts, (size_t)local_E * 4), "counts");
    ck(cudaMalloc(&d_off, ((size_t)local_E + 1) * 4), "off");
    ck(cudaMalloc(&d_btok, h_ids.size() * 4), "btok");
    ck(cudaMalloc(&d_bwt, h_wts.size() * 4), "bwt");
    ck(cudaMalloc(&d_tok, h_ids.size() * 4), "tok");
    ck(cudaMalloc(&d_wt, h_wts.size() * 4), "wt");
    ck(cudaMalloc(&d_token, h_ids.size() * 4), "token");
    ck(cudaMalloc(&d_meta, 16 * 4), "meta");
    ck(cudaMalloc(&d_chunk_hist, (size_t)((T * K + 255) / 256) * (size_t)local_E * 4), "chunk_hist");
    ck(cudaMalloc(&d_route_pos, h_ids.size() * 4), "route_pos");
    ck(cudaMalloc(&d_bucket_to_task, h_ids.size() * 4), "bucket_to_task");
    ck(cudaMalloc(&d_groups, (size_t)4 * cap_groups * sizeof(GpuExpertGroup)), "groups");
    ck(cudaMalloc(&d_pool, (size_t)(local_E + 4) * eb_total), "pool");
    ck(cudaMalloc(&d_slot_map, (size_t)local_E * 4), "slot");
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot_map, slot_map.data(), slot_map.size() * 4, cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    nc_moe_plan_prepare(d_ids, d_wts, T, K, e0, local_E, d_counts, d_off, d_btok, d_bwt,
                        d_chunk_hist, d_route_pos, st);
    RefPlan ref;
    if (batch_mode && !batch_experts.empty()) {
        d_batch_experts = nullptr;
        ck(cudaMalloc(&d_batch_experts, batch_experts.size() * 4), "batch");
        cudaMemcpy(d_batch_experts, batch_experts.data(), batch_experts.size() * 4, cudaMemcpyHostToDevice);
        cudaMemsetAsync(d_token, 0xFF, h_ids.size() * 4, st);
        nc_moe_plan_build_batch(d_counts, d_off, d_btok, d_bwt, d_batch_experts, nullptr,
                                (int)batch_experts.size(), 100, d_pool, eb_total,
                                1024, 1024 + 512, 1024 + 512 + 2048,
                                max_group, p5_mode, tile128_min, 1, d_tok, d_wt, d_groups,
                                cap_groups, d_bucket_to_task, st);
        nc_moe_plan_map_tokens_batch(d_ids, d_route_pos, d_bucket_to_task, d_batch_experts,
                                     (int)batch_experts.size(), T, K, e0, local_E, d_token, st);
        ref = make_ref(h_ids.data(), h_wts.data(), T, K, e0, local_E, slot_map,
                       false, p5_mode, tile128_min, batch_experts, 100, max_group);
    } else {
        cudaMemsetAsync(d_token, 0xFF, h_ids.size() * 4, st);
        nc_moe_plan_build_resident(d_counts, d_off, d_btok, d_bwt,
                                   spill_on ? d_slot_map : nullptr, local_E, spill_on ? 1 : 0,
                                   d_pool, eb_total, 1024, 1024 + 512, 1024 + 512 + 2048,
                                   max_group, p5_mode, tile128_min, 1, d_tok, d_wt, d_groups,
                                   cap_groups, d_bucket_to_task, d_meta, st);
        nc_moe_plan_map_tokens_resident(d_ids, d_route_pos, d_bucket_to_task,
                                        spill_on ? d_slot_map : nullptr, spill_on ? 1 : 0,
                                        T, K, e0, local_E, d_token, st);
        ref = make_ref(h_ids.data(), h_wts.data(), T, K, e0, local_E, slot_map,
                       spill_on, p5_mode, tile128_min, {}, 0, max_group);
    }
    ck(cudaStreamSynchronize(st), "sync");
    int32_t h_meta[8] = {};
    std::vector<int32_t> h_tok(h_ids.size()), h_token(h_ids.size());
    std::vector<float> h_wtout(h_wts.size());
    std::vector<GpuExpertGroup> h_groups((size_t)4 * cap_groups);
    cudaMemcpy(h_meta, d_meta, 16 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tok.data(), d_tok, h_tok.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wtout.data(), d_wt, h_wtout.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_token.data(), d_token, h_token.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_groups.data(), d_groups, h_groups.size() * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost);

    auto fail = [&](const char* why) {
        std::fprintf(stderr, "FAIL %s: %s\n", name, why);
        return 1;
    };
    if (!(batch_mode && !batch_experts.empty()) &&
        (h_meta[0] != (int)ref.groups[0].size() || h_meta[1] != (int)ref.groups[1].size() ||
         h_meta[2] != (int)ref.groups[2].size() || h_meta[3] != (int)ref.groups[3].size() ||
         h_meta[4] != (int)ref.tok.size()))
        return fail("metadata counts differ");
    if (h_tok.size() < ref.tok.size()) return fail("bad ref size");
    for (size_t i = 0; i < ref.tok.size(); ++i) {
        if (h_tok[i] != ref.tok[i]) return fail("token order differs");
        if (std::memcmp(&h_wtout[i], &ref.wt[i], 4) != 0) return fail("weight bits differ");
    }
    for (int c = 0; c < 4; ++c) {
        size_t ng = (spill_on && !batch_mode)
            ? (size_t)h_meta[c] : ref.groups[c].size();
        if (ng != ref.groups[c].size()) return fail("category group count differs");
        for (size_t j = 0; j < ng; ++j) {
            const GpuExpertGroup& g = h_groups[(size_t)c * cap_groups + j];
            const RefGroup& r = ref.groups[c][j];
            if (g.count != r.count || g.tok_offset != r.task_off) return fail("group shape/offset differs");
            size_t pool_off = (size_t)(g.w1_packed - d_pool);
            size_t exp_off = r.weight_row_off * eb_total;
            if (pool_off != exp_off) return fail("expert slot pointer differs");
            if ((size_t)(g.w1_scale - g.w1_packed) != 1024u ||
                (size_t)(g.w2_packed - g.w1_packed) != 1536u ||
                (size_t)(g.w2_scale - g.w1_packed) != 3584u)
                return fail("weight sub-offsets differ");
        }
    }
    for (size_t i = 0; i < ref.token_task.size(); ++i) {
        if (h_token[i] != ref.token_task[i]) return fail("token_task mapping differs");
    }
    std::printf("PASS %-34s T=%d mode=%d spill=%d batch=%d groups=%zu/%zu/%zu/%zu tasks=%zu\n",
                name, T, p5_mode, (int)spill_on, (int)batch_mode,
                ref.groups[0].size(), ref.groups[1].size(), ref.groups[2].size(), ref.groups[3].size(),
                ref.tok.size());
    cudaFree(d_batch_experts);
    cudaStreamDestroy(st);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_counts); cudaFree(d_off);
    cudaFree(d_btok); cudaFree(d_bwt); cudaFree(d_tok); cudaFree(d_wt);
    cudaFree(d_token); cudaFree(d_meta); cudaFree(d_chunk_hist);
    cudaFree(d_route_pos); cudaFree(d_bucket_to_task);
    cudaFree(d_groups); cudaFree(d_pool); cudaFree(d_slot_map);
    return 0;
}

int main() {
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_moe_plan_test: skipped (not gfx1100/gfx1101/gfx1103)\n");
        return 0;
    }
    const int E = 512, K = 8;
    int rc = 0;
    rc += run_case("uniform_T192", 192, K, E, 0, 256, 0, 0, 64, false, false);
    rc += run_case("uniform_T1024", 1024, K, E, 0, 256, 0, 0, 64, false, false);
    rc += run_case("uniform_T4096", 4096, K, E, 0, 256, 0, 0, 64, false, false);
    rc += run_case("random_T1024_rank1", 1024, K, E, 256, 256, 3, 0, 64, false, false);
    rc += run_case("skew_T2048_spilled", 2048, K, E, 0, 256, 1, 0, 64, true, false);
    rc += run_case("same_T512_spilled", 512, K, E, 0, 256, 2, 0, 64, true, false);
    rc += run_case("mode3_adaptive_T1024", 1024, K, E, 0, 256, 3, 3, 64, false, false);
    rc += run_case("mode3_forced_tile128", 512, K, E, 0, 256, 3, 3, 0, false, false);
    rc += run_case("mode4_all_tile128", 512, K, E, 0, 256, 3, 4, 0, false, false);
    rc += run_case("spill_batch_T2048", 2048, K, E, 0, 256, 3, 0, 64, true, true);
    rc += run_case("spill_batch_T1024_mode3", 1024, K, E, 0, 256, 3, 3, 64, true, true);
    if (rc == 0) std::printf("nc_moe_plan_test: PASS\n");
    return rc ? 1 : 0;
}
