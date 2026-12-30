// Phase 11.3 regression test for the bounded GPU verify-MoE planner and batched
// verification kernels.
//
// 1. Planner state machine vs an independent CPU mapping: empty/remote
//    selections, resident/ring hits, all misses, repeated IDs across rows,
//    all rows selecting the same experts, distinct experts, skew,
//    stage-1/stage/stage+1 cold counts, LRU wrap, repeated slot reuse,
//    overflow and alternating ring/phase mappings.
// 2. Batched verification MoE outputs vs per-token calls of the existing
//    deterministic direct_t1 reference kernel, including per-assignment W2
//    partials and final token outputs for T=2..6, profile C column W2,
//    profile A row-major W2, ring hit+cold miss+overflow mapped-host, and a
//    phase-resident slot map with extension and host-tail entries.
#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static constexpr int kMaxTasks = 64;
static constexpr int L = 768, I = 4096;
static constexpr int NB1 = L / 32, NB2 = I / 32;
static constexpr size_t OFF_S1 = (size_t)I * (L / 2);
static constexpr size_t OFF_W2 = OFF_S1 + (size_t)I * NB1;
static constexpr size_t OFF_S2 = OFF_W2 + (size_t)L * (I / 2);
static constexpr size_t EB = OFF_S2 + (size_t)L * NB2;

struct PlanCase {
    int T = 2, K = 4, e0 = 0, local_E = 8;
    int use_ring = 1, keep = 4, stage = 2;
    std::vector<int32_t> ids;
    std::vector<float> wt;
    std::vector<int32_t> slot_map;
    std::vector<int32_t> ring_exp;
    std::vector<uint64_t> ring_last;
    uint64_t ring_seq = 0;
};

struct RefGroup {
    int phys = 0;
    int tok_offset = 0;
    int count = 0;
    int local = -1;
};

struct RefPlan {
    int ng = 0, na = 0, nsub = 0, nc = 0;
    int ring_misses = 0, host_route = 0, ring_hits = 0, copies = 0, resident = 0;
    std::vector<int32_t> task_tok, task_slot;
    std::vector<float> task_wt;
    std::vector<RefGroup> groups, subgroups;
    std::vector<int32_t> copy_hs;
    std::vector<int32_t> ring_exp;
    std::vector<uint64_t> ring_last;
    uint64_t ring_seq = 0;
    uint64_t stats[4] = {0, 0, 0, 0};
    std::vector<uint64_t> policy;
};

static RefPlan cpu_plan(const PlanCase& in, int w2_col) {
    RefPlan out;
    out.copy_hs.assign((size_t)in.stage, -1);
    out.ring_exp = in.ring_exp;
    out.ring_last = in.ring_last;
    out.policy.assign((size_t)in.local_E, 0);
    std::vector<int32_t> grp_phys, grp_local;
    std::vector<uint8_t> pin((size_t)in.stage, 0);
    std::vector<int32_t> cold_local, cold_hs, cold_phys;
    std::vector<uint8_t> cold_state;
    struct Assign { int tok, slot, grp; int local; float wt; };
    std::vector<Assign> assigns;
    uint64_t seq = in.use_ring ? in.ring_seq : 0;
    const int N = in.T * in.K;
    for (int i = 0; i < N; ++i) {
        const int e = in.ids[(size_t)i];
        if (e < in.e0 || e >= in.e0 + in.local_E) continue;
        const int local = e - in.e0;
        out.policy[(size_t)local]++;
        const int enc = in.slot_map[(size_t)local];
        if (enc >= 0) {
            int g = -1;
            for (int u = 0; u < (int)grp_phys.size(); ++u)
                if (grp_phys[(size_t)u] == enc) { g = u; break; }
            if (g < 0) {
                g = (int)grp_phys.size();
                grp_phys.push_back(enc);
                grp_local.push_back(local);
            }
            assigns.push_back({i / in.K, i, g, local, in.wt[(size_t)i]});
            out.resident++;
        } else {
            const int hs = -enc - 1;
            int c = -1;
            for (int u = 0; u < (int)cold_local.size(); ++u)
                if (cold_local[(size_t)u] == local) { c = u; break; }
            if (c < 0) {
                c = (int)cold_local.size();
                cold_local.push_back(local);
                cold_hs.push_back(hs);
            }
            assigns.push_back({i / in.K, i, -(c + 1), local, in.wt[(size_t)i]});
        }
    }
    const int nc = (int)cold_local.size();
    out.nc = nc;
    cold_phys.assign((size_t)nc, 0);
    cold_state.assign((size_t)nc, 2);
    for (int c = 0; c < nc; ++c) {
        cold_phys[(size_t)c] = -(cold_hs[(size_t)c] + 1);
        if (in.use_ring) {
            cold_state[(size_t)c] = 0;
            for (int s = 0; s < in.stage; ++s) {
                if (out.ring_exp[(size_t)s] == cold_local[(size_t)c]) {
                    cold_state[(size_t)c] = 1;
                    pin[(size_t)s] = 1;
                    out.ring_last[(size_t)s] = ++seq;
                    cold_phys[(size_t)c] = in.keep + s;
                    out.ring_hits++;
                    break;
                }
            }
        } else {
            out.host_route++;
        }
    }
    for (int c = 0; c < nc; ++c) {
        if (cold_state[(size_t)c] != 0) continue;
        out.ring_misses++;
        int victim = -1;
        for (int s = 0; s < in.stage; ++s) {
            if (!pin[(size_t)s] && out.ring_exp[(size_t)s] < 0) { victim = s; break; }
        }
        if (victim < 0) {
            uint64_t best = ~0ULL;
            for (int s = 0; s < in.stage; ++s) {
                if (!pin[(size_t)s] && out.ring_last[(size_t)s] < best) {
                    best = out.ring_last[(size_t)s]; victim = s;
                }
            }
        }
        if (victim >= 0) {
            pin[(size_t)victim] = 1;
            out.ring_exp[(size_t)victim] = cold_local[(size_t)c];
            out.ring_last[(size_t)victim] = ++seq;
            out.copy_hs[(size_t)victim] = cold_hs[(size_t)c];
            out.copies++;
            cold_phys[(size_t)c] = in.keep + victim;
        } else {
            out.host_route++;
            cold_phys[(size_t)c] = -(cold_hs[(size_t)c] + 1);
        }
    }
    for (int c = 0; c < nc; ++c) {
        const int g = (int)grp_phys.size();
        grp_phys.push_back(cold_phys[(size_t)c]);
        grp_local.push_back(cold_local[(size_t)c]);
        for (auto& a : assigns) if (a.grp == -(c + 1)) a.grp = g;
    }
    out.ring_seq = seq;
    out.stats[0] = (uint64_t)out.ring_hits;
    out.stats[1] = (uint64_t)out.ring_misses;
    out.stats[2] = (uint64_t)out.copies;
    out.stats[3] = (uint64_t)out.copies * (uint64_t)EB;
    out.ng = (int)grp_phys.size();
    for (int g = 0; g < out.ng; ++g) {
        RefGroup rg;
        rg.tok_offset = out.na;
        rg.phys = grp_phys[(size_t)g];
        rg.local = grp_local[(size_t)g];
        for (const auto& a : assigns) {
            if (a.grp != g) continue;
            out.task_tok.push_back((int32_t)a.tok);
            out.task_slot.push_back((int32_t)a.slot);
            out.task_wt.push_back(a.wt);
            out.na++;
            rg.count++;
        }
        out.groups.push_back(rg);
        if (w2_col) {
            for (int j = 0; j < rg.count; j += 2) {
                RefGroup sg = rg;
                sg.tok_offset = rg.tok_offset + j;
                sg.count = std::min(2, rg.count - j);
                out.subgroups.push_back(sg);
                out.nsub++;
            }
        }
    }
    return out;
}

static void check_eq(const char* name, const char* what, long want, long got) {
    if (want != got) {
        std::fprintf(stderr, "%s: %s mismatch want=%ld got=%ld\n", name, what, want, got);
        std::exit(1);
    }
}

static void run_plan_probe(const char* name, const PlanCase& in, int w2_col) {
    RefPlan ref = cpu_plan(in, w2_col);
    const int N = in.T * in.K;
    int32_t *d_ids = nullptr, *d_smap = nullptr, *d_re = nullptr;
    float* d_wt = nullptr;
    uint64_t *d_rl = nullptr, *d_rs = nullptr, *d_stats = nullptr;
    GpuExpertGroup *d_groups = nullptr, *d_subs = nullptr;
    int32_t *d_ttok = nullptr, *d_tslot = nullptr, *d_copy = nullptr, *d_meta = nullptr;
    float* d_twt = nullptr;
    uint64_t* d_policy = nullptr;
    uint8_t *d_pool = nullptr, *d_host = nullptr;
    ck(cudaMalloc(&d_ids, (size_t)N * 4), "ids");
    ck(cudaMalloc(&d_wt, (size_t)N * 4), "wt");
    ck(cudaMalloc(&d_smap, (size_t)in.local_E * 4), "slotmap");
    ck(cudaMalloc(&d_re, (size_t)in.stage * 4), "ringexp");
    ck(cudaMalloc(&d_rl, (size_t)in.stage * 8), "ringlast");
    ck(cudaMalloc(&d_rs, 8), "ringseq");
    ck(cudaMalloc(&d_stats, 32), "stats");
    ck(cudaMalloc(&d_groups, (size_t)kMaxTasks * sizeof(GpuExpertGroup)), "groups");
    ck(cudaMalloc(&d_subs, (size_t)kMaxTasks * sizeof(GpuExpertGroup)), "subgroups");
    ck(cudaMalloc(&d_ttok, (size_t)kMaxTasks * 4), "ttok");
    ck(cudaMalloc(&d_twt, (size_t)kMaxTasks * 4), "twt");
    ck(cudaMalloc(&d_tslot, (size_t)kMaxTasks * 4), "tslot");
    ck(cudaMalloc(&d_copy, 64 * 4), "copyhs");
    ck(cudaMalloc(&d_meta, 16 * 4), "meta");
    ck(cudaMalloc(&d_policy, (size_t)in.local_E * 8), "policy");
    ck(cudaMalloc(&d_pool, 64), "pool");
    ck(cudaMalloc(&d_host, 64), "host");
    ck(cudaMemcpy(d_ids, in.ids.data(), (size_t)N * 4, cudaMemcpyHostToDevice), "cp ids");
    ck(cudaMemcpy(d_wt, in.wt.data(), (size_t)N * 4, cudaMemcpyHostToDevice), "cp wt");
    ck(cudaMemcpy(d_smap, in.slot_map.data(), (size_t)in.local_E * 4, cudaMemcpyHostToDevice), "cp sm");
    ck(cudaMemcpy(d_re, in.ring_exp.data(), (size_t)in.stage * 4, cudaMemcpyHostToDevice), "cp re");
    ck(cudaMemcpy(d_rl, in.ring_last.data(), (size_t)in.stage * 8, cudaMemcpyHostToDevice), "cp rl");
    ck(cudaMemcpy(d_rs, &in.ring_seq, 8, cudaMemcpyHostToDevice), "cp rs");
    ck(cudaMemset(d_stats, 0, 32), "zero stats");
    ck(cudaMemset(d_policy, 0, (size_t)in.local_E * 8), "zero policy");
    ck(cudaMemset(d_meta, 0, 64), "zero meta");
    nc_verify_moe_plan_probe(
        d_ids, d_wt, d_smap, in.local_E, in.e0, in.T, in.K,
        d_pool, d_host, EB, OFF_S1, OFF_W2, OFF_S2,
        in.use_ring, in.keep, in.stage,
        d_re, d_rl, d_rs, d_stats, d_groups, d_subs,
        d_ttok, d_twt, d_tslot, d_copy, d_meta, d_policy, w2_col, 0);
    ck(cudaDeviceSynchronize(), "sync plan");
    int32_t meta[16] = {};
    std::vector<int32_t> copy((size_t)in.stage), re((size_t)in.stage), ttok(kMaxTasks), tslot(kMaxTasks);
    std::vector<float> twt(kMaxTasks);
    std::vector<uint64_t> policy((size_t)in.local_E), stats(4), rl((size_t)in.stage);
    uint64_t seq = 0;
    GpuExpertGroup groups[kMaxTasks] = {}, subs[kMaxTasks] = {};
    ck(cudaMemcpy(meta, d_meta, 64, cudaMemcpyDeviceToHost), "meta");
    ck(cudaMemcpy(copy.data(), d_copy, (size_t)in.stage * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(re.data(), d_re, (size_t)in.stage * 4, cudaMemcpyDeviceToHost), "re");
    ck(cudaMemcpy(rl.data(), d_rl, (size_t)in.stage * 8, cudaMemcpyDeviceToHost), "rl");
    ck(cudaMemcpy(&seq, d_rs, 8, cudaMemcpyDeviceToHost), "seq");
    ck(cudaMemcpy(stats.data(), d_stats, 32, cudaMemcpyDeviceToHost), "stats");
    ck(cudaMemcpy(policy.data(), d_policy, (size_t)in.local_E * 8, cudaMemcpyDeviceToHost), "policy");
    ck(cudaMemcpy(ttok.data(), d_ttok, kMaxTasks * 4, cudaMemcpyDeviceToHost), "ttok");
    ck(cudaMemcpy(twt.data(), d_twt, kMaxTasks * 4, cudaMemcpyDeviceToHost), "twt");
    ck(cudaMemcpy(tslot.data(), d_tslot, kMaxTasks * 4, cudaMemcpyDeviceToHost), "tslot");
    ck(cudaMemcpy(groups, d_groups, kMaxTasks * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost), "groups");
    ck(cudaMemcpy(subs, d_subs, kMaxTasks * sizeof(GpuExpertGroup), cudaMemcpyDeviceToHost), "subs");
    check_eq(name, "meta[0] ng", ref.ng, meta[0]);
    check_eq(name, "meta[1] na", ref.na, meta[1]);
    check_eq(name, "meta[2] nsub", ref.nsub, meta[2]);
    check_eq(name, "meta[3] nc", ref.nc, meta[3]);
    check_eq(name, "meta[4] ring_misses", ref.ring_misses, meta[4]);
    check_eq(name, "meta[5] host_route", ref.host_route, meta[5]);
    check_eq(name, "meta[6] ring_hits", ref.ring_hits, meta[6]);
    check_eq(name, "meta[7] copies", ref.copies, meta[7]);
    check_eq(name, "meta[8] resident", ref.resident, meta[8]);
    for (int i = 0; i < in.local_E; ++i)
        check_eq(name, "policy", (long)ref.policy[(size_t)i], (long)policy[(size_t)i]);
    for (int s = 0; s < in.stage; ++s) {
        check_eq(name, "copy_hs", ref.copy_hs[(size_t)s], copy[(size_t)s]);
        if (in.use_ring) {
            check_eq(name, "ring_expert", ref.ring_exp[(size_t)s], re[(size_t)s]);
            if (ref.ring_last[(size_t)s] != rl[(size_t)s]) {
                std::fprintf(stderr, "%s: ring_last[%d] mismatch\n", name, s);
                std::exit(1);
            }
        } else {
            check_eq(name, "phase ring_expert unchanged", in.ring_exp[(size_t)s], re[(size_t)s]);
            if (in.ring_last[(size_t)s] != rl[(size_t)s]) {
                std::fprintf(stderr, "%s: phase ring_last changed\n", name);
                std::exit(1);
            }
        }
    }
    if (in.use_ring) {
        check_eq(name, "ring_seq", (long)ref.ring_seq, (long)seq);
        for (int i = 0; i < 4; ++i)
            check_eq(name, "ring_stats", (long)ref.stats[i], (long)stats[(size_t)i]);
    } else {
        check_eq(name, "phase ring_seq unchanged", (long)in.ring_seq, (long)seq);
    }
    for (int a = 0; a < ref.na; ++a) {
        check_eq(name, "task_tok", ref.task_tok[(size_t)a], ttok[(size_t)a]);
        check_eq(name, "task_slot", ref.task_slot[(size_t)a], tslot[(size_t)a]);
        if (std::memcmp(&ref.task_wt[(size_t)a], &twt[(size_t)a], 4) != 0) {
            std::fprintf(stderr, "%s: task_wt[%d] mismatch\n", name, a);
            std::exit(1);
        }
    }
    for (int g = 0; g < ref.ng; ++g) {
        const RefGroup& rg = ref.groups[(size_t)g];
        const GpuExpertGroup& dg = groups[g];
        check_eq(name, "group.tok_offset", rg.tok_offset, dg.tok_offset);
        check_eq(name, "group.count", rg.count, dg.count);
        const uintptr_t base = rg.phys >= 0
            ? (uintptr_t)d_pool + (uintptr_t)((size_t)rg.phys * EB)
            : (uintptr_t)d_host + (uintptr_t)((size_t)(-rg.phys - 1) * EB);
        if ((uintptr_t)dg.w1_packed != base ||
            (uintptr_t)dg.w1_scale != base + OFF_S1 ||
            (uintptr_t)dg.w2_packed != base + OFF_W2 ||
            (uintptr_t)dg.w2_scale != base + OFF_S2) {
            std::fprintf(stderr, "%s: group[%d] pointer mismatch\n", name, g);
            std::exit(1);
        }
    }
    for (int g = 0; g < ref.nsub; ++g) {
        const RefGroup& rg = ref.subgroups[(size_t)g];
        const GpuExpertGroup& dg = subs[g];
        check_eq(name, "subgroup.tok_offset", rg.tok_offset, dg.tok_offset);
        check_eq(name, "subgroup.count", rg.count, dg.count);
        const uintptr_t base = rg.phys >= 0
            ? (uintptr_t)d_pool + (uintptr_t)((size_t)rg.phys * EB)
            : (uintptr_t)d_host + (uintptr_t)((size_t)(-rg.phys - 1) * EB);
        if ((uintptr_t)dg.w1_packed != base ||
            (uintptr_t)dg.w2_packed != base + OFF_W2) {
            std::fprintf(stderr, "%s: subgroup[%d] pointer mismatch\n", name, g);
            std::exit(1);
        }
    }
    cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_smap); cudaFree(d_re); cudaFree(d_rl);
    cudaFree(d_rs); cudaFree(d_stats); cudaFree(d_groups); cudaFree(d_subs);
    cudaFree(d_ttok); cudaFree(d_twt); cudaFree(d_tslot); cudaFree(d_copy);
    cudaFree(d_meta); cudaFree(d_policy); cudaFree(d_pool); cudaFree(d_host);
    std::printf("planner %-46s PASS\n", name);
}

static void fill_wt(std::vector<float>& wt, int n, int seed) {
    wt.resize((size_t)n);
    for (int i = 0; i < n; ++i) wt[(size_t)i] = 0.02f + 0.0013f * (float)((i * 7 + seed) % 97);
}

static void fill_ids(std::vector<int32_t>& ids, int T, int K, int e0, int local_E,
                     int pattern, int seed) {
    ids.resize((size_t)T * K);
    std::mt19937 rng((uint32_t)(seed * 131 + pattern * 17 + T * 7 + K));
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int local = 0;
            if (pattern == 0) local = (t * K + k) % local_E;          // distinct round robin
            else if (pattern == 1) local = k % local_E;               // all rows identical
            else if (pattern == 2) local = (k < 3 ? k : local_E - 1 - (k - 3) % local_E); // skew
            else if (pattern == 3) local = (int)(rng() % (uint32_t)local_E);
            else local = (k * 5 + t) % local_E;
            ids[(size_t)t * K + k] = e0 + local;
        }
    }
}

static PlanCase base_case(int T, int K, int e0, int local_E, int keep, int stage, int use_ring) {
    PlanCase c;
    c.T = T; c.K = K; c.e0 = e0; c.local_E = local_E;
    c.use_ring = use_ring; c.keep = keep; c.stage = stage;
    c.ring_exp.assign((size_t)stage, -1);
    c.ring_last.assign((size_t)stage, 0);
    c.ring_seq = 0;
    return c;
}

static PlanCase resident_case(int T, int K, int e0, int local_E, int pattern, int seed) {
    PlanCase c = base_case(T, K, e0, local_E, local_E, 2, 1);
    c.slot_map.resize((size_t)local_E);
    for (int i = 0; i < local_E; ++i) c.slot_map[(size_t)i] = i;
    fill_ids(c.ids, T, K, e0, local_E, pattern, seed);
    fill_wt(c.wt, T * K, seed);
    return c;
}

static void test_lru_and_phase_sequence() {
    const char* name = "lru_wrap_repeated_slot_reuse_phase_alternate";
    const int T = 3, K = 5, N = T * K;
    const int keep = 8, stage = 3, local_E = 16;
    int32_t *d_ids = nullptr, *d_smap = nullptr, *d_re = nullptr, *d_copy = nullptr;
    int32_t *d_meta = nullptr, *d_ttok = nullptr, *d_tslot = nullptr;
    float* d_wt = nullptr;
    uint64_t *d_rl = nullptr, *d_rs = nullptr, *d_stats = nullptr, *d_policy = nullptr;
    GpuExpertGroup *d_groups = nullptr, *d_subs = nullptr;
    uint8_t *d_pool = nullptr, *d_host = nullptr;
    ck(cudaMalloc(&d_ids, N * 4), "ids");
    ck(cudaMalloc(&d_wt, N * 4), "wt");
    ck(cudaMalloc(&d_smap, local_E * 4), "smap");
    ck(cudaMalloc(&d_re, stage * 4), "re");
    ck(cudaMalloc(&d_rl, stage * 8), "rl");
    ck(cudaMalloc(&d_rs, 8), "rs");
    ck(cudaMalloc(&d_stats, 32), "stats");
    ck(cudaMalloc(&d_policy, local_E * 8), "policy");
    ck(cudaMalloc(&d_groups, kMaxTasks * sizeof(GpuExpertGroup)), "groups");
    ck(cudaMalloc(&d_subs, kMaxTasks * sizeof(GpuExpertGroup)), "subs");
    ck(cudaMalloc(&d_ttok, kMaxTasks * 4), "ttok");
    ck(cudaMalloc(&d_tslot, kMaxTasks * 4), "tslot");
    ck(cudaMalloc(&d_copy, 64 * 4), "copy");
    ck(cudaMalloc(&d_meta, 64), "meta");
    ck(cudaMalloc(&d_pool, 64), "pool");
    ck(cudaMalloc(&d_host, 64), "host");
    std::vector<int32_t> spilled_map((size_t)local_E);
    for (int i = 0; i < local_E; ++i) spilled_map[(size_t)i] = -(i + 1);
    std::vector<int32_t> cur_re((size_t)stage, -1);
    std::vector<uint64_t> cur_rl((size_t)stage, 0), stats(4, 0), policy((size_t)local_E, 0);
    uint64_t cur_seq = 0;
    ck(cudaMemcpy(d_re, cur_re.data(), stage * 4, cudaMemcpyHostToDevice), "re");
    ck(cudaMemcpy(d_rl, cur_rl.data(), stage * 8, cudaMemcpyHostToDevice), "rl");
    ck(cudaMemcpy(d_rs, &cur_seq, 8, cudaMemcpyHostToDevice), "rs");
    ck(cudaMemset(d_stats, 0, 32), "zero stats");
    uint64_t exp_stats[4] = {0, 0, 0, 0};
    const int layers[][N] = {
        {8,9,10, 8,11, 9,12,13, 9,13, 10,14, 11,14, 12},
        {9,9,9, 13,13, 12,12, 10,10, 8,8, 14,14, 15},
        {15,14,13, 12,11, 10,9, 15,14, 13,12, 11,10, 9,15},
        {8,9,10,11,12, 13,14,15,8, 9,10,11, 12,13,14},
        {8,8,8,8,8, 9,9,9,9,9, 10,10,10,10,10},
        {0,1,2,3,4, 5,6,7,8, 9,10,11, 12,13,14},
        {3,4,5,6,7, 3,4,5,6,7, 3,4,5,6,7},
        {9,10,11,12,13, 14,15,8,9,10, 11,12,13,14,15},
    };
    int layer_no = 0;
    for (const auto& row : layers) {
        // Alternate ring and phase-resident mappings; phase calls must leave
        // the ring state byte-identical.
        const bool ring_mode = (layer_no % 3 != 2);
        PlanCase c = base_case(T, K, 0, local_E, keep, stage, ring_mode ? 1 : 0);
        c.ids.assign(row, row + N);
        c.wt.resize((size_t)N);
        for (int i = 0; i < N; ++i) c.wt[(size_t)i] = 0.02f + 0.001f * (float)((i + layer_no) % 37);
        c.ring_exp = cur_re;
        c.ring_last = cur_rl;
        c.ring_seq = cur_seq;
        c.slot_map.resize((size_t)local_E);
        if (ring_mode) {
            c.slot_map = spilled_map;
        } else {
            for (int i = 0; i < local_E; ++i) {
                if (i % 4 == 0) c.slot_map[(size_t)i] = keep + (i / 4) % stage;
                else if (i % 4 == 1) c.slot_map[(size_t)i] = i % keep;
                else c.slot_map[(size_t)i] = -(i % 8 + 1);
            }
        }
        RefPlan ref = cpu_plan(c, 1);
        ck(cudaMemcpy(d_ids, c.ids.data(), N * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(d_wt, c.wt.data(), N * 4, cudaMemcpyHostToDevice), "wt");
        ck(cudaMemcpy(d_smap, c.slot_map.data(), local_E * 4, cudaMemcpyHostToDevice), "smap");
        ck(cudaMemset(d_policy, 0, local_E * 8), "zero pol");
        nc_verify_moe_plan_probe(
            d_ids, d_wt, d_smap, local_E, 0, T, K, d_pool, d_host,
            EB, OFF_S1, OFF_W2, OFF_S2, c.use_ring, keep, stage,
            d_re, d_rl, d_rs, d_stats, d_groups, d_subs,
            d_ttok, d_wt, d_tslot, d_copy, d_meta, d_policy, 1, 0);
        ck(cudaDeviceSynchronize(), "sync seq");
        int32_t meta[16] = {};
        ck(cudaMemcpy(meta, d_meta, 64, cudaMemcpyDeviceToHost), "meta");
        std::vector<int32_t> new_re((size_t)stage);
        std::vector<uint64_t> new_rl((size_t)stage);
        uint64_t new_seq = 0;
        ck(cudaMemcpy(new_re.data(), d_re, stage * 4, cudaMemcpyDeviceToHost), "re");
        ck(cudaMemcpy(new_rl.data(), d_rl, stage * 8, cudaMemcpyDeviceToHost), "rl");
        ck(cudaMemcpy(&new_seq, d_rs, 8, cudaMemcpyDeviceToHost), "rs");
        ck(cudaMemcpy(stats.data(), d_stats, 32, cudaMemcpyDeviceToHost), "stats");
        check_eq(name, "meta[0] ng", ref.ng, meta[0]);
        check_eq(name, "meta[1] na", ref.na, meta[1]);
        check_eq(name, "meta[4] ring_misses", ref.ring_misses, meta[4]);
        check_eq(name, "meta[5] host_route", ref.host_route, meta[5]);
        if (ring_mode) {
            check_eq(name, "ring_seq", (long)ref.ring_seq, (long)new_seq);
            for (int s = 0; s < stage; ++s) {
                check_eq(name, "ring_expert", ref.ring_exp[(size_t)s], new_re[(size_t)s]);
                if (ref.ring_last[(size_t)s] != new_rl[(size_t)s]) {
                    std::fprintf(stderr, "%s: layer %d ring_last[%d] mismatch\n", name, layer_no, s);
                    std::exit(1);
                }
            }
            cur_re = new_re;
            cur_rl = new_rl;
            cur_seq = new_seq;
        } else {
            check_eq(name, "phase ring_seq unchanged", (long)cur_seq, (long)new_seq);
            for (int s = 0; s < stage; ++s) {
                check_eq(name, "phase ring_expert unchanged", cur_re[(size_t)s], new_re[(size_t)s]);
                if (cur_rl[(size_t)s] != new_rl[(size_t)s]) {
                    std::fprintf(stderr, "%s: phase ring_last changed\n", name);
                    std::exit(1);
                }
            }
        }
        exp_stats[0] += (uint64_t)ref.ring_hits;
        exp_stats[1] += (uint64_t)ref.ring_misses;
        exp_stats[2] += (uint64_t)ref.copies;
        exp_stats[3] += (uint64_t)ref.copies * (uint64_t)EB;
        ++layer_no;
    }
    ck(cudaMemcpy(stats.data(), d_stats, 32, cudaMemcpyDeviceToHost), "stats final");
    for (int i = 0; i < 4; ++i)
        check_eq(name, "ring_stats total", (long)exp_stats[i], (long)stats[(size_t)i]);
    cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_smap); cudaFree(d_re); cudaFree(d_rl);
    cudaFree(d_rs); cudaFree(d_stats); cudaFree(d_policy); cudaFree(d_groups); cudaFree(d_subs);
    cudaFree(d_ttok); cudaFree(d_tslot); cudaFree(d_copy); cudaFree(d_meta);
    cudaFree(d_pool); cudaFree(d_host);
    std::printf("planner %-46s PASS\n", name);
}

static uint16_t f2bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static uint32_t hash_name(const char* s);

struct MathFixture {
    std::vector<uint8_t> pool_host;
    std::vector<uint8_t> host_host;
    std::vector<int32_t> slot_map;
    int local_E = 0, keep = 0, stage = 0, spill = 0, pool_slots = 0;
};

static MathFixture build_weights(bool w2_col, int local_E, int keep, int spill,
                                 int pool_slots, const std::vector<int32_t>& slot_map,
                                 const std::vector<std::pair<int, int>>& preload,
                                 uint32_t seed) {
    MathFixture f;
    f.local_E = local_E; f.keep = keep; f.stage = pool_slots - keep;
    f.spill = spill; f.pool_slots = pool_slots;
    f.slot_map = slot_map;
    std::mt19937 rng(seed);
    std::vector<std::vector<uint8_t>> experts((size_t)local_E, std::vector<uint8_t>(EB, 0));
    for (int e = 0; e < local_E; ++e) {
        auto& x = experts[(size_t)e];
        std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * NB1);
        std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * NB2);
        for (auto& v : w1p) v = (uint8_t)(rng() & 0xffu);
        for (auto& v : w2p) v = (uint8_t)(rng() & 0xffu);
        for (auto& v : w1s) v = (uint8_t)(124 + (rng() % 2));
        for (auto& v : w2s) v = (uint8_t)(122 + (rng() % 2));
        std::memcpy(x.data(), w1p.data(), w1p.size());
        std::memcpy(x.data() + OFF_S1, w1s.data(), w1s.size());
        if (w2_col) {
            std::vector<uint8_t> col(w2p.size() + w2s.size());
            nc_dq::convert_mxfp4_ocp_to_col_cells(w2p.data(), w2s.data(), col.data(), L, I);
            std::memcpy(x.data() + OFF_W2, col.data(), col.size());
        } else {
            std::memcpy(x.data() + OFF_W2, w2p.data(), w2p.size());
            std::memcpy(x.data() + OFF_S2, w2s.data(), w2s.size());
        }
    }
    f.pool_host.assign((size_t)pool_slots * EB, 0);
    f.host_host.assign((size_t)std::max(1, spill) * EB, 0);
    for (int e = 0; e < local_E; ++e) {
        const int enc = slot_map[(size_t)e];
        if (enc >= 0) {
            std::memcpy(f.pool_host.data() + (size_t)enc * EB, experts[(size_t)e].data(), EB);
        } else {
            const int hs = -enc - 1;
            std::memcpy(f.host_host.data() + (size_t)hs * EB, experts[(size_t)e].data(), EB);
        }
    }
    for (const auto& p : preload) {
        std::memcpy(f.pool_host.data() + (size_t)p.first * EB,
                    experts[(size_t)p.second].data(), EB);
    }
    return f;
}

static void run_math_case(const char* name, bool w2_col, const MathFixture& fix,
                          int T, int K, const std::vector<int32_t>& ids,
                          const std::vector<float>& wts,
                          const std::vector<int32_t>& init_re,
                          const std::vector<uint64_t>& init_rl,
                          uint64_t init_seq, int use_ring,
                          const std::vector<int32_t>& ref_map_override = {}) {
    const int N = T * K;
    const int stage = std::max(1, (int)init_re.size());
    std::vector<int32_t> re_init = init_re;
    std::vector<uint64_t> rl_init = init_rl;
    if (re_init.empty()) re_init.push_back(-1);
    if (rl_init.empty()) rl_init.push_back(0);
    const int e0 = 0;
    const size_t pool_bytes = (size_t)fix.pool_slots * EB;
    const size_t host_bytes = (size_t)std::max(1, fix.spill) * EB;
    std::mt19937 rng((uint32_t)(hash_name(name) ^ (uint32_t)N));
    std::vector<uint16_t> hx((size_t)T * L);
    for (auto& v : hx) v = f2bf16(-0.35f + 0.0125f * (float)(rng() % 80));
    uint8_t *d_pool = nullptr;
    uint8_t* h_host = nullptr;
    ck(cudaMalloc(&d_pool, pool_bytes), "pool");
    ck(cudaMallocHost((void**)&h_host, host_bytes), "host pinned");
    std::memcpy(h_host, fix.host_host.data(), host_bytes);
    ck(cudaMemcpy(d_pool, fix.pool_host.data(), pool_bytes, cudaMemcpyHostToDevice), "cp pool");
    int32_t *d_ids, *d_smap, *d_re, *d_copy, *d_meta, *d_ttok, *d_tslot;
    float *d_wt, *d_twt;
    uint64_t *d_rl, *d_rs, *d_stats, *d_policy;
    GpuExpertGroup *d_groups, *d_subs;
    __nv_bfloat16 *d_x, *d_inter, *d_ref_inter;
    float *d_lat, *d_part, *d_ref_lat, *d_ref_part;
    uint8_t* d_hq;
    ck(cudaMalloc(&d_ids, N * 4), "ids");
    ck(cudaMalloc(&d_wt, N * 4), "wt");
    ck(cudaMalloc(&d_smap, fix.local_E * 4), "smap");
    ck(cudaMalloc(&d_re, std::max(1, stage) * 4), "re");
    ck(cudaMalloc(&d_rl, std::max(1, stage) * 8), "rl");
    ck(cudaMalloc(&d_rs, 8), "rs");
    ck(cudaMalloc(&d_stats, 32), "stats");
    ck(cudaMalloc(&d_policy, fix.local_E * 8), "policy");
    ck(cudaMalloc(&d_groups, kMaxTasks * sizeof(GpuExpertGroup)), "groups");
    ck(cudaMalloc(&d_subs, kMaxTasks * sizeof(GpuExpertGroup)), "subs");
    ck(cudaMalloc(&d_ttok, kMaxTasks * 4), "ttok");
    ck(cudaMalloc(&d_twt, kMaxTasks * 4), "twt");
    ck(cudaMalloc(&d_tslot, kMaxTasks * 4), "tslot");
    ck(cudaMalloc(&d_copy, 64 * 4), "copy");
    ck(cudaMalloc(&d_meta, 64), "meta");
    ck(cudaMalloc(&d_x, (size_t)T * L * 2), "x");
    ck(cudaMalloc(&d_inter, (size_t)N * I * 2), "inter");
    ck(cudaMalloc(&d_ref_inter, (size_t)K * I * 2), "refinter");
    ck(cudaMalloc(&d_lat, (size_t)T * L * 4), "lat");
    ck(cudaMalloc(&d_part, (size_t)N * L * 4), "part");
    ck(cudaMalloc(&d_ref_lat, (size_t)T * L * 4), "reflat");
    ck(cudaMalloc(&d_ref_part, (size_t)N * L * 4), "refpart");
    ck(cudaMalloc(&d_hq, (size_t)N * 128 * 36), "hq");
    ck(cudaMemcpy(d_ids, ids.data(), N * 4, cudaMemcpyHostToDevice), "cp ids");
    ck(cudaMemcpy(d_wt, wts.data(), N * 4, cudaMemcpyHostToDevice), "cp wt");
    ck(cudaMemcpy(d_smap, fix.slot_map.data(), fix.local_E * 4, cudaMemcpyHostToDevice), "cp sm");
    ck(cudaMemcpy(d_re, re_init.data(), (size_t)stage * 4, cudaMemcpyHostToDevice), "cp re");
    ck(cudaMemcpy(d_rl, rl_init.data(), (size_t)stage * 8, cudaMemcpyHostToDevice), "cp rl");
    ck(cudaMemcpy(d_rs, &init_seq, 8, cudaMemcpyHostToDevice), "cp rs");
    ck(cudaMemset(d_stats, 0, 32), "zero stats");
    ck(cudaMemcpy(d_x, hx.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice), "cp x");
    PlanCase pc = base_case(T, K, e0, fix.local_E, fix.keep, stage, use_ring);
    pc.ids = ids; pc.wt = wts; pc.slot_map = fix.slot_map;
    pc.ring_exp = re_init; pc.ring_last = rl_init; pc.ring_seq = init_seq;
    RefPlan ref = cpu_plan(pc, w2_col ? 1 : 0);
    // Poison the whole workspace. W1 must clear even the remote slots and
    // the final reduction must overwrite the complete window without a memset.
    ck(cudaMemset(d_part, 0xff, (size_t)N * L * 4), "poison partials");
    ck(cudaMemset(d_lat, 0xff, (size_t)T * L * 4), "poison latent");
    nc_mxfp4_experts_gpu_verify_direct(
        d_x, d_pool, EB, OFF_S1, OFF_W2, OFF_S2,
        d_ids, d_wt, d_inter, d_lat, d_smap, e0, fix.local_E,
        T, K, L, I, 16.0f, use_ring, fix.keep, stage,
        d_re, d_rl, d_rs, d_stats, h_host,
        d_groups, d_subs, d_ttok, d_twt, d_tslot, d_copy, d_meta,
        d_part, d_hq, nullptr, w2_col, 0);
    ck(cudaDeviceSynchronize(), "sync verify");
    int32_t meta[16] = {};
    ck(cudaMemcpy(meta, d_meta, 64, cudaMemcpyDeviceToHost), "meta");
    for (int i = 0; i < 9; ++i) {
        const int want[9] = {ref.ng, ref.na, ref.nsub, ref.nc, ref.ring_misses, ref.host_route,
                             ref.ring_hits, ref.copies, ref.resident};
        check_eq(name, "meta vs CPU plan", want[i], meta[i]);
    }
    for (int s = 0; s < stage; ++s) check_eq(name, "copy_hs vs CPU plan", ref.copy_hs[(size_t)s], [&]() {
        int32_t got = 0;
        ck(cudaMemcpy(&got, d_copy + s, 4, cudaMemcpyDeviceToHost), "copyhs");
        return got;
    }());
    // Build the per-local reference map from the independent CPU plan.
    std::vector<int32_t> ref_map = fix.slot_map;
    if (!ref_map_override.empty()) ref_map = ref_map_override;
    for (const auto& g : ref.groups) if (g.local >= 0) ref_map[(size_t)g.local] = g.phys;
    int32_t* d_ref_map = nullptr;
    ck(cudaMalloc(&d_ref_map, fix.local_E * 4), "refmap");
    ck(cudaMemcpy(d_ref_map, ref_map.data(), fix.local_E * 4, cudaMemcpyHostToDevice), "cp refmap");
    ck(cudaMemset(d_ref_part, 0, (size_t)N * L * 4), "zero refpart");
    for (int t = 0; t < T; ++t) {
        nc_mxfp4_experts_gpu_direct_t1(
            d_x + (size_t)t * L, d_pool, EB, OFF_S1, OFF_W2, OFF_S2,
            d_ids + (size_t)t * K, d_wt + (size_t)t * K,
            d_ref_inter, d_ref_lat + (size_t)t * L,
            e0 + fix.local_E, K, L, I, 16.0f, 0,
            e0, e0 + fix.local_E, d_ref_map, h_host, nullptr,
            d_ref_part + (size_t)t * K * L, true, w2_col);
    }
    ck(cudaDeviceSynchronize(), "sync ref");
    std::vector<float> got_part((size_t)N * L), ref_part((size_t)N * L);
    std::vector<float> got_lat((size_t)T * L), ref_lat((size_t)T * L);
    ck(cudaMemcpy(got_part.data(), d_part, got_part.size() * 4, cudaMemcpyDeviceToHost), "gp");
    ck(cudaMemcpy(ref_part.data(), d_ref_part, ref_part.size() * 4, cudaMemcpyDeviceToHost), "rp");
    ck(cudaMemcpy(got_lat.data(), d_lat, got_lat.size() * 4, cudaMemcpyDeviceToHost), "gl");
    ck(cudaMemcpy(ref_lat.data(), d_ref_lat, ref_lat.size() * 4, cudaMemcpyDeviceToHost), "rl");
    auto compare = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b) {
        double maxabs = 0.0;
        size_t first = 0, bad = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = std::fabs((double)a[i] - (double)b[i]);
            if (!std::isfinite(d) || std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                if (!bad) first = i;
                ++bad;
                maxabs = std::max(maxabs, d);
            }
        }
        if (bad) {
            std::fprintf(stderr, "%s: %s mismatch %zu/%zu first=%zu got=%g want=%g maxabs=%g\n",
                         name, what, bad, a.size(), first, (double)a[first], (double)b[first], maxabs);
            std::exit(1);
        }
    };
    compare("partials", got_part, ref_part);
    compare("latent_accum", got_lat, ref_lat);
    cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_smap); cudaFree(d_re); cudaFree(d_rl);
    cudaFree(d_rs); cudaFree(d_stats); cudaFree(d_policy); cudaFree(d_groups); cudaFree(d_subs);
    cudaFree(d_ttok); cudaFree(d_twt); cudaFree(d_tslot); cudaFree(d_copy); cudaFree(d_meta);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_ref_inter); cudaFree(d_lat); cudaFree(d_part);
    cudaFree(d_ref_lat); cudaFree(d_ref_part); cudaFree(d_hq); cudaFree(d_ref_map);
    cudaFreeHost(h_host); cudaFree(d_pool);
    std::printf("kernel  %-46s PASS\n", name);
}

static uint32_t hash_name(const char* s) {
    uint32_t h = 2166136261u;
    for (; *s; ++s) h = (h ^ (uint8_t)*s) * 16777619u;
    return h;
}

// Compare the wide epilogue plus prepared Q4 path with the three individual
// kernels, including row offsets, scales, and the final partial output tile.
static void test_verify_prep() {
    constexpr int H = 3072, N = 259, M = 6;
    std::mt19937 rng(117);
    std::vector<float> streams(M * 3 * H);
    std::vector<uint16_t> bf(N * H);
    for (float& x : streams) x = 0.001f * (int(rng() % 2001) - 1000);
    for (auto& x : bf) x = f2bf16(0.001f * (int(rng() % 2001) - 1000));
    const float params[9] = {0.25f, 0.7f, 1.3f, 0.9f, 0.97f, 1.f, 0.2f, 0.8f, 0.5f};
    float *a, *b, *p;
    __nv_bfloat16 *w, *u, *v, *y, *z;
    uint8_t *q, *ref;
    NcLinearWeight weight{};
    weight.K = H;
    weight.N = N;
    weight.is_q4 = true;
    ck(cudaMalloc(&a, streams.size()*4), "streams");
    ck(cudaMalloc(&b, streams.size()*4), "streams ref");
    ck(cudaMalloc(&p, sizeof(params)), "params");
    ck(cudaMalloc(&w, bf.size()*2), "weights");
    ck(cudaMalloc(&u, M*H*2), "norm");
    ck(cudaMalloc(&v, M*H*2), "norm ref");
    ck(cudaMalloc(&y, M*N*2), "output");
    ck(cudaMalloc(&z, M*N*2), "output ref");
    ck(cudaMalloc(&q, M*H*2), "prepared");
    ck(cudaMalloc(&ref, M*H*2), "prepared ref");
    ck(cudaMalloc(&weight.q4_q, N*H/2), "q4");
    ck(cudaMalloc(&weight.q4_sc, N*H/128*2), "scales");
    ck(cudaMemcpy(w, bf.data(), bf.size()*2, cudaMemcpyHostToDevice), "copy weights");
    ck(cudaMemcpy(p, params, sizeof(params), cudaMemcpyHostToDevice), "copy params");
    nc_quant_bf16_to_q4(w, weight.q4_q, weight.q4_sc, N, H, 0);
    for (int t = 2; t <= M; ++t) {
        const auto bytes = (size_t)t * 3 * H * sizeof(float);
        ck(cudaMemcpy(a, streams.data(), bytes, cudaMemcpyHostToDevice), "init");
        ck(cudaMemcpy(b, streams.data(), bytes, cudaMemcpyHostToDevice), "init ref");
        ck(cudaMemset(q, 0xff, M*H*2), "poison prepared");
        nc_wide_write_read_norm(a, w, p, p+3, .1f, p+6, w+M*H, u, H, 1e-5f, 0, true, q, t);
        nc_q4_linear(u, weight, y, t, q, 0, nullptr, true);
        nc_wide_write(b, w, nullptr, p, p+3, .1f, t, H, 3, 0, true);
        nc_wide_read_rmsnorm(b, p+6, w+M*H, v, t, H, 3, 1e-5f, 0, true);
        nc_q4_linear(v, weight, z, t, ref, 0);
        auto equal = [t](const void* got, const void* want, size_t n, const char* name) {
            std::vector<uint8_t> x(n), y(n);
            ck(cudaMemcpy(x.data(), got, n, cudaMemcpyDeviceToHost), name);
            ck(cudaMemcpy(y.data(), want, n, cudaMemcpyDeviceToHost), name);
            if (x != y) {
                std::fprintf(stderr, "T=%d %s mismatch\n", t, name);
                std::exit(1);
            }
        };
        equal(a, b, bytes, "streams");
        equal(u, v, t*H*2, "norm");
        equal(q, ref, t*(H+H/128*4), "prepared");
        equal(y, z, t*N*2, "q4 output");

        // Chain a second update with a shared branch into a prepared FP32 gate.
        const auto* extra = w + (M+1)*H;
        nc_wide_write_read_norm(a, w, p, p+3, .1f, p+6, w+M*H, u, H, 1e-5f, 0, true, q, t, extra);
        nc_wide_write(b, w, extra, p, p+3, .1f, t, H, 3, 0, true);
        nc_wide_read_rmsnorm(b, p+6, w+M*H, v, t, H, 3, 1e-5f, 0, true);
        equal(a, b, bytes, "shortcut residuals");
        // Reuse the checked residual buffers as FP32 output scratch.
        static_assert(2*N <= H);
        nc_q4_linear_f32(u, weight, reinterpret_cast<float*>(a), t, q, 0, true);
        nc_q4_linear_f32(v, weight, reinterpret_cast<float*>(b), t, ref, 0);
        equal(u, v, t*H*2, "shortcut norm");
        equal(q, ref, t*(H+H/128*4), "shortcut prepared");
        equal(a, b, t*N*4, "fp32 gate");
    }
    cudaFree(a); cudaFree(b); cudaFree(p); cudaFree(w); cudaFree(u); cudaFree(v);
    cudaFree(y); cudaFree(z); cudaFree(q); cudaFree(ref);
    cudaFree(weight.q4_q); cudaFree(weight.q4_sc);
    std::printf("verify wide RMSNorm + prepared Q4 T=2..6 bitwise PASS\n");
}

static void test_math() {
    // Profile C column W2, resident repeated experts across T=2..6.
    {
        const int local_E = 4, keep = 4, spill = 0, pool_slots = 4;
        std::vector<int32_t> sm((size_t)local_E);
        for (int i = 0; i < local_E; ++i) sm[(size_t)i] = i;
        MathFixture fix = build_weights(true, local_E, keep, spill, pool_slots, sm, {}, 0xc011u);
        for (int T = 2; T <= 6; ++T) {
            const int K = 4;
            std::vector<int32_t> ids((size_t)T * K);
            std::vector<float> wts((size_t)T * K);
            for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) {
                ids[(size_t)t * K + k] = (k * 3 + t * 0) % local_E; // all rows select same experts
                wts[(size_t)t * K + k] = 0.03f + 0.002f * (float)((t * K + k) % 41);
            }
            std::vector<int32_t> re((size_t)pool_slots - keep, -1);
            std::vector<uint64_t> rl((size_t)pool_slots - keep, 0);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "C_column_resident_same_experts_T%d", T);
            run_math_case(nm, true, fix, T, K, ids, wts, re, rl, 0, 1);
        }
    }
    // Profile C column W2, ring hit pinned + cold miss copied + overflow mapped-host.
    {
        const int local_E = 6, keep = 3, stage = 2, spill = 3, pool_slots = keep + stage;
        std::vector<int32_t> sm = {2, 0, 1, -1, -2, -3};
        std::vector<std::pair<int, int>> preload = {{keep + 0, 3}};
        MathFixture fix = build_weights(true, local_E, keep, spill, pool_slots, sm, preload, 0xc012u);
        const int T = 4, K = 3;
        const int ids_arr[] = {0,3,4, 1,3,5, 2,4,5, 0,1,2};
        std::vector<int32_t> ids(ids_arr, ids_arr + T * K);
        std::vector<float> wts;
        fill_wt(wts, T * K, 7);
        std::vector<int32_t> re = {3, -1};
        std::vector<uint64_t> rl = {5, 0};
        run_math_case("C_column_ring_hit_miss_overflow_T4", true, fix, T, K, ids, wts, re, rl, 5, 1);
    }
    // Profile A row-major W2, same ring hit/miss/overflow shape.
    {
        const int local_E = 6, keep = 3, stage = 2, spill = 3, pool_slots = keep + stage;
        std::vector<int32_t> sm = {2, 0, 1, -1, -2, -3};
        std::vector<std::pair<int, int>> preload = {{keep + 0, 3}};
        MathFixture fix = build_weights(false, local_E, keep, spill, pool_slots, sm, preload, 0xa012u);
        const int T = 4, K = 3;
        const int ids_arr[] = {0,3,4, 1,3,5, 2,4,5, 0,1,2};
        std::vector<int32_t> ids(ids_arr, ids_arr + T * K);
        std::vector<float> wts;
        fill_wt(wts, T * K, 9);
        std::vector<int32_t> re = {3, -1};
        std::vector<uint64_t> rl = {5, 0};
        run_math_case("A_row_ring_hit_miss_overflow_T4", false, fix, T, K, ids, wts, re, rl, 5, 1);
    }
    // Phase-resident slot map: extension positive slot + mapped-host tail, no ring mutation.
    {
        const int local_E = 6, keep = 3, stage = 2, spill = 3, pool_slots = 6;
        std::vector<int32_t> sm = {0, 4, 1, -1, -2, -3};
        std::vector<std::pair<int, int>> preload = {{4, 1}};
        MathFixture fix = build_weights(true, local_E, keep, spill, pool_slots, sm, preload, 0xc013u);
        const int T = 3, K = 4;
        const int ids_arr[] = {0,1,3,4, 2,4,5,20, 0,2,1,3}; // 20 is remote
        std::vector<int32_t> ids(ids_arr, ids_arr + T * K);
        std::vector<float> wts;
        fill_wt(wts, T * K, 11);
        std::vector<int32_t> re = {7, 8};
        std::vector<uint64_t> rl = {3, 4};
        run_math_case("C_column_phase_extension_host_T3", true, fix, T, K, ids, wts, re, rl, 9, 0);
    }
    // Empty local selection: all assignments remote -> zero local contributions.
    {
        const int local_E = 4, keep = 4, spill = 0, pool_slots = 4;
        std::vector<int32_t> sm = {0, 1, 2, 3};
        MathFixture fix = build_weights(false, local_E, keep, spill, pool_slots, sm, {}, 0xa014u);
        const int T = 2, K = 4;
        std::vector<int32_t> ids = {7,8,9,10, 11,12,13,14};
        std::vector<float> wts;
        fill_wt(wts, T * K, 13);
        std::vector<int32_t> re = {-1, -1};
        std::vector<uint64_t> rl = {0, 0};
        run_math_case("A_row_empty_local_selection_T2", false, fix, T, K, ids, wts, re, rl, 0, 1);
    }
}

int main() {
    // Basic planner cases.
    {
        PlanCase c = base_case(3, 10, 256, 256, 216, 10, 1);
        c.slot_map.assign(256, 0);
        fill_ids(c.ids, 3, 10, 0, 10, 0, 1); // all IDs 0..9, remote for rank e0=256
        fill_wt(c.wt, 30, 1);
        run_plan_probe("empty_local_all_remote_T3K10", c, 1);
    }
    {
        PlanCase c = resident_case(6, 10, 0, 64, 1, 2); // all rows same experts
        run_plan_probe("all_resident_all_rows_same_experts_T6", c, 1);
    }
    {
        PlanCase c = resident_case(6, 10, 0, 128, 0, 3); // all distinct, T*K=60
        run_plan_probe("all_resident_all_distinct_T6K10", c, 1);
    }
    {
        PlanCase c = resident_case(2, 10, 0, 64, 1, 4);
        run_plan_probe("resident_repeated_ids_across_rows_T2", c, 1);
        c.K = 10; c.T = 5; fill_ids(c.ids, 5, 10, 0, 64, 1, 5); fill_wt(c.wt, 50, 5);
        run_plan_probe("resident_repeated_ids_across_rows_T5", c, 1);
    }
    // Mixed remote/local/skew with spill ring.
    for (int T = 2; T <= 6; ++T) {
        const int K = 10, local_E = 24, keep = 12, stage = 4;
        PlanCase c = base_case(T, K, 100, local_E, keep, stage, 1);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i)
            c.slot_map[(size_t)i] = (i < keep) ? i : -(i - keep + 1);
        fill_ids(c.ids, T, K, 100, local_E, 2, 20 + T);
        // sprinkle remote IDs outside rank range
        for (int i = 0; i < T * K; i += 7) c.ids[(size_t)i] = 3 + i;
        fill_wt(c.wt, T * K, 30 + T);
        char nm[64];
        std::snprintf(nm, sizeof(nm), "mixed_remote_skew_T%dK10", T);
        run_plan_probe(nm, c, 1);
    }
    // All misses, dedup across rows, fit / overflow, stage-1/stage/stage+1.
    for (int cold_n : {3, 4, 5}) {
        const int keep = 4, stage = 4, local_E = 16;
        PlanCase c = base_case(3, cold_n, 0, local_E, keep, stage, 1);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i)
            c.slot_map[(size_t)i] = (i < keep) ? i : -((i - keep) % 8 + 1);
        c.ids.resize(3 * cold_n);
        c.wt.resize(3 * cold_n);
        for (int t = 0; t < 3; ++t) for (int k = 0; k < cold_n; ++k) {
            c.ids[(size_t)t * cold_n + k] = keep + (k % 8); // repeated across rows -> dedup
            c.wt[(size_t)t * cold_n + k] = 0.05f + 0.001f * (float)(t * cold_n + k);
        }
        char nm[64];
        std::snprintf(nm, sizeof(nm), "all_misses_unique_%d_stage4", cold_n);
        run_plan_probe(nm, c, 1);
    }
    // All rows select the same cold experts: 6 rows x 4 experts = 24 assignments, 4 unique copies.
    {
        const int keep = 4, stage = 4, local_E = 12, T = 6, K = 4;
        PlanCase c = base_case(T, K, 0, local_E, keep, stage, 1);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i) c.slot_map[(size_t)i] = (i < keep) ? i : -(i - keep + 1);
        c.ids.resize((size_t)T * K);
        c.wt.resize((size_t)T * K);
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) {
            c.ids[(size_t)t * K + k] = keep + k;
            c.wt[(size_t)t * K + k] = 0.04f + 0.002f * (float)(t + k);
        }
        run_plan_probe("all_rows_same_cold_experts_T6K4", c, 1);
    }
    // Stage=1 overflow: only one ring slot, remaining cold experts mapped-host.
    {
        const int keep = 2, stage = 1, local_E = 8, T = 3, K = 3;
        PlanCase c = base_case(T, K, 0, local_E, keep, stage, 1);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i) c.slot_map[(size_t)i] = (i < keep) ? i : -(i - keep + 1);
        c.ids.resize((size_t)T * K);
        c.wt.resize((size_t)T * K);
        for (int i = 0; i < T * K; ++i) {
            c.ids[(size_t)i] = keep + (i % 3);
            c.wt[(size_t)i] = 0.05f + 0.001f * (float)i;
        }
        run_plan_probe("stage1_all_misses_overflow_T3K3", c, 1);
    }
    // LRU hit pin must not be evicted by later miss; explicit pinned-hit case.
    {
        const int keep = 2, stage = 2, local_E = 8, T = 2, K = 3;
        PlanCase c = base_case(T, K, 0, local_E, keep, stage, 1);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i) c.slot_map[(size_t)i] = (i < keep) ? i : -(i - keep + 1);
        c.ring_exp = {4, 5}; // slot0 holds cold4 (old), slot1 holds cold5 (newer)
        c.ring_last = {10, 20};
        c.ring_seq = 20;
        // cold4 appears first? Make old cold5 hit requested while cold4 later; both
        // selected, plus two misses -> both old ring hits pinned, misses overflow.
        c.ids = {5, 6, 7, 4, 6, 7};
        c.wt.resize(6);
        fill_wt(c.wt, 6, 44);
        run_plan_probe("ring_hits_pinned_against_lru_eviction", c, 1);
    }
    // Phase map (use_ring=0): ring state untouched, positive extension and negative tail.
    {
        const int keep = 4, stage = 3, local_E = 16, T = 3, K = 4;
        PlanCase c = base_case(T, K, 0, local_E, keep, stage, 0);
        c.slot_map.resize((size_t)local_E);
        for (int i = 0; i < local_E; ++i) {
            if (i < keep) c.slot_map[(size_t)i] = i;
            else if (i < keep + 3) c.slot_map[(size_t)i] = keep + (i - keep); // extension slots
            else c.slot_map[(size_t)i] = -(i - keep - 3 + 1);
        }
        c.ring_exp = {7, 8, 9};
        c.ring_last = {11, 12, 13};
        c.ring_seq = 13;
        fill_ids(c.ids, T, K, 0, local_E, 2, 77);
        fill_wt(c.wt, T * K, 77);
        run_plan_probe("phase_map_extension_and_host_no_ring_mutation", c, 1);
        run_plan_probe("phase_map_row_layout_no_subgroups", c, 0);
    }
    // W2 column off -> no subgroup descriptors.
    {
        PlanCase c = resident_case(4, 6, 0, 32, 0, 88);
        run_plan_probe("resident_row_layout_no_subgroups_T4", c, 0);
    }
    test_lru_and_phase_sequence();
    {
        // Distinct cold leaders straddle the two waves. Include all 60
        // assignments and exercise ring metadata in the second wave.
        PlanCase c = base_case(6, 10, 0, 64, 4, 64, 1);
        c.slot_map.resize(64);
        for (int i = 0; i < 64; ++i) c.slot_map[i] = i < 4 ? i : 3 - i;
        c.ids.resize(60);
        for (int i = 0; i < 60; ++i) c.ids[i] = (i * 13) % 64;
        c.ring_exp[61] = 13;
        c.ring_exp[63] = 26;
        fill_wt(c.wt, 60, 117);
        run_plan_probe("two_waves_cold_T6K10_stage64", c, 1);
    }
    test_verify_prep();
    test_math();
    std::printf("nc_verify_moe_test: ALL PASS\n");
    return 0;
}
