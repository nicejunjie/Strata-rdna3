// Standalone CPU test for the hybrid expert tier placement policy.
// Build: g++ -std=c++17 -O2 -I../ nc_tier_policy_test.cpp -o nc_tier_policy_test
#include "../nc_tier_policy.hpp"
#include <cassert>
#include <cstdio>

using namespace strata::nemochonk::tier_policy;

static Params params(bool dynamic) {
    Params p;
    p.n_layers = 1;
    p.n_experts = 6;
    p.dynamic = dynamic;
    return p;
}

int main() {
    // Look counts increment on hits, cap at 15, halve every 256 tokens.
    {
        TierPolicy t;
        t.init(params(false), {2});
        for (int i = 0; i < 20; ++i) {
            auto r = t.lookup(0, 0); // resident lookup still increments
            assert(r.resident && !r.cold);
        }
        assert(t.look_count(0, 0) == 15);
        t.begin_token(255);
        assert(t.look_count(0, 0) == 15); // does not cross 256 yet? token 0->255 same bucket
        t.begin_token(1);                 // crosses token/256: 0 -> 1
        assert(t.look_count(0, 0) == 7);  // 15 >> 1
        auto r = t.lookup(0, 0);
        assert(r.looks == 8);
        t.begin_token(256);
        assert(t.look_count(0, 0) == 4);
    }
    // Victim: fewest recent looks, oldest stamp tiebreak.
    {
        TierPolicy t;
        t.init(params(false), {3}); // experts 0,1,2 resident
        t.lookup(0, 0); // stamp1 looks1
        t.lookup(0, 1); // stamp2 looks1
        t.lookup(0, 2); // stamp3 looks1
        t.lookup(0, 0); // stamp4 looks2
        assert(t.select_victim(0) == 1); // 1 oldest among looks1 (1 and2)
        t.lookup(0, 2); // stamp5 looks2 -> expert1 still victim
        assert(t.select_victim(0) == 1);
        t.lookup(0, 1); // stamp6 looks2: all looks2, oldest stamp is expert0 (stamp4)
        assert(t.select_victim(0) == 0);
        assert(t.select_victim(0, -1, {0}) == 2); // exclude busy 0: expert2 (stamp5) older than expert1 (stamp6)
    }
    // Static mode: admission gate does not move residents even after hot uses.
    {
        TierPolicy t;
        t.init(params(false), {3});
        t.begin_token(1);
        t.lookup(0, 3); // cold use1 -> admitted_use false
        auto r = t.lookup(0, 3); // use2 -> admitted_use true
        assert(r.cold && r.admitted_use);
        // candidate looks=2, victim resident0 looks0; margin would pass, but static mode rejects.
        assert(t.consider_admission(0, 3, true) == -1);
        assert(!t.is_resident(0, 3));
        assert(t.promotions() == 0 && t.demotions() == 0);
    }
    // Dynamic mode: admit_uses=2 and admit_margin=2, claim cap per token.
    {
        TierPolicy t;
        t.init(params(true), {3});
        t.begin_token(1);
        auto r1 = t.lookup(0, 3);
        assert(r1.cold && !r1.admitted_use);
        auto r2 = t.lookup(0, 3);
        assert(r2.cold && r2.admitted_use);
        // No resident has been looked up (looks0); candidate looks2 >= 0+2 -> swap.
        int v = t.consider_admission(0, 3, r2.admitted_use);
        assert(v == 0); // oldest resident stamp0
        assert(t.is_resident(0, 3) && !t.is_resident(0, 0));
        assert(t.promotions() == 1 && t.demotions() == 1);
        // New cold expert needs two looks; margin must be met against weakest resident.
        t.begin_token(1);
        t.lookup(0, 4); // use1
        auto r4 = t.lookup(0, 4); // use2, looks2
        // resident0 evicted with looks0, experts1,2 look0 and new expert3 looks2.
        // Margin candidate looks2 vs victim looks0 -> passes; picks oldest stamp among looks0.
        int v2 = t.consider_admission(0, 4, r4.admitted_use);
        assert(v2 >= 1);
        // With claims_per_row capped at1, further claims in same window rejected.
        TierPolicy cap;
        Params pc = params(true);
        pc.claims_per_row = 1;
        cap.init(pc, {4});
        cap.begin_token(1);
        cap.lookup(0, 4); auto a = cap.lookup(0, 4);
        assert(a.admitted_use);
        assert(cap.consider_admission(0, 4, true) >= 0);
        assert(cap.consider_admission(0, 5, true) == -1); // cap exhausted
    }
    // Margin check against the least-hot resident: candidate 2 vs victim 0 passes,
    // but the hot resident (looks 3) is never chosen as victim over cold-stamped ones.
    {
        TierPolicy t;
        t.init(params(true), {3});
        t.begin_token(1);
        t.lookup(0, 0); t.lookup(0, 0); t.lookup(0, 0); // resident0 looks3
        t.lookup(0, 3); auto r = t.lookup(0, 3);        // candidate looks2, admitted
        assert(r.admitted_use);
        assert(t.consider_admission(0, 3, true) == 1);  // victim expert1 looks0, margin passes
        assert(t.is_resident(0, 0) && t.is_resident(0, 3));
    }
    // Deterministic static slot plan from trace weights.
    {
        std::vector<uint64_t> counts(3 * 4, 0);
        for (int e = 0; e < 4; ++e) counts[0 * 4 + e] = 10; // layer0 total40
        for (int e = 0; e < 4; ++e) counts[1 * 4 + e] = 30; // layer1 total120
        for (int e = 0; e < 4; ++e) counts[2 * 4 + e] = 0;  // layer2 total0
        auto w = layer_weights_from_counts(counts, 3, 4);
        assert(w[0] == 40.0 && w[1] == 120.0 && w[2] == 0.0);
        auto plan = allocate_layer_slots(24, w, 2, 16);
        assert((int)plan.size() == 3);
        assert(plan[0] + plan[1] + plan[2] == 24);
        // proportional 4:12 = 1:3 with equal zero layer fallback only from remainder.
        // Exact: layer0=6, layer1=18, layer2=0 clamped to lo=2 causes rebalance.
        for (int v : plan) assert(v >= 2 && v <= 16);
        auto equal = allocate_layer_slots(30, {0.0, 0.0, 0.0}, 1, 16);
        assert(equal[0] == 10 && equal[1] == 10 && equal[2] == 10);
    }
    std::puts("nc_tier_policy_test: PASS");
    return 0;
}
