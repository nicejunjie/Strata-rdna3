// src/program/probe_restore_test.cpp - [claude] q4r1: probe_restore.hpp against a simulation of the adaptive tier.
//
// A cache of S slots (per-layer slot sizes, as a native pack's sized cache) is filled from a "profile", then the
// start reads move it the way the serve path does: the tier's same-layer swaps (a missing expert takes a resident
// one's slot, adapt() / apply_pending), the prompt path's loans (rows lent, marked not resident, refilled into the SAME
// slots, refill_issue), and the elastic K/V-style emptied slots.  plan_fills + the fills must give back, slot by
// slot, what the cache held at the snapshot; the fill count is exactly the slots that differ; no fill writes a blob
// into a slot of another layer or a smaller slot.  CPU only, no engine types.
#include "strata/program/probe_restore.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace PR = strata::program::probe_restore;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct Sim {
    int L, E;                         // layers, experts per layer
    int64_t S;                        // slots
    std::vector<int32_t> res;         // index -> slot (-1 = not resident)
    std::vector<int32_t> content;     // slot -> the index whose bytes it holds (-1 = none / garbage)
    std::vector<int32_t> slot_layer;  // slot -> the layer its size was cut for
    std::vector<int64_t> slot_bytes;  // slot -> size
    std::vector<int64_t> blob;        // layer -> blob size
    std::mt19937 rng;

    Sim(int l, int e, int64_t s, unsigned seed) : L(l), E(e), S(s), rng(seed) {
        res.assign((size_t) (L * E), -1);
        content.assign((size_t) S, -1);
        slot_layer.assign((size_t) S, -1);
        slot_bytes.assign((size_t) S, 0);
        blob.resize((size_t) L);
        for (int i = 0; i < L; ++i) blob[(size_t) i] = 1000 + 37 * (i % 5);   // mixed per-layer sizes
        // the profile fill: slots handed out in a shuffled (layer, expert) rank order, each cut for its expert's layer
        std::vector<int32_t> rank((size_t) (L * E));
        for (size_t i = 0; i < rank.size(); ++i) rank[i] = (int32_t) i;
        std::shuffle(rank.begin(), rank.end(), rng);
        for (int64_t sl = 0; sl < S && sl < (int64_t) rank.size(); ++sl) {
            const int32_t i = rank[(size_t) sl];
            res[(size_t) i] = (int32_t) sl;
            content[(size_t) sl] = i;
            slot_layer[(size_t) sl] = i / E;
            slot_bytes[(size_t) sl] = blob[(size_t) (i / E)];
        }
    }
    // one adapt round: up to n same-layer swaps (a non-resident candidate takes a resident victim's slot)
    void adapt(int n) {
        for (int k = 0; k < n; ++k) {
            const int l = (int) (rng() % (unsigned) L);
            std::vector<int32_t> cand, vict;
            for (int e = 0; e < E; ++e) (res[(size_t) (l * E + e)] < 0 ? cand : vict).push_back(l * E + e);
            if (cand.empty() || vict.empty()) continue;
            const int32_t in = cand[rng() % cand.size()], out = vict[rng() % vict.size()];
            const int32_t sl = res[(size_t) out];
            content[(size_t) sl] = in;   // the copy lands
            res[(size_t) in] = sl;
            res[(size_t) out] = -1;
        }
    }
    // a prompt's loan: the tail's slots lent (bytes overwritten), then refilled with the same experts
    void loan(int64_t n) {
        std::vector<std::pair<int32_t, int32_t>> lent;
        for (size_t i = 0; i < res.size(); ++i)
            if (res[i] >= S - n) { lent.emplace_back((int32_t) i, res[i]); content[(size_t) res[i]] = -1; res[i] = -1; }
        for (const auto& [i, sl] : lent) { content[(size_t) sl] = i; res[(size_t) i] = sl; }
    }
    // a slot given up (its expert leaves the cache, the bytes stay but nothing points at them)
    void give_up(int n) {
        for (int k = 0; k < n; ++k) {
            const size_t i = rng() % res.size();
            if (res[i] >= 0) { content[(size_t) res[i]] = -2; res[i] = -1; }
        }
    }
    // apply planned fills with the engine's rule: the snapshot's table, then the fills' bytes
    bool restore(const std::vector<int32_t>& snap, size_t& n_fills, std::string& why) {
        std::vector<PR::Fill> fills;
        if (!PR::plan_fills(snap, res, S, fills, why)) return false;
        n_fills = fills.size();
        for (const PR::Fill& f : fills) {
            if (f.idx >= 0) {
                const int layer = f.idx / E;
                if (slot_layer[(size_t) f.slot] != layer || slot_bytes[(size_t) f.slot] < blob[(size_t) layer]) {
                    why = "fill crosses a layer or overflows its slot";
                    return false;
                }
                content[(size_t) f.slot] = f.idx;
            }
        }
        res = snap;
        return true;
    }
    bool consistent() const {   // every resident index's slot holds its bytes
        for (size_t i = 0; i < res.size(); ++i)
            if (res[i] >= 0 && content[(size_t) res[i]] != (int32_t) i) return false;
        return true;
    }
};

size_t differing(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int64_t S) {
    std::vector<int32_t> oa, ob;
    std::string w;
    PR::owners(a, S, oa, w);
    PR::owners(b, S, ob, w);
    size_t n = 0;
    for (int64_t s = 0; s < S; ++s) n += oa[(size_t) s] != ob[(size_t) s];
    return n;
}
}  // namespace

int main() {
    std::printf("probe_restore_test\n");
    {   // owners(): inversion and its refusals
        std::vector<int32_t> o;
        std::string why;
        check(PR::owners({-1, 2, 0, -1}, 3, o, why) && o == std::vector<int32_t>({2, -1, 1}), "owners: inverts a table");
        check(!PR::owners({1, 1}, 3, o, why), "owners: two entries in one slot are refused");
        check(!PR::owners({0, 5}, 3, o, why), "owners: a slot past the cache is refused");
        std::vector<PR::Fill> f;
        check(!PR::plan_fills({0, 1}, {0}, 2, f, why), "plan_fills: tables of different sizes are refused");
        check(PR::plan_fills({0, 1, -1}, {0, 1, -1}, 2, f, why) && f.empty(), "plan_fills: nothing moved -> no fill");
        check(PR::plan_fills({0, 1, -1}, {0, -1, 1}, 2, f, why) && f.size() == 1 && f[0].slot == 1 && f[0].idx == 1,
              "plan_fills: one swap -> one fill, the snapshot's owner");
        check(PR::plan_fills({0, -1, -1}, {0, -1, 1}, 2, f, why) && f.size() == 1 && f[0].slot == 1 && f[0].idx == -1,
              "plan_fills: a slot empty at the snapshot -> emptied");
    }
    // the tier, loans and give-ups over many seeds and sizes (Q4: 40 layers x 512 experts, 5730 slots; smaller ones too)
    struct Case { int L, E; int64_t S; int rounds, swaps; const char* name; };
    const Case cases[] = {{40, 512, 5730, 256, 48, "Q4 shape, 8 reads x 32 windows x 48 swaps"},
                          {40, 512, 7000, 256, 32, "IQ3-like, 32 swaps a round"},
                          {8, 16, 100, 50, 12, "small, heavy churn"},
                          {4, 8, 32, 0, 0, "no round at all"},
                          {4, 8, 32, 1, 1, "one swap"},
                          {2, 64, 128, 400, 64, "every slot replaced"}};
    for (const Case& c : cases) {
        bool all_ok = true, exact = true, minimal = true, untouched_ok = true;
        for (unsigned seed = 1; seed <= 20; ++seed) {
            Sim sim(c.L, c.E, c.S, seed);
            const std::vector<int32_t> snap = sim.res;
            const std::vector<int32_t> content0 = sim.content;
            for (int r = 0; r < c.rounds; ++r) {
                sim.adapt(c.swaps);
                if (r % 32 == 0) sim.loan(c.S / 3);
                if (seed % 4 == 0 && r % 64 == 7) sim.give_up(3);
            }
            const size_t want = differing(snap, sim.res, c.S);
            size_t n = 0;
            std::string why;
            if (!sim.restore(snap, n, why)) { all_ok = false; std::printf("    %s seed %u: %s\n", c.name, seed, why.c_str()); continue; }
            exact &= sim.res == snap && sim.consistent();
            for (int64_t s = 0; s < c.S; ++s)   // every slot a resident index points at holds the snapshot's bytes
                if (content0[(size_t) s] >= 0 && snap[(size_t) content0[(size_t) s]] == s) exact &= sim.content[(size_t) s] == content0[(size_t) s];
            minimal &= n == want;
            if (c.rounds == 0) untouched_ok &= n == 0;
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s: restored exactly, minimal fills, in-layer", c.name);
        check(all_ok && exact && minimal && untouched_ok, buf);
    }
    {   // the hash: equal for equal state, different under one changed entry of any component
        auto H = [](const std::vector<int32_t>& r, const std::vector<float>& u, uint64_t pol, uint64_t ple, int64_t rounds) {
            uint64_t h = PR::fnv1a_vec(PR::kFnvBasis, r);
            h = PR::fnv1a_vec(h, u);
            h = PR::fnv1a(h, &pol, sizeof pol);
            h = PR::fnv1a(h, &ple, sizeof ple);
            return PR::fnv1a(h, &rounds, sizeof rounds);
        };
        const std::vector<int32_t> r = {0, -1, 2, 1};
        const std::vector<float> u(4, 0.0f);
        const uint64_t h0 = H(r, u, 7, 9, 0);
        std::vector<int32_t> r2 = r; r2[1] = 3;
        std::vector<float> u2 = u; u2[2] = 0.5f;
        check(h0 == H(r, u, 7, 9, 0), "hash: equal state, equal hash");
        check(h0 != H(r2, u, 7, 9, 0) && h0 != H(r, u2, 7, 9, 0) && h0 != H(r, u, 8, 9, 0) && h0 != H(r, u, 7, 10, 0) &&
              h0 != H(r, u, 7, 9, 1), "hash: one changed entry of each component changes it");
        check(PR::fnv1a_vec(PR::kFnvBasis, std::vector<int32_t>{}) != PR::fnv1a_vec(PR::kFnvBasis, std::vector<int32_t>{0}),
              "hash: the length is hashed");
        check(PR::hex16(0x0123456789abcdefull) == "0123456789abcdef" && PR::hex16(0) == "0000000000000000", "hex16");
    }
    {   // [claude] planner9: production's capture order (run 2 / run 3 production logs) and the loan re-size rule
        check(PR::precapture_order(6, 4) == std::vector<int>({6, 1, 4, 2, 3}), "precapture: Q4 --spec 4 (max_t 6, drafter 4) -> 6 1 4 2 3 (run 3 P)");
        check(PR::precapture_order(4, 2) == std::vector<int>({4, 3, 2, 1}), "precapture: --spec 2 (max_t 4, drafter 2) -> 4 3 2 1 (run 2 P)");
        {
            std::string q;
            for (const PR::Cap& c : PR::precapture_plan(6, 4)) { q += c.kind; q += c.kind == 'S' ? std::string() : std::to_string(c.t); q += ' '; }
            check(q == "V6 P6 V1 P1 R1 S V4 R3 R4 V2 R2 V3 ", "precapture_plan: Q4 --spec 4 = production's first warm-up (p4-nodes)");
            std::string q2;
            for (const PR::Cap& c : PR::precapture_plan(4, 2)) { q2 += c.kind; q2 += std::to_string(c.t); q2 += ' '; }
            check(q2 == "V4 V3 V2 V1 ", "precapture_plan: --spec 2 = the verify windows only (as V0' m2 passed)");
        }
        check(PR::precapture_order(1, 1) == std::vector<int>({1}) && PR::precapture_order(0, 0).empty(), "precapture: one row / none");
        check(PR::precapture_order(8, 4).front() == 8 && PR::precapture_order(8, 4).size() <= 8, "precapture: a wider chain: the widest first, no repeats");
        check(!PR::loan_resize_needed(8705, 8705, 100, 100), "loan: sized for the applied limit (the key) -> kept");
        check(PR::loan_resize_needed(3072, 8705, 100, 100), "loan: sized at 3072 (keyless) -> sized again");
        check(PR::loan_resize_needed(16641, 8705, 5000, 100), "loan: laid out by a start read -> sized again");
        check(PR::loan_resize_needed(8705, 8705, 5000, 100), "loan: same limit, buffers elsewhere -> sized again");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
