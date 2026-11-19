// include/strata/program/probe_restore.hpp - [claude] q4r1 (route 1, results/planner-20261112/next/q4r1/design.md):
// the planner's start reads leave no decode state behind.
//
// The 8 canned start reads (--planner, a cache miss) each decode 64 tokens, and their decode windows move the adaptive
// expert tier: swaps change which expert each GPU cache slot holds.  The tier's swap rule has a long memory, so the
// requests after READY started from a residency the probe text chose instead of the load's profile fill - 1.1-1.5% more
// expert-cache misses and +0.6% ms/window on Q4 (review-fable-q4-results).  The engine now snapshots the residency
// table before the first read and, after the eighth, puts every slot back to the expert it held then.
//
// This header is the pure part (no device, no engine types): which slots need a fill, and the state hash the restore
// line and STRATA_TEST_STATE_HASH print.  probe_restore_test.cpp checks it against a simulation of the tier.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::program::probe_restore {

/// slot -> residency index (layer * n_expert + expert), -1 = the slot holds no expert.  `res` is the engine's
/// residency table (index -> slot, < 0 = not resident).  False (and `why`) when an entry points outside [0, slots)
/// or two entries share a slot: a table that cannot be inverted is never "restored".
inline bool owners(const std::vector<int32_t>& res, int64_t slots, std::vector<int32_t>& out, std::string& why) {
    out.assign((size_t) (slots > 0 ? slots : 0), -1);
    for (size_t i = 0; i < res.size(); ++i) {
        const int32_t s = res[i];
        if (s < 0) continue;
        if ((int64_t) s >= slots) { why = "entry " + std::to_string(i) + " -> slot " + std::to_string(s) + " past " + std::to_string(slots); return false; }
        if (out[(size_t) s] >= 0) { why = "slot " + std::to_string(s) + " held by " + std::to_string(out[(size_t) s]) + " and " + std::to_string(i); return false; }
        out[(size_t) s] = (int32_t) i;
    }
    return true;
}

/// One slot to rewrite: `idx` = the residency index the slot held at the snapshot (-1: it was empty then).
struct Fill { int32_t slot; int32_t idx; };

/// The fills that turn the cache `now` back into `snap` (both residency tables of the same size, slots = the
/// cache's live slots).  Exactly the slots whose owner differs, in slot order.  After them, and `now = snap`,
/// every slot holds what it held at the snapshot.  False (and `why`) when either table cannot be inverted or the
/// sizes differ.
inline bool plan_fills(const std::vector<int32_t>& snap, const std::vector<int32_t>& now, int64_t slots,
                       std::vector<Fill>& fills, std::string& why) {
    fills.clear();
    if (snap.size() != now.size()) { why = "the tables differ in size"; return false; }
    std::vector<int32_t> os, on;
    if (!owners(snap, slots, os, why)) { why = "snapshot: " + why; return false; }
    if (!owners(now, slots, on, why)) { why = "now: " + why; return false; }
    for (int64_t s = 0; s < slots; ++s)
        if (os[(size_t) s] != on[(size_t) s]) fills.push_back({(int32_t) s, os[(size_t) s]});
    return true;
}

/// FNV-1a, 64 bits, over raw bytes (the caller passes the state component by component).
inline uint64_t fnv1a(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= (uint64_t) b[i]; h *= 0x100000001b3ull; }
    return h;
}
inline constexpr uint64_t kFnvBasis = 0xcbf29ce484222325ull;
template <class T> inline uint64_t fnv1a_vec(uint64_t h, const std::vector<T>& v) {
    const uint64_t n = (uint64_t) v.size();
    h = fnv1a(h, &n, sizeof n);
    return v.empty() ? h : fnv1a(h, v.data(), v.size() * sizeof(T));
}
inline std::string hex16(uint64_t h) {
    static const char* d = "0123456789abcdef";
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) { s[(size_t) i] = d[h & 15]; h >>= 4; }
    return s;
}

/// [claude] planner9 (fix 2; review-fable-planner9 condition 2): the order production's first request - the bench's 50-token warm-up,
/// read through windows as 43 tokens and then 7 - captures the verify windows in: the widest, the 43-token part's last window
/// (43 mod max_t), the 7-token part's (6 mod max_t past its first row), the drafter's window S_mtp, then 2 .. S_mtp-1, then 1.
/// Q4 --spec 4 (max_t 6, S_mtp 4): 6 1 4 2 3 and --spec 2 (max_t 4, S_mtp 2): 4 3 2 1, as every run-2 / run-3 production load logs.
/// Widths no first request uses (5 on Q4 --spec 4) are left to their first use, as production does.
inline std::vector<int> precapture_order(int max_t, int s_mtp) {
    std::vector<int> o;
    if (max_t < 1) return o;
    auto add = [&](int t) { if (t >= 1 && t <= max_t && std::find(o.begin(), o.end(), t) == o.end()) o.push_back(t); };
    add(max_t);
    add(43 % max_t);
    add(6 % max_t);
    if (s_mtp > 1) add(s_mtp);
    for (int t = 2; t < s_mtp; ++t) add(t);
    add(1);
    return o;
}

/// [claude] planner9 (review-fable-v0p): the whole first-request capture sequence, the drafter's graphs between the verifier's,
/// as production's first warm-up logs it with STRATA_VERIFY_NODES=1 (v0p/p4-nodes, Q4 --spec 4: max_t 6, S_mtp 4):
///   V6 P6 | V1 P1 R1 S | V4 R3 R4 | V2 R2 | V3
/// V = verify window, P = drafter prefill of T rows (the prompt read through windows: 43 = 7 x 6 + 1), R = draft round of T rows,
/// S = the draft steps.  Below S_mtp 4 (the --spec 2 entry) only the verify windows are captured early (precapture_order): no
/// drafter sequence has been logged there, and V0' passed it without one.
struct Cap { char kind; int t; };
inline std::vector<Cap> precapture_plan(int max_t, int s_mtp) {
    std::vector<Cap> plan;
    const std::vector<int> v = precapture_order(max_t, s_mtp);
    if (s_mtp < 4) { for (int t : v) plan.push_back({'V', t}); return plan; }
    std::vector<int> rounds;
    auto round = [&](int t) { if (t >= 1 && t <= s_mtp && std::find(rounds.begin(), rounds.end(), t) == rounds.end()) { rounds.push_back(t); plan.push_back({'R', t}); } };
    const int r = 43 % max_t;
    for (int t : v) {
        plan.push_back({'V', t});
        if (t == max_t) plan.push_back({'P', t});
        else if (t == r && r >= 1) { plan.push_back({'P', t}); round(1); plan.push_back({'S', 0}); }
        else if (t == s_mtp) { round(s_mtp - 1); round(s_mtp); }
        else round(t);
    }
    return plan;
}

/// [claude] planner9 (fix 1): whether the start-up loan must be sized again after the planner applied its limit - the prompt
/// path is laid out for another staged limit, or its buffers sit elsewhere than the start-up loan (a start read laid them out).
inline bool loan_resize_needed(int64_t layout_smin, int64_t smin_now, int32_t first_now, int32_t first) {
    return layout_smin != smin_now || first_now != first;
}

/// The restore mask (STRATA_TEST_PROBE_RESTORE, a test knob: default all on; 0 = the engine before q4r1).
enum : unsigned { kResidency = 1, kUsage = 2, kPolicy = 4, kCounters = 8, kPle = 16, kAll = 31 };

}  // namespace strata::program::probe_restore
