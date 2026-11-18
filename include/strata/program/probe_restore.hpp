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

/// The restore mask (STRATA_TEST_PROBE_RESTORE, a test knob: default all on; 0 = the engine before q4r1).
enum : unsigned { kResidency = 1, kUsage = 2, kPolicy = 4, kCounters = 8, kPle = 16, kAll = 31 };

}  // namespace strata::program::probe_restore
