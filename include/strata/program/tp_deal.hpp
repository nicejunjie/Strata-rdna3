// include/strata/program/tp_deal.hpp - [claude] dealb-20261201 (results/derive-20261129/round4/rules/rule-D.md sec. 0 and 5,
// review-fable-batch8.md sec. 9 X1-X3): the two-card tensor-parallel expert deal (STRATA_TP_DEAL), and its budget b* derived
// from the two cards' cache rooms.
//
// deal(): which ranked (layer, expert) pairs each card's cache list starts with - moved here unchanged from generate.cpp (the
// loop that was inline at the deal site), so the engine and the CPU test run the same code.
// fit(): the sized-slot loops of both caches (CUDA0: generate.cpp "native_pack && o.expert_cache > 0 && !profile.empty()",
// CUDA1: the stages' loop) - the first entries of a list whose slot strides fit in a byte cap.
// bstar(): b* = the largest budget b with sel_c(b) <= S_c(b) on both cards, S_c(b) = fit(list_c(b), cap_c): every selected pair
// resident on its card.  A downward scan (no monotone assumption on the invariant) from an upper bound hi that rests only on
// the pick rule: the selected total T(b) = sel_0(b) + sel_1(b) does not fall as b grows (a larger budget picks a superset in
// every mode) and S_0 + S_1 <= smax_0 + smax_1 (every slot at least the smallest stride), so no b with T(b) > smax_0 + smax_1
// is feasible; hi = the largest b <= the profile size with T(b) <= smax_0 + smax_1 (a binary search on T alone).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::tp_deal {

using Pair = std::pair<int32_t, int32_t>;   // (layer, expert), the profile's order = rank

struct Deal {
    std::vector<Pair> sel[2], tail[2];
    std::vector<Pair> list(int c) const {   // card c's cache list: its selected pairs, then its share of the rest in rank order
        std::vector<Pair> v = sel[c];
        v.insert(v.end(), tail[c].begin(), tail[c].end());
        return v;
    }
};

/// the deal (generate.cpp's loop, unchanged): mode "half" (default), "layer", "global" or "split"; split = the first layer of
/// card 1's half (split_at[0]); ratio = card 1's share of each layer's selected pairs
/// hot (with hot_half = half a layer's experts): the share is ratio + hot in the layer's better-ranked half and ratio - hot in the other: the
/// same number of experts a card, so the same VRAM, but more of the work on card 1 (hot > 0) or card 0 - for a pair of unequal cards
inline Deal deal(const std::vector<Pair>& profile, int64_t split, int64_t n_layers, const std::string& mode, int64_t budget,
                 double ratio, double hot = 0.0, int64_t hot_half = 0) {
    const auto cum = [&](int64_t k) {
        if (hot == 0.0 || hot_half <= 0) return (int64_t) std::floor((double) k * ratio);
        return (int64_t) std::floor((double) k * ratio + hot * (double) (k <= hot_half ? k : 2 * hot_half - k));
    };
    Deal d;
    std::vector<int64_t> per_layer((size_t) n_layers, 0);
    int64_t taken[2] = {0, 0}, tail_n = 0;
    const int64_t q_layer = std::max<int64_t>(1, 2 * budget / std::max<int64_t>(n_layers, 1));
    for (const auto& pr : profile) {
        const int64_t l = pr.first;
        const int half = l < split ? 0 : 1;
        bool pick;
        if (mode == "layer") pick = per_layer[(size_t) l] < q_layer;
        else if (mode == "global") pick = taken[0] + taken[1] < 2 * budget;
        else pick = taken[half] < budget;
        if (pick) {
            // alternate within the layer, offset by layer ("split": the layer split's own placement, a test)
            const int64_t k = per_layer[(size_t) l] + (l & 1);   // the layer's rank among its selected (offset by layer)
            const int card = mode == "split" ? half
                           : (cum(k + 1) > cum(k)) ? 1 : 0;
            d.sel[card].push_back(pr);
            ++per_layer[(size_t) l];
            ++taken[half];
        } else {
            d.tail[(size_t) (tail_n++ & 1)].push_back(pr);
        }
    }
    return d;
}

/// the selected total sel_0 + sel_1 alone (the pick rule of deal(), no lists): the upper bound's search
inline int64_t selected_total(const std::vector<Pair>& profile, int64_t split, int64_t n_layers, const std::string& mode,
                              int64_t budget) {
    std::vector<int64_t> per_layer((size_t) n_layers, 0);
    int64_t taken[2] = {0, 0}, n = 0;
    const int64_t q_layer = std::max<int64_t>(1, 2 * budget / std::max<int64_t>(n_layers, 1));
    for (const auto& pr : profile) {
        const int64_t l = pr.first;
        const int half = l < split ? 0 : 1;
        const bool pick = mode == "layer" ? per_layer[(size_t) l] < q_layer
                        : mode == "global" ? taken[0] + taken[1] < 2 * budget : taken[half] < budget;
        if (pick) { ++per_layer[(size_t) l]; ++taken[half]; ++n; }
    }
    return n;
}

/// the sized-slot loop: how many first entries of `lst` fit in `cap` bytes, entry stride = stride[layer]
template <class List>
inline int64_t fit(const List& lst, const std::vector<int64_t>& stride, int64_t cap) {
    int64_t used = 0, n = 0;
    for (const auto& pr : lst) {
        const int64_t b = stride[(size_t) pr.first];
        if (used + b > cap) break;
        used += b;
        ++n;
    }
    return n;
}

/// a list given as its two parts (sel then tail) without copying them together
struct Joined {
    const std::vector<Pair>& a; const std::vector<Pair>& b;
    struct It {
        const Joined* j; size_t i;
        const Pair& operator*() const { return i < j->a.size() ? j->a[i] : j->b[i - j->a.size()]; }
        It& operator++() { ++i; return *this; }
        bool operator!=(const It& o) const { return i != o.i; }
    };
    It begin() const { return {this, 0}; }
    It end() const { return {this, a.size() + b.size()}; }
};

struct Facts { int64_t b = 0, sel0 = 0, sel1 = 0, s0 = 0, s1 = 0, n1 = 0; bool ok() const { return sel0 <= s0 && sel1 <= s1; } };

/// the deal at budget b and both caches' slot counts for these caps: (sel_0, sel_1, S_0, S_1, card 1's list size)
inline Facts facts(const std::vector<Pair>& profile, int64_t split, int64_t n_layers, const std::string& mode, double ratio,
                   const std::vector<int64_t>& stride, int64_t cap0, int64_t cap1, int64_t b) {
    const Deal d = deal(profile, split, n_layers, mode, b, ratio);
    Facts f;
    f.b = b;
    f.sel0 = (int64_t) d.sel[0].size();
    f.sel1 = (int64_t) d.sel[1].size();
    f.s0 = fit(Joined{d.sel[0], d.tail[0]}, stride, cap0);
    f.s1 = fit(Joined{d.sel[1], d.tail[1]}, stride, cap1);
    f.n1 = (int64_t) (d.sel[1].size() + d.tail[1].size());
    return f;
}

struct BStar {
    Facts at;          // the facts at b* (at.b = b*; -1 when nothing is feasible, which cannot happen: b = 0 always is)
    int64_t hi = 0;    // the scan's start (the upper bound above)
    int64_t steps = 0; // budgets evaluated
};

/// b* = max b with sel_c(b) <= S_c(b) on both cards; stride[layer] = the cache's slot stride of that layer's blob,
/// cap0 / cap1 = the byte caps of CUDA0's and CUDA1's sized loops
inline BStar bstar(const std::vector<Pair>& profile, int64_t split, int64_t n_layers, const std::string& mode, double ratio,
                   const std::vector<int64_t>& stride, int64_t cap0, int64_t cap1) {
    BStar r;
    int64_t smin = 0;
    for (int64_t l = 0; l < n_layers; ++l)
        if (stride[(size_t) l] > 0 && (smin == 0 || stride[(size_t) l] < smin)) smin = stride[(size_t) l];
    const int64_t smax = smin > 0 ? std::max<int64_t>(cap0, 0) / smin + std::max<int64_t>(cap1, 0) / smin : 0;
    // hi: the largest b in [0, profile size] with T(b) <= smax (T does not fall as b grows)
    int64_t lo = 0, up = (int64_t) profile.size();
    while (lo < up) {
        const int64_t mid = lo + (up - lo + 1) / 2;
        if (selected_total(profile, split, n_layers, mode, mid) <= smax) lo = mid; else up = mid - 1;
    }
    r.hi = lo;
    r.at.b = -1;
    for (int64_t b = r.hi; b >= 0; --b) {
        ++r.steps;
        const Facts f = facts(profile, split, n_layers, mode, ratio, stride, cap0, cap1, b);
        if (f.ok()) { r.at = f; break; }
    }
    return r;
}

}  // namespace strata::program::tp_deal
