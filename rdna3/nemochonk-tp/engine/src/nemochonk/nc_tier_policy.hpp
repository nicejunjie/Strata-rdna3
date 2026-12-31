// engine/src/nemochonk/nc_tier_policy.hpp - CPU-only expert tier placement policy.
// Ported from Krater's basalt::core::policy victim/admission rules, with the
// NemoChonk hybrid-tier defaults from the experiment brief. No CUDA/HIP here.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::nemochonk::tier_policy {

constexpr uint16_t kDefaultLookCap = 15;
constexpr uint32_t kDefaultVictimHalfLife = 256;
constexpr uint16_t kDefaultAdmitUses = 2;
constexpr uint16_t kDefaultAdmitMargin = 2;
constexpr int kDefaultClaimsPerRow = 128;

// Fewer recent looks is a better victim; ties go to the oldest last-use stamp.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a,
                          uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

// Deterministic proportional allocation of `total_slots` across layers from
// optional routing-trace weights. Each layer is clamped to [lo, hi]; remaining
// slots go one at a time to the layer furthest below its exact share, lower
// layer index first on ties. Empty weights => equal shares.
inline std::vector<int> allocate_layer_slots(int total_slots,
                                              const std::vector<double>& weights,
                                              int lo, int hi) {
    const size_t n = weights.size();
    std::vector<int> out(n, 0);
    if (n == 0 || total_slots <= 0) return out;
    lo = std::max(lo, 0);
    hi = std::max(hi, lo);
    double sum = 0.0;
    for (double w : weights) sum += w > 0.0 ? w : 0.0;
    std::vector<double> exact(n, 0.0);
    for (size_t l = 0; l < n; ++l) {
        const double w = sum > 0.0 ? (weights[l] > 0.0 ? weights[l] : 0.0) : 1.0;
        exact[l] = sum > 0.0 ? (double)total_slots * w / sum : (double)total_slots / (double)n;
        out[l] = std::clamp((int)exact[l], lo, hi);
    }
    auto have = [&]() { long long s = 0; for (int v : out) s += v; return s; };
    while (have() != (long long)total_slots) {
        const bool up = have() < (long long)total_slots;
        size_t pick = n;
        double gap = -1.0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double)out[l] : (double)out[l] - exact[l];
            if (pick == n || g > gap) { pick = l; gap = g; }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
    }
    return out;
}

// Per-layer routing trace counts [layer * n_experts + expert] -> layer weights
// (share of all recorded selections), suitable for allocate_layer_slots().
inline std::vector<double> layer_weights_from_counts(const std::vector<uint64_t>& counts,
                                                      int n_layers, int n_experts) {
    std::vector<double> w((size_t)n_layers, 0.0);
    if (n_layers <= 0 || n_experts <= 0) return w;
    for (int l = 0; l < n_layers; ++l) {
        double s = 0.0;
        for (int e = 0; e < n_experts; ++e) {
            const size_t i = (size_t)l * (size_t)n_experts + (size_t)e;
            if (i < counts.size()) s += (double)counts[i];
        }
        w[(size_t)l] = s;
    }
    return w;
}

struct Params {
    int n_layers = 0;
    int n_experts = 0;
    uint16_t look_cap = kDefaultLookCap;
    uint32_t victim_half_life = kDefaultVictimHalfLife;
    uint16_t admit_uses = kDefaultAdmitUses;
    uint16_t admit_margin = kDefaultAdmitMargin;
    int claims_per_row = kDefaultClaimsPerRow;
    bool dynamic = false; // static profile placement when false
};

struct LookupResult {
    bool resident = false;
    bool cold = false;
    bool admitted_use = false; // this cold lookup reached admit_uses
    uint16_t looks = 0;
    uint64_t stamp = 0;
};

class TierPolicy {
public:
    TierPolicy() = default;

    // hot_count_per_layer[l] chooses the hottest profile-ordered experts to be
    // resident. `profile_order` defaults to expert id order and is consumed per
    // layer as profile_order[l*n_experts + i]. Empty order => 0,1,...
    void init(const Params& p, const std::vector<int>& hot_count_per_layer,
              const std::vector<int>& profile_order = {}) {
        p_ = p;
        L_ = std::max(0, p.n_layers);
        E_ = std::max(0, p.n_experts);
        looks_.assign((size_t)L_ * (size_t)E_, 0);
        uses_.assign((size_t)L_ * (size_t)E_, 0);
        stamp_.assign((size_t)L_ * (size_t)E_, 0);
        resident_.assign((size_t)L_ * (size_t)E_, 0);
        expert_slot_.assign((size_t)L_ * (size_t)E_, -1);
        slot_expert_.assign((size_t)L_, {});
        token_ = 0;
        tick_ = 0;
        claims_ = 0;
        claim_cap_ = 0;
        promotions_ = demotions_ = 0;
        for (int l = 0; l < L_; ++l) {
            const int want = std::clamp(l < (int)hot_count_per_layer.size()
                                        ? hot_count_per_layer[(size_t)l] : 0, 0, E_);
            auto& se = slot_expert_[(size_t)l];
            se.reserve((size_t)want);
            for (int s = 0; s < want; ++s) {
                int e = -1;
                if (!profile_order.empty() &&
                    (size_t)l * (size_t)E_ + (size_t)s < profile_order.size()) {
                    e = profile_order[(size_t)l * (size_t)E_ + (size_t)s];
                } else {
                    e = s;
                }
                if (e < 0 || e >= E_) continue;
                const size_t idx = index(l, e);
                if (resident_[idx]) continue;
                resident_[idx] = 1;
                expert_slot_[idx] = s;
                se.push_back(e);
            }
        }
        totals();
    }

    int n_layers() const { return L_; }
    int n_experts() const { return E_; }
    uint64_t tokens() const { return token_; }
    uint64_t promotions() const { return promotions_; }
    uint64_t demotions() const { return demotions_; }
    uint64_t admission_claims() const { return claims_; }
    uint64_t cold_lookups() const { return cold_lookups_; }
    uint64_t resident_lookups() const { return resident_lookups_; }
    const Params& params() const { return p_; }

    // Start a token/window of n_tokens. Decaying lookup counts halve once per
    // crossing of a victim_half_life boundary, before lookups of the window.
    void begin_token(int n_tokens = 1) {
        if (n_tokens <= 0) n_tokens = 1;
        if (p_.victim_half_life > 0 &&
            crosses(token_, (uint64_t)n_tokens, (uint64_t)p_.victim_half_life)) {
            for (uint16_t& v : looks_) v >>= 1;
        }
        token_ += (uint64_t)n_tokens;
        claims_ = 0;
        claim_cap_ = p_.claims_per_row > 0
                         ? (int)((int64_t)p_.claims_per_row * (int64_t)n_tokens < INT32_MAX
                                     ? (int64_t)p_.claims_per_row * (int64_t)n_tokens
                                     : INT32_MAX)
                         : std::numeric_limits<int>::max();
    }

    // Routing lookup, including hits. Increments decaying look count (capped)
    // and stamps the expert. Cold uses accumulate toward admit_uses; once it is
    // reached the counter resets and admitted_use is true.
    LookupResult lookup(int layer, int expert) {
        LookupResult r;
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return r;
        const size_t idx = index(layer, expert);
        if (looks_[idx] < p_.look_cap) ++looks_[idx];
        stamp_[idx] = ++tick_;
        r.resident = resident_[idx] != 0;
        r.cold = !r.resident;
        r.looks = looks_[idx];
        r.stamp = stamp_[idx];
        if (r.resident) {
            ++resident_lookups_;
        } else {
            ++cold_lookups_;
            if (p_.admit_uses == 0) {
                r.admitted_use = true;
            } else {
                uint16_t& u = uses_[idx];
                ++u;
                if (u >= p_.admit_uses) { u = 0; r.admitted_use = true; }
            }
        }
        return r;
    }

    // Victim selection among resident experts of this layer (optionally
    // excluding an expert being used by the current window). -1 if none.
    int select_victim(int layer, int exclude_expert = -1,
                      const std::vector<int>& busy = {}) const {
        if (layer < 0 || layer >= L_) return -1;
        int best = -1;
        uint16_t best_looks = 0;
        uint64_t best_stamp = 0;
        for (const int e : slot_expert_[(size_t)layer]) {
            if (e < 0 || e == exclude_expert) continue;
            bool skip = false;
            for (int b : busy) if (b == e) { skip = true; break; }
            if (skip) continue;
            const size_t idx = index(layer, e);
            if (best < 0 || yields_before(looks_[idx], stamp_[idx], best_looks, best_stamp)) {
                best = e;
                best_looks = looks_[idx];
                best_stamp = stamp_[idx];
            }
        }
        return best;
    }

    // Candidate admission gate. In static mode (dynamic=false) this never
    // changes placement. With dynamic mode, a cold expert that reached
    // admit_uses may claim one slot, at most claims_per_row*n_tokens per window,
    // only when its decaying look count is at least admit_margin above a victim.
    // Returns victim expert id on a swap, -1 otherwise.
    int consider_admission(int layer, int expert, bool admitted_use,
                           const std::vector<int>& busy = {}) {
        if (!p_.dynamic || !admitted_use) return -1;
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return -1;
        const size_t ci = index(layer, expert);
        if (resident_[ci]) return -1;
        if (claims_ >= claim_cap_) return -1;
        const int victim = select_victim(layer, expert, busy);
        if (victim < 0) return -1;
        const size_t vi = index(layer, victim);
        if (p_.admit_margin > 0 &&
            (int)looks_[ci] < (int)looks_[vi] + (int)p_.admit_margin) {
            return -1;
        }
        // Swap residency; caller is responsible for doing this between windows
        // (never while a slot is being read or overwritten).
        const int slot = expert_slot_[vi];
        if (slot < 0) return -1;
        resident_[vi] = 0;
        expert_slot_[vi] = -1;
        resident_[ci] = 1;
        expert_slot_[ci] = slot;
        slot_expert_[(size_t)layer][(size_t)slot] = expert;
        uses_[ci] = 0;
        ++claims_;
        ++promotions_;
        ++demotions_;
        return victim;
    }

    bool is_resident(int layer, int expert) const {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return false;
        return resident_[index(layer, expert)] != 0;
    }
    int slot_of(int layer, int expert) const {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return -1;
        return expert_slot_[index(layer, expert)];
    }
    int expert_in_slot(int layer, int slot) const {
        if (layer < 0 || layer >= L_ || slot < 0 ||
            slot >= (int)slot_expert_[(size_t)layer].size()) return -1;
        return slot_expert_[(size_t)layer][(size_t)slot];
    }
    uint16_t look_count(int layer, int expert) const {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return 0;
        return looks_[index(layer, expert)];
    }
    uint64_t last_stamp(int layer, int expert) const {
        if (layer < 0 || layer >= L_ || expert < 0 || expert >= E_) return 0;
        return stamp_[index(layer, expert)];
    }

    // Optional static per-layer slot weights derived from routing traces.
    std::vector<int> static_slot_plan(int total_slots,
                                      const std::vector<uint64_t>& trace_counts,
                                      int lo, int hi) const {
        return allocate_layer_slots(total_slots,
                                    layer_weights_from_counts(trace_counts, L_, E_), lo, hi);
    }

private:
    size_t index(int layer, int expert) const {
        return (size_t)layer * (size_t)E_ + (size_t)expert;
    }
    void totals() {
        cold_lookups_ = resident_lookups_ = 0;
    }
    Params p_{};
    int L_ = 0, E_ = 0;
    std::vector<uint16_t> looks_, uses_;
    std::vector<uint64_t> stamp_;
    std::vector<uint8_t> resident_;
    std::vector<int> expert_slot_;
    std::vector<std::vector<int>> slot_expert_;
    uint64_t token_ = 0, tick_ = 0;
    int claims_ = 0, claim_cap_ = 0;
    uint64_t promotions_ = 0, demotions_ = 0;
    uint64_t cold_lookups_ = 0, resident_lookups_ = 0;
};

} // namespace strata::nemochonk::tier_policy
