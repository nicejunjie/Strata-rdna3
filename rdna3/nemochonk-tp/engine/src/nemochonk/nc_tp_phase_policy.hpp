// nc_tp_phase_policy.hpp - opt-in phase-aware GPU residency selection.
// The phase switch pays one pinned-host -> VRAM reload per request, so it only
// wins when the expected number of generated tokens amortizes that reload.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace strata::nemochonk::phase_policy {

// Consecutive host experts can share one DMA if the destination slots
// are consecutive too. Stop at the boundary between the two VMM mappings.
inline int reload_run(const std::vector<int>& slots, int first, int base_slots) {
    const int end = static_cast<int>(slots.size());
    const int limit = first < base_slots ? std::min(base_slots, end) : end;
    int next = first + 1;
    while (next < limit && slots[next] == slots[first] + (next - first)) ++next;
    return next - first;
}

// Default policy constants (CPU-only, header-only, deterministic).
constexpr int kDefaultExpectedTokensThreshold = 1050; // >= rawprofile break-even ~1026
constexpr int kMinimumThresholdTokens = 800;         // chat break-even ~785
constexpr double kSafetyFactor = 1.05;               // 5% margin above measured break-even

// Generated tokens needed to recover a one-time reload, given steady decode
// rates with phase off (validated GPU ring) and phase on (resident decode).
// Returns +inf if phase mode is not faster; 0 if reload is free.
inline double break_even_tokens(double reload_ms, double phase_off_tps, double phase_on_tps) {
    if (!(phase_off_tps > 0.0) || !(phase_on_tps > phase_off_tps) || reload_ms <= 0.0)
        return reload_ms <= 0.0 && phase_on_tps > phase_off_tps ? 0.0
                                                                : std::numeric_limits<double>::infinity();
    return (reload_ms / 1000.0) / (1.0 / phase_off_tps - 1.0 / phase_on_tps);
}

// Recommended activation threshold: measured break-even plus safety margin,
// with a floor near the smallest measured chat break-even. Unknown/non-finite
// break-even falls back to the conservative default.
inline int activation_threshold_tokens(double measured_break_even = -1.0) {
    if (!(measured_break_even > 0.0) || !std::isfinite(measured_break_even))
        return kDefaultExpectedTokensThreshold;
    const double with_margin = std::ceil(measured_break_even * kSafetyFactor);
    return std::max(kMinimumThresholdTokens, static_cast<int>(with_margin));
}

// Phase residency is selected only when expected generated tokens reach the
// activation threshold; short chat/requests stay on validated ring/default.
inline bool select_phase_for_expected_tokens(int expected_generated_tokens,
                                             double measured_break_even = -1.0) {
    if (expected_generated_tokens <= 0) return false;
    return expected_generated_tokens >= activation_threshold_tokens(measured_break_even);
}

}  // namespace strata::nemochonk::phase_policy
