#include "../nc_tp_phase_policy.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>

using namespace strata::nemochonk::phase_policy;

int main() {
    const std::vector<int> slots{7, 8, 9, 10, 0, 5, 6};
    assert(reload_run(slots, 0, 2) == 2);
    assert(reload_run(slots, 2, 2) == 2);
    assert(reload_run(slots, 4, 2) == 1);
    assert(reload_run(slots, 5, 2) == 2);
    assert(reload_run(slots, 6, 2) == 1);
    assert(reload_run({2}, 0, 1) == 1);
    // Measured clean target break-evens: rawprofile ~1026, trained chat ~785.
    const double raw_be = break_even_tokens(623.2, 141.82, 155.18);
    const double chat_be = break_even_tokens(622.6, 140.19, 157.72);
    assert(raw_be > 1020.0 && raw_be < 1032.0);
    assert(chat_be > 780.0 && chat_be < 791.0);
    // 5% safety: raw threshold ~1078, chat threshold max(800,824)=824.
    assert(activation_threshold_tokens(raw_be) == 1078);
    assert(activation_threshold_tokens(chat_be) == 825);
    assert(activation_threshold_tokens() == kDefaultExpectedTokensThreshold);
    // Short requests stay on ring/default.
    assert(!select_phase_for_expected_tokens(256, raw_be));
    assert(!select_phase_for_expected_tokens(512, raw_be));
    assert(!select_phase_for_expected_tokens(256, chat_be));
    assert(!select_phase_for_expected_tokens(512, chat_be));
    // 1024 is phase for chat but conservative policy still keeps rawprofile on ring.
    assert(select_phase_for_expected_tokens(1024, chat_be));
    assert(!select_phase_for_expected_tokens(1024, raw_be));
    // Raw profile crosses at its conservative threshold; chat earlier.
    assert(select_phase_for_expected_tokens(1078, raw_be));
    assert(select_phase_for_expected_tokens(825, chat_be));
    assert(!select_phase_for_expected_tokens(824, chat_be));
    // Degenerate/slow phase disables phase promotion.
    assert(std::isinf(break_even_tokens(625.0, 150.0, 150.0)));
    assert(std::isinf(break_even_tokens(625.0, 150.0, 140.0)));
    assert(break_even_tokens(0.0, 140.0, 150.0) == 0.0);
    assert(activation_threshold_tokens() == 1050);
    std::printf("nc_tp_phase_policy_test: PASS raw_be=%.2f chat_be=%.2f\n", raw_be, chat_be);
    return 0;
}
