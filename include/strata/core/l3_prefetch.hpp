// include/strata/core/l3_prefetch.hpp - C2a L3 prefetch: the auto-enable decision and its runtime drift
// guard (c2ship-20261203).  Read this with `l3_prefetch_experts()` in strata/core/expert_source.hpp.
//
// The rule (results/c2ship-20261203/answer.md §1): a profile is enabled at START-UP only -
//   explicit env (STRATA_TEST_L3_PF, a test override) > a `l3_pf <M>` row in the --planner table
//   (per-(pack,host) measured data, like `ref_start`) + static gates (one device, no TP, native pack,
//   valid L3 placement topology) > off.
// It must be a start-up decision because the predictor's router-GEMV + top-k nodes are recorded inside
// the captured per-T window graphs (Verifier::record_window): a decision taken later could stop the
// host hook but not the predictor's GPU work, and that residue measured ~4 % at 8448 (the dry arm,
// results/c2port-20261203 §5: -4.78 %, t -15.0).  So there is no probe-then-enable; there is only
// enable-at-start and the OFF drift guard below, which stops the PREFETCH and the PLACEMENT (the parts
// that can be stopped cheaply and safely mid-run) when the engine's own counters show the predictions
// are no longer ready in time - the exact signal that separated the winning Q4 line (windowed
// not-ready 6.4-8.3 %) from the losing IQ4 line (13.8-16.1 %) in c2port's gate counters.
#pragma once

#include <atomic>

namespace strata::core {

/// The start-up decision, written once by the argument parser (generate.cpp) before any pool or
/// verifier exists, and read afterwards.  `m > 0` is the AUTO candidate (table row + static gates
/// passed); the placement topology check at pool construction may still demote it (runtime_on=false).
struct L3PfAuto {
    std::atomic<int> m{0};                ///< auto M (0: off; the env override does NOT live here)
    std::atomic<bool> runtime_on{true};   ///< the drift guard's latch (auto path only; one-way)
};
inline L3PfAuto& l3pf() { static L3PfAuto s; return s; }

/// The drift guard, as pure state so it is unit-testable (src/core/l3pf_test.cpp): cumulative counters
/// in, verdicts out.  Windows of kWindow layer calls, the first evaluation at kFirst (past warmup);
/// a window with not-ready > kOffFrac or coverage < kCovMin is a strike, and kStrikes CONSECUTIVE
/// strikes latch off (the hysteresis: one bad window - a prefill burst, a stall - never flips state,
/// and a good window clears the strikes).  The thresholds are c2port's measured separation: Q4's worst
/// window 9.3 % vs IQ4's steady 13.8-16.1 % (results/c2ship-20261203/answer.md §1.T3).
struct L3PfWatch {
    static constexpr long long kWindow = 4000;   ///< layer calls per evaluation window
    static constexpr long long kFirst = 8000;    ///< first evaluation at this many calls
    static constexpr int kStrikes = 2;
    static constexpr double kOffFrac = 0.12;     ///< not-ready fraction over which a window strikes
    static constexpr double kCovMin = 0.30;      ///< issued/calls under which a window strikes

    long long c0 = 0, n0 = 0, i0 = 0;   ///< counter snapshot at the last evaluation
    long long next_at = kFirst;
    int strikes = 0;

    /// Feed the hook's CUMULATIVE (calls, not_ready, issued); called once per layer call.
    /// Returns 0 (nothing due / good window), 1 (a strike) or 2 (latch off).  `nr_frac`/`coverage`
    /// carry the window's fractions on a non-zero return.
    int feed(long long calls, long long not_ready, long long issued, double& nr_frac, double& coverage) {
        if (calls < next_at) return 0;
        const long long dc = calls - c0, dn = not_ready - n0, di = issued - i0;
        c0 = calls; n0 = not_ready; i0 = issued;
        next_at += kWindow;
        nr_frac = dc > 0 ? (double) dn / (double) dc : 0.0;
        coverage = dc > 0 ? (double) di / (double) dc : 0.0;
        if (nr_frac > kOffFrac || coverage < kCovMin) {
            if (++strikes >= kStrikes) return 2;
            return 1;
        }
        strikes = 0;
        return 0;
    }
};

}  // namespace strata::core
