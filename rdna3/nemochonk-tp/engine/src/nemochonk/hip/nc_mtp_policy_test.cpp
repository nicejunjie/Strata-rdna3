// CPU regression test for the deterministic adaptive MTP / suffix policy controller.
// Synthetic histories cover profitable/unprofitable switches, partial observations,
// caps, probes/backoff, noisy timers, suffix match/availability buckets and forced
// schedules. An optional real Phase 11.3 timing trace is replayed when supplied.
#include "nc_mtp_policy.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

using namespace strata::nemochonk;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::abort();
    }
}

static NcMtpPolicyDecision observe_round(NcMtpPolicy& p, int context_pos, int max_ctx, int remaining,
                                         int mode, int max_depth, const NcMtpPolicyCandidate& cand,
                                         int accepted, double round_ms, int actual_override = -1) {
    NcMtpPolicyDecision d = p.choose(p.rounds(), context_pos, max_ctx, remaining, mode, max_depth, cand);
    int actual = actual_override;
    if (actual < 0) {
        if (d.action == NcMtpPolicyDecision::Action::Off) actual = 0;
        else if (d.action == NcMtpPolicyDecision::Action::Neural) actual = d.planned_depth;
        else actual = d.planned_depth;
    }
    NcMtpPolicyOutcome o;
    o.actual_depth = actual;
    o.accepted = std::max(0, std::min(accepted, actual));
    o.committed = o.accepted + 1;
    o.round_ms = round_ms;
    o.match = cand.match;
    o.available_len = cand.length;
    o.fallback = d.fallback;
    p.observe(d, o);
    return d;
}

static void test_observations_and_caps() {
    NcMtpPolicy p;
    std::string err;
    check(p.set_forced_schedule("d3", err), "set forced d3");
    const int cp = 100, mc = 8192;
    const double q0 = p.survival_for(1, cp, 0, 0, 0, 0);
    const double q1 = p.survival_for(1, cp, 0, 1, 0, 0);
    const double q2 = p.survival_for(1, cp, 0, 2, 0, 0);
    // accepted=1 in a depth-3 round: positions 0 success, 1 failure, 2 untested.
    NcMtpPolicyCandidate none;
    auto d = observe_round(p, cp, mc, -1, 0, 5, none, 1, 12.0);
    check(d.action == NcMtpPolicyDecision::Action::Neural && d.planned_depth == 3, "forced neural d3");
    check(p.survival_for(1, cp, 0, 0, 0, 0) > q0, "position 0 success updated");
    check(p.survival_for(1, cp, 0, 1, 0, 0) < q1, "position 1 first rejection updated");
    check(std::fabs(p.survival_for(1, cp, 0, 2, 0, 0) - q2) < 1e-12,
          "position 2 after first rejection not treated as failure");
    check(p.stats().neural_drafted == 3 && p.stats().neural_accepted == 1, "draft/accept counters");

    // All accepted counts 0..5 for depths 1..5 must update without counting untested tails.
    for (int depth = 1; depth <= 5; ++depth) {
        for (int acc = 0; acc <= depth; ++acc) {
            NcMtpPolicy q;
            std::string e2;
            check(q.set_forced_schedule("d" + std::to_string(depth), e2), "forced loop schedule");
            for (int pos = 0; pos < 5; ++pos) {}
            auto dd = observe_round(q, cp, mc, -1, 0, 5, none, acc, 10.0);
            check((int)dd.planned_depth == depth, "forced depth in 0..5 matrix");
            check(q.stats().rounds == 1 && q.stats().neural_accepted == (uint64_t)acc,
                  "accepted count in 0..5 matrix");
            // For each position > a rejected index, the posterior equals the prior value.
            if (acc < depth) {
                NcMtpPolicy fresh;
                for (int pos = acc + 1; pos < depth; ++pos) {
                    // survival_for on untested policy is prior; no observation at this position.
                    check(std::fabs(q.survival_for(1, cp, 0, pos, 0, 0) -
                                    fresh.survival_for(1, cp, 0, pos, 0, 0)) < 1e-12,
                          "untested positions remain prior after rejection");
                }
            }
        }
    }

    // Short remaining output and context capacity force ordinary single-token decode.
    NcMtpPolicy cap;
    check(cap.set_forced_schedule("d5", err), "set forced d5");
    auto short_d = cap.choose(cap.rounds(), cp, mc, 1, 0, 5, none);
    check(short_d.action == NcMtpPolicyDecision::Action::Off && short_d.fallback, "remaining=1 forces off");
    cap.clear_forced_schedule();
    auto capped = cap.choose(cap.rounds(), cp, mc, 2, 0, 2, none);
    check(capped.planned_depth <= 1 && capped.max_depth == 2, "remaining=2 caps drafts at 1");
    auto ctx_cap = cap.choose(cap.rounds(), mc - 1, mc, -1, 0, 5, none);
    check(ctx_cap.action == NcMtpPolicyDecision::Action::Off, "near-limit context chooses off");
    auto depth_cap = cap.choose(cap.rounds(), cp, mc, 128, 0, 2, none);
    check(depth_cap.planned_depth <= 2, "maximum requested depth is a cap");
}

static void test_forced_schedule_and_reset() {
    NcMtpPolicy p;
    std::string err;
    check(p.set_forced_schedule("off,d2,suffix,d3,off,d1", err), "parse forced schedule");
    NcMtpPolicyCandidate cand;
    cand.available = true; cand.length = 3; cand.match = 8; cand.source = 1;
    const char* want_actions[] = {"off", "neural", "suffix", "neural", "off", "neural"};
    const int want_depth[] = {0, 2, 3, 3, 0, 1};
    for (int i = 0; i < 6; ++i) {
        NcMtpPolicyDecision d = p.choose(p.rounds(), 100, 8192, 128, 0, 5, cand);
        check(std::string(NcMtpPolicy::action_name(d.source)) == want_actions[i], "forced schedule action");
        check(d.planned_depth == want_depth[i], "forced schedule depth");
        NcMtpPolicyOutcome o;
        o.actual_depth = d.planned_depth;
        o.accepted = d.planned_depth > 0 ? std::min(d.planned_depth, i % (d.planned_depth + 1)) : 0;
        o.committed = o.accepted + 1;
        o.round_ms = 10.0 + o.accepted;
        o.match = cand.match;
        o.available_len = cand.length;
        p.observe(d, o);
    }
    check(p.stats().rounds == 6 && p.stats().action_rounds[0] == 2 &&
          p.stats().action_rounds[1] == 3 && p.stats().action_rounds[2] == 1,
          "forced schedule counters");
    // Forced suffix with no candidate must fall back explicitly rather than silently run neural.
    NcMtpPolicy f;
    check(f.set_forced_schedule("suffix", err), "forced suffix parse");
    NcMtpPolicyCandidate none;
    auto fd = f.choose(f.rounds(), 100, 8192, 128, 0, 5, none);
    check(fd.action == NcMtpPolicyDecision::Action::Off && fd.fallback, "missing suffix forced fallback");
    // Reset clears bounded state/statistics and restarts the forced schedule index.
    p.reset();
    check(p.rounds() == 0 && p.stats().neural_rounds == 0 && p.cooldown_remaining() == 0,
          "reset clears state");
    auto first = p.choose(p.rounds(), 100, 8192, 128, 0, 5, cand);
    check(first.action == NcMtpPolicyDecision::Action::Off && first.planned_depth == 0,
          "reset restarts forced schedule");
    p.clear_forced_schedule();
    p.reset();
    check(p.rounds() == 0, "clear forced and reset");
}

static void test_profitable_unprofitable_and_backoff() {
    NcMtpPolicy p;
    NcMtpPolicyCandidate none;
    // Warmup: ordinary loaded single-token rounds establish the off baseline.
    for (int i = 0; i < 2; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        check(d.action == NcMtpPolicyDecision::Action::Off, "warmup chooses off");
        NcMtpPolicyOutcome o; o.round_ms = 7.0; o.committed = 1;
        p.observe(d, o);
    }
    // Profitable predictable stretch: full acceptance with realistic ~1.5 ms/depth cost.
    bool saw_neural = false;
    int max_depth_seen = 0;
    for (int i = 0; i < 60; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        int actual = (d.action == NcMtpPolicyDecision::Action::Neural) ? d.planned_depth : 0;
        saw_neural |= actual > 0;
        max_depth_seen = std::max(max_depth_seen, actual);
        double ms = actual > 0 ? (7.0 + 1.5 * actual) : 7.0;
        NcMtpPolicyOutcome o;
        o.actual_depth = actual;
        o.accepted = actual; // full acceptance
        o.committed = actual + 1;
        o.round_ms = ms;
        p.observe(d, o);
    }
    check(saw_neural, "controller probes neural on predictable text");
    check(max_depth_seen >= 3, "controller raises depth on full acceptance");
    check(p.stats().depth_rounds[1][3] + p.stats().depth_rounds[1][4] + p.stats().depth_rounds[1][5] > 0,
          "time/depth counters record profitable depth");

    // High-to-low: repeated rejection must eventually drive the posterior expected
    // tokens/ms below loaded-off and back off. Unlike the old zero-accept streak
    // trigger, a long profitable history takes many rejected rounds to overturn.
    int losses_before = (int)p.stats().losses;
    int backoffs_before = (int)p.stats().backoffs;
    int probes_before = (int)p.stats().probes;
    bool lost = false;
    for (int i = 0; i < 160 && !lost; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        if (d.action == NcMtpPolicyDecision::Action::Off) {
            NcMtpPolicyOutcome o; o.round_ms = 7.0; o.committed = 1;
            p.observe(d, o);
            continue;
        }
        int actual = d.planned_depth;
        NcMtpPolicyOutcome o;
        o.actual_depth = actual; o.accepted = 0; o.committed = 1; o.round_ms = 15.0;
        p.observe(d, o);
        lost = p.last_loss();
        if (!lost) continue;
        auto next = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        check(next.action == NcMtpPolicyDecision::Action::Off, "immediate backoff to off after loss");
        check(p.cooldown_remaining() > 0, "loss sets cooldown");
        NcMtpPolicyOutcome oo; oo.round_ms = 7.0; oo.committed = 1;
        p.observe(next, oo);
    }
    check(lost, "low acceptance produced a loss");
    check((int)p.stats().backoffs > backoffs_before, "backoff counter increased");

    // Continue unprofitable text: probes remain bounded, most rounds stay at off.
    uint64_t start_off = p.stats().off_rounds;
    uint64_t start_rounds = p.stats().rounds;
    uint64_t start_probes = p.stats().probes;
    for (int i = 0; i < 40; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        int actual = (d.action == NcMtpPolicyDecision::Action::Neural) ? d.planned_depth : 0;
        NcMtpPolicyOutcome o;
        o.actual_depth = actual;
        o.accepted = 0;
        o.committed = 1;
        o.round_ms = actual > 0 ? 15.0 : 7.0;
        p.observe(d, o);
    }
    uint64_t rounds_done = p.stats().rounds - start_rounds;
    uint64_t off_done = p.stats().off_rounds - start_off;
    check(rounds_done == 40, "40 extra rounds");
    check(off_done * 2 >= rounds_done, "unprofitable regime spends most rounds at off");
    check((int)p.stats().probes - probes_before <= 25, "re-probes are bounded");
    check(p.stats().probes >= start_probes, "probe counter monotonic");
    // Profitable history after reset starts clean.
    p.reset();
    check(p.rounds() == 0 && p.stats().losses == 0, "reset clears loss history");
}

static void test_suffix_reliability_and_recovery() {
    NcMtpPolicy p;
    NcMtpPolicyCandidate none;
    for (int i = 0; i < 2; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        NcMtpPolicyOutcome o; o.round_ms = 7.0; o.committed = 1;
        p.observe(d, o);
    }
    // Unmeasured suffix bucket with match=8 has a strong prior and is probed cheaply.
    NcMtpPolicyCandidate s;
    s.available = true; s.length = 3; s.match = 8; s.source = 1;
    auto ds = p.choose(p.rounds(), 100, 8192, -1, 0, 5, s);
    check(ds.action == NcMtpPolicyDecision::Action::Suffix, "suffix selected/probed when available");
    check(ds.probe, "unmeasured suffix marked probe");
    NcMtpPolicyOutcome os;
    os.actual_depth = ds.planned_depth; os.accepted = ds.planned_depth; os.committed = ds.planned_depth + 1;
    os.round_ms = 9.0; os.match = 8; os.available_len = 3;
    p.observe(ds, os);
    check(p.stats().suffix_rounds == 1 && p.stats().suffix_accepted == (uint64_t)ds.planned_depth,
          "suffix contribution counted separately");
    check(p.survival_for(2, 100, 0, 0, 8, 3) > p.survival_for(2, 100, 0, 0, 3, 1),
          "suffix match/availability buckets scored separately");

    // Suffix loss backs off once the posterior expected tokens/ms drops below off
    // (not on a short zero-accept streak); high-match repeat recovers after cooldown.
    bool lost = false;
    for (int i = 0; i < 240 && !lost; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, s);
        if (d.action != NcMtpPolicyDecision::Action::Suffix) {
            NcMtpPolicyOutcome o; o.round_ms = 7.0; o.committed = 1;
            p.observe(d, o);
            // Posterior economics may abandon the suffix action before a hard loss
            // round is recorded; that is an equally valid backoff.
            if (p.stats().suffix_rounds >= 4) lost = true;
            continue;
        }
        NcMtpPolicyOutcome o;
        o.actual_depth = d.planned_depth; o.accepted = 0; o.committed = 1; o.round_ms = 14.0;
        o.match = 8; o.available_len = 3;
        p.observe(d, o);
        lost = p.last_loss();
        if (!lost) continue;
        auto next = p.choose(p.rounds(), 100, 8192, -1, 0, 5, s);
        check(next.action == NcMtpPolicyDecision::Action::Off, "suffix loss immediately backs off");
        NcMtpPolicyOutcome oo; oo.round_ms = 7.0; oo.committed = 1;
        p.observe(next, oo);
    }
    check(lost, "suffix backoff/abandonment observed");
    // Repetitive long match arrives: prior probability is high; after cooldown it should
    // re-enter within a few rounds rather than waiting for the neural reprobe interval.
    NcMtpPolicyCandidate rep;
    rep.available = true; rep.length = 4; rep.match = 24; rep.source = 1;
    bool recovered = false;
    int rounds_to_recover = 0;
    for (int i = 0; i < 8; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, rep);
        NcMtpPolicyOutcome o;
        rounds_to_recover++;
        if (d.action == NcMtpPolicyDecision::Action::Suffix) {
            recovered = true;
            o.actual_depth = d.planned_depth; o.accepted = d.planned_depth; o.committed = d.planned_depth + 1;
            o.round_ms = 9.0; o.match = rep.match; o.available_len = rep.length;
            p.observe(d, o);
            break;
        }
        o.round_ms = 7.0; o.committed = 1;
        p.observe(d, o);
    }
    check(recovered, "fast repetitive suffix recovery after cooldown");
    check(rounds_to_recover <= 6, "suffix recovery bounded latency");
}

static void test_noisy_timers_and_truth() {
    NcMtpPolicy p;
    NcMtpPolicyCandidate none;
    std::string err;
    check(p.set_forced_schedule("off", err), "force off for timing");
    for (int i = 0; i < 2; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
        NcMtpPolicyOutcome o; o.round_ms = 7.0; o.committed = 1;
        p.observe(d, o);
    }
    double before = p.cost_ms_for(0, 0, 100, 0);
    auto d = p.choose(p.rounds(), 100, 8192, -1, 0, 5, none);
    NcMtpPolicyOutcome outlier; outlier.round_ms = 700.0; outlier.committed = 1;
    p.observe(d, outlier);
    double after = p.cost_ms_for(0, 0, 100, 0);
    check(after < before * 2.5, "timer outlier winsorized");
    // Non-finite/zero timing must not produce NaN costs or negative rates.
    p.observe(d, NcMtpPolicyOutcome{0, 0, 1, 0.0, 0, 0, false, ""});
    p.observe(d, NcMtpPolicyOutcome{0, 0, 1, std::numeric_limits<double>::quiet_NaN(), 0, 0, false, ""});
    check(std::isfinite(p.cost_ms_for(0, 0, 100, 0)) && p.cost_ms_for(0, 0, 100, 0) >= 1e-4,
          "invalid timers do not poison cost");
    // Loaded off is the policy baseline; unloaded --mtp 0 is a separate CLI mode and
    // is never represented as a policy cost cell.
    check(p.cost_ms_for(0, 0, 100, 0) > 0.0 && p.off_ms_for(100, 0) > 0.0,
          "off baseline positive");
    // Different coarse context regime/mode is a distinct cost cell.
    check(p.cost_trials(1, 3, 100, 0) == 0 && p.cost_trials(1, 3, 100, 1) == 0,
          "mode/context/source cells separated");
}

static void test_real_trace_replay(const char* path) {
    if (!path || !*path) return;
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "WARN: trace fixture not found: %s\n", path);
        return;
    }
    NcMtpPolicy p;
    std::string err;
    check(p.set_forced_schedule("d3", err), "force d3 for replay");
    std::regex re(R"(\[nc-tp\]\[mtp-time\].*vlen=(\d+) accepted=(\d+) lookup=(\d+) depth=(\d+).*round_ms=([0-9.]+))");
    std::string line;
    int rows = 0;
    int accepted_sum = 0;
    double round_sum = 0.0;
    NcMtpPolicyCandidate none;
    while (std::getline(in, line)) {
        std::smatch m;
        if (!std::regex_search(line, m, re)) continue;
        int vlen = std::stoi(m[1]);
        int accepted = std::stoi(m[2]);
        int lookup = std::stoi(m[3]);
        int depth = std::stoi(m[4]);
        double round_ms = std::stod(m[5]);
        if (lookup != 0 || depth != 3) continue;
        auto d = p.choose(p.rounds(), 1024, 8192, -1, 0, 5, none);
        check(d.action == NcMtpPolicyDecision::Action::Neural && d.planned_depth == 3,
              "replay chooses forced d3");
        NcMtpPolicyOutcome o;
        o.actual_depth = depth;
        o.accepted = accepted;
        o.committed = accepted + 1;
        o.round_ms = round_ms;
        p.observe(d, o);
        rows++;
        accepted_sum += accepted;
        round_sum += round_ms;
        (void)vlen;
    }
    check(rows == 61, "real trace has 61 d3 rounds");
    check(p.stats().rounds == 61 && p.stats().neural_drafted == 183,
          "trace replay draft stats");
    check(p.stats().neural_accepted == (uint64_t)accepted_sum, "trace replay accepted stats");
    check(p.cost_trials(1, 3, 1024, 0) == 61, "trace replay cost cell trials");
    check(p.cost_trials(1, 2, 1024, 0) == 0 && p.cost_trials(1, 4, 1024, 0) == 0,
          "counterfactual depths not inferred from single-action trace");
    check(std::fabs(p.cost_ms_for(1, 3, 1024, 0) - (round_sum / rows)) < 8.0,
          "trace replay cost estimate tracks observed mean");
    // Deep positions were rarely tested (accepted=3 windows); untested tails stay prior-like.
    check(p.survival_for(1, 1024, 0, 0, 0, 0) > 0.0 && p.survival_for(1, 1024, 0, 0, 0, 0) < 1.0,
          "trace survival bounded");
}

static void test_sampled_prior_and_posterior_backoff() {
    // Calibrated sampled short-context prior prefers depth 2 at startup (after
    // warmup off rounds observing ~6.8 ms/token) without any depth-1 detour.
    NcMtpPolicy p;
    NcMtpPolicyCandidate none;
    for (int i = 0; i < 2; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
        check(d.action == NcMtpPolicyDecision::Action::Off, "sampled warmup off");
        NcMtpPolicyOutcome o; o.round_ms = 6.8; o.committed = 1;
        p.observe(d, o);
    }
    auto d0 = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
    check(d0.action == NcMtpPolicyDecision::Action::Neural && d0.planned_depth == 2,
          "sampled startup prior prefers depth 2");
    check(p.cost_ms_for(1, 2, 100, 1) < p.cost_ms_for(1, 3, 100, 1),
          "sampled calibrated prior grows with depth");
    // A short zero-accept streak on an otherwise profitable D2 posterior must not
    // trigger loss/cooldown; three rejected drafts are ~7.5% likely at p0~0.42.
    bool lost_on_streak = false;
    for (int i = 0; i < 3; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
        check(d.action == NcMtpPolicyDecision::Action::Neural && d.planned_depth == 2,
              "D2 remains selected after short zero streak");
        NcMtpPolicyOutcome o;
        o.actual_depth = 2; o.accepted = 0; o.committed = 1; o.round_ms = 10.1;
        p.observe(d, o);
        lost_on_streak |= p.last_loss();
    }
    check(!lost_on_streak && p.stats().losses == 0 && p.cooldown_remaining() == 0,
          "short zero-accept streak does not back off");
    // The sampled short-context startup must stay on calibrated D2 rather than
    // falling into a prior-only D1/D3 detour; Off remains the fallback path.
    auto stay = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
    check(stay.action == NcMtpPolicyDecision::Action::Neural && stay.planned_depth == 2,
          "sampled D2 startup stays on calibrated depth");
    // A --mtp-depth 1 cap still permits D1 (no D2 candidate exists).
    auto one = p.choose(p.rounds(), 100, 8192, 400, 1, 1, none);
    check(one.action == NcMtpPolicyDecision::Action::Neural && one.planned_depth == 1,
          "sampled depth-1 cap remains usable");
    // Sustained rejection still drives posterior tokens/ms below off and backs off.
    bool lost = false;
    for (int i = 0; i < 80 && !lost; ++i) {
        auto d = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
        NcMtpPolicyOutcome o;
        o.actual_depth = d.action == NcMtpPolicyDecision::Action::Neural ? d.planned_depth : 0;
        o.accepted = 0; o.committed = 1;
        o.round_ms = o.actual_depth > 0 ? 10.1 : 6.8;
        p.observe(d, o);
        lost = p.last_loss();
    }
    check(lost, "sustained low acceptance produces posterior loss");
    auto next = p.choose(p.rounds(), 100, 8192, 400, 1, 5, none);
    check(next.action == NcMtpPolicyDecision::Action::Off && p.cooldown_remaining() > 0,
          "posterior loss backs off to off with cooldown");
}

static void test_direct_verify_cost() {
    NcMtpPolicy ref, fast;
    fast.set_direct_verify_cost(true);
    fast.reset();
    for (int d = 1; d <= 5; ++d) {
        check(fast.cost_ms_for(1, d, 100, 0) < ref.cost_ms_for(1, d, 100, 0), "direct greedy prior");
        check(fast.cost_ms_for(1, d, 100, 1) == ref.cost_ms_for(1, d, 100, 1), "sampled prior unchanged");
        check(fast.cost_ms_for(1, d, 4096, 0) == ref.cost_ms_for(1, d, 4096, 0), "long prior unchanged");
        check(fast.cost_ms_for(2, d, 100, 0) == ref.cost_ms_for(2, d, 100, 0), "suffix prior unchanged");
    }
    std::string err;
    check(fast.set_forced_schedule("d3", err), "fixed action overrides prior");
    for (int i = 0; i < NcMtpPolicy::kMinEvidence; ++i)
        observe_round(fast, 100, 8192, 128, 0, 5, {}, 2, 17.0);
    check(fast.cost_ms_for(1, 3, 100, 0) == 17.0, "observed time replaces prior");
}

int main(int argc, char** argv) {
    test_direct_verify_cost();
    test_sampled_prior_and_posterior_backoff();
    test_observations_and_caps();
    test_forced_schedule_and_reset();
    test_profitable_unprofitable_and_backoff();
    test_suffix_reliability_and_recovery();
    test_noisy_timers_and_truth();
    if (argc > 1) test_real_trace_replay(argv[1]);
    std::printf("nc_mtp_policy_test: PASS\n");
    return 0;
}
