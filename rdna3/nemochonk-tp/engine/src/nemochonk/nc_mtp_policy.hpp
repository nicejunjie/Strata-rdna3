// engine/src/nemochonk/nc_mtp_policy.hpp - low-overhead adaptive MTP / EAGLE-3 / suffix policy.
//
// Header-only, deterministic, no CUDA/HIP dependencies so it can be unit-tested on the CPU.
// The policy chooses between ordinary single-token decode (still with the drafter loaded in
// auto mode), a neural draft depth 1..max_depth, or a suffix proposal selected from committed
// request-local history. Expected committed tokens use conditional prefix survival
// probabilities and are capped by output budget and context capacity. Costs are full round
// wall times (draft + verify + sync + rollback/refresh + state catch-up) keyed by proposal
// source, depth, greedy/sampled mode and a coarse context regime.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcMtpPolicyCandidate {
    bool available = false;
    int length = 0;          // continuation tokens available (capped to supported T<=6 window by caller)
    int match = 0;           // suffix match length in committed request-local tokens + anchor
    int source = 0;          // suffix drafter source (diagnostic only; never a workload label)
};

struct NcMtpPolicyDecision {
    enum class Action : uint8_t { Off = 0, Neural = 1, Suffix = 2 };
    enum class Reason : uint8_t {
        Warmup = 0, Cooldown, Explore, Profit, Hysteresis, ProbeSuffix, ProbeDepth,
        Forced, CapZero, SuffixUnavailable, ShortRequest, Fallback, LossBackoff
    };
    Action action = Action::Off;
    int source = 0;          // 0=off, 1=neural, 2=suffix
    int planned_depth = 0;   // neural drafts or suffix tokens selected for this round
    int requested_depth = 0; // caller-facing requested depth (neural cap/selected or suffix candidate length)
    int max_depth = 0;
    double predicted_tokens = 1.0;
    double predicted_ms = 1.0;
    double predicted_rate = 1.0; // committed tokens / ms
    double off_rate = 1.0;
    bool probe = false;
    bool fallback = false;
    Reason reason = Reason::Warmup;
    uint32_t cooldown_after = 0;
    uint32_t round = 0;
    int regime = 0;
    int mode = 0;
};

struct NcMtpPolicyOutcome {
    int actual_depth = 0;    // drafts actually proposed (after capacity / fallback)
    int accepted = 0;        // drafts accepted before first rejection (0..actual_depth)
    int committed = 1;       // engine committed tokens (accepted prefix + replacement/bonus)
    double round_ms = 0.0;   // full measured round time
    int match = 0;
    int available_len = 0;
    bool fallback = false;
    const char* fallback_reason = "";
};

class NcMtpPolicy {
public:
    static constexpr int kMaxDepth = 5;
    static constexpr int kRegimes = 3;
    static constexpr int kModes = 2;
    static constexpr int kSources = 3;     // 0 off, 1 neural, 2 suffix
    static constexpr int kMatchBuckets = 4;
    static constexpr int kAvailBuckets = 3;
    static constexpr int kMinEvidence = 3;
    static constexpr int kWarmupOffRounds = 2;
    static constexpr int kCooldownRounds = 2;
    static constexpr int kNeuralReprobeInterval = 8;
    static constexpr int kSuffixReprobeInterval = 2;
    static constexpr int kOffReprobeInterval = 8;
    static constexpr double kHysteresis = 0.04;
    static constexpr double kProbeJoint = 0.45;
    static constexpr double kLossMargin = 0.02;
    static constexpr double kDefaultOffMs = 8.0;

    NcMtpPolicy() { reset(); }

    // Load-time configuration. Keep it across independent request resets.
    void set_direct_verify_cost(bool enabled) { direct_verify_cost_ = enabled; }

    void reset() {
        for (auto& a : cost_) for (auto& b : a) for (auto& c : b) for (auto& d : c) d = CostCell{};
        for (auto& a : neural_surv_) for (auto& b : a) for (auto& c : b) c = SurvCell{};
        for (auto& a : suffix_surv_) for (auto& b : a) for (auto& c : b)
            for (auto& d : c) for (auto& e : d) e = SurvCell{};
        off_scale_[0] = 0.0;
        off_scale_[1] = 0.0;
        stats_ = Stats{};
        incumbent_action_ = 0;
        incumbent_depth_ = 0;
        cooldown_remaining_ = 0;
        neural_probe_not_before_ = 0;
        suffix_probe_not_before_ = 0;
        consecutive_losses_ = 0;
        last_spec_round_ = 0;
        last_loss_ = false;
        pending_round_ = 0;
        last_decision_ = NcMtpPolicyDecision{};
        last_outcome_ = NcMtpPolicyOutcome{};
        last_emitted_ = 0;
        // Forced schedules survive reset (diagnostic override); index follows completed rounds.
    }

    bool set_forced_schedule(const std::string& spec, std::string& err) {
        forced_.clear();
        std::string cur;
        auto flush = [&]() -> bool {
            while (!cur.empty() && (cur.front() == ' ' || cur.front() == '\t')) cur.erase(cur.begin());
            while (!cur.empty() && (cur.back() == ' ' || cur.back() == '\t')) cur.pop_back();
            if (cur.empty()) return true;
            std::string s;
            for (char ch : cur) s.push_back((char)std::tolower((unsigned char)ch));
            Forced f;
            if (s == "off" || s == "d0" || s == "0") {
                f.action = NcMtpPolicyDecision::Action::Off; f.depth = 0;
            } else if (s == "suffix" || s == "s" || s == "lookup") {
                f.action = NcMtpPolicyDecision::Action::Suffix; f.depth = 0;
            } else if ((s[0] == 'd' || s[0] == 'n' || s[0] == 'm') && s.size() >= 2) {
                int d = std::atoi(s.c_str() + 1);
                if (d < 0 || d > kMaxDepth) { err = "forced depth out of range: " + cur; return false; }
                f.action = (d == 0) ? NcMtpPolicyDecision::Action::Off : NcMtpPolicyDecision::Action::Neural;
                f.depth = d;
            } else {
                int d = std::atoi(s.c_str());
                if (d < 0 || d > kMaxDepth) { err = "bad forced action: " + cur; return false; }
                f.action = (d == 0) ? NcMtpPolicyDecision::Action::Off : NcMtpPolicyDecision::Action::Neural;
                f.depth = d;
            }
            forced_.push_back(f);
            cur.clear();
            return true;
        };
        for (char ch : spec) {
            if (ch == ',' || ch == ';' || ch == ' ') { if (!flush()) return false; }
            else cur.push_back(ch);
        }
        if (!flush()) return false;
        if (forced_.empty()) { err = "empty forced schedule"; return false; }
        return true;
    }

    void clear_forced_schedule() { forced_.clear(); }

    // round_index is the 0-based count of completed rounds (0 on the first call).
    NcMtpPolicyDecision choose(uint64_t round_index, int context_pos, int max_ctx,
                               int remaining_output, int mode,
                               int max_neural_depth, const NcMtpPolicyCandidate& suffix) {
        NcMtpPolicyDecision d;
        d.round = (uint32_t)(round_index + 1);
        d.max_depth = std::clamp(max_neural_depth, 0, kMaxDepth);
        d.mode = (mode != 0) ? 1 : 0;
        d.regime = regime_for(context_pos);
        const int capacity_drafts = std::max(0, max_ctx - context_pos - 1);
        const int remaining = (remaining_output > 0) ? remaining_output : std::numeric_limits<int>::max();
        const int output_drafts = std::max(0, remaining - 1);
        const int cap_drafts = std::min({d.max_depth, capacity_drafts, output_drafts});

        NcMtpPolicyCandidate cand = suffix;
        int suffix_len = 0;
        if (cand.available && cand.match >= 3 && cand.length >= 1 && cap_drafts > 0) {
            // --mtp-depth is the maximum requested verification depth; suffix is capped too.
            suffix_len = std::clamp(std::min({cand.length, cap_drafts, d.max_depth}), 0, kMaxDepth);
        }

        const double off_ms = estimate_ms(0, 0, d.regime, d.mode);
        const double off_rate = 1.0 / std::max(1e-6, off_ms);
        d.off_rate = off_rate;

        auto cap_tokens = [&](int drafts) -> int {
            const int possible = 1 + std::max(0, drafts);
            return std::max(1, std::min({possible, remaining, 1 + capacity_drafts}));
        };

        auto finish = [&](NcMtpPolicyDecision::Action a, int depth, bool probe,
                          NcMtpPolicyDecision::Reason reason) {
            d.action = a;
            d.source = (int)a;
            d.planned_depth = depth;
            d.requested_depth = (a == NcMtpPolicyDecision::Action::Suffix)
                                    ? std::max(depth, cand.length)
                                    : depth;
            if (a == NcMtpPolicyDecision::Action::Off) {
                d.predicted_tokens = 1.0;
                d.predicted_ms = off_ms;
                d.predicted_rate = off_rate;
            } else if (a == NcMtpPolicyDecision::Action::Neural) {
                d.predicted_tokens = expected_tokens(1, depth, d.regime, d.mode, cand, cap_tokens(depth));
                d.predicted_ms = estimate_ms(1, depth, d.regime, d.mode);
                d.predicted_rate = d.predicted_tokens / std::max(1e-6, d.predicted_ms);
            } else {
                d.predicted_tokens = expected_tokens(2, depth, d.regime, d.mode, cand, cap_tokens(depth));
                d.predicted_ms = estimate_ms(2, depth, d.regime, d.mode);
                d.predicted_rate = d.predicted_tokens / std::max(1e-6, d.predicted_ms);
            }
            d.probe = probe;
            d.reason = reason;
            d.cooldown_after = cooldown_remaining_;
            return d;
        };

        if (!forced_.empty()) {
            const Forced& f = forced_[(size_t)(round_index % forced_.size())];
            if (f.action == NcMtpPolicyDecision::Action::Off) {
                return finish(f.action, 0, false, NcMtpPolicyDecision::Reason::Forced);
            }
            if (f.action == NcMtpPolicyDecision::Action::Neural) {
                if (cap_drafts <= 0) {
                    d.fallback = true;
                    return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                                  NcMtpPolicyDecision::Reason::Forced);
                }
                if (f.depth > cap_drafts) {
                    d.fallback = true;
                    return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                                  NcMtpPolicyDecision::Reason::Forced);
                }
                return finish(NcMtpPolicyDecision::Action::Neural, f.depth, false,
                              NcMtpPolicyDecision::Reason::Forced);
            }
            if (suffix_len <= 0) {
                d.fallback = true;
                return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                              NcMtpPolicyDecision::Reason::Forced);
            }
            return finish(NcMtpPolicyDecision::Action::Suffix, suffix_len, false,
                          NcMtpPolicyDecision::Reason::Forced);
        }

        if (d.max_depth <= 0 && suffix_len <= 0) {
            return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                          NcMtpPolicyDecision::Reason::CapZero);
        }
        if (remaining <= 1 || capacity_drafts <= 0) {
            return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                          NcMtpPolicyDecision::Reason::ShortRequest);
        }
        if (round_index < (uint64_t)kWarmupOffRounds) {
            return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                          NcMtpPolicyDecision::Reason::Warmup);
        }
        if (cooldown_remaining_ > 0) {
            --cooldown_remaining_;
            return finish(NcMtpPolicyDecision::Action::Off, 0, false,
                          NcMtpPolicyDecision::Reason::Cooldown);
        }

        struct Cand {
            NcMtpPolicyDecision::Action action;
            int depth;
            double tokens, ms, rate;
            bool untrusted;
        };
        std::array<Cand, 1 + kMaxDepth + kMaxDepth> cands{};
        int n = 0;
        cands[(size_t)n++] = {NcMtpPolicyDecision::Action::Off, 0, 1.0, off_ms, off_rate, false};

        if (round_index >= neural_probe_not_before_) {
            // Sampled short-context measurements on this model show calibrated
            // D2 dominates prior-only D1/D3+ detours. This regime intentionally
            // offers only D2 (when the cap permits) or ordinary Off; deeper
            // exploration remains available to greedy and long-context modes.
            const bool sampled_short = d.mode == 1 && d.regime == 0;
            for (int depth = 1; depth <= cap_drafts; ++depth) {
                const CostCell& cc = cost_[d.regime][d.mode][1][depth];
                const bool untrusted = cc.trials < (uint32_t)kMinEvidence;
                if (sampled_short && cap_drafts >= 2 && depth != 2) continue;
                const double ms = estimate_ms(1, depth, d.regime, d.mode);
                const double tok = expected_tokens(1, depth, d.regime, d.mode, cand, cap_tokens(depth));
                cands[(size_t)n++] = {NcMtpPolicyDecision::Action::Neural, depth, tok, ms, tok / std::max(1e-6, ms), untrusted};
            }
        }
        if (round_index >= suffix_probe_not_before_) {
            for (int k = 1; k <= suffix_len; ++k) {
                const CostCell& cc = cost_[d.regime][d.mode][2][k];
                const bool untrusted = cc.trials < (uint32_t)kMinEvidence;
                const double ms = estimate_ms(2, k, d.regime, d.mode);
                const double tok = expected_tokens(2, k, d.regime, d.mode, cand, cap_tokens(k));
                cands[(size_t)n++] = {NcMtpPolicyDecision::Action::Suffix, k, tok, ms, tok / std::max(1e-6, ms), untrusted};
            }
        }

        auto better = [](const Cand& a, const Cand& b) {
            // Higher rate wins; deterministic tie-break prefers off, then lower depth, then neural.
            if (a.rate != b.rate) return a.rate > b.rate;
            if ((a.action == NcMtpPolicyDecision::Action::Off) != (b.action == NcMtpPolicyDecision::Action::Off))
                return a.action == NcMtpPolicyDecision::Action::Off;
            if (a.depth != b.depth) return a.depth < b.depth;
            return (int)a.action < (int)b.action;
        };
        int best_i = 0;
        for (int i = 1; i < n; ++i) if (better(cands[(size_t)i], cands[(size_t)best_i])) best_i = i;

        // Hysteresis against flapping. Downgrades back to off are immediate when off is
        // clearly better; upgrades need a modest margin unless exploring/probing.
        if (incumbent_action_ != 0 || incumbent_depth_ != 0) {
            int inc_i = -1;
            for (int i = 0; i < n; ++i) {
                if ((int)cands[(size_t)i].action == incumbent_action_ && cands[(size_t)i].depth == incumbent_depth_) {
                    inc_i = i; break;
                }
            }
            if (inc_i >= 0 && best_i != inc_i) {
                const double br = cands[(size_t)best_i].rate;
                const double ir = cands[(size_t)inc_i].rate;
                // Dropping back to off is immediate when it is even slightly better;
                // switching between speculative depths/actions needs the hysteresis
                // margin so noisy conditional-survival estimates do not flap between
                // depth 1 and depth 2.
                const bool downshift = br < ir &&
                    cands[(size_t)best_i].action == NcMtpPolicyDecision::Action::Off;
                const bool clear_win = br > ir * (1.0 + kHysteresis);
                const bool clear_loss = br < ir * (1.0 - kHysteresis);
                // In sampled short context a profitable incumbent neural depth
                // should not be replaced by an untrusted depth just because its
                // prior is noisy; require a clear win (or sustained loss to off).
                // This keeps startup on the calibrated D2 candidate while still
                // allowing measured D1/D3 or an immediate off downshift.
                const bool sampled_neural = d.mode == 1 && d.regime == 0 &&
                    incumbent_action_ == 1 && incumbent_depth_ > 0;
                const bool trusted_override = !sampled_neural &&
                    (cands[(size_t)best_i].untrusted || cands[(size_t)inc_i].untrusted);
                if (!(clear_win || clear_loss || downshift || trusted_override)) {
                    best_i = inc_i;
                }
            }
        }

        // Bounded deeper-depth probe when the current prefix is confidently accepted:
        // a guessed/stale cost for the next depth must not veto measuring it. The
        // current depth itself needs minimum evidence; conservative priors alone
        // don't jump from the first speculative probe to deeper windows.
        if (cands[(size_t)best_i].action == NcMtpPolicyDecision::Action::Neural &&
            cands[(size_t)best_i].depth < cap_drafts &&
            round_index >= neural_probe_not_before_ &&
            !(d.mode == 1 && d.regime == 0)) {
            const int best_depth = cands[(size_t)best_i].depth;
            const CostCell& curc = cost_[d.regime][d.mode][1][best_depth];
            const CostCell& nextc = cost_[d.regime][d.mode][1][best_depth + 1];
            if (curc.trials >= (uint32_t)kMinEvidence && nextc.trials < (uint32_t)kMinEvidence) {
                double joint = 1.0;
                for (int i = 0; i < best_depth; ++i)
                    joint *= survival_q(1, d.regime, d.mode, i, cand);
                const double next_rate = expected_tokens(1, best_depth + 1, d.regime, d.mode, cand,
                                                         cap_tokens(best_depth + 1)) /
                                         std::max(1e-6, estimate_ms(1, best_depth + 1, d.regime, d.mode));
                if (joint >= kProbeJoint && next_rate >= off_rate * 0.98 &&
                    next_rate > cands[(size_t)best_i].rate * 0.75) {
                    for (int i = 0; i < n; ++i) {
                        if (cands[(size_t)i].action == NcMtpPolicyDecision::Action::Neural &&
                            cands[(size_t)i].depth == best_depth + 1) { best_i = i; break; }
                    }
                }
            }
        }
        // Probe regular suffix candidates when unmeasured and at least competitive with off.
        if (cands[(size_t)best_i].action == NcMtpPolicyDecision::Action::Off &&
            suffix_len > 0 && round_index >= suffix_probe_not_before_) {
            int probe_i = -1;
            for (int i = 0; i < n; ++i) {
                const auto& c = cands[(size_t)i];
                if (c.action != NcMtpPolicyDecision::Action::Suffix || !c.untrusted) continue;
                if (c.rate < off_rate * 0.98) continue;
                if (probe_i < 0 || better(c, cands[(size_t)probe_i])) probe_i = i;
            }
            if (probe_i >= 0) best_i = probe_i;
        }

        // Ordinary off decode is sticky too: a measured speculative mode must beat
        // loaded single-token decode by the hysteresis margin before replacing it.
        // Untrusted/unmeasured or periodic re-probes may still enter when reasonably
        // competitive, so unlucky early rounds do not freeze the policy at off forever.
        if (cands[(size_t)best_i].action != NcMtpPolicyDecision::Action::Off &&
            cands[(size_t)best_i].rate < off_rate * (1.0 + kHysteresis)) {
            const bool allow_probe = (cands[(size_t)best_i].untrusted && cands[(size_t)best_i].rate >= off_rate * 0.95) ||
                                     (stats_.rounds >= last_spec_round_ + (uint64_t)kOffReprobeInterval &&
                                      cands[(size_t)best_i].rate >= off_rate * 0.90);
            if (!allow_probe) {
                for (int i = 0; i < n; ++i) {
                    if (cands[(size_t)i].action == NcMtpPolicyDecision::Action::Off) { best_i = i; break; }
                }
            }
        }
        // If the evaluation still lands on off after a quiet speculative stretch,
        // schedule one bounded re-probe of the best competitive speculative action.
        if (cands[(size_t)best_i].action == NcMtpPolicyDecision::Action::Off &&
            stats_.rounds >= last_spec_round_ + (uint64_t)kOffReprobeInterval) {
            int reprobe_i = -1;
            for (int i = 0; i < n; ++i) {
                const auto& c = cands[(size_t)i];
                if (c.action == NcMtpPolicyDecision::Action::Off) continue;
                if (c.rate < off_rate * 0.90) continue;
                if (reprobe_i < 0 || better(c, cands[(size_t)reprobe_i])) reprobe_i = i;
            }
            if (reprobe_i >= 0) best_i = reprobe_i;
        }
        const Cand& chosen = cands[(size_t)best_i];
        bool probe = chosen.untrusted ||
                     (chosen.action != NcMtpPolicyDecision::Action::Off &&
                      chosen.rate < off_rate * (1.0 + kHysteresis));
        NcMtpPolicyDecision::Reason reason = chosen.untrusted
            ? (chosen.action == NcMtpPolicyDecision::Action::Suffix
                   ? NcMtpPolicyDecision::Reason::ProbeSuffix
                   : NcMtpPolicyDecision::Reason::ProbeDepth)
            : NcMtpPolicyDecision::Reason::Profit;
        if (!chosen.untrusted && chosen.action == NcMtpPolicyDecision::Action::Off) {
            reason = NcMtpPolicyDecision::Reason::Hysteresis;
        }
        return finish(chosen.action, chosen.depth, probe, reason);
    }

    void observe(const NcMtpPolicyDecision& d, const NcMtpPolicyOutcome& o) {
        const int regime = std::clamp(d.regime, 0, kRegimes - 1);
        const int mode = std::clamp(d.mode, 0, kModes - 1);
        const int src = (int)d.action;
        const int depth = (src == 0) ? 0 : std::clamp(o.actual_depth, 0, kMaxDepth);
        const double ms = std::isfinite(o.round_ms) && o.round_ms > 1e-6 ? o.round_ms : 0.0;
        if (ms > 0.0) update_cost(src, depth, regime, mode, ms);

        // Conditional agreement only for positions actually reached and tested.
        const int accepted = std::clamp(o.accepted, 0, o.actual_depth);
        if (src == 1) {
            for (int i = 0; i < o.actual_depth; ++i) {
                if (i < accepted) update_surv(neural_surv_[regime][mode][i], true);
                else if (i == accepted) update_surv(neural_surv_[regime][mode][i], false);
                else break; // untested after first rejection
            }
        } else if (src == 2) {
            const int mb = match_bucket(o.match);
            const int ab = avail_bucket(o.available_len);
            for (int i = 0; i < o.actual_depth; ++i) {
                if (i < accepted) update_surv(suffix_surv_[regime][mode][mb][ab][i], true);
                else if (i == accepted) update_surv(suffix_surv_[regime][mode][mb][ab][i], false);
                else break;
            }
        }

        const int committed = std::max(0, o.committed);
        stats_.rounds++;
        stats_.action_rounds[src]++;
        stats_.depth_rounds[src][depth]++;
        stats_.committed_total += (uint64_t)committed;
        stats_.time_ms_by_source_depth[src][depth] += ms;
        if (src == 0) stats_.off_rounds++;
        if (src != 0) last_spec_round_ = stats_.rounds;
        if (src == 1) {
            stats_.neural_rounds++;
            stats_.neural_drafted += (uint64_t)std::max(0, o.actual_depth);
            stats_.neural_accepted += (uint64_t)accepted;
        } else if (src == 2) {
            stats_.suffix_rounds++;
            stats_.suffix_drafted += (uint64_t)std::max(0, o.actual_depth);
            stats_.suffix_accepted += (uint64_t)accepted;
        }
        if (d.probe) stats_.probes++;
        if (o.fallback) stats_.fallbacks++;

        // Economic loss vs ordinary loaded single-token decode. Use robust posterior
        // estimates rather than declaring a loss on every isolated rejected round:
        // a profitable D2 naturally has zero-accept rounds. Backoff is triggered
        // when the action's posterior expected tokens/ms falls below loaded Off.
        const double off_ms = estimate_ms(0, 0, regime, mode);
        const double off_rate = 1.0 / std::max(1e-6, off_ms);
        bool loss = false;
        if (src != 0) {
            if (committed <= 0 || ms <= 0.0) {
                loss = true;
            } else {
                NcMtpPolicyCandidate oc;
                oc.available = (src == 2);
                oc.match = o.match;
                oc.length = o.available_len;
                oc.source = 1;
                const double post_tokens = expected_tokens(src, depth, regime, mode, oc, depth + 1);
                const double post_ms = estimate_ms(src, depth, regime, mode);
                const double post_rate = post_tokens / std::max(1e-6, post_ms);
                loss = post_rate < off_rate * (1.0 - kLossMargin);
            }
        }
        last_loss_ = loss;
        if (loss) {
            stats_.losses++;
            consecutive_losses_++;
            cooldown_remaining_ = kCooldownRounds;
            incumbent_action_ = 0;
            incumbent_depth_ = 0;
            if (src == 1) neural_probe_not_before_ = stats_.rounds + kNeuralReprobeInterval;
            if (src == 2) suffix_probe_not_before_ = stats_.rounds + kSuffixReprobeInterval;
            stats_.backoffs++;
        } else {
            consecutive_losses_ = 0;
            if (src != 0) {
                incumbent_action_ = src;
                incumbent_depth_ = depth;
            } else if (d.reason != NcMtpPolicyDecision::Reason::Cooldown) {
                // Remain open to probing; don't treat warmup off as incumbent hysteresis.
                if (stats_.rounds >= (uint64_t)kWarmupOffRounds + kCooldownRounds) {
                    incumbent_action_ = 0;
                    incumbent_depth_ = 0;
                }
            }
        }
        pending_round_ = d.round;
        last_decision_ = d;
        last_decision_.fallback = o.fallback;
        last_outcome_ = o;
        if (o.fallback) {
            if (o.fallback_reason && *o.fallback_reason) {
                std::snprintf(fallback_reason_, sizeof(fallback_reason_), "%s", o.fallback_reason);
            } else {
                std::snprintf(fallback_reason_, sizeof(fallback_reason_), "unspecified");
            }
        } else {
            fallback_reason_[0] = '\0';
        }
    }

    void note_emitted(int emitted) {
        if (emitted < 0) emitted = 0;
        last_emitted_ = emitted;
        stats_.emitted_total += (uint64_t)emitted;
    }

    void add_controller_ms(double ms) {
        if (std::isfinite(ms) && ms > 0.0) stats_.controller_ms += ms;
    }

    double cost_ms_for(int source, int depth, int context_pos, int mode) const {
        return estimate_ms(source, std::clamp(depth, 0, kMaxDepth),
                           regime_for(context_pos), mode != 0 ? 1 : 0);
    }
    double off_ms_for(int context_pos, int mode) const {
        return estimate_ms(0, 0, regime_for(context_pos), mode != 0 ? 1 : 0);
    }
    double survival_for(int source, int context_pos, int mode, int position, int match, int avail) const {
        NcMtpPolicyCandidate c;
        c.available = source == 2; c.match = match; c.length = avail; c.source = 1;
        return survival_q(source, regime_for(context_pos), mode != 0 ? 1 : 0,
                          std::clamp(position, 0, kMaxDepth - 1), c);
    }
    uint32_t cost_trials(int source, int depth, int context_pos, int mode) const {
        return cost_[regime_for(context_pos)][mode != 0 ? 1 : 0][std::clamp(source, 0, 2)]
                    [std::clamp(depth, 0, kMaxDepth)].trials;
    }

    const NcMtpPolicyDecision& last_decision() const { return last_decision_; }
    const NcMtpPolicyOutcome& last_outcome() const { return last_outcome_; }
    int last_emitted() const { return last_emitted_; }
    bool last_loss() const { return last_loss_; }
    int cooldown_remaining() const { return cooldown_remaining_; }
    uint64_t rounds() const { return stats_.rounds; }

    struct Stats {
        uint64_t rounds = 0;
        uint64_t off_rounds = 0;
        uint64_t neural_rounds = 0;
        uint64_t suffix_rounds = 0;
        uint64_t action_rounds[kSources] = {};
        uint64_t depth_rounds[kSources][kMaxDepth + 1] = {};
        double time_ms_by_source_depth[kSources][kMaxDepth + 1] = {};
        uint64_t probes = 0;
        uint64_t backoffs = 0;
        uint64_t losses = 0;
        uint64_t fallbacks = 0;
        uint64_t neural_drafted = 0;
        uint64_t neural_accepted = 0;
        uint64_t suffix_drafted = 0;
        uint64_t suffix_accepted = 0;
        uint64_t committed_total = 0;
        uint64_t emitted_total = 0;
        double controller_ms = 0.0;
    };
    const Stats& stats() const { return stats_; }

    static const char* action_name(int a) {
        return a == 0 ? "off" : (a == 1 ? "neural" : "suffix");
    }
    static const char* reason_name(NcMtpPolicyDecision::Reason r) {
        switch (r) {
            case NcMtpPolicyDecision::Reason::Warmup: return "warmup_off";
            case NcMtpPolicyDecision::Reason::Cooldown: return "cooldown_off";
            case NcMtpPolicyDecision::Reason::Explore: return "explore";
            case NcMtpPolicyDecision::Reason::Profit: return "profit";
            case NcMtpPolicyDecision::Reason::Hysteresis: return "hysteresis";
            case NcMtpPolicyDecision::Reason::ProbeSuffix: return "probe_suffix";
            case NcMtpPolicyDecision::Reason::ProbeDepth: return "probe_depth";
            case NcMtpPolicyDecision::Reason::Forced: return "forced";
            case NcMtpPolicyDecision::Reason::CapZero: return "cap_zero";
            case NcMtpPolicyDecision::Reason::SuffixUnavailable: return "suffix_unavailable";
            case NcMtpPolicyDecision::Reason::ShortRequest: return "short_request";
            case NcMtpPolicyDecision::Reason::Fallback: return "fallback";
            case NcMtpPolicyDecision::Reason::LossBackoff: return "loss_backoff";
        }
        return "unknown";
    }

    std::string summary() const {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "rounds=%llu off_rounds=%llu neural=%llu suffix=%llu "
            "time_ms[off=%.1f n1=%.1f n2=%.1f n3=%.1f n4=%.1f n5=%.1f s1=%.1f s2=%.1f s3=%.1f s4=%.1f s5=%.1f] "
            "drafted[n=%llu s=%llu] accepted[n=%llu s=%llu] committed=%llu emitted=%llu "
            "probes=%llu backoffs=%llu losses=%llu fallbacks=%llu controller_ms=%.3f",
            (unsigned long long)stats_.rounds, (unsigned long long)stats_.off_rounds,
            (unsigned long long)stats_.neural_rounds, (unsigned long long)stats_.suffix_rounds,
            stats_.time_ms_by_source_depth[0][0],
            stats_.time_ms_by_source_depth[1][1], stats_.time_ms_by_source_depth[1][2],
            stats_.time_ms_by_source_depth[1][3], stats_.time_ms_by_source_depth[1][4],
            stats_.time_ms_by_source_depth[1][5],
            stats_.time_ms_by_source_depth[2][1], stats_.time_ms_by_source_depth[2][2],
            stats_.time_ms_by_source_depth[2][3], stats_.time_ms_by_source_depth[2][4],
            stats_.time_ms_by_source_depth[2][5],
            (unsigned long long)stats_.neural_drafted, (unsigned long long)stats_.suffix_drafted,
            (unsigned long long)stats_.neural_accepted, (unsigned long long)stats_.suffix_accepted,
            (unsigned long long)stats_.committed_total, (unsigned long long)stats_.emitted_total,
            (unsigned long long)stats_.probes, (unsigned long long)stats_.backoffs,
            (unsigned long long)stats_.losses, (unsigned long long)stats_.fallbacks,
            stats_.controller_ms);
        return std::string(buf);
    }

    const char* fallback_reason() const { return fallback_reason_; }

private:
    struct Forced { NcMtpPolicyDecision::Action action; int depth; };
    struct CostCell {
        double ema_ms = 0.0;
        uint32_t trials = 0;
    };
    struct SurvCell {
        double ok = 0.0;
        double bad = 0.0;
        uint32_t seen = 0;
    };
    struct Stats stats_;

    CostCell cost_[kRegimes][kModes][kSources][kMaxDepth + 1];
    SurvCell neural_surv_[kRegimes][kModes][kMaxDepth];
    SurvCell suffix_surv_[kRegimes][kModes][kMatchBuckets][kAvailBuckets][kMaxDepth];
    double off_scale_[kModes] = {};
    bool direct_verify_cost_ = false;
    std::vector<Forced> forced_;

    int incumbent_action_ = 0;
    int incumbent_depth_ = 0;
    int cooldown_remaining_ = 0;
    uint64_t neural_probe_not_before_ = 0;
    uint64_t suffix_probe_not_before_ = 0;
    int consecutive_losses_ = 0;
    uint64_t last_spec_round_ = 0;
    bool last_loss_ = false;
    uint32_t pending_round_ = 0;
    NcMtpPolicyDecision last_decision_{};
    NcMtpPolicyOutcome last_outcome_{};
    int last_emitted_ = 0;
    char fallback_reason_[64] = {};

    static int regime_for(int pos) {
        return pos < 4096 ? 0 : (pos < 16384 ? 1 : 2);
    }
    static int match_bucket(int m) {
        return m < 6 ? 0 : (m < 12 ? 1 : (m < 24 ? 2 : 3));
    }
    static int avail_bucket(int n) {
        return n <= 1 ? 0 : (n <= 3 ? 1 : 2);
    }
    static double prior_ratio(int source, int depth) {
        if (source == 0) return 1.0;
        if (source == 1) return 1.0 + 0.40 * (double)depth;
        return 1.0 + 0.30 * (double)depth;
    }
    static double neural_prior(int pos) {
        static const double p[kMaxDepth] = {0.55, 0.55, 0.52, 0.50, 0.48};
        return p[std::clamp(pos, 0, kMaxDepth - 1)];
    }
    static double suffix_prior(int match_bucket_id) {
        static const double p[kMatchBuckets] = {0.75, 0.88, 0.93, 0.96};
        return p[std::clamp(match_bucket_id, 0, kMatchBuckets - 1)];
    }

    double estimate_ms(int source, int depth, int regime, int mode) const {
        depth = std::clamp(depth, 0, kMaxDepth);
        const double base = off_scale_[mode] > 0.0 ? off_scale_[mode] : kDefaultOffMs;
        // Short-context greedy rounds on TP2: the second and later draft
        // tokens amortize target dispatch. Measured costs replace this prior
        // after kMinEvidence visits. Don't extrapolate to sampling or long KV.
        const bool direct = direct_verify_cost_ && source == 1 && depth > 0 &&
                            regime == 0 && mode == 0;
        // Sampled short-context rounds share the same dispatch amortization as the
        // calibrated direct-verify greedy prior: Phase 11.8 controlled rounds give
        // T=2..6 at 8.5..13.8 ms and Phase 11.9 sampled D2 at ~10.1 ms with
        // ~1.12 ms of draft time, so cost grows ~1.1*off + 0.2*off per depth
        // rather than the generic 1 + 0.4*depth. Long contexts and suffix
        // proposals keep the generic conservative prior.
        const bool sampled = source == 1 && depth > 0 && regime == 0 && mode == 1;
        const double prior =
            base * ((direct || sampled) ? 1.10 + 0.20 * depth : prior_ratio(source, depth));
        const CostCell& c = cost_[regime][mode][source][depth];
        if (c.trials == 0 || !(c.ema_ms > 0.0)) return std::max(1e-4, prior);
        const double w = std::min(1.0, (double)c.trials / (double)kMinEvidence);
        return std::max(1e-4, prior * (1.0 - w) + c.ema_ms * w);
    }

    void update_cost(int source, int depth, int regime, int mode, double ms) {
        CostCell& c = cost_[regime][mode][source][depth];
        if (!(ms > 0.0) || !std::isfinite(ms)) return;
        double sample = ms;
        if (c.trials >= 2 && c.ema_ms > 0.0) {
            // Winsorize noisy timer outliers around the running estimate.
            sample = std::clamp(sample, c.ema_ms * 0.5, c.ema_ms * 2.0);
        }
        if (c.trials == 0 || !(c.ema_ms > 0.0)) c.ema_ms = sample;
        else c.ema_ms = 0.75 * c.ema_ms + 0.25 * sample;
        if (c.trials < 1000000000u) ++c.trials;
        if (source == 0 && depth == 0) {
            if (off_scale_[mode] <= 0.0) off_scale_[mode] = sample;
            else {
                const double clamped = std::clamp(sample, off_scale_[mode] * 0.5, off_scale_[mode] * 2.0);
                off_scale_[mode] = 0.8 * off_scale_[mode] + 0.2 * clamped;
            }
        }
    }

    static void update_surv(SurvCell& s, bool ok) {
        constexpr double decay = 0.98;
        s.ok *= decay;
        s.bad *= decay;
        if (ok) s.ok += 1.0; else s.bad += 1.0;
        if (s.seen < 1000000000u) ++s.seen;
    }

    double q_neural(int regime, int mode, int pos) const {
        const SurvCell& s = neural_surv_[regime][mode][std::clamp(pos, 0, kMaxDepth - 1)];
        constexpr double prior_n = 6.0;
        const double p = neural_prior(pos);
        return std::clamp((s.ok + prior_n * p) / (s.ok + s.bad + prior_n), 0.01, 0.99);
    }
    double q_suffix(int regime, int mode, int mb, int ab, int pos) const {
        const SurvCell& s = suffix_surv_[regime][mode][std::clamp(mb, 0, kMatchBuckets - 1)]
                                        [std::clamp(ab, 0, kAvailBuckets - 1)]
                                        [std::clamp(pos, 0, kMaxDepth - 1)];
        constexpr double prior_n = 4.0;
        const double p = suffix_prior(mb);
        return std::clamp((s.ok + prior_n * p) / (s.ok + s.bad + prior_n), 0.01, 0.99);
    }

    double survival_q(int source, int regime, int mode, int pos, const NcMtpPolicyCandidate& cand) const {
        if (source == 1) return q_neural(regime, mode, pos);
        return q_suffix(regime, mode, match_bucket(cand.match), avail_bucket(cand.length), pos);
    }

    double expected_tokens(int source, int depth, int regime, int mode,
                           const NcMtpPolicyCandidate& cand, int cap_tokens) const {
        double e = 1.0, prefix = 1.0;
        for (int i = 0; i < depth; ++i) {
            prefix *= survival_q(source, regime, mode, i, cand);
            e += prefix;
        }
        return std::min(e, (double)std::max(1, cap_tokens));
    }
};

}  // namespace strata::nemochonk
