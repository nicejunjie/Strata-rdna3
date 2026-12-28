// include/strata/program/vram_split.hpp - [claude 12-27] who gets the next piece of VRAM, experts or the shared K/V pool (host only, header only).
//
// Every expert and every K/V cell is in host RAM too, or can be: VRAM is a cache of both.  Nothing here is set by hand, per model, quant, card or prompt
// length; the rule prices both sides in milliseconds of a window (docs: MULTISTREAM.md):
//   - experts: a card's owned experts in the order of their last use.  The place an expert had in that order when it was used again tells for EVERY cache
//     size at once whether it would have been in VRAM (one pass, no second cache to simulate): misses(slots).  A miss costs what a copy costs here, measured
//     at the start;
//   - K/V: a request that finds no room waits.  With it the windows carry one stream more: worth it if (n + 1) / T(n + 1) > n / T(n), T from the windows
//     measured so far plus the misses the smaller expert cache is about to have;
//   - back again: free K/V room is worth nothing, but moving it costs a refill.  The misses the larger expert cache would have avoided add up window by
//     window; once they have paid for the refill (and for reading again what would be dropped) the room goes back.  No threshold, no delay to choose.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace strata::program {

/// One card's experts in the order of their last use, the latest first.
class UseOrder {
public:
    static constexpr int64_t kBin = 32;
    void init(std::vector<int32_t> hottest_first) {
        order_ = std::move(hottest_first);
        hist_.assign(order_.size() / (size_t) kBin + 1, 0.0);
        weight_ = 0;
    }
    const std::vector<int32_t>& order() const { return order_; }
    /// A window used the experts for which `used(i)` is true.
    template <class Used> void window(Used used) {
        front_.clear(); rest_.clear();
        for (size_t d = 0; d < order_.size(); ++d) {
            if (used(order_[d])) { hist_[d / (size_t) kBin] += 1.0; front_.push_back(order_[d]); }
            else rest_.push_back(order_[d]);
        }
        std::copy(front_.begin(), front_.end(), order_.begin());
        std::copy(rest_.begin(), rest_.end(), order_.begin() + (std::ptrdiff_t) front_.size());
        if ((weight_ += 1.0) >= 512.0) { weight_ *= 0.5; for (double& h : hist_) h *= 0.5; }   // (the estimate's memory; not a decision's delay)
    }
    /// Misses a window with room for `slots` of them.
    double misses(int64_t slots) const {
        if (weight_ <= 0 || slots >= (int64_t) order_.size()) return 0.0;
        double n = 0;
        slots = std::max<int64_t>(0, slots);
        const size_t b = (size_t) (slots / kBin);
        for (size_t k = b + 1; k < hist_.size(); ++k) n += hist_[k];
        if (b < hist_.size()) n += hist_[b] * (double) (kBin - slots % kBin) / (double) kBin;
        return n / weight_;
    }
private:
    std::vector<int32_t> order_, front_, rest_;
    std::vector<double> hist_;   // uses by the place an expert had before the window
    double weight_ = 0;
};

class VramSplit {
public:
    using Slots = std::array<int64_t, 2>;   ///< expert slots of each card
    UseOrder card[2];
    std::array<double, 2> miss_ms{};        ///< one expert out of host RAM, measured at the start

    /// A window over `n` streams took `ms`; `missed` experts of each card were read from RAM, with `s` slots a card.
    void window(int64_t n, double ms, const std::array<int64_t, 2>& missed, const Slots& s) {
        if (n <= 0) return;
        // (the set in VRAM follows the use a few experts a window, not at once as the order does: the misses there really were against the order's)
        for (size_t c = 0; c < 2; ++c) { real_ += (double) missed[c]; told_ += card[c].misses(s[c]); }
        if (told_ > 4096.0) { real_ *= 0.5; told_ *= 0.5; }
        if ((int64_t) t_.size() <= n) t_.resize((size_t) n + 1);
        Mean& m = t_[(size_t) n];
        m.sum += std::max(0.0, ms - std::max((double) missed[0] * miss_ms[0], (double) missed[1] * miss_ms[1]));
        if ((m.n += 1.0) >= 512.0) { m.sum *= 0.5; m.n *= 0.5; }
        n_ = n;
    }
    /// The misses' time in a window; the cards work side by side, the slower one counts.
    double cold_ms(const Slots& s) const { return lag() * std::max(card[0].misses(s[0]) * miss_ms[0], card[1].misses(s[1]) * miss_ms[1]); }
    double lag() const { return told_ >= 1.0 ? std::max(1.0, real_ / told_) : 1.0; }
    /// A window's time over n streams without misses: measured, else along the line through the nearest measured widths (one only: that one's).
    double window_ms(int64_t n) const {
        int64_t a = -1, b = -1;   // the two nearest
        for (int64_t k = 1; k < (int64_t) t_.size(); ++k) {
            if (t_[(size_t) k].n <= 0) continue;
            if (k == n) return mean(k);
            if (a < 0 || std::abs(k - n) <= std::abs(a - n)) { b = a; a = k; }
            else if (b < 0 || std::abs(k - n) < std::abs(b - n)) b = k;
        }
        if (a < 0) return 0.0;
        if (b < 0) return mean(a);
        const double slope = std::max(0.0, (mean(a) - mean(b)) / (double) (a - b));   // (a wider window is never faster)
        return std::max(0.0, mean(a) + slope * (double) (n - a));
    }
    /// Is one stream more beside `n` running ones worth the experts between `now` and `then`?
    bool worth(int64_t n, const Slots& now, const Slots& then) const {
        if (n <= 0) return true;   // nobody runs: a request is never refused for the sake of a cache
        const double t0 = window_ms(n);
        if (t0 <= 0) return true;  // nothing measured yet
        const double wide = n_ > 0 ? (double) (n + 1) / (double) n_ : 1.0, base = n_ > 0 ? (double) n / (double) n_ : 1.0;   // (misses go with the rows, at most)
        return (double) (n + 1) / (window_ms(n + 1) + wide * cold_ms(then)) > (double) n / (t0 + base * cold_ms(now));
    }
    /// A window passed while the room between `now` and `then` (more expert slots) was nobody's need; the move back costs `move_ms`.  true: it has paid for itself.
    bool back(const Slots& now, const Slots& then, double move_ms) {
        saved_ += std::max(0.0, cold_ms(now) - cold_ms(then));
        if (saved_ <= move_ms) return false;
        saved_ = 0;
        return true;
    }
    void needed() { saved_ = 0; }
    double saved_ms() const { return saved_; }
private:
    struct Mean { double sum = 0, n = 0; };
    double mean(int64_t k) const { return t_[(size_t) k].sum / t_[(size_t) k].n; }
    std::vector<Mean> t_;
    int64_t n_ = 0;
    double saved_ = 0, real_ = 0, told_ = 0;
};

}  // namespace strata::program
