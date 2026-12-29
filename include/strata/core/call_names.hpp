#pragma once
// [claude 12-29] The names a tool call may have.  A request with tools says which token sequences may follow the call's opening token:
//   calls=OPEN:THINK_END:a.b.c;a.b.d      (OPEN: the tokens a call opens with, x or x.y; THINK_END: -1 when the reply starts outside the thinking)
// Nothing here knows a model or a call format: the server takes both from the model's own chat template (serve/call_names.py).  The host follows the tokens as they are accepted.  One that leaves
// every sequence is drawn again among those that stay in one: the draw that was refused and the second one together are the model's own
// distribution over the names there are, so a reply whose calls are right keeps every bit.
// The opening followed by something else than the sequences' first token is prose that names it: not touched, nor is anything in the thinking.
// `!` before OPEN: the name follows the opening at once and no plain reply holds that opening, so already the first token has to fit.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class CallNames {
public:
    bool on() const { return tree_ != nullptr; }

    static bool parse(const std::string& s, int64_t vocab, CallNames& out, std::string& err) {
        out = CallNames{};
        const char* p = s.c_str();
        const bool strict = *p == '!';
        if (strict) ++p;
        auto num = [&](long long& v) { char* e = nullptr; v = std::strtoll(p, &e, 10); if (e == p) return false; p = e; return true; };
        std::vector<int32_t> open;
        long long end = 0, o = 0;
        bool good = true;
        do { good = num(o) && o >= 0 && o < vocab; if (good) open.push_back((int32_t) o); } while (good && *p == '.' && *p++);
        if (!good || *p++ != ':' || !num(end) || *p++ != ':' || end < -1 || end >= vocab) { err = "calls: expected OPEN:THINK_END:sequences"; return false; }
        std::vector<Node> t(1);
        while (true) {
            int at = 0, len = 0;
            while (true) {
                long long v = 0;
                if (!num(v) || v < 0 || v >= vocab) { err = "calls: a token that is none"; return false; }
                int k = -1;
                for (const auto& c : t[(size_t) at].next) if (c.first == (int32_t) v) k = c.second;
                if (k < 0) { k = (int) t.size(); t[(size_t) at].next.push_back({(int32_t) v, k}); t.emplace_back(); }
                at = k; ++len;
                if (*p != '.') break;
                ++p;
            }
            if (len < 2) { err = "calls: a sequence of one token"; return false; }
            t[(size_t) at].last = true;
            if (*p == '\0') break;
            if (*p++ != ';') { err = "calls: expected ';'"; return false; }
        }
        out.tree_ = std::make_shared<const std::vector<Node>>(std::move(t)); out.open_ = std::make_shared<const std::vector<int32_t>>(std::move(open)); out.strict_ = strict; out.end_ = (int32_t) end; out.thinking_ = end >= 0;
        return true;
    }

    /// The tokens allowed next; nullptr: any.
    const std::vector<std::pair<int32_t, int>>* allowed() const { return at_ > 0 || (at_ == 0 && strict_) ? &(*tree_)[(size_t) at_].next : nullptr; }

    bool fits(int32_t tok) const {
        const auto* a = allowed();
        return a == nullptr || std::any_of(a->begin(), a->end(), [&](const auto& c) { return c.first == tok; });
    }

    /// `tok` was accepted (it fits).
    void take(int32_t tok) {
        if (!on()) return;
        if (thinking_) { if (tok == end_) thinking_ = false; return; }
        if (at_ >= 0) {
            int k = -1;
            for (const auto& c : (*tree_)[(size_t) at_].next) if (c.first == tok) k = c.second;
            at_ = k < 0 || (*tree_)[(size_t) k].last ? -1 : k;     // a name that begins another one: its `>` ends the sequence, so `last` has no children
            if (k >= 0) { seen_.clear(); return; }
        }
        // the longest end of what was written that begins the opening (a call may open with several ordinary tokens)
        if (open_->size() == 1) { if (tok == open_->front()) at_ = 0; return; }
        seen_.push_back(tok);
        if (seen_.size() > open_->size()) seen_.erase(seen_.begin());
        if (seen_ == *open_) { at_ = 0; seen_.clear(); }
    }

    /// Among the allowed tokens, drawn from this row's logits; temperature 0: the largest.  u in [0, 1).
    int32_t draw(const float* logits, double temperature, double u) const {
        const auto& a = *allowed();
        double top = -INFINITY;
        int32_t best = a.front().first;
        for (const auto& c : a) if (logits[c.first] > top) { top = logits[c.first]; best = c.first; }
        if (!(temperature > 0.0) || !std::isfinite(top)) return best;
        double sum = 0.0;
        for (const auto& c : a) sum += std::exp((logits[c.first] - top) / temperature);
        double left = u * sum;
        for (const auto& c : a) { left -= std::exp((logits[c.first] - top) / temperature); if (left < 0.0) return c.first; }
        return best;
    }

private:
    struct Node { std::vector<std::pair<int32_t, int>> next; bool last = false; };
    std::shared_ptr<const std::vector<Node>> tree_;          // shared: a copy of the state is a few words
    std::shared_ptr<const std::vector<int32_t>> open_;
    std::vector<int32_t> seen_;
    int32_t end_ = -1;
    int at_ = -1;             // -1: outside a call; 0: right behind the opening token; else inside a name
    bool thinking_ = false, strict_ = false;
};

/// The first of outv[0..n) that leaves the names, or n; `c` is taken forward over the tokens before it.
inline int call_names_first_bad(CallNames& c, const int32_t* outv, int n) {
    for (int i = 0; i < n; ++i) { if (!c.fits(outv[i])) return i; c.take(outv[i]); }
    return n;
}

/// u in [0, 1) for the second draw at a position: from the request's seed, so a reply is the same alone and beside others.
inline double call_names_u(uint64_t seed, int64_t pos) {
    uint64_t z = seed ^ (0x9E3779B97F4A7C15ull * (uint64_t) (pos + 1)) ^ 0x63616C6C73ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (double) ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

}  // namespace strata::core
