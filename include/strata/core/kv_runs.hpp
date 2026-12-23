// include/strata/core/kv_runs.hpp - [claude 12-22] the shared K/V pool's ledger (host only, header only): which run of cells belongs to which stream.
//
// docs/MULTISTREAM-DESIGN.md section 3.3 (first version).  One run id per stream position, the same for every layer and every card; the ledger knows
// nothing of where the memory is.  A stream declares its maximum when it is admitted and grows run by run.  A grant is made only when some order still
// exists in which every live stream reaches its maximum (the banker's rule): no stream ever runs out for good, whatever the clients asked for.
// Runs of an idle stream (a finished conversation kept for its next turn) count as free: they are taken back, longest idle first.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::core {

struct KvRunLedger {
    static constexpr int64_t kRunCells = 1024;   ///< cells in a run
    struct Stream {
        std::vector<int32_t> runs;   ///< logical run -> physical run
        int64_t max = 0;             ///< the most runs it may ever need
        bool live = false;           ///< admitted and not finished; false with runs: idle, reclaimable
        int64_t since = 0;           ///< admission order (live) / idle order
    };
    int64_t total = 0;
    std::vector<int32_t> free_runs;
    std::vector<Stream> s;
    int64_t tick = 0, evictions = 0, refusals = 0;

    static int64_t runs_for(int64_t cells) { return cells <= 0 ? 0 : (cells + kRunCells - 1) / kRunCells; }

    /// Physical runs [first, first + n) for `streams` streams; `seed` != 0: handed out in a shuffled order (tests).
    void init(int32_t first, int64_t n, size_t streams, uint32_t seed = 0) {
        total = n;
        free_runs.clear();
        for (int64_t i = n; i-- > 0;) free_runs.push_back(first + (int32_t) i);
        if (seed != 0) std::shuffle(free_runs.begin(), free_runs.end(), std::mt19937(seed));
        s.assign(streams, {});
    }
    int64_t held(size_t i) const { return (int64_t) s[i].runs.size(); }
    int64_t idle_runs(size_t but) const {
        int64_t n = 0;
        for (size_t k = 0; k < s.size(); ++k) if (k != but && !s[k].live) n += held(k);
        return n;
    }
    /// Whether every live stream can still finish once stream `i` (live, maximum `max`) holds `to` runs.
    bool safe(size_t i, int64_t to, int64_t max) const {
        int64_t avail = (int64_t) free_runs.size() + idle_runs(i) + held(i) - to;
        if (avail < 0 || max > total) return false;
        std::vector<std::pair<int64_t, int64_t>> need;   // (still to come, held)
        need.emplace_back(std::max<int64_t>(0, max - to), to);
        for (size_t k = 0; k < s.size(); ++k)
            if (k != i && s[k].live) need.emplace_back(std::max<int64_t>(0, s[k].max - held(k)), held(k));
        std::sort(need.begin(), need.end());
        for (const auto& [more, has] : need) {
            if (more > avail) return false;
            avail += has;
        }
        return true;
    }
    /// Stream `i` gets runs up to `to`; `evicted` gains every idle stream that lost its runs.
    bool take(size_t i, int64_t to, std::vector<size_t>& evicted) {
        while ((int64_t) free_runs.size() < to - held(i)) {
            size_t v = s.size();
            for (size_t k = 0; k < s.size(); ++k)
                if (k != i && !s[k].live && held(k) > 0 && (v == s.size() || s[k].since < s[v].since)) v = k;
            if (v == s.size()) return false;
            release(v);
            evicted.push_back(v);
            ++evictions;
        }
        while (held(i) < to) { s[i].runs.push_back(free_runs.back()); free_runs.pop_back(); }
        return true;
    }
    /// Admits stream `i` (its runs, if it is idle, stay its first ones) with `now` runs, at most `max`.  false: wait.
    bool admit(size_t i, int64_t now, int64_t max, std::vector<size_t>& evicted) {
        now = std::max(now, held(i));
        max = std::max(max, now);
        if (!safe(i, now, max)) { ++refusals; return false; }
        if (!take(i, now, evicted)) return false;
        s[i].live = true;
        s[i].max = max;
        s[i].since = ++tick;
        return true;
    }
    /// A live stream grows to `to` runs (at most its maximum).  false: it waits, unchanged.
    bool grow(size_t i, int64_t to, std::vector<size_t>& evicted) {
        to = std::min(to, s[i].max);
        if (to <= held(i)) return true;
        return safe(i, to, s[i].max) && take(i, to, evicted);
    }
    /// It ended: its runs stay (idle) until someone needs them.
    void idle(size_t i) { s[i].live = false; s[i].max = 0; s[i].since = ++tick; }
    void release(size_t i) {
        for (size_t k = s[i].runs.size(); k-- > 0;) free_runs.push_back(s[i].runs[k]);
        s[i].runs.clear();
        s[i].live = false;
        s[i].max = 0;
    }
};

}  // namespace strata::core
