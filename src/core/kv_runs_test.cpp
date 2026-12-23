// src/core/kv_runs_test.cpp - [claude 12-22] KvRunLedger: every run has one owner, a grant never strands a live stream, idle runs come back.
#include "strata/core/kv_runs.hpp"

#include <cstdio>
#include <set>

using strata::core::KvRunLedger;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void owners(const KvRunLedger& l, int32_t first) {
    std::set<int32_t> seen(l.free_runs.begin(), l.free_runs.end());
    size_t n = l.free_runs.size();
    for (const auto& x : l.s) { seen.insert(x.runs.begin(), x.runs.end()); n += x.runs.size(); }
    CHECK((int64_t) n == l.total && (int64_t) seen.size() == l.total);
    CHECK(seen.empty() || (*seen.begin() == first && *seen.rbegin() == first + (int32_t) l.total - 1));
}

int main() {
    std::vector<size_t> ev;
    {   // two streams that each may need the whole pool: one waits, the other finishes, then it goes on
        KvRunLedger l; l.init(1, 10, 3);
        CHECK(l.admit(0, 4, 10, ev)); CHECK(!l.admit(1, 4, 10, ev) || l.grow(0, 6, ev));
        KvRunLedger m; m.init(1, 10, 3);
        CHECK(m.admit(0, 4, 8, ev)); CHECK(m.admit(1, 2, 8, ev));       // 4 free: stream 0 can finish
        CHECK(!m.grow(1, 3, ev)); CHECK(m.grow(0, 8, ev));              // 1 would leave 3 free, 4 needed
        m.idle(0); CHECK(m.grow(1, 8, ev) && ev.size() == 1 && ev[0] == 0);
        owners(m, 1);
    }
    {   // idle runs are reclaimed, longest idle first; a stream continues on its own
        KvRunLedger l; l.init(1, 8, 4); ev.clear();
        CHECK(l.admit(0, 3, 3, ev)); l.idle(0); CHECK(l.admit(1, 3, 3, ev)); l.idle(1);
        const auto keep = l.s[1].runs;
        CHECK(l.admit(1, 4, 5, ev) && ev.empty() && std::equal(keep.begin(), keep.end(), l.s[1].runs.begin()));
        CHECK(l.admit(2, 3, 3, ev) && ev.size() == 1 && ev[0] == 0); owners(l, 1);
        CHECK(!l.admit(3, 1, 9, ev));   // more than the pool: never
    }
    // random traffic: whenever something is live, some live stream can move, and everybody finishes
    std::mt19937 r(7);
    int64_t paused = 0, waits = 0, done = 0;
    for (int trial = 0; trial < 400; ++trial) {
        KvRunLedger l; const int n = 1 + (int) (r() % 16);
        l.init(1, 4 + (int64_t) (r() % 60), (size_t) n, r());
        std::vector<int64_t> want((size_t) n, 0);
        for (int step = 0; step < 600; ++step) {
            ev.clear();
            const size_t a = r() % (size_t) n;
            if (!l.s[a].live && step < 500) {
                const int64_t mx = 1 + (int64_t) (r() % (uint32_t) l.total), now = 1 + (int64_t) (r() % (uint32_t) mx);
                if (l.admit(a, now, mx, ev)) want[a] = l.s[a].max; else ++waits;
            }
            bool any = false, moved = false;
            for (size_t k = 0; k < l.s.size(); ++k) {
                if (!l.s[k].live) continue;
                any = true;
                if (l.held(k) >= want[k] || r() % 40 == 0) { if (r() % 2) l.idle(k); else l.release(k); moved = true; ++done; }
                else if (l.grow(k, l.held(k) + 1, ev)) moved = true;
                else ++paused;
            }
            for (size_t v : ev) CHECK(!l.s[v].live);
            CHECK(!any || moved);
            owners(l, 1);
            if (fails) return 1;
        }
        for (const auto& x : l.s) CHECK(!x.live);
    }
    std::printf("kv_runs: %lld finished, %lld growths waited, %lld admissions waited, %s\n", (long long) done, (long long) paused, (long long) waits,
                fails ? "FAILED" : "all passed");
    return fails != 0;
}
