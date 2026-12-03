// [claude] c2ship-20261203: the C2a L3 prefetch auto-enable rule, CPU-only.
//   (1) the planner-table `l3_pf` line grammar (planner_c::l3_pf_line) and load_pack's unknown-line
//       tolerance (the property that makes the row invisible to engines before this commit);
//   (2) the drift guard's windowed state machine (core::L3PfWatch), replayed on the counter shapes
//       results/c2port-20261203 measured: Q4's windows (4.8-9.3 % not ready, 92-94 % coverage) must
//       never latch off; IQ4's (9-10.3 % startup, 13.8-16.1 % steady) must latch off at the second
//       consecutive strike; a single bad window followed by a good one must not.
// build: cmake --build build-p1o --target l3pf_test   (or: g++ -O2 -std=c++20 -Iinclude src/core/l3pf_test.cpp -o /tmp/l3pf_test)
#include "strata/core/l3_prefetch.hpp"
#include "strata/program/planner_c.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "l3pf_test: FAIL %s\n", what); ++bad; }
}

/// Advance one kWindow of layer calls at `nr_pct` % not ready / `cov_pct` % issued, and return the
/// verdict of any evaluation that came due (0/1/2).  The watch evaluates every kFirst + n*kWindow-th
/// call over the calls since its last look - the engine's cumulative counters, driven window by window.
static int feed_window(strata::core::L3PfWatch& w, long long& calls, long long& nr, long long& iss,
                       double nr_pct, double cov_pct) {
    const long long step = strata::core::L3PfWatch::kWindow;
    nr += (long long) (step * nr_pct / 100.0 + 0.5);
    iss += (long long) (step * cov_pct / 100.0 + 0.5);
    calls += step;
    double f1 = 0, f2 = 0;
    return w.feed(calls, nr, iss, f1, f2);
}

int main() {
    using strata::core::L3PfWatch;
    std::string err;

    // ---- (1) the l3_pf line ----
    int m = -1;
    check(strata::program::planner_c::l3_pf_line("quant q4\nl3_pf 6\nwin 31.95\n", m, err) && m == 6, "l3_pf 6 between rows");
    check(strata::program::planner_c::l3_pf_line("  l3_pf 4  \n", m, err) && m == 4, "indented l3_pf 4");
    check(strata::program::planner_c::l3_pf_line("quant q4\n# l3_pf 9 (not yet)\n", m, err) && m == 0, "commented l3_pf is absent");
    check(strata::program::planner_c::l3_pf_line("quant q4\n", m, err) && m == 0, "absent -> 0");
    check(strata::program::planner_c::l3_pf_line("l3_pf 6\nl3_pf 6\n", m, err) && m == 6, "duplicate, same value");
    check(strata::program::planner_c::l3_pf_line("l3_pf 32\n", m, err) && m == 32, "M=32 (top of range)");
    check(!strata::program::planner_c::l3_pf_line("l3_pf 6\nl3_pf 4\n", m, err), "duplicate, different values refused");
    for (const char* t : {"l3_pf 0\n", "l3_pf 33\n", "l3_pf -1\n", "l3_pf\n", "l3_pf six\n", "l3_pf 6.0\n",
                          "l3_pf 99999999999999999999\n"})
        check(!strata::program::planner_c::l3_pf_line(t, m, err), "malformed l3_pf refused");
    for (const char* t : {"l3_pfX 6\n", "xl3_pf 6\n", "quant l3_pf 6\n"})
        check(strata::program::planner_c::l3_pf_line(t, m, err) && m == 0, "a word that only starts like l3_pf is ignored");
    {   // the compat property: load_pack (untouched) hears nothing about the row - with and without it,
        // the same table loads or refuses IDENTICALLY (here: both reach the counts-file stage alike)
        const std::string base = "quant q4\nengine_pack unsloth-ud-q4_k_xl\nprofile caa0c5d52cc0b041\n"
                                 "n_chunks 108\nwin 31.95\nref_start 2426.2 13.7806\n";
        check(strata::program::planner_c::l3_pf_line(base + "l3_pf 6\n", m, err) && m == 6, "row read from a real-shaped table");
        char path[64];
        std::snprintf(path, sizeof path, "/tmp/l3pf_test_table_%d.txt", (int) getpid());
        std::string err_with, err_without;
        bool ok_with = false, ok_without = false;
        for (int pass = 0; pass < 2; ++pass) {
            const std::string table = pass == 0 ? base : base + "l3_pf 6\n";
            if (std::FILE* wf = std::fopen(path, "wb")) {
                std::fwrite(table.data(), 1, table.size(), wf);
                std::fclose(wf);
                strata::program::planner_c::Pack p;
                const bool ok = strata::program::planner_c::load_pack(path, "/tmp", p, err);
                if (pass == 0) { ok_without = ok; err_without = err; } else { ok_with = ok; err_with = err; }
            } else check(false, "cannot write the temp table");
        }
        std::remove(path);
        check(ok_with == ok_without && err_with == err_without, "load_pack treats the l3_pf line exactly like any unknown line");
    }

    // ---- (2) the drift guard ----
    // (the first evaluation at kFirst spans the two windows fed before it - the replays below keep the
    //  two startup windows at one value so each named window is what it says)
    {   // Q4: the measured spread, window after window - never latches
        L3PfWatch w; long long calls = 0, nr = 0, iss = 0;
        check(feed_window(w, calls, nr, iss, 7.0, 93.0) == 0, "Q4: nothing due before the first window");
        check(feed_window(w, calls, nr, iss, 7.0, 93.0) == 0, "Q4: first evaluation (startup span), good");
        bool clean = true;
        for (int i = 0; i < 10; ++i)
            if (feed_window(w, calls, nr, iss, i % 2 ? 9.3 : 6.4, 92.0) != 0) { clean = false; break; }
        check(clean && w.strikes == 0, "Q4: the worst window on record (9.3 %) never strikes");
    }
    {   // IQ4: measured shape - startup 9.5 %, then 13.8-16.1 %: strike, then latch off
        L3PfWatch w; long long calls = 0, nr = 0, iss = 0;
        feed_window(w, calls, nr, iss, 9.5, 87.0);
        check(feed_window(w, calls, nr, iss, 9.5, 87.0) == 0, "IQ4: startup window below the limit");
        check(feed_window(w, calls, nr, iss, 13.8, 87.0) == 1, "IQ4: first steady window strikes");
        check(feed_window(w, calls, nr, iss, 16.1, 87.0) == 2, "IQ4: second consecutive window latches off");
    }
    {   // hysteresis: one bad window, then a good one, clears the strike (a prefill burst, a stall)
        L3PfWatch w; long long calls = 0, nr = 0, iss = 0;
        feed_window(w, calls, nr, iss, 7.0, 93.0);
        check(feed_window(w, calls, nr, iss, 7.0, 93.0) == 0, "hysteresis: startup fine");
        check(feed_window(w, calls, nr, iss, 14.0, 93.0) == 1, "one bad window strikes");
        check(feed_window(w, calls, nr, iss, 6.0, 93.0) == 0, "a good window clears the strike");
        check(w.strikes == 0, "strike cleared");
        check(feed_window(w, calls, nr, iss, 14.0, 93.0) == 1, "and the count starts over");
    }
    {   // coverage: blobs left RAM (issued/calls under 30 %) strikes the same way
        L3PfWatch w; long long calls = 0, nr = 0, iss = 0;
        feed_window(w, calls, nr, iss, 7.0, 93.0);
        check(feed_window(w, calls, nr, iss, 7.0, 93.0) == 0, "coverage: startup fine");
        check(feed_window(w, calls, nr, iss, 7.0, 25.0) == 1, "coverage 25 % strikes");
        check(feed_window(w, calls, nr, iss, 7.0, 20.0) == 2, "coverage 20 % latches off");
    }
    {   // threshold edges: exactly 12 % and exactly 30 % do not strike (the limits are strict)
        L3PfWatch w; long long calls = 0, nr = 0, iss = 0;
        feed_window(w, calls, nr, iss, 12.0, 30.0);
        check(feed_window(w, calls, nr, iss, 12.0, 30.0) == 0, "at the limits, not over: no strike");
    }
    {   // the decision holder starts off; the latch is a plain one-way store
        check(strata::core::l3pf().m.load() == 0, "auto decision starts off");
        strata::core::l3pf().m.store(6);
        check(strata::core::l3pf().m.load() == 6, "argument time can set it");
        strata::core::l3pf().runtime_on.store(false);
        check(!strata::core::l3pf().runtime_on.load(), "the latch is observable");
        strata::core::l3pf().m.store(0);
        strata::core::l3pf().runtime_on.store(true);
    }

    if (bad) { std::fprintf(stderr, "l3pf_test: %d FAILURES\n", bad); return 1; }
    std::puts("l3pf_test: passed (l3_pf row grammar, load_pack tolerance, drift-guard replays of the measured Q4/IQ4 counter shapes)");
    return 0;
}
