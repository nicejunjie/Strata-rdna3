// mixer_guard_test.cpp - [claude 12-24] (CPU; needs a geometry build's include path)
#include "strata/core/mixer_guard.hpp"

#include <cstdio>

static int bad = 0;
#define CHECK(c) do { if (!(c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    strata::core::MixerLedger l;
    int qa = 0, qb = 0, qc = 0;
    bool a_done = false, b_done = false;
    CHECK(l.conflict(0, &qa).empty());
    l.launched(0, &qa, "window", [&] { return a_done; });
    CHECK(l.conflict(0, &qa).empty());            // its own queue is ordered behind it
    CHECK(l.conflict(1, &qb).empty());            // the other card
    CHECK(l.conflict(0, &qb) == "window");
    a_done = true;
    CHECK(l.conflict(0, &qb).empty());
    l.launched(0, &qb, "round", [&] { return b_done; });
    CHECK(l.conflict(0, &qa) == "round");
    a_done = false;                               // a's next launch on its own queue; both still there: a third sees one of them
    l.launched(0, &qa, "window", [&] { return a_done; });
    CHECK(!l.conflict(0, &qc).empty());
    a_done = true;
    CHECK(l.conflict(0, &qc) == "round");
    b_done = true;
    CHECK(l.conflict(0, &qc).empty());
    std::printf("mixer_guard_test: %d failures\n", bad);
    return bad != 0;
}
