// batch_fail_test.cpp - [claude 12-24] who ends when a batch window fails (CPU; needs a geometry build's include path)
#include "strata/core/batch_fail.hpp"

#include <cstdio>

using namespace strata::core;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    const std::vector<int> in{3, 7, 1};
    const std::vector<double> since{10.0, 30.0, 20.0};
    { BatchFailRule r; const auto e = r.decide(BatchFail::slot, in, since, 1, true); CHECK(!e.fatal && e.slots == std::vector<int>{1}); }
    { BatchFailRule r; CHECK(r.decide(BatchFail::slot, in, since, 5, true).fatal); }              // not in the window
    { BatchFailRule r; const auto e = r.decide(BatchFail::layout, in, since, -1, true); CHECK(!e.fatal && e.slots == std::vector<int>{7}); }   // the newest
    { BatchFailRule r; const auto e = r.decide(BatchFail::window, in, since, -1, true); CHECK(!e.fatal && e.slots == in); }
    for (const BatchFail f : {BatchFail::slot, BatchFail::layout, BatchFail::window}) {
        BatchFailRule r;
        const auto e = r.decide(f, in, since, 1, false);   // a card in error: always the engine
        CHECK(e.fatal && e.slots.empty());
    }
    { BatchFailRule r; CHECK(r.decide(BatchFail::fatal, in, since, 1, true).fatal); CHECK(BatchFailRule().decide(BatchFail::window, {}, {}, -1, true).fatal); }
    {   // 16 streams may end one by one and once more; whole windows not for ever; a good window forgives
        BatchFailRule r;
        for (int i = 0; i < 32; ++i) CHECK(!r.decide(BatchFail::layout, in, since, -1, true).fatal);
        CHECK(r.decide(BatchFail::layout, in, since, -1, true).fatal);
        BatchFailRule w;
        for (int i = 0; i < 4; ++i) CHECK(!w.decide(BatchFail::window, in, since, -1, true).fatal);
        w.good();
        for (int i = 0; i < 4; ++i) CHECK(!w.decide(BatchFail::window, in, since, -1, true).fatal);
        CHECK(w.decide(BatchFail::window, in, since, -1, true).fatal);
    }
    std::printf("batch_fail_test: %d failures\n", bad);
    return bad != 0;
}
