// bounded_wait_test.cpp - [claude 12-24] (CPU; needs a geometry build's include path)
#include "strata/core/bounded_wait.hpp"

#include <cstdio>
#include <thread>

using strata::core::StallClock;
static int bad = 0;
#define CHECK(c) do { if (!(c)) { ++bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
    using namespace std::chrono;
    const auto t0 = StallClock::Clock::now();
    {   // a queue that moves, however slowly, is waited for past any total time
        StallClock c(20.0);
        for (int i = 0; i < 100; ++i) CHECK(!c.stuck((uint64_t) i, t0 + seconds(19 * i)));
    }
    {   // one that stands still: not before the limit, then always; and it is forgiven when it moves again
        StallClock c(20.0);
        CHECK(!c.stuck(7, t0));
        CHECK(!c.stuck(7, t0 + seconds(20)));
        CHECK(c.stuck(7, t0 + milliseconds(20001)));
        CHECK(!c.stuck(8, t0 + seconds(21)));
        CHECK(!c.stuck(8, t0 + seconds(40)));
        CHECK(c.stuck(8, t0 + seconds(42)));
    }
    int calls = 0;
    CHECK(strata::core::wait_bounded([&] { return ++calls == 5000; }, [] {}, 10.0));
    CHECK(calls == 5000);
    const auto a = steady_clock::now();
    CHECK(!strata::core::wait_bounded([] { return false; }, [] { std::this_thread::yield(); }, 0.05));
    CHECK(steady_clock::now() - a >= milliseconds(50));
    CHECK(steady_clock::now() - a < seconds(5));
    std::printf("bounded_wait_test: %d failures\n", bad);
    return bad != 0;
}
