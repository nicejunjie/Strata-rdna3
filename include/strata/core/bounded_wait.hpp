// bounded_wait.hpp - [claude 12-24] host-side waits for a card that end: a wait gives up once what it waits for has not moved for kGpuStallS seconds.
// A window takes milliseconds and a full queue drains by itself, so nothing healthy comes near it; it is under the engine's 60 s watchdog, whose
// abort names no cause.  Whoever gives up ends the engine: a kernel that does not come back cannot be taken off a card by its own process.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace strata::core {
/// (STRATA_TEST_GPU_STALL_S: tests)
inline double gpu_stall_s() {
    static const double s = [] { const char* e = std::getenv("STRATA_TEST_GPU_STALL_S"); const double v = e ? std::atof(e) : 0.0; return v > 0.0 ? v : 20.0; }();
    return s;
}
/// True once `mark` (a queue's read index, a count of events, or a constant for a wait with one end) has stood still for `limit_s`.
class StallClock {
public:
    using Clock = std::chrono::steady_clock;
    explicit StallClock(double limit_s) : limit_(limit_s) {}
    bool stuck(uint64_t mark, Clock::time_point now = Clock::now()) {
        if (!begun_ || mark != mark_) { begun_ = true; mark_ = mark; since_ = now; return false; }
        return std::chrono::duration<double>(now - since_).count() > limit_;
    }
private:
    double limit_;
    bool begun_ = false;
    uint64_t mark_ = 0;
    Clock::time_point since_{};
};
/// Calls `done` until it is true, looking at the clock every 1024 calls.  False: it was not for `limit_s`.
template <class Done, class Pause>
bool wait_bounded(Done&& done, Pause&& pause, double limit_s) {
    StallClock c(limit_s);
    for (uint32_t spins = 0; !done(); pause())
        if ((++spins & 1023u) == 0 && c.stuck(0)) return false;
    return true;
}
}  // namespace strata::core
#endif
