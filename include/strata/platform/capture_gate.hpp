// capture_gate.hpp - graph captures and synchronous runtime calls keep out of each other's way.
//
// [claude 12-28] ROCm 7: a synchronous hipMemcpy / hipMemset / hipMemcpyTo|FromSymbol or a hipDeviceSynchronize on ANY thread, for ANY card, marks every open
// graph capture of the process invalid, and returns an error itself without having copied anything (CHECK_STREAM_CAPTURING and CHECK_SUPPORTED_DURING_CAPTURE in
// hip_internal.hpp).  So a drafter that records its graph while a request runs could lose the capture to another thread's copy, and that thread its copy.
// Here such calls wait until no other thread has a capture open, and a capture waits until those under way are through.  Captures may overlap each other.
// Nobody waits longer than two seconds: then the call goes ahead as it did before, with a line in the log.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>

namespace strata::capture_gate {

struct Gate {
    std::mutex m;
    std::condition_variable cv;
    int captures = 0;          // open captures of all threads
    int syncs = 0;             // synchronous calls under way
    int waiting = 0;           // threads about to open a capture (they go first)
    unsigned epoch = 0;        // raised when captures that never ended are written off
};
inline Gate g_gate;
inline thread_local int t_mine = 0;            // this thread's open captures ...
inline thread_local unsigned t_epoch = 0;      // ... and the epoch they belong to
inline constexpr std::chrono::seconds kPatience{2};

inline int mine() { return t_epoch == g_gate.epoch ? t_mine : 0; }   // (with the lock held)

inline void capture_enter() {
    std::unique_lock<std::mutex> l(g_gate.m);
    if (mine() == 0) {
        ++g_gate.waiting;
        const bool ok = g_gate.cv.wait_for(l, kPatience, [] { return g_gate.syncs == 0; });
        --g_gate.waiting;
        if (!ok) std::fprintf(stderr, "strata: a graph capture starts beside a synchronous copy that has not returned for 2 s\n");
    }
    t_mine = mine() + 1;
    t_epoch = g_gate.epoch;
    ++g_gate.captures;
}
inline void capture_leave() {
    {
        std::lock_guard<std::mutex> l(g_gate.m);
        if (mine() == 0) return;   // written off meanwhile
        --t_mine;
        --g_gate.captures;
    }
    g_gate.cv.notify_all();
}

/// Held around one synchronous call.  A thread with a capture of its own open passes: that call is its own mistake, and waiting would never end.
class Sync {
    bool held_ = false;

public:
    Sync() {
        std::unique_lock<std::mutex> l(g_gate.m);
        if (mine() > 0) return;
        if (!g_gate.cv.wait_for(l, kPatience, [] { return g_gate.captures == 0 && g_gate.waiting == 0; }) && g_gate.captures > 0) {
            std::fprintf(stderr, "strata: %d graph capture(s) still open after 2 s: a synchronous copy goes ahead\n", g_gate.captures);
            g_gate.captures = 0;
            ++g_gate.epoch;
        }
        ++g_gate.syncs;
        held_ = true;
    }
    ~Sync() {
        if (!held_) return;
        {
            std::lock_guard<std::mutex> l(g_gate.m);
            --g_gate.syncs;
        }
        g_gate.cv.notify_all();
    }
    Sync(const Sync&) = delete;
    Sync& operator=(const Sync&) = delete;
};

template <class F>
inline auto synced(F&& f) {
    const Sync s;
    return f();
}

}  // namespace strata::capture_gate
