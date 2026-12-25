// Whose request a STOP line ends.  `STOP` ends the request whose GEN / BGEN line was the last one read; `STOP <n>` ends the
// request whose line carried req=<n> (the server counts them up), whether it runs, waits, or has ended already.  The reader
// thread calls read() and stop(), the serve loop begin() and stopped(); `flag` is what the running request polls.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

class StopLines {
public:
    explicit StopLines(std::atomic<bool>& flag) : flag_(flag) {}

    /// The req= of a GEN / BGEN line (0: none).
    static uint64_t request_of(const std::string& l) {
        if (l.rfind("GEN", 0) != 0 && l.rfind("BGEN", 0) != 0) return 0;
        const size_t at = l.find(" req=");
        if (at == std::string::npos) return 0;
        return std::strtoull(l.c_str() + at + 5, nullptr, 10);
    }
    /// A line arrived.  True: it was a STOP and is dealt with.
    bool read(const std::string& l) {
        std::lock_guard<std::mutex> g(mu_);
        if (l.rfind("GEN", 0) == 0 || l.rfind("BGEN", 0) == 0) {
            own_ = last_begun_ = false;
            last_ = std::hash<std::string>{}(l);
            return false;
        }
        if (l == "STOP") {
            own_ = true;
            // the last line's request still waits behind the one that runs, and begin() will take this STOP for it: the running one goes on
            if (last_begun_ || !own_counts_) flag_.store(true);
            return true;
        }
        if (l.rfind("STOP ", 0) != 0) return false;
        const uint64_t n = std::strtoull(l.c_str() + 5, nullptr, 10);
        if (n == 0) return true;                       // names nobody
        if (n == running_) flag_.store(true);
        else if (n > running_) named_.push_back(n);    // not begun yet (a smaller number has ended)
        return true;
    }
    /// The serve loop starts on line `l`.  `own_counts`: a bare STOP behind the last line read is this request's.
    void begin(const std::string& l, bool own_counts) {
        std::lock_guard<std::mutex> g(mu_);
        own_counts_ = own_counts;
        if (std::hash<std::string>{}(l) == last_) last_begun_ = true;
        const uint64_t n = request_of(l);
        const bool named = n != 0 && std::find(named_.begin(), named_.end(), n) != named_.end();
        if (n != 0) {
            running_ = n;
            named_.erase(std::remove_if(named_.begin(), named_.end(), [n](uint64_t x) { return x <= n; }), named_.end());
        }
        flag_.store(named || (own_counts && own_));
    }
    /// Whether the request of a line that still waits was stopped.
    bool stopped(const std::string& l) const {
        std::lock_guard<std::mutex> g(mu_);
        const uint64_t n = request_of(l);
        return own_ || (n != 0 && std::find(named_.begin(), named_.end(), n) != named_.end());
    }

private:
    std::atomic<bool>& flag_;
    mutable std::mutex mu_;
    std::vector<uint64_t> named_;
    uint64_t running_ = 0;
    bool own_ = false;          // a bare STOP came behind the last line read
    size_t last_ = 0;           // that line (its hash)
    bool last_begun_ = true;    // ... and whether begin() has seen it (no line yet: whatever runs)
    bool own_counts_ = false;   // begin()'s, for the lines behind it
};

}  // namespace strata::core
