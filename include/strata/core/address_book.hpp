// Which stretches of one large address reservation are taken (vmm.cpp's start-up arena).  Without returns the stretches follow one
// another; one that is given back joins its neighbours and serves later requests (the smallest that fits).  Offsets only: no memory.
#pragma once

#include <cstdint>
#include <iterator>
#include <map>

namespace strata::core {

class AddressBook {
public:
    static constexpr uint64_t kNone = ~uint64_t{0};

    void reset(uint64_t size) {
        free_.clear();
        size_ = size;
        used_ = 0;
        if (size > 0) free_[0] = size;
    }
    uint64_t take(uint64_t n) {
        auto best = free_.end();
        for (auto it = free_.begin(); it != free_.end(); ++it)
            if (it->second >= n && (best == free_.end() || it->second < best->second)) best = it;
        if (n == 0 || best == free_.end()) return kNone;
        const uint64_t at = best->first, len = best->second;
        free_.erase(best);
        if (len > n) free_[at + n] = len - n;
        used_ += n;
        return at;
    }
    void give(uint64_t at, uint64_t n) {
        if (n == 0) return;
        used_ -= n;
        auto next = free_.lower_bound(at);
        if (next != free_.end() && next->first == at + n) {
            n += next->second;
            next = free_.erase(next);
        }
        if (next != free_.begin()) {
            const auto prev = std::prev(next);
            if (prev->first + prev->second == at) {
                prev->second += n;
                return;
            }
        }
        free_[at] = n;
    }
    uint64_t size() const { return size_; }
    uint64_t used() const { return used_; }

private:
    std::map<uint64_t, uint64_t> free_;   // offset -> length
    uint64_t size_ = 0, used_ = 0;
};

}  // namespace strata::core
