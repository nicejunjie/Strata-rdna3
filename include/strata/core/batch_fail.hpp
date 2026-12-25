// batch_fail.hpp - [claude 12-24] how much of a batch a failure costs.  A window changes no lasting state before its commit, with one exception: a
// window of one row a stream keeps its rows itself.  So there are three places a window can fail, and what each may end:
//   before it is launched    nothing has changed on either card.  The stream whose own row is at fault ends; where the window as a whole could not be
//                            made (no VRAM for a new layout), the newest one: the others' layout is one that has run before
//   after it ran to its end  its rows are unusable and may be in its streams' states: all of ITS streams end, those not in it go on
//   anything else            a card that does not answer, a launch on one card of two, a table half written: the engine ends and is started again
// Whatever ends a stream drops its state too, so the server may send the request again: it is read from its tokens, never from what is left here.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {
enum class BatchFail : uint8_t { none, slot, layout, window, fatal };

struct BatchEnd {
    bool fatal = false;
    std::vector<int> slots;   ///< who ends (fatal: nobody, the engine does)
};
class BatchFailRule {
public:
    /// `why` of a window over the slots `in` (in order of rows); `at_fault`: slot's; `since`: when each of `in` was admitted (any growing number);
    /// `cards_ok`: both cards finished what they had without an error.  A failure that comes back too often with no good window between is not
    /// about its streams: the engine ends.
    BatchEnd decide(BatchFail why, const std::vector<int>& in, const std::vector<double>& since, int at_fault, bool cards_ok) {
        BatchEnd e;
        e.fatal = why == BatchFail::fatal || !cards_ok || in.empty() || (row_ += why == BatchFail::window ? 8 : 1) > kMost;
        if (e.fatal) return e;
        if (why == BatchFail::window) { e.slots = in; return e; }
        size_t k = in.size();
        if (why == BatchFail::slot) for (k = 0; k < in.size() && in[k] != at_fault; ++k) {}
        else {
            k = 0;
            for (size_t i = 1; i < in.size(); ++i) if (since[i] > since[k]) k = i;
        }
        if (k < in.size()) e.slots.push_back(in[k]);
        else e.fatal = true;   // a stream that is not in the window: nobody to end, and the next window would be the same
        return e;
    }
    void good() { row_ = 0; }
private:
    static constexpr int kMost = 32;   // 16 streams ended one by one, and sent again; or 4 whole windows
    int row_ = 0;
};
}  // namespace strata::core
#endif
