// mixer_guard.hpp - [claude 12-24] the mixers' grid barriers belong to a card, not to a launch: every group of the kernel stands on the card at once, and
// the arrivals are counted in the card's own words (rdna_gr.cu, g_gr_bar).  Two such kernels at the same time, from two queues, count into each
// other and take each other's places, and both wait for good.  The engine orders them (a drafter's round on the windows' own queue, events between
// queues); this says so out loud where that is broken, at the launch that breaks it instead of 60 s later at the watchdog.
// Debug builds, or -DSTRATA_BARRIER_CHECK (one event record a launch, so not for timing).  In every other build: nothing.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#if !defined(NDEBUG) || defined(STRATA_BARRIER_CHECK)
#define STRATA_MIXER_GUARD 1
#else
#define STRATA_MIXER_GUARD 0
#endif

namespace strata::core {
/// Which queues' mixers may still be on which card.
class MixerLedger {
public:
    /// Before queue `q` of `card` launches one: who else's is there still ("": nobody's).
    std::string conflict(int card, const void* q) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string who;
        for (auto it = on_.begin(); it != on_.end();) {
            if (it->first.first != card || it->first.second == q) { ++it; continue; }
            if (it->second.ended()) { it = on_.erase(it); continue; }
            who = it->second.who;
            ++it;
        }
        return who;
    }
    /// After it: `ended` tells when the last of its mixers is off the card.
    void launched(int card, const void* q, std::string who, std::function<bool()> ended) {
        std::lock_guard<std::mutex> lk(mu_);
        on_[{card, q}] = {std::move(who), std::move(ended)};
    }
private:
    struct On { std::string who; std::function<bool()> ended; };
    std::mutex mu_;
    std::map<std::pair<int, const void*>, On> on_;
};
}  // namespace strata::core

#if STRATA_MIXER_GUARD && defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
namespace strata::core {
inline MixerLedger& mixer_ledger() { static MixerLedger l; return l; }
inline void mixer_check(int card, cudaStream_t s, const char* who) {
    const std::string other = mixer_ledger().conflict(card, (const void*) s);
    if (other.empty()) return;
    std::fprintf(stderr, "strata mixer guard: card %d: %s is launched while a mixer of %s may be on the card, from another queue: both would hang\n", card, who, other.c_str());
    std::fflush(stderr);
    std::abort();
}
inline void mixer_launched(int card, cudaStream_t s, const char* who) {
    std::shared_ptr<cudaEvent_t> ev(new cudaEvent_t{}, [](cudaEvent_t* e) { if (*e) (void) cudaEventDestroy(*e); delete e; });
    if (cudaEventCreateWithFlags(ev.get(), cudaEventDisableTiming) != cudaSuccess || cudaEventRecord(*ev, s) != cudaSuccess) return;
    mixer_ledger().launched(card, (const void*) s, who, [ev] { return cudaEventQuery(*ev) != cudaErrorNotReady; });
}
/// Around one launch: checked before it, noted once it is out (`out`: false when the launch is still with another thread).
struct MixerLaunch {
    int card; cudaStream_t s; const char* who; std::function<bool()> out;
    MixerLaunch(int c, cudaStream_t q, const char* w, std::function<bool()> o = nullptr) : card(c), s(q), who(w), out(std::move(o)) { mixer_check(card, s, who); }
    ~MixerLaunch() { if (!out || out()) mixer_launched(card, s, who); }
};
}  // namespace strata::core
#define STRATA_MIXER_LAUNCH(...) const strata::core::MixerLaunch mixer_launch_{__VA_ARGS__}
#endif
#endif
#ifndef STRATA_MIXER_LAUNCH
#define STRATA_MIXER_LAUNCH(...) ((void) 0)
#endif
