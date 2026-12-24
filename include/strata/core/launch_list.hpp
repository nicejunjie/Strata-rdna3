// include/strata/core/launch_list.hpp - [claude 12-24] the kernel launches of a piece of host code as a list, without a HIP graph.
//
// A window graph is only ever wanted for its packets (own_dispatch.hpp replays them itself), but capturing one through HIP costs 2.8 ms a
// card on the home machine and ~8 on one with a slow driver, at every new layout: while streams join or end that is nearly every window.
// The recorder takes the launches at hipLaunchKernel (the executables of a selected-geometry build are linked with --wrap for it and the
// calls below): function, blocks, group and the explicit arguments at the offsets the code object gives.  ~0.15 us a launch.
//   OBSERVE  the launches also go to HIP (a normal capture): what OwnDispatch learns the packets' fixed parts from
//   RECORD   nothing reaches HIP.  Anything but a kernel launch on the recorded stream makes the list `foreign`: not usable
#pragma once

#if defined(STRATA_USE_HIP) && !defined(_WIN32) && __has_include("strata/core/geometry_selected.hpp")
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace strata::core {

struct LaunchList {
    struct Param { uint32_t off, len; };
    struct Launch {
        const void* fn = nullptr;                     ///< the host function: the kernel, whatever the card
        const std::vector<Param>* params = nullptr;   ///< its explicit arguments (kept for the process)
        uint32_t blocks[3] = {}, group[3] = {};
        uint32_t arg_at = 0, arg_len = 0;             ///< in `args`; bytes between arguments are zero
    };
    enum Mode { OFF, OBSERVE, RECORD };
    std::vector<Launch> v;
    std::vector<uint8_t> args;
    const char* foreign = nullptr;                    ///< the call that makes the list unusable
    cudaStream_t stream = nullptr;

    void begin(Mode m, cudaStream_t s);               ///< this thread's launches from here on
    static void end();
};

// A handle in the place of a cudaGraphExec_t for a window that exists only as a tape.  HIP never sees one: destroying it is a no-op
// and launching it through HIP is refused (launch_list.cpp).
cudaGraphExec_t launch_token();
inline bool is_launch_token(cudaGraphExec_t x) { return ((uintptr_t) x & 1u) != 0; }

}  // namespace strata::core
#endif
