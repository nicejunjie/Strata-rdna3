// include/strata/kernels/own_dispatch_mark.hpp - [claude 12-24] launches of a window that may run beside the one before them.
//
// The own-packet replay (strata/core/own_dispatch.hpp) sends every kernel with the barrier bit, so each waits for the one before to end
// (~2.3 us of idle card a launch) even where neither reads what the other writes (a layer's K, V and Q projections).  own_dispatch_mark(stream)
// says: the NEXT launch needs nothing the launch right before it writes, nor writes what that one (or any other launch still
// beside it: everything since the last launch without a mark) reads or writes.  The mark is an empty kernel in the captured graph; build() drops it and clears the barrier bit
// of the packet behind it.  The arithmetic and the arguments stay as they are.
// Marks are recorded only between own_dispatch_marks(true) and (false): the verifier's batch window captures.  Elsewhere the call does nothing.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#define STRATA_OD_MARK_MAGIC 0x314B52414D444F53ull
namespace strata::kernels {
#if __has_include("strata/core/geometry_selected.hpp") && defined(STRATA_USE_HIP) && !defined(_WIN32)
void own_dispatch_marks(bool on);
void own_dispatch_mark(cudaStream_t stream);
#else
inline void own_dispatch_marks(bool) {}
inline void own_dispatch_mark(cudaStream_t) {}
#endif
}
