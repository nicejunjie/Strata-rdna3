// include/strata/kernels/scratch_owner.hpp - one card's static scratch, used by launches of more than one stream: hold a ScratchUse across the
// launches that use it.  Launches of one stream run in order; when another stream comes, the last one's launches end first (a host wait, only then).
#pragma once
#include <cuda_runtime.h>
#include <mutex>

namespace strata::kernels {

struct ScratchOwner {
    std::mutex mu;
    void* stream = nullptr;
    bool used = false;
};

class ScratchUse {
  public:
    ScratchUse(ScratchOwner& o, void* stream) : lock_(o.mu) {
        if (o.used && o.stream != stream && cudaStreamSynchronize((cudaStream_t) o.stream) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaDeviceSynchronize();   // (the stream is gone: whatever it had left)
        }
        o.used = true;
        o.stream = stream;
    }

  private:
    std::lock_guard<std::mutex> lock_;
};

}  // namespace strata::kernels
