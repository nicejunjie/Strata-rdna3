// include/strata/kernels/router_top10.hpp - the MoE router, host-callable (P2.S2).
//
// logits (n_tokens, n_expert) -> the top-k experts per token with renormalised weights.  Semantics are
// `ref/moe.py::router`'s: softmax over ALL experts, stable descending argsort (ties break by index), gather,
// then renormalise with ggml's 2**-14 lower clamp.
//
// The BF16 GEMV that PRODUCES the logits is a separate kernel and is not here; this handles the routing only,
// which is why `logits` is taken as an f32 buffer the caller has already filled.
#pragma once

#include <cstdint>
#if __has_include("strata/core/geometry_selected.hpp")
#include "strata/kernels/verify_kernels.hpp"   // TpXArgs
#endif

namespace strata::kernels {

// `stream` may be null, in which case the call synchronises before returning.  `ids` is (n_tokens, k) int32 and
// `weights` is (n_tokens, k) f32, both device pointers.  k must be <= 64.
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream);

/// Tests (S6, HIP only): one router kernel by name - 0 the portable kernel, 1 the AMD fast kernel (the default there
/// for 64 < n_expert <= 512, k <= 32; bitwise the same results), 2 the fast kernel forced onto its serial-sum path.
/// False (nothing launched) on CUDA builds or outside that geometry.
#if __has_include("strata/core/geometry_selected.hpp")
// [claude] q4topk: verify's resident_plan arguments (verify_kernels.hpp), built in the top-k's launch.  `ids` must be the
// top-k's ids and `n` its n_tokens * k entries.  router_top10_attach_plan: a request for this thread's next router_top10
// call (Qwen4's 256 x 8 routing only); router_top10_plan_taken: whether that call built the plan (else the caller runs
// resident_plan itself), and the request is dropped either way.
struct RouterPlanArgs {
    const int32_t* ids; int n; int k; const int32_t* res; int n_expert; const uint8_t* cache_base;
    const unsigned long long* slot_off; long long blob; int32_t* pl; long long capx; uint32_t* skip; uint32_t ring;
    uint32_t* plan_err; bool partial;
    uint32_t* usage = nullptr;   // [claude q4reg] the layer's routed counts (one per token-expert entry), or none
    // [claude 12-18] TP routing share: the plan's block also sends xsend[0, xsend_n) (the window's weights then ids) to the peer
    // (TpXArgs mode 1, one publishing block) - the separate send launch on rank 0's chain goes.  nullptr: no send
    float* xsend = nullptr;
    long long xsend_n = 0;
    TpXArgs xa{};
};
void router_top10_attach_plan(const RouterPlanArgs* plan);
bool router_top10_plan_taken();
/// [claude 12-24] the peer's routing taken in (tp_exchange mode 2 of n floats into buf: weights then ids) and resident_plan on it, in one
/// launch; bitwise the two.  False: more entries than the block has threads, nothing launched.
bool router_recv_plan(float* buf, long long n, const TpXArgs& xa, const RouterPlanArgs& plan, void* stream);
#endif

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant);

}  // namespace strata::kernels
