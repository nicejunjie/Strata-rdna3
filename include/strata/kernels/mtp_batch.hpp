// include/strata/kernels/mtp_batch.hpp - kernels of the batched MTP drafter (src/kernels/cuda/mtp_batch.cu)
#pragma once
#include <cstddef>
#include <cstdint>
namespace strata::kernels {
/// One slot's ring: K and V of its last W cells, FP16, [K, V][nkv][W][256].
size_t mtp_ring_bytes(int nkv, int W);
size_t mtp_ring_part_floats(int n_slots, int nkv, int W);
/// k, v: [rows][nkv][256] floats; row r goes to cell[r] % W of slot row_slot[r]'s ring.
void mtp_ring_append(const float* k, const float* v, const int32_t* row_slot, const int32_t* cell, void* ring, int rows, int nkv, int W, void* stream);
/// q: [n_slots][nkv * 8][256]; slot[i]'s cells first[i] .. last[i] (at most W); attn in q's layout.
void mtp_ring_attention(const float* q, const void* ring, const int32_t* slot, const int32_t* last, const int32_t* first, float* part, float* attn,
                        int n_slots, int nkv, int W, void* stream);
void mtp_publish(const int32_t* ids, const float* probs, int n, int32_t* out, float* out_p, void* stream);
}  // namespace strata::kernels
