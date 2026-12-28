// include/strata/prefill/moe_fused_iq.hpp - #136: the fused int8 prompt experts (moe_fused.hpp) for the native GGUF
// packs (tools/iq_pack.py: an expert is its raw GGUF slices [gate rows | up rows | down rows], formats per layer in
// expert_layout().fmt), opt-in with the same STRATA_PF_FUSED=1 (NVIDIA sm_80 and newer; sm_75 and HIP: MMQ).
//
// The grouping on the GPU (fused::group), the per-expert pointers (fused::Batch: a cache slot or a ring slot, no
// gather) and the launch shape are the Q2_0 path's.  What differs is the load stage: the i-quant blocks are decoded to
// int8 in shared memory before the mma (codebook and sign lookups, as llama.cpp's MMQ load_tiles does), with the
// block's scale per 32 (or per 16: IQ2_XS, IQ2_S, multiplied at m16n8k16) beside them.  The activations and H are
// int8 per 32 values in their natural order here (quantize_act_native), not the Q2_0 path's permuted one.
//
// Covered: gate/up IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; down Q2_0, IQ4_NL - every layer of the IQ2_XS,
// IQ3_XXS and IQ3_S packs but the IQ1_M ones (which MMQ does not cover either).  Other layers keep MMQ.
#pragma once

#include "strata/prefill/moe_fused.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused {

/// One layer's native expert geometry (cpu::NativeFmt's fields the kernels read; n_embd 2560, n_ff 640).
struct NativeGeom {
    int gu_type = -1, d_type = -1;    ///< ggml types
    size_t gu_row = 0, d_row = 0;     ///< bytes per gate/up row and per down row
    size_t up_off = 0, down_off = 0;  ///< inside the blob
#if __has_include("strata/core/geometry_selected.hpp")
    int u_type = -1;                  ///< [claude 12-28] the up rows' own type and bytes a row (gu_type, gu_row: the gate's)
    size_t u_row = 0;
#endif
};
/// a layer's geometry out of its cpu::NativeFmt
template <class F> NativeGeom native_geom(const F& f) {
    NativeGeom g;
    g.gu_type = f.gu_type; g.d_type = f.d_type; g.gu_row = f.gu_row; g.d_row = f.d_row; g.up_off = f.up_off; g.down_off = f.down_off;
#if __has_include("strata/core/geometry_selected.hpp")
    g.u_type = f.u_type; g.u_row = f.u_row;
#endif
    return g;
}

/// enabled() (STRATA_PF_FUSED=1 on sm_80+), and the kernels cover this gate/up and down pair on this device.
bool native_supported(int gu_type, int d_type);
/// the same for a layer whose up rows may have a type of their own
bool native_supported3(int g_type, int u_type, int d_type);
template <class F> bool native_covers(const F& f) { return native_supported3(f.gu_type, f.u_type, f.d_type); }

/// x [rows][cols] FP32 -> `xa` (act_bytes(rows, cols)): int8 per 32 values in natural order, the native kernels' form.
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

/// experts() for native blobs: b.blob[e - e0] is the native blob of expert e (gate at 0, up at g.up_off, down at
/// g.down_off; 2-byte aligned).  `xa` from quantize_act_native; H in `ha` (act_bytes(n, 640)); down into `dm` at the
/// rows of `group`.  `dm` 16-byte aligned (gfx12 stores float4; checked there - the prompt path's buffers are 256-aligned
/// through Alloc's 256-byte takes from a 256-aligned cache slot or cudaMalloc).
void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);
/// [claude] STRATA_PF_F16=1 (gfx11): the native kernels with FP16 operands - weights decoded to FP16 with their scales
/// applied, FP16 activations and H, FP32 accumulation, no per-WMMA scale epilogue.  f16_on(): requested and available.
bool f16_on();
/// x [rows][cols] FP32 -> `xh` FP16 [rows][cols] (saturated to +-65504); cols a multiple of 4
void act_f16(const float* x, int64_t rows, int64_t cols, void* xh, void* stream);
/// experts_native() on FP16 rows: `xh` from act_f16, H as FP16 [n][640] in `hh`, down into `dm` as there
void experts_native_f16(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xh,
                        const int32_t* src, void* hh, float* dm, void* stream);
/// [claude] STRATA_PREFILL_TIMING: called by experts_native between the gate/up and the down launches (nullptr: none)
void set_mid_hook(void (*fn)(void*), void* ctx);

}  // namespace strata::prefill::fused
