// prod.cuh - the accumulation of the row-dot kernels (iq_kernels.cu, native_mmvq.cu)
#pragma once
namespace strata::kernels {
// A call's result while it is still a product.  Adding it to a sum is one fused multiply-add of THIS product, written out: with `s += d * i`
// the compiler may fuse another product of the sum instead (seen in an unrolled tile: fma(d0, i0, d1 * i1), one ulp in 1 of 57344 values), and
// then a row's bits depend on how many rows share the kernel's instance.
struct Prod {
    float d, i;
    __device__ __forceinline__ operator float() const { return d * i; }
};
__device__ __forceinline__ float& operator+=(float& s, const Prod& p) { return s = __fmaf_rn(p.d, p.i, s); }
}  // namespace strata::kernels
