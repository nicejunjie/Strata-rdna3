// include/strata/prefill/tp_gdn_layout.hpp - [claude] tpq4-20261206: the GDN head-half index math of the two-card TP prompt
// path, for any shape (results/qwen4-20261206/tpq4-REPORT.md).
//
// Card r of 2 holds the GDN k-heads [r HK/2, (r+1) HK/2) and the v-heads j HK + r HK/2 + [0, HK/2), j < R = HV / HK
// (core/tp.cpp v_heads, kernels.cu tp_vh).  In the qkv row (q heads | k heads | v heads, S channels a head) its channels are
// then 2 + R ranges of HK/2 x S rows each, and in the z row R ranges; in columns of a T x C (T x ZV) block they are exactly the
// HK/2 x S blocks at kBlk r + 2 kBlk k (k < 2 + R, resp. k < R) - the alternating blocks of the row, so +-kBlk maps one half's set
// onto the other's (the l2-20261129 interleave) for every R.  Flash-Next: S 128, HK 16, HV 48 (R 3: C = 5 x 2048, ZV = 3 x 2048);
// q4_lite: HV 32 (R 2: C = 4 x 2048, ZV = 2 x 2048).
//
// Header-only and dependency-free: prefill.cpp (host) and the CPU test (src/prefill/tp_gdn_layout_test.cpp) include it.  The
// device side (kernels.cu tp_vh / tp_kh / tp_cblk) keeps its own copy; `vh` / `cblk` below mirror it and the test checks both.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::prefill::tp_gdn {

template <int64_t S, int64_t HK, int64_t HV>
struct Layout {
    static_assert(S > 0 && HK > 0 && HK % 2 == 0, "the k-heads split in two equal halves");
    static_assert(HV % HK == 0, "each k-head reads a whole number of v-heads");
    static constexpr int64_t R = HV / HK;            ///< v-heads per k-head (3 Flash-Next, 2 q4_lite)
    static constexpr int64_t HKH = HK / 2;           ///< k-heads a card
    static constexpr int64_t kBlk = HKH * S;         ///< a head half's column block (1024 on both shapes)
    static constexpr int64_t C = (2 * HK + HV) * S;  ///< the qkv / conv channels
    static constexpr int64_t ZV = HV * S;            ///< the value width (z, y)
    static constexpr int64_t kQkvRanges = 2 + R;     ///< card r's qkv row ranges: q, k, and R v groups
    static constexpr int64_t kZRanges = R;           ///< card r's z row ranges
    static_assert(C == kQkvRanges * 2 * kBlk && ZV == kZRanges * 2 * kBlk, "the interleave: alternating kBlk column blocks");

    /// first rows of card r's qkv (attn_qkv.weight) row ranges, each kBlk rows: q heads, k heads, then v group j < R
    static constexpr std::array<int64_t, 2 + R> qkv_starts(int64_t r) {
        std::array<int64_t, 2 + R> a{};
        a[0] = (r * HKH) * S;
        a[1] = (HK + r * HKH) * S;
        for (int64_t j = 0; j < R; ++j) a[(std::size_t) (2 + j)] = (2 * HK + j * HK + r * HKH) * S;
        return a;
    }
    /// first rows of card r's z (attn_gate.weight) row ranges, each kBlk rows: v group j < R
    static constexpr std::array<int64_t, R> z_starts(int64_t r) {
        std::array<int64_t, R> a{};
        for (int64_t j = 0; j < R; ++j) a[(std::size_t) j] = (j * HK + r * HKH) * S;
        return a;
    }
    /// host mirror of kernels.cu tp_vh: card r's local v-head j -> the global v-head (r < 0: the whole layer)
    static constexpr int64_t vh(int64_t j, int64_t r) { return r < 0 ? j : (j / HKH) * HK + r * HKH + j % HKH; }
    /// host mirror of kernels.cu tp_cblk: card r's local S-channel block b of qkv -> the global block
    static constexpr int64_t cblk(int64_t b, int64_t r) {
        if (r < 0) return b;
        if (b < HKH) return r * HKH + b;
        if (b < 2 * HKH) return HK + r * HKH + (b - HKH);
        return 2 * HK + vh(b - 2 * HKH, r);
    }
};

}  // namespace strata::prefill::tp_gdn
