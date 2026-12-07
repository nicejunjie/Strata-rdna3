// src/prefill/tp_gdn_layout_test.cpp - [claude] tpq4-20261206: CPU test of tp_gdn_layout.hpp (the TP prompt path's GDN head-half
// index math) on Flash-Next's shape, q4_lite's, and R = 1 / 4 (every ratio geometry_checks allows).
// Build: c++ -O2 -std=c++20 -Iinclude src/prefill/tp_gdn_layout_test.cpp -o tp_gdn_layout_test
// Run:   ./tp_gdn_layout_test          (prints "tp_gdn_layout_test: N checks, 0 failures"; exit 1 on a failure)
//
// Checks, per shape:
//  1. Flash-Next: qkv_starts / z_starts are the literals prefill.cpp had ({8r, 16+8r, 32+8r, 48+8r, 64+8r} x 128, {8r, 16+8r,
//     32+8r} x 128), and C / ZV / kBlk are 10240 / 6144 / 1024.
//  2. the row ranges the in-projection writes (native_rows: rows [r0, r0 + kBlk) land in columns [r0, r0 + kBlk)) are exactly
//     the core/tp.cpp split (an independent copy of its v_heads / qkv_rows with STRATA_TP_KHEADS unset) - the decode weights
//     and the prompt path agree on which channels a card owns.
//  3. the columns the head-half kernels read (kernels.cu tp_cblk / tp_vh, mirrored as cblk / vh) are the columns written, in
//     the same local order, and the two cards' sets partition the row.
//  4. the interleave (gdn_il): in one buffer of T rows (+ kBlk slack), card r's qkv at +kBlk r and its hbuf at +kBlk (1 - r)
//     touch disjoint addresses, inside the allocation; the same for z / y.
//  5. tp_gdn_merge's ownership rule (v-head h is card (h % HK) / (HK/2)'s) and tp_y16_pack's columns (vh(lh) S + j % S) cover the
//     value row exactly once over both cards.
#include "strata/prefill/tp_gdn_layout.hpp"

#include <cstdio>
#include <set>
#include <vector>

static int checks = 0, fails = 0;
#define CHECK(c) do { ++checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {
struct Range { int64_t begin, count; };
// an independent copy of src/core/tp.cpp's split (k_range with tp_kheads0 = HK / 2, v_heads, qkv_rows)
std::vector<Range> tp_cpp_v_heads(int64_t HK, int64_t HV, int rank) {
    const int64_t kb = rank == 0 ? 0 : HK / 2, ke = rank == 0 ? HK / 2 : HK;
    std::vector<Range> v;
    for (int64_t j = 0; j < HV / HK; ++j) v.push_back({j * HK + kb, ke - kb});
    return v;
}
std::vector<Range> tp_cpp_qkv_rows(int64_t S, int64_t HK, int64_t HV, int rank) {
    const int64_t kb = rank == 0 ? 0 : HK / 2, hk = HK / 2;
    const int64_t k0 = HK * S, v0 = 2 * HK * S;
    std::vector<Range> r{{kb * S, hk * S}, {k0 + kb * S, hk * S}};
    for (const Range& x : tp_cpp_v_heads(HK, HV, rank)) r.push_back({v0 + x.begin * S, x.count * S});
    return r;
}
std::vector<Range> tp_cpp_z_rows(int64_t S, int64_t HK, int64_t HV, int rank) {
    std::vector<Range> r;
    for (const Range& x : tp_cpp_v_heads(HK, HV, rank)) r.push_back({x.begin * S, x.count * S});
    return r;
}

template <int64_t S, int64_t HK, int64_t HV>
void check_shape(const char* name) {
    using L = strata::prefill::tp_gdn::Layout<S, HK, HV>;
    const int c0 = checks, f0 = fails;
    // 2. the in-projection's row ranges = core/tp.cpp's split
    for (int r = 0; r < 2; ++r) {
        const auto qs = L::qkv_starts(r);
        const auto want = tp_cpp_qkv_rows(S, HK, HV, r);
        CHECK(qs.size() == want.size());
        for (size_t i = 0; i < qs.size() && i < want.size(); ++i) CHECK(qs[i] == want[i].begin && L::kBlk == want[i].count);
        const auto zs = L::z_starts(r);
        const auto wz = tp_cpp_z_rows(S, HK, HV, r);
        CHECK(zs.size() == wz.size());
        for (size_t i = 0; i < zs.size() && i < wz.size(); ++i) CHECK(zs[i] == wz[i].begin && L::kBlk == wz[i].count);
    }
    // 3. kernels read what the projection wrote, in order; the two halves partition the row
    std::vector<int> owner((size_t) L::C, -1);
    for (int r = 0; r < 2; ++r) {
        const auto qs = L::qkv_starts(r);
        const int64_t nblk = L::C / S / 2;   // the half grid of gdn_conv_tp (C / 128 / 2)
        for (int64_t b = 0; b < nblk; ++b) {
            const int64_t g = L::cblk(b, r);
            CHECK(g >= 0 && g < L::C / S);
            // local block b is the (b % HKH)-th head of range b / HKH
            CHECK(g * S == qs[(size_t) (b / L::HKH)] + (b % L::HKH) * S);
            for (int64_t c = g * S; c < (g + 1) * S && c < L::C; ++c) {
                CHECK(owner[(size_t) c] == -1);
                owner[(size_t) c] = r;
                CHECK((c / L::kBlk) % 2 == r);   // the alternating kBlk blocks: card r owns kBlk r + 2 kBlk k
            }
        }
        CHECK(L::cblk(5, -1) == 5 && L::vh(7, -1) == 7);
    }
    for (int o : owner) CHECK(o >= 0);
    // 4. the interleave inside one allocation (T rows + kBlk slack)
    for (int64_t W : {L::C, L::ZV}) {
        const bool is_qkv = W == L::C;
        const int64_t T = 3;
        for (int r = 0; r < 2; ++r) {
            std::vector<int> used((size_t) (T * W + L::kBlk), 0);
            const int64_t main_off = r == 0 ? 0 : L::kBlk, other_off = r == 0 ? L::kBlk : 0;
            std::vector<int64_t> cols;
            if (is_qkv) for (int64_t s : L::qkv_starts(r)) for (int64_t c = s; c < s + L::kBlk; ++c) cols.push_back(c);
            else for (int64_t s : L::z_starts(r)) for (int64_t c = s; c < s + L::kBlk; ++c) cols.push_back(c);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c : cols) {
                    const int64_t a = main_off + t * W + c, b = other_off + t * W + c;   // qkv_o / hb_o (z_o / y_o) + t W + c
                    CHECK(a >= 0 && a < (int64_t) used.size() && b >= 0 && b < (int64_t) used.size());
                    if (a >= 0 && a < (int64_t) used.size()) { CHECK((used[(size_t) a] & 1) == 0 && (used[(size_t) a] & 2) == 0); used[(size_t) a] |= 1; }
                    if (b >= 0 && b < (int64_t) used.size()) { CHECK((used[(size_t) b] & 2) == 0 && (used[(size_t) b] & 1) == 0); used[(size_t) b] |= 2; }
                }
        }
    }
    // 5. state ownership (tp_gdn_merge) and the y16 pack's columns
    std::vector<int> vown((size_t) HV, -1), ycol((size_t) L::ZV, 0);
    for (int r = 0; r < 2; ++r)
        for (int64_t lh = 0; lh < HV / 2; ++lh) {
            const int64_t h = L::vh(lh, r);
            CHECK(h >= 0 && h < HV);
            if (h < 0 || h >= HV) continue;
            CHECK(vown[(size_t) h] == -1);
            vown[(size_t) h] = r;
            CHECK((h % HK) / (HK / 2) == r);   // tp_gdn_merge_kernel's `mine` for the recurrent state
            for (int64_t j = 0; j < S; ++j) ++ycol[(size_t) (h * S + j)];   // tp_y16_pack_kernel: col = tp_vh(lh) S + j % S
        }
    for (int o : vown) CHECK(o >= 0);
    for (int n : ycol) CHECK(n == 1);
    std::printf("  %-10s S %lld HK %lld HV %lld (R %lld): C %lld ZV %lld kBlk %lld, %d checks, %d failures\n", name, (long long) S,
                (long long) HK, (long long) HV, (long long) L::R, (long long) L::C, (long long) L::ZV, (long long) L::kBlk,
                checks - c0, fails - f0);
}
}  // namespace

int main() {
    // 1. Flash-Next: today's literals
    using FN = strata::prefill::tp_gdn::Layout<128, 16, 48>;
    static_assert(FN::C == 10240 && FN::ZV == 6144 && FN::kBlk == 1024 && FN::HKH == 8 && FN::kQkvRanges == 5 && FN::kZRanges == 3);
    for (int r = 0; r < 2; ++r) {
        const int64_t HKH = 8, SH = 128;
        const int64_t qr[5] = {r * HKH * SH, (16 + r * HKH) * SH, (32 + r * HKH) * SH, (48 + r * HKH) * SH, (64 + r * HKH) * SH};
        const int64_t zr[3] = {(r * HKH) * SH, (16 + r * HKH) * SH, (32 + r * HKH) * SH};
        const auto q = FN::qkv_starts(r);
        const auto z = FN::z_starts(r);
        for (int i = 0; i < 5; ++i) CHECK(q[(size_t) i] == qr[i]);
        for (int i = 0; i < 3; ++i) CHECK(z[(size_t) i] == zr[i]);
    }
    using Q4 = strata::prefill::tp_gdn::Layout<128, 16, 32>;
    static_assert(Q4::C == 8192 && Q4::ZV == 4096 && Q4::kBlk == 1024 && Q4::kQkvRanges == 4 && Q4::kZRanges == 2);
    static_assert(Q4::qkv_starts(1)[0] == 1024 && Q4::qkv_starts(1)[1] == 3072 && Q4::qkv_starts(1)[2] == 5120 && Q4::qkv_starts(1)[3] == 7168);
    static_assert(Q4::z_starts(0)[1] == 2048 && Q4::z_starts(1)[1] == 3072);
    check_shape<128, 16, 48>("flash_next");
    check_shape<128, 16, 32>("q4_lite");
    check_shape<128, 16, 16>("R=1");
    check_shape<128, 16, 64>("R=4");
    std::printf("tp_gdn_layout_test: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
