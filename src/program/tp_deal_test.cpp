// src/program/tp_deal_test.cpp - [claude] dealb-20261201: CPU test of tp_deal.hpp (the deal and its derived budget b*).
// Build: c++ -O2 -std=c++17 -Iinclude src/program/tp_deal_test.cpp -o tp_deal_test
// Run:   ./tp_deal_test                                   (unit cases: synthetic profiles, b* = the brute-force maximum)
//        ./tp_deal_test PROFILE NATIVE_EXPERTS CAP0 ROOM1 [--rows B_LO B_HI] [--brute]
//            the engine's b* on a real pack: PROFILE = the STRP v1 ranking, NATIVE_EXPERTS = the pack's native_experts.txt
//            (blob bytes per layer, column 5), CAP0 = CUDA0's sized-loop cap, ROOM1 = CUDA1's room (bytes); split 24, deal
//            "half", ratio 0.5, slot guard 0 (STRATA_MMQ_DIRECT unset) as the live engine.  Prints
//            `bstar B sel0 N sel1 M s0 S0 s1 S1 n1 L hi H steps K`; --rows prints `row b sel0 sel1 s0 s1 n1` for every b in
//            [B_LO, B_HI); --brute checks every b above hi up to the profile size is infeasible (the bound cuts nothing).
#include "strata/program/tp_deal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

namespace TD = strata::program::tp_deal;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static int64_t brute(const std::vector<TD::Pair>& P, int64_t split, int64_t nl, const std::string& mode, double ratio,
                     const std::vector<int64_t>& stride, int64_t c0, int64_t c1) {
    for (int64_t b = (int64_t) P.size(); b >= 0; --b)
        if (TD::facts(P, split, nl, mode, ratio, stride, c0, c1, b).ok()) return b;
    return -1;
}

static int unit() {
    std::mt19937 rng(7);
    // 1. the deal: every pair once, selected pairs per half <= budget, alternation within a layer
    for (int t = 0; t < 40; ++t) {
        const int64_t nl = 4 + rng() % 12, ne = 8 + rng() % 24, split = 1 + rng() % (nl - 1);
        std::vector<TD::Pair> P;
        for (int64_t l = 0; l < nl; ++l) for (int64_t e = 0; e < ne; ++e) P.push_back({(int32_t) l, (int32_t) e});
        std::shuffle(P.begin(), P.end(), rng);
        std::vector<int64_t> stride((size_t) nl);
        for (auto& s : stride) s = 256 * (2 + rng() % 5);
        for (const char* mode : {"half", "global", "layer", "split"}) {
            const int64_t b = rng() % (int64_t) P.size();
            const TD::Deal d = TD::deal(P, split, nl, mode, b, 0.5);
            CHECK(d.sel[0].size() + d.sel[1].size() + d.tail[0].size() + d.tail[1].size() == P.size());
            CHECK((int64_t) (d.sel[0].size() + d.sel[1].size()) == TD::selected_total(P, split, nl, mode, b));
            if (std::string(mode) == "half") {
                int64_t h[2] = {0, 0};
                for (int c = 0; c < 2; ++c) for (const auto& p : d.sel[c]) ++h[p.first < split ? 0 : 1];
                CHECK(h[0] <= b && h[1] <= b);
            }
            // T(b) does not fall as b grows (the bound's one assumption)
            int64_t last = 0;
            for (int64_t bb = 0; bb <= (int64_t) P.size(); bb += 3) {
                const int64_t T = TD::selected_total(P, split, nl, mode, bb);
                CHECK(T >= last);
                last = T;
            }
            // 2. b* = the brute-force maximum, for caps from tiny to everything
            for (int k = 0; k < 4; ++k) {
                const int64_t tot = (int64_t) P.size() * 256 * 6;
                const int64_t c0 = (int64_t) (rng() % (uint64_t) tot), c1 = (int64_t) (rng() % (uint64_t) tot);
                const TD::BStar bs = TD::bstar(P, split, nl, mode, 0.5, stride, c0, c1);
                const int64_t bb = brute(P, split, nl, mode, 0.5, stride, c0, c1);
                CHECK(bs.at.b == bb);
                CHECK(bs.at.ok());
                CHECK(bs.at.b <= bs.hi);
            }
        }
    }
    // 3. joined fit = fit of the copied list
    {
        std::vector<TD::Pair> a = {{0, 1}, {1, 2}}, b = {{2, 3}, {0, 4}};
        std::vector<int64_t> st = {256, 512, 768};
        std::vector<TD::Pair> ab = a; ab.insert(ab.end(), b.begin(), b.end());
        for (int64_t cap = 0; cap < 3000; cap += 128) CHECK(TD::fit(TD::Joined{a, b}, st, cap) == TD::fit(ab, st, cap));
    }
    std::printf("tp_deal_test: unit cases %s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc == 1) return unit();
    if (argc < 5) { std::fprintf(stderr, "usage: see the head of tp_deal_test.cpp\n"); return 2; }
    std::ifstream pf(argv[1], std::ios::binary);
    std::string pb((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
    if (pb.size() < 24 || pb.compare(0, 4, "STRP") != 0) { std::fprintf(stderr, "not an STRP profile\n"); return 2; }
    uint32_t h[5];
    std::memcpy(h, pb.data() + 4, sizeof h);
    if (h[0] != 1 || pb.size() < 24 + 4 * (size_t) h[4]) { std::fprintf(stderr, "STRP v1 expected\n"); return 2; }
    const int64_t nl = h[1];
    std::vector<TD::Pair> P;
    for (uint32_t i = 0; i < h[4]; ++i) {
        uint16_t r[2];
        std::memcpy(r, pb.data() + 24 + 4 * (size_t) i, 4);
        P.push_back({(int32_t) r[0], (int32_t) r[1]});
    }
    std::vector<int64_t> blob((size_t) nl, -1), stride((size_t) nl);
    std::ifstream nf(argv[2]);
    for (std::string line; std::getline(nf, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int64_t f[5];
        for (auto& x : f) ls >> x;
        if (ls && f[0] >= 0 && f[0] < nl) blob[(size_t) f[0]] = f[4];
    }
    for (int64_t l = 0; l < nl; ++l) {
        if (blob[(size_t) l] < 0) { std::fprintf(stderr, "layer %lld has no blob size\n", (long long) l); return 2; }
        stride[(size_t) l] = (blob[(size_t) l] + 255) / 256 * 256;   // ExpertCache::slot_stride(blob, 0)
    }
    const int64_t cap0 = std::atoll(argv[3]), room1 = std::atoll(argv[4]), split = 24;
    const std::string mode = "half";
    const auto t0 = std::chrono::steady_clock::now();
    const TD::BStar bs = TD::bstar(P, split, nl, mode, 0.5, stride, cap0, room1);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("bstar %lld sel0 %lld sel1 %lld s0 %lld s1 %lld n1 %lld hi %lld steps %lld sec %.3f\n", (long long) bs.at.b,
                (long long) bs.at.sel0, (long long) bs.at.sel1, (long long) bs.at.s0, (long long) bs.at.s1, (long long) bs.at.n1,
                (long long) bs.hi, (long long) bs.steps, sec);
    for (int i = 5; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rows") == 0 && i + 2 < argc) {
            const int64_t lo = std::atoll(argv[i + 1]), hi = std::atoll(argv[i + 2]);
            for (int64_t b = lo; b < hi; ++b) {
                const TD::Facts f = TD::facts(P, split, nl, mode, 0.5, stride, cap0, room1, b);
                std::printf("row %lld %lld %lld %lld %lld %lld\n", (long long) b, (long long) f.sel0, (long long) f.sel1,
                            (long long) f.s0, (long long) f.s1, (long long) f.n1);
            }
            i += 2;
        } else if (std::strcmp(argv[i], "--brute") == 0) {
            int64_t above = 0;
            for (int64_t b = bs.hi + 1; b <= (int64_t) P.size(); ++b) above += TD::facts(P, split, nl, mode, 0.5, stride, cap0, room1, b).ok();
            int64_t between = 0;   // the scan's own claim: nothing in (b*, hi] is feasible
            for (int64_t b = bs.at.b + 1; b <= bs.hi; ++b) between += TD::facts(P, split, nl, mode, 0.5, stride, cap0, room1, b).ok();
            std::printf("brute feasible above hi %lld (of %lld budgets), in (b*, hi] %lld\n", (long long) above,
                        (long long) ((int64_t) P.size() - bs.hi), (long long) between);
            if (above || between) ++fails;
        }
    }
    return fails ? 1 : 0;
}
