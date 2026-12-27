// [claude 12-27] kv_ram_seat.hpp: every key row a table names lies inside a run the seat owns, once; the stretches against a plain page map.
#include "strata/core/kv_ram_seat.hpp"
#include <cstdio>
#include <random>
#include <set>
using namespace strata::core;
int main() {
    int bad = 0;
    const int64_t pages = 1 << 20, unit = 256;
    const uint64_t G = 2u << 20, per[5] = {1024, 1024, 32, 32, 512};
    uint64_t off[5], at = 0;
    for (int a = 0; a < 5; ++a) { off[a] = at; at += (per[a] * (uint64_t) pages + G - 1) / G * G; }
    KvKeyRuns k;
    bad += !k.set(unit, off[0], per[0], off[1], per[1], off[4], per[4]) || k.rows() != 1280 || k.runs_for(262144) != 205 || k.runs_for(1280) != 1 || k.runs_for(1281) != 2;
    std::mt19937 rng(3);
    std::vector<int32_t> runs;
    { std::set<int32_t> s; while (s.size() < 205) s.insert((int32_t) (rng() % (pages / unit))); runs.assign(s.begin(), s.end()); std::shuffle(runs.begin(), runs.end(), rng); }
    std::vector<int32_t> t(262144);
    bad += !k.fill(runs, 0, 262144, t.data()) || k.fill(runs, 0, 205 * 1280 + 1, t.data());
    std::set<int32_t> own(runs.begin(), runs.end()), seen;
    for (size_t q = 0; q < t.size(); ++q) {
        const uint64_t b = (uint64_t) t[q] * 512;   // from the K array on
        bad += !seen.insert(t[q]).second || (q % 8 != 0 && t[q] != t[q - 1] + 1);
        int in = 0;
        for (const int a : {0, 1, 4}) if (b >= off[a] && b + 512 <= off[a] + per[a] * (uint64_t) pages) { ++in; bad += own.count((int32_t) ((b - off[a]) / (per[a] * unit))) == 0; }
        bad += in != 1;
    }
    KvKeyRuns no;
    bad += no.set(unit, 0, 1024, 100, 1024, G, 512) || no.set(3, 0, 1024, G, 1024, 2 * G, 512);
    KvStretches st(4096);
    std::vector<int> map(4096, -1);
    std::vector<std::pair<int64_t, int64_t>> live;
    for (int i = 0; i < 20000; ++i) {
        if (rng() % 2) {
            const int64_t n = 1 + (int64_t) (rng() % 900), l = st.largest(), a = st.take(n);
            bad += (a >= 0) != (n <= l);
            if (a >= 0) { for (int64_t x = a; x < a + n; ++x) { bad += map[(size_t) x] != -1; map[(size_t) x] = i; } live.push_back({a, n}); }
        } else if (!live.empty()) {
            const size_t j = rng() % live.size();
            const auto [a, n] = live[j];
            bad += !st.give(a, n) || st.give(a, n);
            for (int64_t x = a; x < a + n; ++x) map[(size_t) x] = -1;
            live.erase(live.begin() + (long) j);
        }
        int64_t f = 0, h = 0;
        for (const int m : map) f += m == -1;
        for (const auto& x : st.holes) h += x.n;
        bad += f != h;
    }
    for (const auto& [a, n] : live) bad += !st.give(a, n);
    bad += st.holes.size() != 1 || st.largest() != 4096;
    std::printf("kv_ram_seat_test: %s (%d)\n", bad == 0 ? "ok" : "FAILED", bad);
    return bad != 0;
}
