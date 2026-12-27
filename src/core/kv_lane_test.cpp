// [claude 12-27] KvTurns with a lane: random admissions, growth, ends, reads that borrow the lane.  Every run has one owner at all times, a stream's bytes
// follow it through every shift, and what the reader writes into the lent lane never lands in a stream's cells.
#include "strata/core/kv_turns.hpp"
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
using T = strata::core::KvTurns;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "seed %u step %d: %s\n", seed, step, #x); std::exit(1); } } while (0)
// The same with staging (KvTurns::stage) in place of the lane, and a request that starts without a seat (stream N) and is handed one later.
static void staging() {
    long reads = 0, refused = 0, parked = 0, handed = 0;
    for (unsigned seed = 1; seed <= 400; ++seed) {
        std::mt19937 g(seed);
        auto rnd = [&](int64_t a, int64_t b) { return a + (int64_t) (g() % (uint32_t) (b - a + 1)); };
        const int64_t n = rnd(40, 300);
        const size_t N = (size_t) rnd(2, 8), S = N + 1;
        T k;
        const int64_t hosts[3] = {0, n / 4, 4 * n};
        k.init(1, n, hosts[rnd(0, 2)], S, seed % 3 == 0 ? seed : 0);
        std::map<int32_t, long> mem;
        std::vector<std::vector<long>> mine(S), out(S);
        long tag = 0;
        double t = 0;
        int step = 0;
        auto evict = [&](const std::vector<size_t>& ev) { for (size_t v : ev) mine[v].clear(); };
        auto apply = [&](const std::vector<T::Move>& mv) {
            for (const auto& m : mv) {
                if (m.park) { ++parked; for (size_t q = 0; q < std::min(m.runs.size(), mine[m.s].size()); ++q) CHECK(mem[m.runs[q]] == mine[m.s][q]); out[m.s] = mine[m.s]; }
                else for (size_t q = 0; q < out[m.s].size(); ++q) mem[m.runs[q]] = out[m.s][q];
            }
        };
        auto fill = [&](size_t b) { while (mine[b].size() < k.s[b].runs.size()) { mem[k.s[b].runs[mine[b].size()]] = ++tag; mine[b].push_back(tag); } };
        auto check = [&] {
            std::multiset<int32_t> all(k.free_runs.begin(), k.free_runs.end());
            all.insert(k.staged.begin(), k.staged.end());
            for (size_t b = 0; b < S; ++b) {
                all.insert(k.s[b].runs.begin(), k.s[b].runs.end());
                for (size_t q = 0; q < k.s[b].runs.size() && q < mine[b].size(); ++q) CHECK(mem[k.s[b].runs[q]] == mine[b][q]);
            }
            CHECK((int64_t) all.size() == n);
            CHECK(k.host_used() <= k.host);
            int32_t want = 1;
            for (const int32_t r : all) CHECK(r == want++);
        };
        for (step = 0; step < 400; ++step) {
            t += 0.5;
            const size_t b = (size_t) rnd(0, (int64_t) S - 1);
            std::vector<size_t> ev;
            std::vector<T::Move> mv;
            if (!k.in(b)) {
                const int64_t now = rnd(1, n / 2), had = k.held(b), L = std::max(now, had);
                if (k.admit(b, now, now + rnd(0, 20), t, (double) rnd(0, 15), ev, mv, L)) {
                    evict(ev);
                    apply(mv);
                    if (had == 0) mine[b].clear();
                    ev.clear();
                    CHECK(k.stage(L, std::vector<char>(S, 1), ev) && ev.empty() && (int64_t) k.staged.size() == L);   // `extra` made the room
                    ++reads;
                    for (const int32_t r : k.staged) mem[r] = -1;
                    std::vector<int64_t> need(S, 0);
                    for (size_t x = 0; x < S; ++x) { k.s[x].busy = x == b; if (k.s[x].at == T::At::live) need[x] = k.held(x) + (x != b && rnd(0, 1)); }
                    mv.clear();
                    k.step(need, t, ev, mv);
                    evict(ev);
                    apply(mv);
                    for (size_t x = 0; x < S; ++x) if (k.s[x].at == T::At::live) fill(x);
                    check();
                    k.stage_back();
                } else ++refused;
            } else if (b == N && k.s[b].at == T::At::live && rnd(0, 1) == 0) {
                size_t to = N;
                for (size_t x = 0; x < N; ++x) if (!k.in(x)) to = x;
                if (to < N) { const std::vector<int32_t> r = k.s[N].runs; k.hand_over(N, to); CHECK(k.s[to].runs == r && k.held(N) == 0); mine[to] = std::move(mine[N]); mine[N].clear(); ++handed; }
            } else if (rnd(0, 2) == 0) {
                if (k.s[b].at == T::At::parked) mine[b].clear();
                k.idle(b, t);
            } else {
                std::vector<int64_t> need(S, 0);
                for (size_t x = 0; x < S; ++x) { k.s[x].busy = false; if (k.s[x].at == T::At::live) need[x] = k.held(x) + rnd(0, 1); }
                k.step(need, t, ev, mv);
                evict(ev);
                apply(mv);
                for (size_t x = 0; x < S; ++x) if (k.s[x].at == T::At::live) fill(x);
            }
            check();
        }
    }
    std::printf("kv_staging: ok (%ld reads, %ld handed over, %ld parked, %ld refused)\n", reads, handed, parked, refused);
}
int main() {
    staging();
    long lends = 0, shifted = 0, refused = 0, parked = 0;
    for (unsigned seed = 1; seed <= 400; ++seed) {
        std::mt19937 g(seed);
        auto rnd = [&](int64_t a, int64_t b) { return a + (int64_t) (g() % (uint32_t) (b - a + 1)); };
        const int64_t n = rnd(40, 300), lane = std::min<int64_t>(n / 2, 8 * rnd(1, 8));
        const size_t N = (size_t) rnd(2, 8);
        T k;
        const int64_t hosts[3] = {0, n / 4, 4 * n};
        k.init(1, n, hosts[rnd(0, 2)], N, seed % 3 == 0 ? seed : 0, 8, lane);
        std::map<int32_t, long> mem;                     // physical run -> what is in it
        std::vector<std::vector<long>> mine(N), out(N);  // what each stream wrote, by logical run
        long tag = 0;
        double t = 0;
        int step = 0;
        auto evict = [&](const std::vector<size_t>& ev) { for (size_t v : ev) mine[v].clear(); };
        auto apply = [&](const std::vector<T::Move>& mv) {
            for (const auto& m : mv) {
                if (m.park) { ++parked; for (size_t q = 0; q < std::min(m.runs.size(), mine[m.s].size()); ++q) CHECK(mem[m.runs[q]] == mine[m.s][q]);   /* (a run it got in this very step is empty) */ out[m.s] = mine[m.s]; }
                else for (size_t q = 0; q < out[m.s].size(); ++q) mem[m.runs[q]] = out[m.s][q];
            }
        };
        auto fill = [&](size_t b) { while (mine[b].size() < k.s[b].runs.size()) { mem[k.s[b].runs[mine[b].size()]] = ++tag; mine[b].push_back(tag); } };
        auto check = [&] {
            std::multiset<int32_t> all(k.free_runs.begin(), k.free_runs.end());
            all.insert(k.lent.begin(), k.lent.end());
            all.insert(k.lane_lent.begin(), k.lane_lent.end());
            for (size_t b = 0; b < N; ++b) {
                all.insert(k.s[b].runs.begin(), k.s[b].runs.end());
                for (size_t q = 0; q < k.s[b].runs.size() && q < mine[b].size(); ++q) CHECK(mem[k.s[b].runs[q]] == mine[b][q]);
            }
            CHECK((int64_t) all.size() == n);
            CHECK(k.host_used() <= k.host);   // whoever goes out has room in host RAM, also while a read holds the lane
            int32_t want = 1;
            for (const int32_t r : all) CHECK(r == want++);
        };
        for (step = 0; step < 400; ++step) {
            t += 0.5;
            const size_t b = (size_t) rnd(0, (int64_t) N - 1);
            std::vector<size_t> ev, moved;
            std::vector<T::Move> mv;
            std::vector<T::Shift> sh;
            if (!k.in(b)) {
                const int64_t now = rnd(1, n / 2), L = std::min(lane, (now + 7) / 8 * 8), had = k.held(b);
                if (k.admit(b, now, now + rnd(0, 20), t, (double) rnd(0, 15), ev, mv, L)) {
                    evict(ev);
                    apply(mv);
                    if (had == 0) mine[b].clear();
                    ev.clear();
                    std::vector<char> keep(N, 1);       // nobody has to go: `extra` made the room
                    CHECK(k.lane_lend(L, keep, ev, sh, moved) && ev.empty());
                    ++lends;
                    shifted += (long) sh.size();
                    std::vector<long> hold;
                    for (const auto& x : sh) hold.push_back(mem[x.from]);
                    for (size_t i = 0; i < sh.size(); ++i) mem[sh[i].to] = hold[i];
                    check();
                    for (int64_t r = 0; r < L; ++r) mem[k.lane0 + (int32_t) r] = -1;   // the reader writes the whole of it
                    // windows run beside the read
                    std::vector<int64_t> need(N, 0);
                    for (size_t x = 0; x < N; ++x) { k.s[x].busy = x == b; if (k.s[x].at == T::At::live) need[x] = k.held(x) + (x != b && rnd(0, 1)); }
                    std::vector<size_t> e2;
                    std::vector<T::Move> m2;
                    k.step(need, t, e2, m2);
                    evict(e2);
                    apply(m2);
                    for (size_t x = 0; x < N; ++x) if (k.s[x].at == T::At::live) fill(x);
                    check();
                    k.lane_back();
                } else ++refused;
            } else if (rnd(0, 2) == 0) {
                if (k.s[b].at == T::At::parked) mine[b].clear();
                k.idle(b, t);
            } else {
                std::vector<int64_t> need(N, 0);
                for (size_t x = 0; x < N; ++x) { k.s[x].busy = false; if (k.s[x].at == T::At::live) need[x] = k.held(x) + rnd(0, 1); }
                k.step(need, t, ev, mv);
                evict(ev);
                apply(mv);
                for (size_t x = 0; x < N; ++x) if (k.s[x].at == T::At::live) fill(x);
            }
            check();
        }
    }
    std::printf("kv_lane: ok (%ld loans, %ld runs shifted, %ld parked, %ld refused)\n", lends, shifted, parked, refused);
}
