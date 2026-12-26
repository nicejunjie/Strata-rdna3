// src/core/kv_turns_test.cpp - [claude 12-23] the pool's turns under random traffic (CPU): runs never shared, the host pool never over, nobody stands
// still for long, everybody ends.  One step = one window of 20 ms.
#include "strata/core/kv_turns.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

using strata::core::KvTurns;
static int g_bad = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++g_bad <= 10) { std::printf("FAIL %s: ", #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

struct Req { int64_t cells, end, max; double came, last; double worst = 0; bool small = true; };

static void sim(uint32_t seed, int64_t total, int64_t host, size_t n, int64_t lanes, double secs, double runaway, double rate, bool print) {
    std::mt19937 r(seed);
    auto u = [&] { return std::uniform_real_distribution<double>(0, 1)(r); };
    KvTurns k;
    k.init(1, total, host, n, seed % 2 ? seed : 0);   // even seeds: the pool in order, as in the engine, with its end on loan to prompt reads
    double loan_end = -1;
    int64_t loans = 0, clears = 0;
    k.lanes = lanes;
    std::vector<Req> q, on(n);
    const double dt = 0.02;
    double t = 0, small_wait = 0, small_frozen = 0, big_frozen = 0;
    int64_t done = 0, asked = 0, lost = 0;
    std::vector<double> moved(n, -1);
    for (; t < secs || !q.empty() || k.admitted() > 0; t += dt) {
        if (t > secs + 40000) { CHECK(false, "seed %u: stuck, %zu queued, %lld in", seed, q.size(), (long long) k.admitted()); break; }
        if (t < secs && u() < rate * dt) {
            Req x{};
            x.cells = 20 + (int64_t) (u() < 0.8 ? u() * 2000 : u() * 30000);
            const bool wild = u() < runaway;
            x.max = std::min<int64_t>(total * 1024, wild ? 65536 : x.cells + 400);
            x.cells = std::min(x.cells, x.max - 10);
            x.end = wild && u() < 0.5 ? x.max - 8 : std::min<int64_t>(x.max - 8, x.cells + (int64_t) (u() * 390));
            x.came = x.last = t;
            q.push_back(x);
            ++asked;
        }
        std::vector<size_t> ev;
        std::vector<KvTurns::Move> mv;
        if (!k.lent.empty() && t >= loan_end) k.lend_back();
        for (size_t j = 0; j < q.size() && k.lent.empty();) {   // (nobody is admitted while a prompt is read)
            size_t b = n;
            for (size_t i = 0; i < n; ++i) if (!k.in(i) && (b == n || k.held(i) < k.held(b))) b = i;
            if (b == n) break;
            if (k.s[b].at == KvTurns::At::idle) k.release(b);
            const int64_t now = KvTurns::runs_for(q[j].cells + 9);
            const int64_t share = total / (k.admitted() + 1);
            if (k.admit(b, now, std::max(now, KvTurns::runs_for(q[j].max + 9) > total ? total : KvTurns::runs_for(q[j].max + 9)), t, t - q[j].came, ev, mv)) {
                on[b] = q[j];
                on[b].last = t;
                on[b].small = now <= share;
                small_wait = std::max(small_wait, on[b].small ? t - on[b].came : 0);
                q.erase(q.begin() + (long) j);
            } else if (t - q[j].came >= k.starve) break;   // an aged one: nobody goes before it
            else ++j;
        }
        if (seed % 2 == 0 && u() < 0.2) {   // a read, or its next part, for up to 0.4 s; the pool's end is made free for it
            const int32_t from = 1 + (int32_t) (total / 2 + (int64_t) (u() * (double) total / 2));
            const bool there = !k.lent.empty() && k.lent_from <= from;
            bool lent = k.lend(from);
            if (!lent) {
                std::vector<int64_t> mem((size_t) total + 2, -1), was;   // what each physical run holds
                std::vector<char> keep(n, 0);
                for (size_t i = 0; i < n; ++i) {
                    keep[i] = u() < 0.2;
                    for (size_t j = 0; j < k.s[i].runs.size(); ++j) mem[(size_t) k.s[i].runs[j]] = (int64_t) (i * 100000 + j);
                }
                std::vector<size_t> gone, moved_s;
                std::vector<KvTurns::Shift> sh;
                const KvTurns before = k;
                if (k.clear_end(from, keep, gone, sh, moved_s)) {
                    ++clears;
                    for (const auto& x : sh) { CHECK(x.from >= from && x.to < from && x.to > 0, "seed %u: a shift %d -> %d", seed, x.from, x.to); mem[(size_t) x.to] = mem[(size_t) x.from]; }
                    for (size_t i = 0; i < n; ++i) {
                        const bool went = std::find(gone.begin(), gone.end(), i) != gone.end();
                        CHECK(!went || (before.s[i].at == KvTurns::At::idle && !keep[i]), "seed %u: a stream that had to stay was dropped", seed);
                        CHECK(went ? k.s[i].runs.empty() : k.s[i].runs.size() == before.s[i].runs.size(), "seed %u: runs of stream %zu", seed, i);
                        const bool m = std::find(moved_s.begin(), moved_s.end(), i) != moved_s.end();
                        CHECK(went || m || k.s[i].runs == before.s[i].runs, "seed %u: a stream moved unsaid", seed);
                        for (size_t j = 0; j < k.s[i].runs.size(); ++j)
                            CHECK(mem[(size_t) k.s[i].runs[j]] == (int64_t) (i * 100000 + j) && k.s[i].runs[j] < from, "seed %u: a moved run holds something else", seed);
                    }
                    lent = k.lend(from);
                    CHECK(lent, "seed %u: cleared, and still no loan", seed);
                } else CHECK(k.free_runs == before.free_runs && gone.empty() && sh.empty(), "seed %u: a refusal changed something", seed);
            }
            if (lent && loan_end <= t && !there) { loan_end = t + 0.4 * u(); ++loans; }
        }
        std::vector<int64_t> need(n, 0);
        for (size_t i = 0; i < n; ++i) if (k.in(i)) need[i] = KvTurns::runs_for(on[i].cells + 9);
        int64_t peak = 0, out = k.host_used();   // while the bytes move: a parked state holds its host room until it is back in VRAM
        k.step(need, t, ev, mv);
        for (const auto& m : mv) if (m.park) out += need[m.s];
        peak = out;
        CHECK(peak <= std::max(host, (int64_t) 0), "seed %u: host pool over while moving: %lld of %lld", seed, (long long) peak, (long long) host);
        // [claude 12-24] a move whose copy failed: its stream ends (the engine's kvp_moves, then kvp_sync), parked or back, and every other one
        // goes on: the checks below are the same with and without
        if (seed % 3 == 0)
            for (const auto& m : mv)
                if (k.in(m.s) && u() < 0.05) { k.idle(m.s, t); k.release(m.s); need[m.s] = 0; ++done; ++lost; }
        std::set<int32_t> seen(k.free_runs.begin(), k.free_runs.end());
        seen.insert(k.lent.begin(), k.lent.end());
        size_t cnt = k.free_runs.size() + k.lent.size();
        for (size_t i = 0; i < n; ++i) { cnt += k.s[i].runs.size(); seen.insert(k.s[i].runs.begin(), k.s[i].runs.end()); }
        CHECK(cnt == (size_t) total && seen.size() == cnt, "seed %u t %.2f: runs lost or shared (%zu, %zu)", seed, t, cnt, seen.size());
        CHECK(k.live() <= lanes, "seed %u: %lld live, %lld places", seed, (long long) k.live(), (long long) lanes);
        CHECK(k.host_used() <= host, "seed %u: host pool over: %lld of %lld", seed, (long long) k.host_used(), (long long) host);
        for (size_t i = 0; i < n; ++i) {
            if (k.s[i].at == KvTurns::At::live) {
                CHECK(k.held(i) >= std::min(need[i], k.s[i].max), "seed %u: a live stream without its runs", seed);
                const double w = t - on[i].last;
                (KvTurns::runs_for(on[i].cells) <= total / (int64_t) n ? small_frozen : big_frozen) =
                    std::max(KvTurns::runs_for(on[i].cells) <= total / (int64_t) n ? small_frozen : big_frozen, w);
                on[i].last = t;
                on[i].cells += 4;
                if (on[i].cells >= on[i].end) { k.idle(i, t); ++done; }
            }
        }
    }
    CHECK(seed % 2 || total < 16 || loans > 0, "seed %u: the pool's end was never lent", seed);
    if (print) std::printf("  the end was made free %lld times\n", (long long) clears);
    CHECK(done == asked, "seed %u: %lld of %lld ended", seed, (long long) done, (long long) asked);
    // a small stream stands still for one turn of each stream that starved, at most; a big one until all the others above their share had theirs
    CHECK(small_frozen <= k.starve + 2.0 * (double) n / (double) lanes * (k.quantum + 0.1), "seed %u: a small stream stood still %.1f s", seed, small_frozen);
    CHECK(big_frozen <= k.starve + 2.0 * (double) n * (k.quantum + 0.1), "seed %u: a big stream stood still %.1f s", seed, big_frozen);
    if (print) std::printf("seed %u total %lld n %zu: %lld done, %lld lost to a failed copy, frozen small %.2f s big %.2f s, small waited %.1f s for a seat, parks %lld, evictions %lld, %.0f s\n", seed,
                           (long long) total, n, (long long) done, (long long) lost, small_frozen, big_frozen, small_wait, (long long) k.parks, (long long) k.evictions, t);
}

static void fixed_cases() {
    std::vector<size_t> ev; std::vector<KvTurns::Move> mv;
    {   // three streams of 40 runs, 64 + 64: only two may be promised a place
        KvTurns k; k.init(0, 64, 64, 4);
        CHECK(k.admit(0, 1, 40, 0, 0, ev, mv), "first of 40"); 
        CHECK(!k.admit(1, 1, 40, 0, 99, ev, mv), "80 runs fit neither 64 nor 64");
        k.host = 80; CHECK(k.admit(1, 1, 40, 0, 0, ev, mv) && !k.admit(2, 1, 40, 0, 99, ev, mv), "host 80: two of 40, not three");
        std::vector<int64_t> need{40, 40, 0, 0}; int64_t ran[2] = {0, 0};
        for (double t = 0; t < 60; t += 0.02) { mv.clear(); k.step(need, t, ev, mv); for (int i = 0; i < 2; ++i) ran[i] += k.s[(size_t) i].at == KvTurns::At::live && k.held((size_t) i) == 40; }
        CHECK(ran[0] > 1000 && ran[1] > 1000, "two streams that exclude each other take turns: %lld and %lld windows", (long long) ran[0], (long long) ran[1]);
        CHECK(k.parks <= 32, "... of a full quantum: %lld parks in 60 s", (long long) k.parks);
    }
    {   // small streams that come and come: the big one is brought in all the same
        KvTurns k; k.init(0, 72, 2000, 16);
        CHECK(k.admit(0, 60, 65, 0, 0, ev, mv), "the big one");
        std::vector<int64_t> need(16, 4); need[0] = 64; double last = 0, worst = 0; int64_t big = 0;
        for (double t = 0.02; t < 120; t += 0.02) {
            for (size_t i = 1; i < 16; ++i) { if (k.in(i) && ((int64_t) (t * 50) + (int64_t) i * 31) % 500 == 0) k.release(i); if (!k.in(i)) (void) k.admit(i, 4, 4, t, 0, ev, mv); }
            mv.clear(); k.step(need, t, ev, mv);
            if (k.s[0].at == KvTurns::At::live) { ++big; last = t; } worst = std::max(worst, t - last);
        }
        CHECK(big > 500 && worst <= k.starve + 3 * k.quantum, "the big stream ran %lld windows, stood still %.1f s", (long long) big, worst);
    }
    {   // a prompt being read is never parked
        KvTurns k; k.init(0, 10, 100, 3);
        CHECK(k.admit(0, 8, 9, 0, 0, ev, mv), "a"); k.s[0].busy = true;
        CHECK(!k.admit(1, 4, 4, 50, 50, ev, mv) && k.s[0].at == KvTurns::At::live, "its runs were taken while it was read");
        k.s[0].busy = false; CHECK(k.admit(1, 4, 4, 50, 50, ev, mv) && k.s[0].at == KvTurns::At::parked, "after it: they are");
    }
}

// [claude 12-24] the pool's end on loan: only when it is free and nobody can need it; never handed out meanwhile; whole again after
static int lend_checks() {
    using strata::core::KvTurns;
    int bad = 0;
    auto ck = [&](bool ok, const char* w) { if (!ok) { std::fprintf(stderr, "lend: %s\n", w); ++bad; } };
    std::vector<size_t> ev; std::vector<KvTurns::Move> mv;
    KvTurns k; k.init(1, 100, 100, 4);
    ck(k.admit(0, 3, 30, 0, 0, ev, mv), "admit 0");
    ck(k.lend(71), "free end"); ck(k.lent.size() == 30, "30 runs"); ck(k.lend(71), "again: the same loan");
    k.step({30, 0, 0, 0}, 1, ev, mv);
    ck(k.held(0) == 30, "grows beside the loan");
    for (const int32_t r : k.s[0].runs) ck(r < 71, "a lent run was handed out");
    ck(k.loan_fits(), "room beside the loan");
    {   KvTurns z = k; z.free_runs.resize(0); z.s[0].max = 40; ck(!z.loan_fits(), "a stream short of room ends the loan"); }
    k.lend_back(); ck(k.free_runs.size() == 70 && k.lent.empty(), "all back");
    ck(k.admit(1, 5, 60, 2, 0, ev, mv), "admit 1");
    ck(k.reserved() <= k.host, "the host pool takes both"); ck(k.lend(71) && k.free_runs.size() == 35, "two runs each are enough then"); k.lend_back();
    k.host = 80; ck(!k.lend(71), "stream 1 may still need it"); ck(k.lent.empty() && k.free_runs.size() == 65, "a refusal changes nothing"); k.host = 100;
    k.step({30, 60, 0, 0}, 3, ev, mv); k.idle(0, 4); k.release(0);
    ck(!k.lend(71), "stream 1 is in it");
    {   KvTurns z = k; std::vector<size_t> g, m; std::vector<KvTurns::Shift> sh;
        const size_t inside = (size_t) std::count_if(z.s[1].runs.begin(), z.s[1].runs.end(), [](int32_t r) { return r >= 71; });
        ck(inside > 0 && z.clear_end(71, {}, g, sh, m) && sh.size() == inside && g.empty() && m.size() == 1 && z.lend(71), "it moves down"); }
    k.release(1); ck(k.lend(71), "free again"); ck(k.lend(41) && k.lent.size() == 60, "made longer"); ck(k.lend(90) && k.lent.size() == 60, "a shorter one fits in it");
    k.lend_back(); ck(k.free_runs.size() == 100, "whole");
    return bad;
}

int main(int argc, char** argv) {
    if (lend_checks() != 0) return 1;
    fixed_cases();
    const int seeds = argc > 1 ? std::atoi(argv[1]) : 40;
    for (int i = 1; i <= seeds; ++i) {
        sim((uint32_t) i, 71, 64 * 65, 64, 16, 120, 0.05, 1.5, i <= 3);         // the pool of the round that froze
        sim((uint32_t) i + 1000, 256, 64 * 65, 64, 16, 120, 0.2, 1.5, i <= 3);  // a large pool, many without a limit
        sim((uint32_t) i + 2000, 66, 130, 8, 8, 60, 0.3, 1.0, i <= 3);         // little host RAM: requests queue, nothing else
        sim((uint32_t) i + 3000, 71, 0, 16, 16, 60, 0.0, 0.5, i <= 1);          // no host pool: nothing may be parked
    }
    std::printf("%s (%d failures)\n", g_bad ? "FAIL" : "kv_turns: all ok", g_bad);
    return g_bad != 0;
}
