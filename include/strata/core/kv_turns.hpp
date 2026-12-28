// include/strata/core/kv_turns.hpp - [claude 12-23] who holds the shared K/V pool, and whose turn it is (host only, header only, no clock of its own).
//
// Replaces the banker's rule of kv_runs.hpp: that one promises that every stream ends, not when, so one reply without a length limit froze all others
// for minutes (docs: MULTISTREAM.md B7).  Here a stream takes runs as it needs them, and when none is free the stream furthest above its fair share is
// PARKED: its exact state moves to host RAM at a window boundary, and it comes back in turn.  The ledger only decides; the caller moves the bytes.
//   - admitted: the declared maxima of all streams fit the VRAM pool, or fit the host pool (then everybody can be out at once, whoever is to run).
//     (VRAM + host together is not enough: 64 + 64 runs, three streams of 40 - none can change places.)
//   - a stream within its fair share (pool / admitted streams) gives way only to one that has been out for `starve` seconds, and then for one turn.
//   - the places in the decode windows (`lanes`) are shared the same way: more streams than places may be admitted, and when all places are taken a
//     stream that waited a turn gets the place of the one that has had it longest.
//   - nobody new goes in while a stream that has been out for `starve` seconds still waits.
//   - a parked stream comes back when there is room, else after a turn `quantum`, for streams above their share that have had theirs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::core {

struct KvTurns {
    static constexpr int64_t kRunCells = 1024;
    enum class At : uint8_t { none, idle, live, parked };   ///< idle: a finished conversation, its runs are free for the taking
    struct Stream {
        std::vector<int32_t> runs;   ///< logical run -> physical run (none while parked)
        At at = At::none;
        int64_t max = 0, out = 0;    ///< declared maximum; runs its parked state has
        double since = 0;            ///< live: its turn began; parked: went out; idle: ended
        int64_t order = 0;
        bool busy = false;           ///< live, but its prompt is being read or its bytes are on their way: never parked, the caller sets and clears it
    };
    struct Move { bool park; size_t s; std::vector<int32_t> runs; };   ///< to be done in this order: park (bytes out of `runs`, others have them next), or resume (into `runs`)

    int64_t total = 0, host = 0;
    int64_t reach = 0;               ///< [claude 12-27] runs the pool can be given (resize); a request may declare that many.  0: `total` is all there is
    int64_t lanes = 0;               ///< streams that may be live at once
    double quantum = 2.0, starve = 10.0;
    double run_copy = 0.0;           ///< seconds to move one run out or in (measured by the caller): a turn is at least 10 round trips long
    std::vector<int32_t> free_runs;
    std::vector<Stream> s;
    bool shuffled = false;
    int32_t lent_from = 0;
    int64_t tick = 0, evictions = 0, parks = 0;

    int64_t lend_n[5] = {};          ///< loans: made; refused: a stream is parked, an ended / a running one sits there, the running ones may still need it
    std::vector<int32_t> lent;       ///< [claude 12-24] runs out on loan (lend): no stream's

    /// What a running stream may need while a prompt is read: two runs (2,048 tokens) at most, whatever maximum it declared.  A read takes seconds; should one
    /// need more after all, step() parks a stream, as it does whenever the pool is full.  Where the host pool could not take everybody, no stream may have
    /// to go out for a loan: its whole maximum then.
    int64_t growth(const Stream& x) const { return std::min<int64_t>(reserved() <= host ? 2 : x.max, std::max<int64_t>(0, x.max - (int64_t) x.runs.size())); }
    /// Every run from `from` on, for as long as a prompt is read, if all are free and the running streams keep room to grow (growth).
    /// A loan that is out already is made longer when `from` is lower; a refusal leaves it as it was.
    bool lend(int32_t from) {
        if (!lent.empty() && lent_from <= from) { ++lend_n[0]; return true; }
        for (const std::vector<int32_t>* v : {&staged, &next_own, &next_staged}) for (const int32_t r : *v) if (r >= from) { ++lend_n[3]; return false; }
        int64_t tail = (int64_t) lent.size(), more = 0;
        const int64_t all = (int64_t) (free_runs.size() + lent.size());
        for (const Stream& x : s) {
            if (x.at == At::parked) { ++lend_n[1]; return false; }
            if (x.at == At::live) more += growth(x);
            for (const int32_t r : x.runs) if (r >= from) { ++lend_n[x.at == At::idle ? 2 : 3]; return false; }
        }
        for (const int32_t r : free_runs) tail += r >= from;
        if (tail == 0 || all - tail < more) { ++lend_n[4]; return false; }
        ++lend_n[0];
        std::vector<int32_t> rest;
        for (const int32_t r : free_runs) (r >= from ? lent : rest).push_back(r);
        free_runs.swap(rest);
        lent_from = from;
        return true;
    }
    /// A loan that is out may stay for another part of the read: nobody waits outside the pool, and the running streams still have room to grow.
    bool loan_fits() const {
        int64_t more = 0;
        for (const Stream& x : s) {
            if (x.at == At::parked) return false;
            if (x.at == At::live) more += growth(x);
        }
        return (int64_t) free_runs.size() >= more;
    }
    struct Shift { int32_t from, to; };
    /// [claude 12-25] Makes the pool's end free for lend(from): the runs that streams hold there change places with free ones below, and where those do not
    /// suffice the ended conversations that are oldest go (`keep`[k]: not this one).  The caller copies every shift's bytes and writes the tables of `moved`.
    /// false: not possible, nothing changed.
    bool clear_end(int32_t from, const std::vector<char>& keep, std::vector<size_t>& evicted, std::vector<Shift>& shifts, std::vector<size_t>& moved) {
        for (const std::vector<int32_t>* v : {&staged, &next_own, &next_staged}) for (const int32_t r : *v) if (r >= from) return false;   // (the read that would borrow the end is writing there)
        int64_t low = 0, there = 0, more = 0;
        for (const int32_t r : free_runs) low += r < from;
        for (const Stream& x : s) {
            if (x.at == At::parked) return false;
            if (x.at == At::live) more += growth(x);
            for (const int32_t r : x.runs) there += r >= from;
        }
        std::vector<size_t> old;
        for (size_t k = 0; k < s.size(); ++k) if (s[k].at == At::idle && held(k) > 0 && !(k < keep.size() && keep[k])) old.push_back(k);
        std::sort(old.begin(), old.end(), [&](size_t a, size_t b) { return s[a].order < s[b].order; });
        size_t n = 0;
        for (; low < there + more && n < old.size(); ++n)
            for (const int32_t r : s[old[n]].runs) (r >= from ? there : low) += r >= from ? -1 : 1;
        if (low < there + more) return false;
        for (size_t i = 0; i < n; ++i) { release(old[i]); evicted.push_back(old[i]); ++evictions; }
        std::vector<int32_t> below, rest;
        for (const int32_t r : free_runs) (r < from ? below : rest).push_back(r);
        std::sort(below.begin(), below.end(), [](int32_t a, int32_t b) { return a > b; });   // (the lowest is taken first, as in take())
        for (size_t k = 0; k < s.size(); ++k) {
            bool any = false;
            for (int32_t& r : s[k].runs) {
                if (r < from) continue;
                const int32_t to = below.back();
                below.pop_back();
                shifts.push_back({r, to});
                rest.push_back(r);
                r = to;
                any = true;
            }
            if (any) moved.push_back(k);
        }
        free_runs = std::move(rest);
        free_runs.insert(free_runs.end(), below.begin(), below.end());
        return true;
    }
    /// [claude 12-27] The pool gets runs [first + total, first + to) more, or gives those from first + to on back: only when they are free (clear_end), no loan is out.
    bool resize(int32_t first, int64_t to) {
        if (!lent.empty()) return false;
        if (to > total) {
            std::vector<int32_t> more;
            for (int64_t i = to; i-- > total;) more.push_back(first + (int32_t) i);
            free_runs.insert(free_runs.begin(), more.begin(), more.end());   // (the lowest are handed out first)
        } else {
            const int32_t from = first + (int32_t) to;
            if (std::count_if(free_runs.begin(), free_runs.end(), [&](int32_t r) { return r >= from; }) != total - to) return false;
            free_runs.erase(std::remove_if(free_runs.begin(), free_runs.end(), [&](int32_t r) { return r >= from; }), free_runs.end());
        }
        total = to;
        return true;
    }
    /// Runs still missing for `want` more: beyond the free ones and those of ended conversations, the running streams' room to grow kept.
    int64_t short_of(int64_t want) const {
        int64_t have = (int64_t) free_runs.size(), more = 0;
        for (const Stream& x : s) {
            if (x.at == At::idle) have += (int64_t) x.runs.size();
            if (x.at == At::live) more += growth(x);
        }
        return std::max<int64_t>(0, want + more - have);
    }
    void lend_back() { free_runs.insert(free_runs.begin(), lent.begin(), lent.end()); lent.clear(); }

    // [claude 12-27] STAGING (docs/MULTISTREAM-SOLO-POOL.md 14): while a prompt is read on the pair each card needs both K/V heads of every layer.  Its own head
    // goes into the request's runs, the other one into these: any free runs, nobody's, given back when the read ends.  One read at a time.
    std::vector<int32_t> staged;
    /// At least n runs of staging.  Free runs must suffice (admit's `extra` saw to it); else the ended conversations that are oldest go, `keep`[k] never.
    /// false: nothing changed.
    bool stage(int64_t n, const std::vector<char>& keep, std::vector<size_t>& evicted) {
        const int64_t more = n - (int64_t) staged.size();
        if (more <= 0) return true;
        std::vector<size_t> old;
        for (size_t k = 0; k < s.size(); ++k) if (s[k].at == At::idle && held(k) > 0 && !(k < keep.size() && keep[k])) old.push_back(k);
        std::sort(old.begin(), old.end(), [&](size_t a, size_t b) { return s[a].order < s[b].order; });
        int64_t have = (int64_t) free_runs.size();
        size_t go = 0;
        for (; have < more && go < old.size(); ++go) have += held(old[go]);
        if (have < more) return false;
        for (size_t i = 0; i < go; ++i) { release(old[i]); evicted.push_back(old[i]); ++evictions; }
        for (int64_t i = 0; i < more; ++i) staged.push_back(pop_run());
        return true;
    }
    void stage_back() { free_runs.insert(free_runs.begin(), staged.begin(), staged.end()); staged.clear(); }
    /// [claude 12-27] the next prompt, read ahead while the one before is still being read: runs that are nobody's yet, its own and its staging ones.  Free ones only.
    std::vector<int32_t> next_own, next_staged;
    int64_t next_held() const { return (int64_t) (next_own.size() + next_staged.size()); }
    bool next_take(int64_t n) {
        next_back();
        if ((int64_t) free_runs.size() < 2 * n) return false;
        for (int64_t i = 0; i < n; ++i) { next_own.push_back(pop_run()); next_staged.push_back(pop_run()); }
        return true;
    }
    void next_back() {
        for (std::vector<int32_t>* v : {&next_own, &next_staged}) { free_runs.insert(free_runs.begin(), v->begin(), v->end()); v->clear(); }
    }
    /// Its request came and has stream k: what was read ahead becomes the first runs of k and of what is staged for k.  false: k has too few of either
    bool next_becomes(size_t k) {
        if (next_own.empty() || s[k].runs.size() < next_own.size() || staged.size() < next_staged.size()) return false;
        std::swap_ranges(next_own.begin(), next_own.end(), s[k].runs.begin());
        std::swap_ranges(next_staged.begin(), next_staged.end(), staged.begin());
        next_back();
        return true;
    }
    /// Stream `from`'s place, runs and turn become stream `to`'s (what `to` had left is given up): no cell moves.
    void hand_over(size_t from, size_t to) {
        if (from == to) return;
        release(to);
        s[to] = std::move(s[from]);
        s[from] = Stream{};
    }

    // [claude 12-27] THE LANE: runs [lane0, lane0 + lane_n) are also the first cells of the session prompts are read in (one memory, two mappings).  They are
    // ordinary runs, handed out last; for a read their first n are lent to that session (nobody's while it lasts), so what it writes is never a stream's.
    int32_t lane0 = 0;
    int64_t lane_n = 0;
    std::vector<int32_t> lane_lent;
    bool in_lane(int32_t r) const { return r >= lane0 && r < lane0 + (int32_t) lane_n; }
    /// The lane's first n runs for a read: streams' runs there change places with free ones (`shifts`: the caller copies the bytes, then writes the tables of
    /// `moved`).  Free runs must suffice (admit's `extra` saw to it); else the ended conversations that are oldest go, `keep`[k] never.  false: nothing changed.
    bool lane_lend(int64_t n, const std::vector<char>& keep, std::vector<size_t>& evicted, std::vector<Shift>& shifts, std::vector<size_t>& moved) {
        n = std::min(n, lane_n);
        if ((int64_t) lane_lent.size() >= n) return true;
        lane_back();
        std::vector<size_t> old;
        for (size_t k = 0; k < s.size(); ++k) if (s[k].at == At::idle && held(k) > 0 && !(k < keep.size() && keep[k])) old.push_back(k);
        std::sort(old.begin(), old.end(), [&](size_t a, size_t b) { return s[a].order < s[b].order; });
        int64_t have = (int64_t) free_runs.size();
        size_t go = 0;
        for (; have < n && go < old.size(); ++go) have += held(old[go]);
        if (have < n) return false;
        for (size_t i = 0; i < go; ++i) { release(old[i]); evicted.push_back(old[i]); ++evictions; }
        const int32_t end = lane0 + (int32_t) n;
        std::vector<int32_t> rest;
        for (const int32_t r : free_runs) (r >= lane0 && r < end ? lane_lent : rest).push_back(r);
        // where they go: outside the lane first, the lowest first; then the lane's own end, the last first
        std::sort(rest.begin(), rest.end(), [&](int32_t a, int32_t b) { return before(b, a); });
        for (size_t k = 0; k < s.size(); ++k) {
            bool any = false;
            for (int32_t& r : s[k].runs) {
                if (r < lane0 || r >= end) continue;
                shifts.push_back({r, rest.back()});
                lane_lent.push_back(r);
                r = rest.back();
                rest.pop_back();
                any = true;
            }
            if (any) moved.push_back(k);
        }
        free_runs = std::move(rest);
        return true;
    }
    void lane_back() { free_runs.insert(free_runs.begin(), lane_lent.begin(), lane_lent.end()); lane_lent.clear(); }
    /// The order runs are handed out in.
    bool before(int32_t a, int32_t b) const { return in_lane(a) != in_lane(b) ? !in_lane(a) : in_lane(a) ? a > b : a < b; }

    static int64_t runs_for(int64_t cells) { return cells <= 0 ? 0 : (cells + kRunCells - 1) / kRunCells; }
    /// Runs [lane, lane + lane_runs) among them are the lane.
    void init(int32_t first, int64_t n, int64_t host_runs, size_t streams, uint32_t seed = 0, int32_t lane = 0, int64_t lane_runs = 0) {
        total = n;
        lane0 = lane;
        lane_n = lane_runs;
        lane_lent.clear();
        staged.clear();
        host = host_runs;
        lanes = (int64_t) streams;
        free_runs.clear();
        for (int64_t i = n; i-- > 0;) free_runs.push_back(first + (int32_t) i);
        shuffled = seed != 0;
        lent.clear();
        if (seed != 0) std::shuffle(free_runs.begin(), free_runs.end(), std::mt19937(seed));
        s.assign(streams, {});
    }
    double turn_of(size_t i) const { return std::max(quantum, 20.0 * run_copy * (double) std::max(held(i), s[i].out)); }
    int64_t held(size_t i) const { return (int64_t) s[i].runs.size(); }
    bool in(size_t i) const { return s[i].at == At::live || s[i].at == At::parked; }
    int64_t admitted() const { int64_t n = 0; for (size_t k = 0; k < s.size(); ++k) n += in(k); return n; }
    int64_t live() const { int64_t n = 0; for (const Stream& x : s) n += x.at == At::live; return n; }
    int64_t reserved() const { int64_t n = 0; for (size_t k = 0; k < s.size(); ++k) if (in(k)) n += s[k].max; return n; }
    int64_t host_used() const { int64_t n = 0; for (const Stream& x : s) if (x.at == At::parked) n += x.out; return n; }

    /// A new request in stream `i` with `now` runs, at most `max`; it has waited `waited` seconds.  false: not yet, nothing changed.
    /// `extra`: runs that are free besides once it is in (stage or lane_lend, right after this).
    bool admit(size_t i, int64_t now, int64_t max, double t, double waited, std::vector<size_t>& evicted, std::vector<Move>& moves, int64_t extra = 0) {
        now = std::max<int64_t>({now, 1, s[i].at == At::idle ? held(i) : 0});
        max = std::max(max, now);
        if (in(i) || max > std::max(total, reach) || now + extra > total) return false;
        for (const Stream& x : s) if (x.at == At::parked && t - x.since >= starve) return false;
        const int64_t sum = reserved() + max;
        // (while a prompt is read the lane is not the streams': beside others the maxima fit what is left, or host RAM holds whoever goes out)
        if (sum > (admitted() > 0 ? total - std::max(lane_n, std::max(extra, (int64_t) staged.size())) : total) && sum > host) return false;
        const int64_t share = total / (admitted() + 1);
        std::vector<size_t> go;
        if (!room(i, now + extra, share, now <= share || waited >= quantum, now > share && waited >= starve, waited >= quantum, t, go)) return false;
        for (const size_t v : go) park(v, t, moves);
        take(i, now, evicted, extra);
        s[i].at = At::live;
        s[i].max = max;
        s[i].since = t;
        s[i].order = ++tick;
        return true;
    }
    /// Before a window: parked streams whose turn it is come in, then every live stream i gets runs up to need[i] or goes out.
    void step(const std::vector<int64_t>& need, double t, std::vector<size_t>& evicted, std::vector<Move>& moves) {
        std::vector<size_t> by;
        for (size_t k = 0; k < s.size(); ++k) if (s[k].at == At::parked) by.push_back(k);
        std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return s[a].since != s[b].since ? s[a].since < s[b].since : s[a].order < s[b].order; });
        for (const size_t p : by) {
            const int64_t to = std::min(s[p].max, s[p].out + 1), share = total / std::max<int64_t>(1, admitted());   // + 1: it can work through its turn
            const double w = t - s[p].since;
            std::vector<size_t> go;
            if (!room(p, to, share, w >= quantum, w >= starve, w >= quantum, t, go)) {
                if (w >= starve) break;   // nobody slips in before one that has waited that long
                continue;
            }
            for (const size_t v : go) park(v, t, moves);
            take(p, to, evicted);
            s[p].at = At::live;
            s[p].since = t;
            s[p].out = 0;
            moves.push_back({false, p, s[p].runs});
        }
        by.clear();
        for (size_t k = 0; k < s.size(); ++k) if (s[k].at == At::live) by.push_back(k);
        std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return s[a].order < s[b].order; });
        for (const size_t b : by) {
            if (s[b].at != At::live) continue;   // went out for one before it
            const int64_t to = std::min(need[b], s[b].max), share = total / std::max<int64_t>(1, admitted());
            while (to > held(b) && avail(b) < to - held(b)) {
                size_t v = s.size();
                for (int pass = 0; pass < 2 && v == s.size(); ++pass)   // first those that have had their turn
                    for (size_t k = 0; k < s.size(); ++k) {
                        if (s[k].at != At::live || s[k].busy || (k == b ? to : held(k)) <= share || (pass == 0 && t - s[k].since < turn_of(k))) continue;
                        if (v == s.size() || held(k) > held(v)) v = k;
                    }
                if (v == s.size()) v = b;   // (only after a share shrank by an admission in between: it waits its turn like the others)
                park(v, t, moves);
                if (v == b) break;
            }
            if (s[b].at == At::live && to > held(b)) take(b, to, evicted);
        }
    }
    void idle(size_t i, double t) {   ///< it ended: a live one's runs stay until someone needs them
        if (s[i].at == At::parked) { release(i); return; }
        s[i].at = At::idle;
        s[i].max = 0;
        s[i].since = t;
        s[i].order = ++tick;
    }
    void release(size_t i) {
        for (size_t k = s[i].runs.size(); k-- > 0;) free_runs.push_back(s[i].runs[k]);
        s[i] = Stream{};
    }

private:
    int64_t avail(size_t but) const {
        int64_t n = (int64_t) free_runs.size();
        for (size_t k = 0; k < s.size(); ++k) if (k != but && s[k].at == At::idle) n += held(k);
        return n;
    }
    /// Whom to park so that stream `i` can hold `to` runs: `above`: streams above `share` that have had their turn; `anyone`: the others that have too.  false: not enough, `go` is meaningless.
    bool room(size_t i, int64_t to, int64_t share, bool above, bool anyone, bool lane, double t, std::vector<size_t>& go) const {
        int64_t have = avail(i) + held(i);
        if (live() >= lanes) {   // no place free: the one that has had its place longest makes one
            size_t v = s.size();
            for (size_t k = 0; lane && k < s.size(); ++k)
                if (k != i && s[k].at == At::live && !s[k].busy && t - s[k].since >= turn_of(k) &&
                    (v == s.size() || s[k].since < s[v].since || (s[k].since == s[v].since && s[k].order < s[v].order))) v = k;
            if (v == s.size()) return false;
            go.push_back(v);
            have += held(v);
        }
        if (have >= to) return true;
        std::vector<size_t> c;
        for (size_t k = 0; k < s.size(); ++k) {
            if (k == i || s[k].at != At::live || s[k].busy || (!go.empty() && go[0] == k) || t - s[k].since < turn_of(k)) continue;
            if ((above && held(k) > share) || anyone) c.push_back(k);
        }
        std::sort(c.begin(), c.end(), [&](size_t a, size_t b) { return held(a) != held(b) ? held(a) > held(b) : s[a].order < s[b].order; });
        for (const size_t k : c) {
            if (have >= to) break;
            go.push_back(k);
            have += held(k);
        }
        return have >= to;
    }
    void park(size_t i, double t, std::vector<Move>& moves) {
        moves.push_back({true, i, s[i].runs});
        for (size_t k = s[i].runs.size(); k-- > 0;) free_runs.push_back(s[i].runs[k]);
        s[i].out = held(i);
        s[i].runs.clear();
        s[i].at = At::parked;
        s[i].since = t;
        ++parks;
    }
    void take(size_t i, int64_t to, std::vector<size_t>& evicted, int64_t extra = 0) {   // the room is known to be there
        while ((int64_t) free_runs.size() < to - held(i) + extra) {
            size_t v = s.size();
            for (size_t k = 0; k < s.size(); ++k)
                if (k != i && s[k].at == At::idle && held(k) > 0 && (v == s.size() || s[k].order < s[v].order)) v = k;
            if (v == s.size()) return;
            release(v);
            evicted.push_back(v);
            ++evictions;
        }
        while (held(i) < to) s[i].runs.push_back(pop_run());
    }
    int32_t pop_run() {   // the lowest free run (tests with a shuffled pool: the last), so that the pool's end stays free for a loan
        if (!shuffled) std::iter_swap(std::min_element(free_runs.begin(), free_runs.end(), [&](int32_t a, int32_t b) { return before(a, b); }), free_runs.end() - 1);
        const int32_t r = free_runs.back();
        free_runs.pop_back();
        return r;
    }
};

}  // namespace strata::core
