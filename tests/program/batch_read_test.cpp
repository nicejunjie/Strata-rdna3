// batch_read.hpp: the pieces of a --batch prompt read, where the concurrent read runs (synthetic: no model, no GPU).
#include "strata/program/batch_read.hpp"

#include <cstdio>
#include <cstring>
#include <iterator>

using strata::program::batch_read_piece;
using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
using strata::program::piped_decode_budget_ms;
using strata::program::piped_read_lead_in;
using strata::program::piped_read_piece;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    strata::program::DecodePace pace;
    CHECK(pace.ceiling(65536) == 125);  // no observations yet
    pace.observe(0, 100);
    pace.observe(16384, 0);
    CHECK(pace.ms_per_token == 0);
    pace.observe(16384, 2048);
    CHECK(pace.ceiling(4096) == 256);
    CHECK(pace.ceiling(65536) == 4000);
    CHECK(pace.budget(65536, 16384, 0.5, 500, 500, 0) == 125);
    CHECK(pace.budget(65536, 16384, 0.5, 500, 500, 150) == 150);  // stalled
    CHECK(pace.budget(65536, 16384, 0.5, 500, 0, 150) == 150);  // done
    CHECK(pace.budget(65536, 16384, 0.5, 500, 480, 200) == 4000);  // hits cap
    // At the boundary, finish before the read even when only the last window remains.
    CHECK(pace.budget(65536, 16384, 0.5, 500, 450, 200) == 2000);
    CHECK(pace.budget(65536, 16384, 0.5, 500, 5, 1980) == 2000);
    // A smaller read can fit a reply through one regular decode interval.
    CHECK(pace.budget(24576, 16384, 0.5, 100, 80, 200) == 1000);
    CHECK(pace.budget(24576, 16384, 0.5, 100, 84, 200) == 482);  // 1250 - 768
    // A long reply with a short tail should still leave time for prefill.
    CHECK(pace.budget(65536, 16384, 0.5, 500, 100, 2400) == 2400);
    CHECK(pace.budget(65536, 16384, 0.5, 500, 475, 200) == 3232);
    CHECK(pace.budget(24576, 16384, 1.0, 100, 90, 200) == 1536);  // cap wins
    CHECK(pace.budget(65536, 16384, 0, 500, 450, 200) == 2000);  // no interleave
    CHECK(pace.budget(16384, 16384, 0.5, 100, 50, 200) == 400);  // single piece
    CHECK(pace.budget(65536, 16384, 0.5, 500, 495, 200) == 200);  // long reply
    CHECK(pace.budget(65536, 16384, 0.5, 500, 400, 4010) == 4010);  // no more steps
    pace.observe(16384, 4096);
    CHECK(pace.ceiling(4096) == 320);  // moving average

    // A zero budget, a short read or an idle card must not trigger a window.
    int t = 0;
    auto clock_ms = [&] { return t; };
    auto active = [] { return true; };
    auto idle = [] { return false; };
    auto advance = [&] { t += 30; return true; };
    strata::program::DecodeFirst lead{0};
    CHECK(lead.before_read(4096, active, advance, clock_ms));
    lead.milliseconds = 100;
    CHECK(lead.before_read(4095, active, advance, clock_ms));
    CHECK(lead.before_read(4096, idle, advance, clock_ms));
    CHECK(t == 0);
    CHECK(lead.before_read(4096, active, advance, clock_ms));
    CHECK(t == 120);  // finish the window crossing the deadline
    CHECK(lead.before_read(8192, active, advance, clock_ms));
    CHECK(t == 120);  // no second allowance for another segment
    lead.milliseconds = 1000;
    CHECK(lead.before_read(8192, [&] { return t < 150; }, advance, clock_ms));
    CHECK(t == 150);
    lead.milliseconds = 1000;
    CHECK(!lead.before_read(8192, active, [] { return false; }, clock_ms));

    // no --batch, or the pipelined groups: one run
    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);
    using strata::program::interactive_piece;
    CHECK(interactive_piece(16384, 0, 65536, true, true) == 16384);
    CHECK(interactive_piece(16384, 4096, 65536, true, false) == 4096);
    CHECK(interactive_piece(16384, 4096, 61440, false, false) == 16384);
    CHECK(interactive_piece(16384, 4096, 61440, false, true) == 4096);
    CHECK(interactive_piece(16384, 4096, 16384, true, false) == 16384);
    CHECK(interactive_piece(2048, 4096, 8192, true, true) == 2048);
    // one GPU: a chunk per piece, whether or not a slot decodes (the yield point is the chunk boundary)
    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 2048);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2048);
    // layer split with slots decoding: a chunk per piece as before
    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);
    // layer split, nobody decoding: pieces of 8 chunks - the BYIELD of a shorter request can be taken (it was one run)
    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);
    // STRATA_BATCH_YIELD_CHUNKS=0 keeps the old single run
    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);
    // a degenerate chunk never gives a zero piece
    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 1);
    // a piece is always a multiple of the chunk
    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);
    using strata::program::stable_misses;
    int32_t slots[] = {0, -1, 1, -1};
    auto in_ram = [](int64_t layer, int64_t expert) { return layer < 2 && expert == 1; };
    CHECK(stable_misses(slots, 4, 2, 2, in_ram));
    CHECK(!stable_misses(slots, 3, 2, 2, in_ram));
    CHECK(!stable_misses(nullptr, 4, 2, 2, in_ram));
    CHECK(!stable_misses(slots, 4, 2, 0, in_ram));
    slots[2] = -1;
    CHECK(!stable_misses(slots, 4, 2, 2, in_ram));
    using strata::program::uncovered_decode_ms;
    CHECK(uncovered_decode_ms(0.5, 600, 0) == 300);
    CHECK(uncovered_decode_ms(0.5, 600, 210) == 90);
    CHECK(uncovered_decode_ms(0.5, 600, 650) == 0);
    CHECK(uncovered_decode_ms(0, 600, 0) == 0);

    // concurrent_read_off (STRATA_PIPED_CONCURRENT): runs with nothing set; each setting alone keeps it off, named
    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));   // a reason of its own
    }
    CHECK(same(named[0], "STRATA_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));
    // with several, the first in the struct's order is named
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }
    // piped_read_piece (#1906): off -> one run; whole chunks, at least one, at most 32
    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);      // rounded down to whole chunks
    CHECK(piped_read_piece(4096, 8192) == 8192);        // never below one chunk
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);             // chunk 0 guarded as 1 (and the cap applies)
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);   // the header's rule
    // piped_decode_budget_ms: share x piece, capped, floored; negatives are 0
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);   // no cap
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);
    // piped_read_lead_in: on, beside decoding slots, within 1000 ms + the budget of the previous piecewise read's end
    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
