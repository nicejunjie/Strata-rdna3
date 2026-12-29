// [claude 12-28] the SSD store of parked conversations: every payload comes back bit for bit, from RAM, while it is written, and from the file;
// RAM stays under the budget; a full file drops the oldest; damaged bytes are refused; the file has no name.   conversation_spill_test [DIR]
#include "strata/core/conversation_spill.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>

using namespace strata::core;
namespace {
int checks = 0;
void check(bool v, const char* what) { ++checks; if (!v) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); } }
void fill(ConversationBuffer& b, size_t n, std::mt19937_64& r) {
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t k, size_t) { for (size_t i = 0; i + 8 <= k; i += 8) { const uint64_t w = r(); std::memcpy(p + i, &w, 8); } return true; });
}
CheckpointBlock block(size_t n, std::mt19937_64& r) { CheckpointBlock b; b.resize(n); uint8_t* p = b.mutable_data(); for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) r(); return b; }
SavedConversation image(int32_t id, size_t kv, uint64_t seed) {
    std::mt19937_64 r(seed);
    SavedConversation s;
    s.live.ids = {id, 2, 3, 4, 5};
    s.live.gdn = block(300001, r);
    ConversationCheckpoint c = s.live;   // shares gdn
    c.ids = {id, 2, 3};
    c.tails = block(777, r);
    s.checkpoints.push_back(c);
    s.kv.resize(2);
    for (auto& k : s.kv) { fill(k.k, kv, r); fill(k.v, kv / 2 + 13, r); fill(k.pooled, 101, r); }
    s.stage_images.resize(1);
    s.stage_images[0].kv.resize(1);
    fill(s.stage_images[0].kv[0].v, kv / 3 + 1, r);
    s.stage_images[0].live.ple = block(4097, r);
    return s;
}
bool same(const SavedConversation& a, const SavedConversation& b) {
    auto ck = [](const ConversationCheckpoint& x, const ConversationCheckpoint& y) { return x.ids == y.ids && x.gdn == y.gdn && x.ple == y.ple && x.tails == y.tails && x.dead == y.dead && x.block_pos == y.block_pos; };
    if (!ck(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() || a.kv.size() != b.kv.size() || a.stage_images.size() != b.stage_images.size()) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i) if (!ck(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i)
        if (!(a.kv[i].k == b.kv[i].k && a.kv[i].v == b.kv[i].v && a.kv[i].k_scale == b.kv[i].k_scale && a.kv[i].v_scale == b.kv[i].v_scale && a.kv[i].pooled == b.kv[i].pooled)) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i) if (!same(a.stage_images[i], b.stage_images[i])) return false;
    return true;
}
}  // namespace
int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    check(ConversationSpill::open("/dev/shm", 1 << 30, why) == nullptr, "a store in RAM is refused");
    check(ConversationSpill::open("/no/such/dir", 1 << 30, why) == nullptr && !why.empty(), "a missing folder is refused, with a reason");
    auto st = ConversationSpill::open(dir, (uint64_t) 1 << 30, why);
    if (!st) { std::printf("SKIP: %s\n", why.c_str()); return 0; }
    ConversationSpill* const s = st.get();
    for (const size_t kv : {(size_t) 100, (size_t) (3 << 20), (size_t) (40 << 20)}) for (int how = 0; how < 3; ++how) {
        SavedConversation a = image(1, kv, kv + (size_t) how), b = image(1, kv, kv + (size_t) how);
        SpillPayload p = spill_detach(a);
        check(a.kv[0].k.empty() && a.live.gdn.empty() && a.live.ids.size() == 5, "the ids stay, the payload is gone");
        auto j = s->submit(p);
        check(j != nullptr, "submitted");
        if (how == 1) std::this_thread::sleep_for(std::chrono::milliseconds(3));   // in the middle of a write
        if (how == 2) { s->wait_idle(); check(j->ram() == 0, "written: no RAM held"); }
        SpillPayload q;
        check(s->recall(j, q, why), "recalled");
        spill_attach(a, std::move(q));
        check(same(a, b), "bit for bit");
        check(a.live.gdn.data() == a.checkpoints[0].gdn.data(), "shared state is shared again");
        SpillPayload again;
        check(!s->recall(j, again, why), "a job is spent once");
        check(s->used() == 0, "its place in the file is free again");
    }
    {   // damaged bytes
        SavedConversation a = image(1, 3 << 20, 5);
        SpillPayload p = spill_detach(a), q;
        auto j = s->submit(p);
        s->wait_idle();
        s->test_flip_byte(*j, 1234567);
        check(!s->recall(j, q, why), "a flipped bit is refused");
    }
    {   // the cache: 12 conversations of ~14 MB in 60 MB of RAM
        SpillingCache c((size_t) 60 << 20, 64);
        c.spill_to(std::move(st));
        size_t most = 0;
        for (int i = 0; i < 12; ++i) {
            check(c.put(image(100 + i, 4 << 20, 1000 + (uint64_t) i)), "parked");
            most = std::max(most, c.bytes());
        }
        check(most <= (size_t) 60 << 20, "RAM stays under the budget");
        check(c.size() == 12 && c.evictions() == 0, "nothing dropped");
        for (int i = 11; i >= 0; --i) {
            const std::vector<int32_t> prompt = {100 + i, 2, 3, 4, 5, 6};
            const auto m = c.best(prompt, {}, true);
            check(m.tokens == 5, "found by its ids");
            if (i % 2) check(c.load(m.serial, why) && c.find(m.serial) != nullptr && same(*c.find(m.serial), image(100 + i, 4 << 20, 1000 + (uint64_t) i)), "a donor is loaded in place");
            check(same(c.take(c.index_of(m.serial)), image(100 + i, 4 << 20, 1000 + (uint64_t) i)), "taken bit for bit");
        }
        check(c.size() == 0 && c.bytes() == 0 && c.store()->used() == 0, "nothing left behind");
        c.put(image(7, 4 << 20, 7)); check(c.evict_oldest() && c.size() == 1 && c.on_disk() == 1, "RAM freed at once, the conversation kept");
        c.clear(); check(c.store()->used() == 0 && c.bytes() == 0, "cleared");
    }
    {   // a file for three of them only
        SpillingCache c((size_t) 60 << 20, 64);
        c.spill_to(ConversationSpill::open(dir, (uint64_t) 45 << 20, why));
        for (int i = 0; i < 12; ++i) check(c.put(image(200 + i, 4 << 20, (uint64_t) i)), "parked with a small file");
        check(c.evictions() > 0 && c.size() >= 4, "the oldest go when the file is full");
        const auto m = c.best(std::vector<int32_t>{211, 2, 3, 4, 5, 6}, {}, true);
        check(m.tokens == 5 && same(c.take(m.index), image(211, 4 << 20, 11)), "the youngest is there");
    }
    {   // speed
        auto t = ConversationSpill::open(dir, (uint64_t) 4 << 30, why);
        SavedConversation a = image(1, (size_t) 512 << 20, 9);
        SpillPayload p = spill_detach(a), q;
        const double mb = (double) p.bytes() / 1e6;
        const auto t0 = std::chrono::steady_clock::now();
        auto j = t->submit(p); t->wait_idle();
        const auto t1 = std::chrono::steady_clock::now();
        check(t->recall(j, q, why), "large one back");
        const auto t2 = std::chrono::steady_clock::now();
        std::printf("%.0f MB: written at %.2f GB/s, read at %.2f GB/s\n", mb, mb / 1e3 / std::chrono::duration<double>(t1 - t0).count(), mb / 1e3 / std::chrono::duration<double>(t2 - t1).count());
    }
    for (const auto& f : std::filesystem::directory_iterator(dir)) check(f.path().filename().string().rfind("strata-spill-", 0) != 0, "no file left");
    std::printf("conversation_spill_test: %d checks passed\n", checks);
}
