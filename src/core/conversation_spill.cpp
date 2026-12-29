#if __has_include("strata/core/geometry_selected.hpp") || defined(STRATA_SPILL_TEST)
#include "strata/core/conversation_spill.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {
template<class B, class K> void walk(SavedConversation& c, B&& block, K&& buffer) {
    auto check = [&](auto&& self, ConversationCheckpoint& k) -> void {
        for (CheckpointBlock* b : {&k.gdn, &k.ple, &k.tails, &k.dead, &k.block_pos}) block(*b);
        for (auto& s : k.stage_parts) self(self, s);
    };
    check(check, c.live);
    for (auto& k : c.checkpoints) check(check, k);
    for (auto& v : c.kv) for (ConversationBuffer* b : {&v.k, &v.v, &v.k_scale, &v.v_scale, &v.pooled}) buffer(*b);
    for (auto& s : c.stage_images) walk(s, block, buffer);
}
uint64_t checksum(const uint8_t* p, size_t n) {   // n is a multiple of 32 here (the chunks are padded)
    uint64_t h[4] = {0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0x27d4eb2f165667c5ull};
    for (size_t i = 0; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; ++k) {
            uint64_t w; std::memcpy(&w, p + i + 8 * k, 8);
            h[k] = (h[k] ^ w) * 0x9fb21c651e98df25ull; h[k] ^= h[k] >> 29;
        }
    uint64_t r = n;
    for (uint64_t x : h) { r = (r ^ x) * 0xff51afd7ed558ccdull; r ^= r >> 32; }
    return r;
}
struct Aligned {
    uint8_t* p = nullptr;
    explicit Aligned(size_t n) { void* q = nullptr; if (posix_memalign(&q, ConversationSpill::kAlign, n) == 0) p = (uint8_t*) q; }
    ~Aligned() { std::free(p); }
};
size_t padded(size_t n) { return (n + ConversationSpill::kAlign - 1) / ConversationSpill::kAlign * ConversationSpill::kAlign; }
}  // namespace

SpillPayload spill_detach(SavedConversation& c) {
    SpillPayload p;
    std::unordered_map<const uint8_t*, int32_t> known;
    walk(c, [&](CheckpointBlock& b) {
        if (b.empty()) { p.refs.push_back(-1); return; }
        const auto it = known.emplace(b.data(), (int32_t) p.blocks.size());
        if (it.second) p.blocks.push_back(std::move(b));
        b.clear();
        p.refs.push_back(it.first->second);
    }, [&](ConversationBuffer& b) { p.bufs.push_back(std::move(b)); b = {}; });
    return p;
}
void spill_attach(SavedConversation& c, SpillPayload&& p) {
    size_t r = 0, k = 0;
    walk(c, [&](CheckpointBlock& b) { const int32_t i = p.refs[r++]; if (i >= 0) b = p.blocks[(size_t) i]; },
         [&](ConversationBuffer& b) { b = std::move(p.bufs[k++]); });
}

SpillJob::~SpillJob() { if (home_ != nullptr) { std::lock_guard<std::mutex> l(home_->mu_); home_->give_back(*this); } }

void ConversationSpill::give_back(SpillJob& j) {
    if (j.state_ == SpillJob::State::gone) return;
    j.state_ = SpillJob::State::gone;
    if (j.len_ != 0 && taken_.erase(j.at_)) used_ -= j.len_;
}
bool ConversationSpill::place(size_t len, uint64_t& at) {   // first fit
    uint64_t from = 0;
    for (const auto& [o, n] : taken_) { if (o - from >= len) break; from = o + n; }
    if (from + len > limit_) return false;
    at = from;
    taken_[at] = len;
    used_ += len;
    return true;
}

#if defined(__linux__)
bool ConversationSpill::is_ram_fs(int fd) {
    struct statfs s;
    return fstatfs(fd, &s) != 0 || s.f_type == TMPFS_MAGIC || s.f_type == RAMFS_MAGIC;
}
std::unique_ptr<ConversationSpill> ConversationSpill::open(const std::string& dir, uint64_t limit, std::string& why) {
    std::unique_ptr<ConversationSpill> s(new ConversationSpill());
    s->limit_ = limit / kAlign * kAlign;
    if (s->limit_ == 0) { why = "no room asked for"; return nullptr; }
    int fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {   // a file system without unnamed files: a named one, unlinked before anything is in it
        std::string t = dir + "/strata-spill-XXXXXX";
        fd = ::mkostemp(t.data(), O_CLOEXEC);
        if (fd < 0) { why = dir + ": " + std::strerror(errno); return nullptr; }
        ::unlink(t.c_str());
    }
    s->fd_ = fd;
    if (is_ram_fs(fd)) { why = dir + " is in RAM (tmpfs)"; return nullptr; }
    const int fl = ::fcntl(fd, F_GETFL);   // past the page cache where the file system can: it would fill the RAM this is to save
    if (fl >= 0) (void) ::fcntl(fd, F_SETFL, fl | O_DIRECT);
    s->writer_ = std::thread([p = s.get()] { p->run(); });
    return s;
}
ConversationSpill::~ConversationSpill() {
    { std::lock_guard<std::mutex> l(mu_); quit_ = true; cv_.notify_all(); }
    if (writer_.joinable()) writer_.join();
    if (fd_ >= 0) ::close(fd_);
}
#else
bool ConversationSpill::is_ram_fs(int) { return true; }
std::unique_ptr<ConversationSpill> ConversationSpill::open(const std::string&, uint64_t, std::string& why) { why = "Linux only"; return nullptr; }
ConversationSpill::~ConversationSpill() = default;
#endif

std::shared_ptr<SpillJob> ConversationSpill::submit(SpillPayload& p) {
    auto j = std::make_shared<SpillJob>();
    size_t data = 0;
    for (const auto& b : p.bufs) { j->buf_size_.push_back(b.size()); data += b.size(); }
    for (const auto& b : p.blocks) { j->block_size_.push_back(b.size()); data += b.size(); }
    if (data == 0) return nullptr;
    j->sums_.assign((data + kChunk - 1) / kChunk, 0);
    std::lock_guard<std::mutex> l(mu_);
    if (broken_ || quit_ || !place(padded(data), j->at_)) return nullptr;
    j->data_ = data;
    j->len_ = padded(data);
    j->refs_ = p.refs;
    j->ram_ = p.bytes();
    j->payload_ = std::move(p);
    j->home_ = this;
    queue_.push_back(j);
    cv_.notify_all();
    return j;
}

#if defined(__linux__)
bool ConversationSpill::write_job(SpillJob& j) {
    Aligned buf(kChunk);
    if (buf.p == nullptr) return false;
    size_t fill = 0, chunk = 0;
    auto flush = [&]() -> bool {
        const size_t n = padded(fill);
        std::memset(buf.p + fill, 0, n - fill);
        j.sums_[chunk] = checksum(buf.p, n);
        for (size_t done = 0; done < n;) {
            const ssize_t w = ::pwrite(fd_, buf.p + done, n - done, (off_t) (j.at_ + chunk * kChunk + done));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            done += (size_t) w;
        }
        ++chunk; fill = 0;
        return true;
    };
    auto put = [&](const uint8_t* q, size_t n) -> bool {
        while (n > 0) {
            if (j.stop_.load(std::memory_order_acquire)) return false;
            const size_t k = std::min(n, kChunk - fill);
            std::memcpy(buf.p + fill, q, k);
            fill += k; q += k; n -= k;
            if (fill == kChunk && !flush()) return false;
        }
        return true;
    };
    for (const auto& b : j.payload_.bufs) if (!b.visit(0, b.size(), [&](const uint8_t* q, size_t n, size_t) { return put(q, n); })) return false;
    for (const auto& b : j.payload_.blocks) if (!put(b.data(), b.size())) return false;
    return fill == 0 || flush();
}
bool ConversationSpill::recall(const std::shared_ptr<SpillJob>& job, SpillPayload& p, std::string& why) {
    SpillJob& j = *job;
    {
        std::unique_lock<std::mutex> l(mu_);
        j.stop_.store(true, std::memory_order_release);   // a write under way ends after its chunk
        done_.wait(l, [&] { return j.state_ != SpillJob::State::writing; });
        if (j.state_ == SpillJob::State::queued || j.state_ == SpillJob::State::failed) {
            p = std::move(j.payload_);
            j.ram_ = 0;
            give_back(j);
            return true;
        }
        if (j.state_ != SpillJob::State::written) { why = "taken before"; return false; }
    }
    struct Back { ConversationSpill& s; SpillJob& j; ~Back() { std::lock_guard<std::mutex> l(s.mu_); s.give_back(j); } } back{*this, j};
    Aligned buf(kChunk);
    if (buf.p == nullptr) { why = "no memory"; return false; }
    size_t have = 0, at = 0, chunk = 0, left = j.data_;
    auto load = [&]() -> bool {
        const size_t n = padded(std::min(left, kChunk));
        for (size_t done = 0; done < n;) {
            const ssize_t r = ::pread(fd_, buf.p + done, n - done, (off_t) (j.at_ + chunk * kChunk + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { why = r < 0 ? std::strerror(errno) : "a short read"; return false; }
            done += (size_t) r;
        }
        if (checksum(buf.p, n) != j.sums_[chunk]) { why = "the bytes read are not the bytes written"; return false; }
        have = std::min(left, kChunk); left -= have; at = 0; ++chunk;
        return true;
    };
    auto get = [&](uint8_t* q, size_t n) -> bool {
        while (n > 0) {
            if (at == have && !load()) return false;
            const size_t k = std::min(n, have - at);
            std::memcpy(q, buf.p + at, k);
            at += k; q += k; n -= k;
        }
        return true;
    };
    SpillPayload out;
    try {
        for (const size_t n : j.buf_size_) {
            ConversationBuffer b;
            b.resize_for_overwrite(n);
            if (!b.visit(0, n, [&](uint8_t* q, size_t k, size_t) { return get(q, k); })) return false;
            progress_beat();
            out.bufs.push_back(std::move(b));
        }
        for (const size_t n : j.block_size_) {
            CheckpointBlock b;
            b.assign_for_overwrite(n);
            if (!get(b.mutable_data(), n)) return false;
            progress_beat();
            out.blocks.push_back(std::move(b));
        }
    } catch (const std::bad_alloc&) { why = "no memory"; return false; }
    out.refs = j.refs_;
    p = std::move(out);
    return true;
}
void ConversationSpill::test_flip_byte(const SpillJob& job, uint64_t offset) {
    Aligned b(kAlign);
    const off_t at = (off_t) (job.at_ + offset / kAlign * kAlign);
    if (::pread(fd_, b.p, kAlign, at) != (ssize_t) kAlign) return;
    b.p[offset % kAlign] ^= 1;
    (void) !::pwrite(fd_, b.p, kAlign, at);
}
#else
bool ConversationSpill::write_job(SpillJob&) { return false; }
bool ConversationSpill::recall(const std::shared_ptr<SpillJob>&, SpillPayload&, std::string& why) { why = "Linux only"; return false; }
void ConversationSpill::test_flip_byte(const SpillJob&, uint64_t) {}
#endif

void ConversationSpill::run() {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
        cv_.wait(l, [&] { return quit_ || !queue_.empty(); });
        if (quit_) return;
        std::shared_ptr<SpillJob> j = queue_.front().lock();
        queue_.pop_front();
        if (j && j->state_ == SpillJob::State::queued) {
            j->state_ = SpillJob::State::writing;
            busy_ = true;
            l.unlock();
            const bool ok = write_job(*j);
            SpillPayload drop;
            l.lock();
            if (ok) { drop = std::move(j->payload_); written_ += j->len_; j->state_ = SpillJob::State::written; j->ram_ = 0; }
            else { j->state_ = SpillJob::State::failed; if (!j->stop_.load()) broken_ = true; }   // (it keeps its payload: still usable from RAM)
            done_.notify_all();
            l.unlock();
            drop = {};
            j.reset();   // (may be the last reference: its destructor takes the mutex)
            l.lock();
        } else { l.unlock(); j.reset(); l.lock(); }
        busy_ = false;
        done_.notify_all();
    }
}
void ConversationSpill::wait_idle() {
    std::unique_lock<std::mutex> l(mu_);
    done_.wait(l, [&] { return queue_.empty() && !busy_; });
}
void ConversationSpill::drop(const SpillJob& j) { j.stop_.store(true, std::memory_order_release); }
void SpillingCache::end_all() {
    for (auto& j : jobs_) store_->drop(*j.second);
    jobs_.clear();
    if (store_) store_->wait_idle();   // (at most one chunk: the writer lets go of the last one)
}
void ConversationSpill::wait(const SpillJob& j) {
    std::unique_lock<std::mutex> l(mu_);
    done_.wait(l, [&] { return j.state_ != SpillJob::State::queued && j.state_ != SpillJob::State::writing; });
}

void SpillingCache::sync() {
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        if (index_of(it->first) != SIZE_MAX) { ++it; continue; }
        store_->drop(*it->second);
        it = jobs_.erase(it);
    }
}
bool SpillingCache::spill_one() {
    if (!store_) return false;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const uint64_t id = serials_[i];
        if (jobs_.count(id) || (guarded_ != 0 && id == guarded_)) continue;
        SavedConversation& e = entries_[i];
        const size_t before = e.bytes();
        SpillPayload p = spill_detach(e);
        for (;;) {
            if (auto j = store_->submit(p)) { jobs_.emplace(id, std::move(j)); ++spilled_; bytes_ -= before - e.bytes(); return true; }
            // the file is full: the oldest conversation in it goes (never one for a younger one's sake: entries are oldest first)
            size_t k = 0;
            while (!store_->broken() && k < i && (!jobs_.count(serials_[k]) || entries_[k].pinned() || (guarded_ != 0 && serials_[k] == guarded_))) ++k;
            if (store_->broken() || k >= i) break;
            store_->drop(*jobs_.at(serials_[k]));
            jobs_.erase(serials_[k]);
            bytes_ -= entries_[k].bytes();
            erase(k);
            ++evictions_;
            --i;
        }
        spill_attach(entries_[i], std::move(p));
        return false;
    }
    return false;
}
bool SpillingCache::load(uint64_t serial, std::string& why) {
    const auto it = jobs_.find(serial);
    if (it == jobs_.end()) return index_of(serial) != SIZE_MAX;
    const std::shared_ptr<SpillJob> j = std::move(it->second);
    jobs_.erase(it);
    const size_t i = index_of(serial);
    if (i == SIZE_MAX) { why = "gone"; return false; }
    SpillPayload p;
    const size_t before = entries_[i].bytes();
    if (!store_->recall(j, p, why)) { bytes_ -= before; erase(i); ++evictions_; return false; }
    spill_attach(entries_[i], std::move(p));
    bytes_ += entries_[i].bytes() - before;
    return true;
}
SavedConversation SpillingCache::take(size_t index) {
    std::string why;
    const uint64_t id = serials_.at(index);
    if (!load(id, why)) return {};   // (the caller validates an image before it uses it: an empty one is refused)
    return ConversationCache::take(index_of(id));
}
bool SpillingCache::make_room(size_t incoming, size_t held) {
    if (!store_) return ConversationCache::make_room(incoming, held);
    if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
    const size_t room = budget_ - held - incoming;
    if (bytes() > room) reuse_ = {};
    while (ConversationCache::bytes() > room && spill_one()) {}
    // what is on its way to the disk still takes RAM: wait for it only as far as this image needs
    for (auto& j : jobs_) { if (bytes() <= room) break; if (j.second->ram() != 0) store_->wait(*j.second); }
    const size_t whole = budget_, away = std::min(in_flight(), budget_);
    budget_ -= away;
    const bool ok = ConversationCache::make_room(incoming, held);
    budget_ = whole;
    sync();
    return ok;
}
bool SpillingCache::put(SavedConversation&& image, size_t held) {
    if (!store_) return ConversationCache::put(std::move(image), held);
    drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
    sync();
    if (!make_room(image.bytes(), held)) return false;
    const bool ok = ConversationCache::put(std::move(image), held);
    sync();
    // written before the room is needed: past three quarters of the budget, down to a half
    if (ConversationCache::bytes() > budget_ / 4 * 3) while (ConversationCache::bytes() > budget_ / 2 && spill_one()) {}
    return ok;
}
bool SpillingCache::evict_oldest() {
    if (store_) {
        for (auto& j : jobs_) if (j.second->ram() != 0) { store_->wait(*j.second); if (j.second->ram() == 0) return true; }
        for (size_t before = jobs_.size(); spill_one();) {
            for (auto& j : jobs_) if (j.second->ram() != 0) store_->wait(*j.second);
            if (jobs_.size() >= before && !store_->broken()) return true;
            break;
        }
    }
    const bool ok = ConversationCache::evict_oldest();
    sync();
    return ok;
}
size_t SpillingCache::clear() { end_all(); return ConversationCache::clear(); }

} // namespace strata::core
#endif
