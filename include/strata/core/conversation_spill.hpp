#pragma once
// [claude 12-28] owner: when RAM is short, parked conversations go to the SSD instead of being dropped, and RAM use stays bounded.
// A parked conversation keeps its token ids, image keys and shapes in RAM (the cache matches prompts on them); its payload (K/V buffers and the
// checkpoints' running state) moves to a SpillJob, which a writer thread puts into one unnamed temporary file.  The payload is owned either by the
// conversation or by its job, never by both, so nothing is copied for the hand-over and no thread reads what another one writes:
//   detach -> submit -> (written: the RAM is given back) -> recall -> attach
// recall() of a job that is not written yet hands the payload back from RAM.  Every chunk has a checksum: a payload that does not come back bit for
// bit is an error the caller answers by reading the prompt from its start, never a wrong reply.
// The file has no name (O_TMPFILE, or unlinked at once): no exit, crash or kill leaves chat data behind.
#include "strata/core/conversation_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace strata::core {

struct SpillPayload {
    std::vector<ConversationBuffer> bufs;    // in the order of the walk
    std::vector<CheckpointBlock> blocks;     // each once: checkpoints share theirs
    std::vector<int32_t> refs;               // the walk's blocks -> blocks (-1: empty)
    size_t bytes() const {
        size_t n = 0;
        for (const auto& b : bufs) n += b.bytes();
        for (const auto& b : blocks) n += b.capacity();
        return n;
    }
};
SpillPayload spill_detach(SavedConversation& c);
void spill_attach(SavedConversation& c, SpillPayload&& p);

class ConversationSpill;
class SpillJob {
public:
    ~SpillJob();
    size_t ram() const { return ram_.load(std::memory_order_acquire); }   // bytes still in RAM (0: written)
    size_t file_bytes() const { return len_; }
private:
    friend class ConversationSpill;
    enum class State { queued, writing, written, failed, gone };
    ConversationSpill* home_ = nullptr;      // (outlives its jobs: SpillingCache)
    SpillPayload payload_;
    std::vector<size_t> buf_size_, block_size_;
    std::vector<int32_t> refs_;
    std::vector<uint64_t> sums_;             // a chunk each
    uint64_t at_ = 0; size_t len_ = 0, data_ = 0;   // its place in the file; its bytes without the padding
    State state_ = State::queued;            // (under the store's mutex)
    mutable std::atomic<bool> stop_{false};
    std::atomic<size_t> ram_{0};
};

class ConversationSpill {
public:
    static constexpr size_t kChunk = (size_t) 8 << 20, kAlign = 4096;
    /// A store of at most `limit` bytes in `dir`, which must be on a disk (not tmpfs: that is RAM); nullptr and `why` otherwise.
    static std::unique_ptr<ConversationSpill> open(const std::string& dir, uint64_t limit, std::string& why);
    ~ConversationSpill();
    /// Takes the payload and queues it.  nullptr (the payload stays as it is) when there is no room for it or a write has failed before.
    std::shared_ptr<SpillJob> submit(SpillPayload& p);
    /// Nobody wants it any more: a write under way ends after its chunk, one not begun never starts.
    void drop(const SpillJob& job);
    /// The payload back, from RAM or from the file; false: lost.  The job is spent either way.
    bool recall(const std::shared_ptr<SpillJob>& job, SpillPayload& p, std::string& why);
    uint64_t used() const { std::lock_guard<std::mutex> l(mu_); return used_; }
    uint64_t limit() const { return limit_; }
    bool broken() const { std::lock_guard<std::mutex> l(mu_); return broken_; }
    uint64_t written() const { std::lock_guard<std::mutex> l(mu_); return written_; }
    void wait_idle();
    void wait(const SpillJob& job);          // until it is written, or has failed
    void test_flip_byte(const SpillJob& job, uint64_t offset);
    static bool is_ram_fs(int fd);
private:
    friend class SpillJob;
    ConversationSpill() = default;
    void run();
    bool write_job(SpillJob& j);
    void give_back(SpillJob& j);             // (mu_ held)
    bool place(size_t len, uint64_t& at);    // (mu_ held)
    int fd_ = -1;
    uint64_t limit_ = 0, used_ = 0, written_ = 0;
    bool broken_ = false, quit_ = false, busy_ = false;
    std::map<uint64_t, uint64_t> taken_;     // offset -> length
    std::deque<std::weak_ptr<SpillJob>> queue_;
    mutable std::mutex mu_;
    std::condition_variable cv_, done_;
    std::thread writer_;
};

/// The cache of parked conversations with a store behind it.  Without one (spill_to never called) it is the plain cache.
/// Used by one thread, like the plain cache; only the store's writer runs beside it.
class SpillingCache : public ConversationCache {
public:
    using ConversationCache::ConversationCache;
    ~SpillingCache() { end_all(); }          // (before store_)
    void spill_to(std::unique_ptr<ConversationSpill> s) { store_ = std::move(s); }
    const ConversationSpill* store() const { return store_.get(); }
    size_t on_disk() const { size_t n = 0; for (const auto& j : jobs_) n += j.second->ram() == 0; return n; }
    size_t spilled() const { return spilled_; }
    size_t in_flight() const { size_t n = 0; for (const auto& j : jobs_) n += j.second->ram(); return n; }
    size_t bytes() const { return ConversationCache::bytes() + in_flight(); }
    /// Bytes to read before the entry can be used (0: it is in RAM).
    size_t cold_bytes(uint64_t serial) const { const auto it = jobs_.find(serial); return it == jobs_.end() || it->second->ram() != 0 ? 0 : it->second->file_bytes(); }
    /// The entry's payload in RAM again.  False: it is lost, and the entry is gone.
    bool load(uint64_t serial, std::string& why);
    SavedConversation take(size_t index);
    bool make_room(size_t incoming, size_t held = 0);
    bool put(SavedConversation&& image, size_t held = 0);
    bool evict_oldest();                     // frees RAM now: to the disk when it can (it waits for the write), else dropped as in the plain cache
    size_t clear();
private:
    bool spill_one();                        // the oldest entry in RAM; false: none can go
    void sync();                             // jobs of entries that are gone end
    void end_all();
    std::unique_ptr<ConversationSpill> store_;
    std::map<uint64_t, std::shared_ptr<SpillJob>> jobs_;   // by the entry's serial
    size_t spilled_ = 0;
};

} // namespace strata::core
