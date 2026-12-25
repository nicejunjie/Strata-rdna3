// src/ngram/ple_reader.cpp - see include/strata/ngram/ple_reader.hpp.
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace strata::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

namespace {

constexpr size_t LATENCY_RING = 65536;
constexpr uint32_t WAYS = 8;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

/// Set-associative row cache: 8 ways per set, round-robin replacement inside a set. Bounded by construction.
struct RowCache {
    uint64_t sets = 0;
    uint32_t rb = ROW_BYTES;        // bytes per row
    std::vector<uint32_t> keys;     // sets * WAYS
    std::vector<uint8_t> data;      // sets * WAYS * rb
    std::vector<uint8_t> next;      // per-set replacement pointer
    uint64_t used = 0;

    void init(uint64_t rows, uint32_t row_bytes = ROW_BYTES) {
        sets = rows / WAYS;
        rb = row_bytes;
        keys.assign(sets * WAYS, EMPTY);
        data.assign(sets * WAYS * rb, 0);
        next.assign(sets, 0);
        used = 0;
    }
    static uint64_t mix(uint32_t r) {
        uint64_t x = r * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 29);
    }
    const uint8_t* find(uint32_t row) const {
        if (sets == 0) return nullptr;
        const uint64_t s = mix(row) % sets;
        for (uint32_t w = 0; w < WAYS; ++w)
            if (keys[s * WAYS + w] == row) return &data[(s * WAYS + w) * rb];
        return nullptr;
    }
    void insert(uint32_t row, const uint8_t* bytes) {
        if (sets == 0 || find(row) != nullptr) return;
        const uint64_t s = mix(row) % sets;
        uint32_t w = next[s];
        next[s] = (uint8_t) ((w + 1) % WAYS);
        if (keys[s * WAYS + w] == EMPTY) ++used;
        keys[s * WAYS + w] = row;
        std::memcpy(&data[(s * WAYS + w) * rb], bytes, rb);
    }
};

struct Use {
    uint32_t row;
    uint32_t in_page;      // byte offset of the row inside the read buffer
    uint8_t* dst;
};

struct Job {
    uint64_t offset = 0;   // aligned file offset
    uint32_t length = 0;   // PAGE or 2 * PAGE (a row that straddles a page boundary)
    uint32_t ticket = 0;
    std::vector<Use> uses;
    double issued_us = 0;
    bool keepalive = false;// no rows and no ticket: it only keeps the SSD awake (`set_keepalive`)
};

struct TicketState {
    uint32_t pending = 0;  // jobs not yet completed
    std::string error;     // one of its reads failed: `collect` says so, the other tickets are not touched
};

}  // namespace

// THREADING. With `io_thread` (the default) one worker thread owns every DirectFile call: it submits queued jobs
// and reaps completions, so `issue` on the caller's thread only builds jobs and wakes it (~11 us per ReadFile
// no longer lands on the host loop). `mu` guards everything below except `file`, which only the worker touches
// (plus `wake`, which is thread-safe). Without `io_thread` the caller does all of it, as before.
struct PleReader::Impl {
    DirectFile file;
    uint64_t table_offset = 0;
    uint64_t n_rows = 0;
    uint32_t row_bytes = ROW_BYTES;
    uint32_t max_inflight = 0;
    uint8_t* slab = nullptr;              // max_inflight slots of 2 pages
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;            // indexed by slot
    std::vector<Completion> delayed;      // completed but held back by fault injection
    std::deque<Job> queue;                // not yet submitted
    std::unordered_map<uint32_t, TicketState> tickets;
    uint32_t next_ticket = 1;
    RowCache cache;
    ReaderStats stats;
    size_t ring_pos = 0;
    double delay_us = 0;
    int fail_reads = 0;                   // fault injection: this many of the next table reads fail
    // The reader itself is broken (a completion that is none of its reads): nothing is read any more, every ticket fails.  A read that
    // fails belongs to its ticket: the next one is served.
    std::string error;
    // the keep-alive (`set_keepalive`), steady-clock microseconds; `keep_us` 0 = off
    double keep_us = 0;
    double keep_window_us = 0;
    double last_issue_us = 0;             // the last `issue`
    double last_read_us = 0;              // the last read that went out, rows or keep-alive
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    bool threaded = false;
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv_work;      // worker: there is something to submit
    std::condition_variable cv_done;      // collectors: a ticket may have completed
    std::thread worker;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * 2 * PAGE; }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }

    void job_done(uint32_t ticket) {
        auto it = tickets.find(ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
    }
    /// The reads of `ticket` still queued are dropped, those under way are waited for (their buffers are the caller's).
    void fail_ticket(uint32_t ticket, const std::string& why) {
        auto it = tickets.find(ticket);
        if (it == tickets.end()) return;
        if (it->second.error.empty()) it->second.error = why;
        for (auto q = queue.begin(); q != queue.end();) {
            if (q->keepalive || q->ticket != ticket) { ++q; continue; }
            q = queue.erase(q);
            job_done(ticket);
        }
    }
    void broken(const char* why) {
        if (error.empty()) error = why;
        for (const Job& job : queue)
            if (!job.keepalive) job_done(job.ticket);
        queue.clear();
    }

    void record_latency(double us) {
        stats.read_us_sum += us;
        if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
        else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
    }

    void pump() {
        while (!queue.empty() && !free_slots.empty()) {
            const uint32_t s = free_slots.back();
            free_slots.pop_back();
            inflight[s] = std::move(queue.front());
            queue.pop_front();
            Job& j = inflight[s];
            j.issued_us = now_us();
            std::string serr;
            if (!file.submit(j.offset, slot_buf(s), j.length, s, serr)) {
                if (j.keepalive) {                 // no more of them: the SSD may sleep as before
                    keep_us = 0;
                    j.keepalive = false;
                    free_slots.push_back(s);
                    continue;
                }
                j.uses.clear();
                free_slots.push_back(s);
                fail_ticket(j.ticket, serr.empty() ? "PleReader: submit failed" : serr);
                job_done(j.ticket);
                continue;
            }
            last_read_us = j.issued_us;
            if (!j.keepalive) {                    // a keep-alive read counts when it completes (`finish`)
                stats.submit_us += now_us() - j.issued_us;
                ++stats.reads;
            }
        }
    }

    /// When the next keep-alive read is due, or < 0 when none is: it is off, the reader failed, or no rows
    /// were asked for within the window (then the SSD may sleep; the next `issue` re-arms it).
    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
        return last_read_us + keep_us;
    }

    /// One page of the table, a different one each time, so the SSD really reads (not its controller's buffer).
    void queue_keepalive() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const uint64_t first = table_offset / PAGE, end = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
        Job j;
        j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
        j.length = PAGE;
        j.keepalive = true;
        queue.push_back(std::move(j));
    }

    void finish(const Completion& c) {      // (the tag is one of ours: `process`)
        const uint32_t s = (uint32_t) c.tag;
        Job& j = inflight[s];
        if (j.keepalive) {                         // no rows: it counts once it is done, with how long it took;
            if (c.ok) {                            // a failed one turns the keep-alive off, not the reader
                ++stats.keepalive_reads;
                stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
            } else {
                keep_us = 0;
            }
            j.keepalive = false;
            free_slots.push_back(s);
            pump();
            return;
        }
        const char* why = nullptr;
        if (!c.ok || fail_reads > 0) {
            if (fail_reads > 0) --fail_reads;
            why = "PleReader: a table read failed";
        } else {
            for (const Use& u : j.uses)
                if (u.in_page + row_bytes > c.bytes) why = "PleReader: short read inside the table";
        }
        if (why != nullptr || !error.empty()) {    // (broken: the collectors have left, their buffers may be gone)
            j.uses.clear();
            free_slots.push_back(s);
            if (why != nullptr) fail_ticket(j.ticket, why);
            job_done(j.ticket);
            pump();
            return;
        }
        record_latency(now_us() - j.issued_us);
        stats.bytes += c.bytes;
        const uint8_t* buf = slot_buf(s);
        for (const Use& u : j.uses) {
            std::memcpy(u.dst, buf + u.in_page, row_bytes);
            cache.insert(u.row, buf + u.in_page);
        }
        job_done(j.ticket);
        j.uses.clear();
        free_slots.push_back(s);
        pump();
    }

    /// Completions (or wake packets) just returned by `file.wait`, applying fault injection.
    void process(const Completion* got, int n) {
        for (int i = 0; i < n; ++i) {
            if (got[i].tag == DirectFile::WAKE_TAG) continue;
            if (got[i].tag >= inflight.size()) {
                broken("PleReader: invalid table-read completion");
                continue;
            }
            if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
                delayed.push_back(got[i]);
                ++stats.late_injected;
                continue;
            }
            finish(got[i]);
        }
    }

    void release_delayed() {
        const double now = now_us();
        for (size_t i = 0; i < delayed.size();) {
            if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
                const Completion c = delayed[i];
                delayed.erase(delayed.begin() + (ptrdiff_t) i);
                finish(c);
            } else {
                ++i;
            }
        }
    }

    /// Caller-thread mode: process whatever has completed; blocks up to `timeout_ms` for the first completion.
    void drain(int timeout_ms) {
        Completion got[64];
        if (!delayed.empty()) {
            release_delayed();
            timeout_ms = 0;                        // keep polling the held completions
        }
        const int n = file.wait(got, 64, timeout_ms);
        process(got, n);
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // Idle: wait for work. While rows are being asked for, the wait ends in time for a keep-alive read.
            while (!(stop || !queue.empty() || busy())) {
                const double now = now_us();
                const double due = keepalive_due(now);
                if (due < 0) cv_work.wait(lk);
                else if (now >= due) queue_keepalive();
                else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
            }
            if (stop && !busy()) break;
            pump();
            if (!delayed.empty()) release_delayed();
            if (!busy()) { cv_done.notify_all(); continue; }
            // Block in the port WITHOUT the lock, so `issue` can queue work; `issue` wakes us with a packet.
            const int timeout = delayed.empty() ? -1 : 0;
            lk.unlock();
            Completion got[64];
            const int n = file.wait(got, 64, timeout);
            lk.lock();
            process(got, n);
            cv_done.notify_all();
        }
    }
};

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, bool io_thread, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
#if __has_include("strata/core/geometry_selected.hpp") && defined(__linux__)
    impl_->file.use_uring(true);   // [claude] q4pf5: the table's random reads at the reader's full depth (DirectFile::use_uring)
#endif
    if (!impl_->file.open(path, err)) return false;
    impl_->row_bytes = row_bytes;
    if (table_offset + n_rows * (uint64_t) row_bytes > impl_->file.size()) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->max_inflight = max_inflight;
    impl_->slab = (uint8_t*) DirectFile::alloc_aligned((size_t) max_inflight * 2 * PAGE);
    if (impl_->slab == nullptr) { err = "PleReader: cannot allocate read buffers"; close(); return false; }
    impl_->inflight.assign(max_inflight, Job{});
    impl_->free_slots.clear();
    for (uint32_t s = max_inflight; s-- > 0;) impl_->free_slots.push_back(s);
    impl_->cache.init(cache_rows, row_bytes);
    impl_->error.clear();
    impl_->keep_us = 0;
    impl_->last_issue_us = impl_->last_read_us = 0;
    impl_->rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (impl_->rng == 0) impl_->rng = 1;
    reset_stats();
    impl_->stop = false;
    impl_->threaded = io_thread;
    if (io_thread) {
        try {
            impl_->worker = std::thread([this] { strata::aux_cpus::pin_current_thread(); impl_->worker_loop(); });
        } catch (const std::exception& e) {
            err = std::string("PleReader: cannot create I/O worker: ") + e.what();
            close();
            return false;
        } catch (...) {
            err = "PleReader: cannot create I/O worker";
            close();
            return false;
        }
    }
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();                       // unsubmitted work is dropped; in-flight reads still drain
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    // Outstanding reads must finish before their buffers are released (caller-thread mode, or a worker that
    // stopped on an error).
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.cache.init(0);
    m.threaded = false;
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
#if __has_include("strata/core/geometry_selected.hpp")
    // [claude] q4pf5: a prompt's batch (a TP path's half of a 16K chunk is ~130K rows) is handed to the worker in slices of
    // kSlice rows, the lock taken per slice: building all its jobs under the lock first (a page map, a sort, a vector per
    // job) held the worker - and the other TP path's issue - off for 22-94 ms before the first read went out.  The same
    // dedup inside the ticket (one page map for all slices) and the same row cache; the reads go out in row order (the
    // rows are hashes: offset order bought nothing).  Small batches (decode windows) take the path below unchanged.
    constexpr size_t kSlice = 2048;
    if (m.threaded && n > kSlice) {
        uint32_t id;
        TicketState* ts;
        bool rearm;
        {
            std::lock_guard<std::mutex> lk(m.mu);
            id = m.next_ticket++;
            if (m.next_ticket == 0) m.next_ticket = 1;
            const double now = now_us();
            rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
            m.last_issue_us = now;
            ts = &m.tickets[id];
            ts->pending = 1;   // held until the last slice is queued (a slice's reads may all finish before the next)
        }
        const uint32_t rb = m.row_bytes;
        std::unordered_map<uint64_t, std::pair<size_t, size_t>> by_page;   // page -> (slice serial, index in that slice's jobs)
        by_page.reserve(n);
        std::vector<Job> jobs;
        size_t serial = 0;
        for (size_t s0 = 0; s0 < n; s0 += kSlice, ++serial) {
            const size_t s1 = std::min(n, s0 + kSlice);
            jobs.clear();
            std::lock_guard<std::mutex> lk(m.mu);
            if (!m.error.empty() || !ts->error.empty()) {     // an earlier slice's read failed: the ticket does, no more reads for it
                --ts->pending;   // the hold
                m.cv_done.notify_all();
                break;
            }
            for (size_t i = s0; i < s1; ++i) {
                uint8_t* dst = out_raw + i * rb;
                ++m.stats.requests;
                if (rows[i] >= m.n_rows) { std::memset(dst, 0, rb); continue; }
                if (const uint8_t* hit = m.cache.find(rows[i])) {
                    std::memcpy(dst, hit, rb);
                    ++m.stats.cache_hits;
                    continue;
                }
                const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
                const uint64_t first = at / PAGE * PAGE;
                const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
                auto f = by_page.find(first);
                if (f != by_page.end() && f->second.first == serial) {   // a page of this slice: one read
                    Job& j = jobs[f->second.second];
                    j.length = std::max(j.length, length);
                    j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
                    ++m.stats.dedup_rows;
                    continue;
                }
                if (f != by_page.end()) {
                    // a page an earlier slice reads: when it already landed its rows are in the cache (the hit above);
                    // still in flight: read it again (rare - the same n-gram twice in a prompt, slices apart)
                    f->second = {serial, jobs.size()};
                } else {
                    by_page.emplace(first, std::make_pair(serial, jobs.size()));
                }
                Job j;
                j.offset = first;
                j.length = length;
                j.ticket = id;
                j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
                jobs.push_back(std::move(j));
            }
            ts->pending += (uint32_t) jobs.size();
            if (s1 == n) --ts->pending;   // the hold
            for (Job& j : jobs) m.queue.push_back(std::move(j));
            m.cv_work.notify_one();
            m.file.wake();
        }
        if (rearm) m.cv_work.notify_one();
        return Ticket{id};
    }
#endif
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    TicketState& ts = m.tickets[id];
    std::unordered_map<uint64_t, size_t> by_page;     // aligned offset -> index in `jobs`
    std::vector<Job> jobs;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t rb = m.row_bytes;
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) {
            std::memset(dst, 0, rb);
            continue;
        }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        const uint32_t length = (uint32_t) ((at + rb - 1) / PAGE * PAGE - first + PAGE);
        auto f = by_page.find(first);
        if (f != by_page.end()) {
            Job& j = jobs[f->second];
            j.length = std::max(j.length, length);
            j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
            ++m.stats.dedup_rows;
            continue;
        }
        by_page.emplace(first, jobs.size());
        Job j;
        j.offset = first;
        j.length = length;
        j.ticket = id;
        j.uses.push_back(Use{rows[i], (uint32_t) (at - first), dst});
        jobs.push_back(std::move(j));
    }
    // Sorted by offset: prefill chunks then read the SSD in near-sequential order.
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.offset < b.offset; });
    ts.pending = (uint32_t) jobs.size();
    const bool has_jobs = ts.pending > 0;
    for (Job& j : jobs) m.queue.push_back(std::move(j));
    if (!m.error.empty()) m.broken("");
    if (m.threaded) {
        lk.unlock();
        if (has_jobs) {
            m.cv_work.notify_one();
            m.file.wake();                         // in case the worker is blocked in the port
        } else if (rearm) {
            m.cv_work.notify_one();                // the keep-alive had lapsed: start it again
        }
    } else {
        m.pump();
    }
    return Ticket{id};
}

bool PleReader::collect(Ticket t, std::string& err) {
    Impl& m = *impl_;
    const double start = now_us();
    if (m.threaded) {
        std::unique_lock<std::mutex> lk(m.mu);
        auto it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        m.cv_done.wait(lk, [&] {
            const auto current = m.tickets.find(t.id);
            return current == m.tickets.end() || current->second.pending == 0 || !m.error.empty();
        });
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
        if (!m.error.empty() || !it->second.error.empty()) {
            err = m.error.empty() ? it->second.error : m.error;
            m.tickets.erase(it);
            return false;
        }
        m.stats.wait_us += now_us() - start;
        m.tickets.erase(it);
        return true;
    }
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    while (it->second.pending > 0 && m.error.empty()) {
        m.drain(-1);
        it = m.tickets.find(t.id);
        if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    }
    if (!m.error.empty() || !it->second.error.empty()) {
        err = m.error.empty() ? it->second.error : m.error;
        m.tickets.erase(it);
        return false;
    }
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = m.threaded && period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
void PleReader::set_injected_failures(int reads) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->fail_reads = reads;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();                     // the worker may be counting a keep-alive read
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const { return impl_->cache.used; }

// [claude] q4r1: the row cache image (probe_restore.hpp: the planner's start reads leave no PLE rows behind)
namespace {
struct CacheHead { uint64_t sets; uint32_t rb; uint32_t ways; uint64_t used; };
}  // namespace
// no read queued or in flight (the caller holds `lk` when the I/O thread runs): a completion inserts rows
// (a generic lambda: Impl is private to PleReader, only its members name it)
const auto ple_cache_idle = [](auto& m, std::unique_lock<std::mutex>& lk, std::string* why) -> bool {
    if (m.threaded)
        m.cv_done.wait_for(lk, std::chrono::seconds(5), [&] { return m.queue.empty() && !m.busy(); });
    if (m.queue.empty() && !m.busy()) return true;
    if (why) *why = "a PLE read is still in flight";
    return false;
};
bool PleReader::cache_save(std::vector<uint8_t>& image, std::string* why) const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    if (!ple_cache_idle(m, lk, why)) return false;
    const RowCache& c = m.cache;
    const CacheHead h{c.sets, c.rb, WAYS, c.used};
    const size_t nk = c.keys.size() * sizeof(uint32_t);
    image.resize(sizeof h + nk + c.next.size() + c.data.size());
    uint8_t* p = image.data();
    std::memcpy(p, &h, sizeof h);
    p += sizeof h;
    if (nk) std::memcpy(p, c.keys.data(), nk);
    p += nk;
    if (!c.next.empty()) std::memcpy(p, c.next.data(), c.next.size());
    p += c.next.size();
    if (!c.data.empty()) std::memcpy(p, c.data.data(), c.data.size());
    return true;
}
bool PleReader::cache_load(const std::vector<uint8_t>& image, std::string* why) {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    if (!ple_cache_idle(m, lk, why)) return false;
    RowCache& c = m.cache;
    CacheHead h{};
    if (image.size() < sizeof h) { if (why) *why = "image too short"; return false; }
    std::memcpy(&h, image.data(), sizeof h);
    const size_t nk = c.keys.size() * sizeof(uint32_t);
    if (h.sets != c.sets || h.rb != c.rb || h.ways != WAYS || image.size() != sizeof h + nk + c.next.size() + c.data.size()) {
        if (why) *why = "image of another geometry";
        return false;
    }
    const uint8_t* p = image.data() + sizeof h;
    if (nk) std::memcpy(c.keys.data(), p, nk);
    p += nk;
    if (!c.next.empty()) std::memcpy(c.next.data(), p, c.next.size());
    p += c.next.size();
    if (!c.data.empty()) std::memcpy(c.data.data(), p, c.data.size());
    c.used = h.used;
    return true;
}
uint64_t PleReader::cache_hash() const {
    Impl& m = *impl_;
    std::unique_lock<std::mutex> lk(m.mu, std::defer_lock);
    if (m.threaded) lk.lock();
    const RowCache& c = m.cache;
    uint64_t x = 0xcbf29ce484222325ull;
    auto put = [&x](const void* q, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(q);
        for (size_t i = 0; i < n; ++i) { x ^= (uint64_t) b[i]; x *= 0x100000001b3ull; }
    };
    put(&c.sets, sizeof c.sets);
    put(&c.used, sizeof c.used);
    if (!c.keys.empty()) put(c.keys.data(), c.keys.size() * sizeof(uint32_t));
    if (!c.next.empty()) put(c.next.data(), c.next.size());
    return x;
}

}  // namespace strata::ngram
