// src/platform/direct_file.cpp - see include/strata/platform/direct_file.hpp.
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if !defined(_WIN32) && defined(__linux__) && __has_include("strata/core/geometry_selected.hpp") && __has_include(<linux/io_uring.h>)
#define STRATA_DF_URING 1   // [claude] q4pf5: the io_uring reader (selected geometries only: the flash_next build is unchanged)
#include <csignal>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <cerrno>
#include <ctime>
#endif

namespace strata::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: STRATA_IO_THREADS, else 4 (Windows: overlapped submits) / 16 (Linux: each
/// thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("STRATA_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    std::mutex mu;                      // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF) or failed
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath((size_t) (wlen > 0 ? wlen : 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv.notify_one();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {          // a wake() packet (or an immediate completion's nudge)
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (n < max) out[n++] = Completion{WAKE_TAG, 0, true};
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        out[n++] = c;
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// perf-review F-2: a pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread
// count is the queue depth).  It replaced one synchronous pread inside `submit`, which read the n-gram table's
// rows one at a time.
struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;
#if STRATA_DF_URING
    // [claude] q4pf5: one io_uring instead of the pool (`use_uring`).  `submit` writes an SQE (under `umu`) and enters
    // the kernel only every 32 of them; `wait` enters with every SQE not yet entered and blocks for a completion; `wake`
    // posts a NOP whose completion carries WAKE_TAG.  Only the thread in `wait` reads the completion queue.
    bool want_uring = false;
    int ring = -1;
    uint8_t* sq_map = nullptr;
    size_t sq_map_sz = 0;
    uint8_t* cq_map = nullptr;
    size_t cq_map_sz = 0;
    io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr, sq_entries = 0;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    unsigned* sq_flags = nullptr;
    bool sqpoll = false;   // a kernel thread takes the SQEs (STRATA_IO_URING_SQPOLL=<idle ms>, 0 = off)
    std::mutex umu;
    unsigned unsent = 0;   // SQEs written but not yet entered (umu)

    static int enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags, const void* arg, size_t argsz) {
        return (int) syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, arg, argsz);
    }
    bool ring_open() {
        io_uring_params p;
        std::memset(&p, 0, sizeof p);
        p.flags = IORING_SETUP_CQSIZE;
        p.cq_entries = 4096;
        // the submissions are the reader's bound: ~0.65 us of block-layer work per O_DIRECT read inside io_uring_enter on
        // the one worker thread (~0.9 M reads/s).  With SQPOLL a kernel thread does it; it sleeps after `idle` ms without
        // a submission (a decode window's few reads re-wake it, a prompt's burst keeps it running).  Off by default: on the
        // engine the plain ring is as fast for fresh prompts (TP 17.6K-36.8K within 0.5 %) and decode is no slower without
        // the spinning thread (46-prompt TP 8.46 / 8.54 vs 8.51 / 8.70 ms/window); STRATA_IO_URING_SQPOLL=<idle ms> turns it on
        const char* sp = std::getenv("STRATA_IO_URING_SQPOLL");
        const unsigned idle = sp ? (unsigned) std::atoi(sp) : 0u;
        if (idle > 0) { p.flags |= IORING_SETUP_SQPOLL; p.sq_thread_idle = idle; }
        int fd = (int) syscall(__NR_io_uring_setup, 1024u, &p);
        if (fd < 0 && idle > 0) {   // no SQPOLL here: the plain ring
            std::memset(&p, 0, sizeof p);
            p.flags = IORING_SETUP_CQSIZE;
            p.cq_entries = 4096;
            fd = (int) syscall(__NR_io_uring_setup, 1024u, &p);
        }
        if (fd < 0) return false;
        sqpoll = (p.flags & IORING_SETUP_SQPOLL) != 0;
        ring = fd;
        sq_entries = p.sq_entries;
        sq_map_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_map_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        const bool single = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if (single) sq_map_sz = cq_map_sz = std::max(sq_map_sz, cq_map_sz);
        void* sm = mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        if (sm == MAP_FAILED) { ring_close(); return false; }
        sq_map = (uint8_t*) sm;
        if (single) cq_map = sq_map;
        else {
            void* cm = mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
            if (cm == MAP_FAILED) { ring_close(); return false; }
            cq_map = (uint8_t*) cm;
        }
        sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
        void* se = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (se == MAP_FAILED) { ring_close(); return false; }
        sqes = (io_uring_sqe*) se;
        sq_head = (unsigned*) (sq_map + p.sq_off.head);
        sq_tail = (unsigned*) (sq_map + p.sq_off.tail);
        sq_mask = (unsigned*) (sq_map + p.sq_off.ring_mask);
        sq_array = (unsigned*) (sq_map + p.sq_off.array);
        sq_flags = (unsigned*) (sq_map + p.sq_off.flags);
        cq_head = (unsigned*) (cq_map + p.cq_off.head);
        cq_tail = (unsigned*) (cq_map + p.cq_off.tail);
        cq_mask = (unsigned*) (cq_map + p.cq_off.ring_mask);
        cqes = (io_uring_cqe*) (cq_map + p.cq_off.cqes);
        unsent = 0;
        return true;
    }
    void ring_close() {
        if (sqes != nullptr) munmap(sqes, sqes_sz);
        if (cq_map != nullptr && cq_map != sq_map) munmap(cq_map, cq_map_sz);
        if (sq_map != nullptr) munmap(sq_map, sq_map_sz);
        if (ring >= 0) ::close(ring);
        sqes = nullptr; cq_map = sq_map = nullptr; ring = -1; unsent = 0;
    }
    /// enters the kernel with every unsent SQE (umu held); false on a hard error
    bool flush_locked() {
        if (sqpoll) {   // the kernel thread takes them; wake it when it sleeps
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            if (unsent > 0 && (__atomic_load_n(sq_flags, __ATOMIC_RELAXED) & IORING_SQ_NEED_WAKEUP) != 0)
                (void) enter(ring, 0, 0, IORING_ENTER_SQ_WAKEUP, nullptr, 0);
            unsent = 0;
            return true;
        }
        while (unsent > 0) {
            const int r = enter(ring, unsent, 0, 0, nullptr, 0);
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EBUSY) { std::this_thread::yield(); continue; }
                return false;
            }
            unsent -= std::min<unsigned>(unsent, (unsigned) r);
        }
        return true;
    }
    /// one SQE (umu held): a read, or a NOP for `wake`; makes room by entering when the queue is full
    bool push_locked(uint8_t op, uint64_t offset, void* buffer, uint32_t length, uint64_t tag) {
        for (;;) {
            const unsigned head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE), tail = *sq_tail;
            if (tail - head < sq_entries) break;
            if (!flush_locked()) return false;
            if (__atomic_load_n(sq_head, __ATOMIC_ACQUIRE) == head) std::this_thread::yield();
        }
        const unsigned tail = *sq_tail, idx = tail & *sq_mask;
        io_uring_sqe& e = sqes[idx];
        std::memset(&e, 0, sizeof e);
        e.opcode = op;
        e.fd = op == IORING_OP_NOP ? -1 : fd;
        e.addr = (uint64_t) (uintptr_t) buffer;
        e.len = length;
        e.off = offset;
        e.user_data = tag;
        sq_array[idx] = idx;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        ++unsent;
        return true;
    }
    int reap(Completion* out, int max) {
        int n = 0;
        unsigned head = *cq_head;
        const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        while (n < max && head != tail) {
            const io_uring_cqe& c = cqes[head & *cq_mask];
            out[n++] = Completion{c.user_data, c.res < 0 ? 0u : (uint32_t) c.res, c.res >= 0};
            ++head;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        return n;
    }
    int ring_wait(Completion* out, int max, int timeout_ms) {
        unsigned n_sub;
        {
            std::lock_guard<std::mutex> lk(umu);
            if (sqpoll) flush_locked();   // (wakes the kernel thread if it sleeps on unsent SQEs)
            n_sub = unsent;
            unsent = 0;
        }
        int n = reap(out, max);
        if (n > 0 || timeout_ms == 0) {
            if (n_sub > 0) {
                std::lock_guard<std::mutex> lk(umu);
                unsent += n_sub;
                flush_locked();
            }
            return n > 0 ? n : reap(out, max);
        }
        for (;;) {
            int r;
            if (timeout_ms < 0) {
                r = enter(ring, n_sub, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
            } else {
                __kernel_timespec ts{(int64_t) (timeout_ms / 1000), (long long) (timeout_ms % 1000) * 1000000ll};
                io_uring_getevents_arg ga;
                std::memset(&ga, 0, sizeof ga);
                ga.sigmask_sz = _NSIG / 8;
                ga.ts = (uint64_t) (uintptr_t) &ts;
                r = enter(ring, n_sub, 1, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG, &ga, sizeof ga);
            }
            if (r >= 0) { n_sub -= std::min<unsigned>(n_sub, (unsigned) r); }
            n = reap(out, max);
            if (n > 0 || (r < 0 && errno == ETIME)) break;
            if (r < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) break;
            if (timeout_ms > 0 && r >= 0 && n_sub == 0) break;   // a timed wait that returned without a completion
        }
        if (n_sub > 0) {
            std::lock_guard<std::mutex> lk(umu);
            unsent += n_sub;
            flush_locked();
        }
        return n;
    }
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done.push_back(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) { ::close(impl_->fd); impl_->fd = -1; }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    if (impl_->fd < 0) { err = "DirectFile: cannot open " + path; return false; }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if STRATA_DF_URING
    if (impl_->want_uring) {
        const char* v = std::getenv("STRATA_IO_URING");
        if ((v == nullptr || v[0] != '0') && impl_->ring_open()) return true;
    }
#endif
    const int n = io_threads(16);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

#if STRATA_DF_URING
void DirectFile::use_uring(bool on) { impl_->want_uring = on; }
bool DirectFile::uring() const { return impl_->ring >= 0; }
#endif

void DirectFile::close() {
    impl_->stop_pool();
#if STRATA_DF_URING
    impl_->ring_close();
#endif
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (offset % alignment() || length % alignment() || ((uintptr_t) buffer) % alignment() || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
#if STRATA_DF_URING
    if (impl_->ring >= 0) {
        std::lock_guard<std::mutex> lk(impl_->umu);
        if (!impl_->push_locked(IORING_OP_READ, offset, buffer, length, tag) ||
            ((impl_->sqpoll || impl_->unsent >= 32) && !impl_->flush_locked())) {
            err = "DirectFile: io_uring submit failed";
            return false;
        }
        return true;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv_work.notify_one();
    return true;
}

void DirectFile::wake() {
#if STRATA_DF_URING
    if (impl_->ring >= 0) {
        std::lock_guard<std::mutex> lk(impl_->umu);
        if (impl_->push_locked(IORING_OP_NOP, 0, nullptr, 0, WAKE_TAG)) impl_->flush_locked();
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
#if STRATA_DF_URING
    if (impl_->ring >= 0) return impl_->ring_wait(out, max, timeout_ms);
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace strata::platform
