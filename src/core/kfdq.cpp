// [claude] 2026-11-07 kfdq: park ROCr's idle utility queue while the engine is idle (Linux, AMD KFD).
//
// gfx1100 gives a process 8 compute queue slots a card. With GPU_MAX_HW_QUEUES=8 (the 2-GPU setting) HIP opens 8 queues
// and ROCr adds its internal utility queue (64 packets; GpuAgent::QueueCreate creates it before the first user queue,
// used for blit-kernel copies and cache invalidates): 9 > 8, so MES time-slices forever and both cards sit at 100% busy,
// ~95 W, while idle. Fewer HIP queues fit but decode 2-5% slower. This keeps the 9 queues while the engine submits work
// and deactivates the utility queue (AMDKFD_IOC_UPDATE_QUEUE, percentage 0 - the call ROCr itself uses - so MES unmaps it)
// after STRATA_KFDQ_IDLE_MS without any write-pointer change on any queue; the next submission reactivates it within
// STRATA_KFDQ_POLL_US. Only a card holding more than STRATA_KFDQ_SLOTS (8) queues is touched. When another process
// (a vision server, a second engine) shares the card and the card's total from KFD's sysfs is over the slots, the idle
// engine parks all of its queues on that card instead, so the other process's queues fit.
// Measured (2x RX 7900 XTX, IQ3/IQ4/Q4, 1K-128K): idle 98 + 91 W -> 5 + 13 W, prefill and ms/window equal.
//
// Mechanism: the strata executable defines and exports ioctl() (CMake: --export-dynamic-symbol=ioctl), so ROCr's
// KFD calls come here first; we record each queue's ring and read/write pointers and forward to libc.
// KFD commands match by type, number and direction with a minimum size (the build's kfd_ioctl.h and ROCr's may differ in
// struct size, e.g. 88 vs 96 bytes for create); in a PID namespace the own queues are the ones this hook recorded.
// Env: STRATA_KFDQ=0 off; STRATA_KFDQ_SLOTS (8); STRATA_KFDQ_IDLE_MS (2000); STRATA_KFDQ_POLL_US (2000);
//      STRATA_KFDQ_LOG=1 logs queue creation, park and unpark to stderr.
#if defined(__linux__) && __has_include(<linux/kfd_ioctl.h>)
#include <dirent.h>
#include <dlfcn.h>
#include <linux/kfd_ioctl.h>
#include <pthread.h>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <ctime>
#include <unistd.h>

namespace {

constexpr int kMaxQueues = 128;
struct Queue {
    int used, fd, parked, util;
    kfd_ioctl_create_queue_args a;   // as created (queue_id filled by KFD)
    uint64_t last_w;
};

Queue qs[kMaxQueues];
pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
using IoctlFn = int (*)(int, unsigned long, ...);
IoctlFn real_ioctl;
int enabled = -1, logon;
long idle_ms = 2000, poll_us = 2000, slots = 8;
int th_started;
uint32_t util_gpu_seen[16];
int n_util_gpu;

long now_ms() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000L + t.tv_nsec / 1000000L;
}

double wall() {   // unix time with ms, for the STRATA_KFDQ_LOG lines
    timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

long env_long(const char* name, long def) {
    const char* e = getenv(name);
    return e && *e ? atol(e) : def;
}

int set_pct(Queue& q, uint32_t pct) {
    kfd_ioctl_update_queue_args u{};
    u.ring_base_address = q.a.ring_base_address;
    u.queue_id = q.a.queue_id;
    u.ring_size = q.a.ring_size;
    u.queue_percentage = pct;
    u.queue_priority = q.a.queue_priority;
    return real_ioctl(q.fd, AMDKFD_IOC_UPDATE_QUEUE, &u);
}

uint32_t run_pct(const Queue& q) { return q.a.queue_percentage ? q.a.queue_percentage : 100; }

int gpu_queues(uint32_t gpu) {
    int n = 0;
    for (auto& q : qs) n += q.used && q.a.gpu_id == gpu;
    return n;
}

// System-wide compute queues on one GPU (every process, from KFD's sysfs) and how many belong to other processes.
int sys_queues(uint32_t gpu, int* others) {
    int n = 0;
    *others = 0;
    char path[600], buf[32];
    bool seen_self = false;
    DIR* pd = opendir("/sys/class/kfd/kfd/proc");
    if (!pd) return -1;
    while (dirent* pe = readdir(pd)) {
        if (pe->d_name[0] < '0' || pe->d_name[0] > '9') continue;
        bool mine = atoi(pe->d_name) == static_cast<int>(getpid());
        seen_self |= mine;
        snprintf(path, sizeof path, "/sys/class/kfd/kfd/proc/%s/queues", pe->d_name);
        DIR* qd = opendir(path);
        if (!qd) continue;
        while (dirent* qe = readdir(qd)) {
            if (qe->d_name[0] < '0' || qe->d_name[0] > '9') continue;
            unsigned long g = 0, ty = 9;
            snprintf(path, sizeof path, "/sys/class/kfd/kfd/proc/%s/queues/%s/gpuid", pe->d_name, qe->d_name);
            if (FILE* f = fopen(path, "r")) { if (fgets(buf, sizeof buf, f)) g = strtoul(buf, nullptr, 10); fclose(f); }
            snprintf(path, sizeof path, "/sys/class/kfd/kfd/proc/%s/queues/%s/type", pe->d_name, qe->d_name);
            if (FILE* f = fopen(path, "r")) { if (fgets(buf, sizeof buf, f)) ty = strtoul(buf, nullptr, 10); fclose(f); }
            if (g == gpu && ty == 0) { n++; if (!mine) (*others)++; }   // type 0 = compute (AQL); SDMA queues map elsewhere
        }
        closedir(qd);
    }
    closedir(pd);
    // In a PID namespace (Docker, Podman) getpid() is the namespace's PID while KFD's sysfs lists host PIDs, so no
    // entry is ours and every queue of ours would count as another process's (an idle card then parks all 9). The
    // queues this hook recorded are ours, so the rest of the card's total belongs to other processes.
    if (!seen_self) { *others = n - gpu_queues(gpu); if (*others < 0) *others = 0; }
    return n;
}

void* watcher(void*) {
    long last_act = now_ms();
    bool parked = false;
    for (;;) {
        usleep(parked ? poll_us : 20000);
        bool act = false;
        pthread_mutex_lock(&mu);
        for (auto& q : qs) {
            if (!q.used) continue;
            uint64_t w = *reinterpret_cast<volatile uint64_t*>(static_cast<uintptr_t>(q.a.write_pointer_address));
            uint64_t r = *reinterpret_cast<volatile uint64_t*>(static_cast<uintptr_t>(q.a.read_pointer_address));
            if (w != q.last_w || r != w) act = true;
            q.last_w = w;
        }
        long t = now_ms();
        if (act) last_act = t;
        if (parked && act) {
            for (auto& q : qs)
                if (q.used && q.parked) {
                    double t0 = wall();
                    int rc = set_pct(q, run_pct(q));
                    q.parked = 0;
                    if (logon) fprintf(stderr, "[kfdq %.3f] unpark gpu %u q %u rc %d ioctl_ms %.2f\n", wall(), q.a.gpu_id, q.a.queue_id, rc, (wall() - t0) * 1e3);
                }
            parked = false;
        } else if (!parked && t - last_act >= idle_ms) {
            // Per GPU: park the utility queue when this process alone holds more than the slots; when other processes
            // also hold queues there (e.g. a vision server) and the card's total is over the slots, park every queue
            // of this idle process so the rest fit.
            uint32_t gpus[16];
            bool all[16] = {};
            int ng = 0;
            for (auto& q : qs) {
                if (!q.used || ng == 16) continue;
                bool seen = false;
                for (int g = 0; g < ng; g++) seen |= gpus[g] == q.a.gpu_id;
                if (seen) continue;
                int others = 0, tot = sys_queues(q.a.gpu_id, &others);
                // Our own queues can exceed the slots even without the utility queue: HIP pools GPU_MAX_HW_QUEUES per
                // stream priority, so a high-priority stream (q4_lite's K/V prefetch) opens one more. Park them all then.
                const int own = gpu_queues(q.a.gpu_id);
                int util = 0;
                for (auto& u : qs) util += u.used && u.util && u.a.gpu_id == q.a.gpu_id;
                const bool own_over = own - util > slots;
                all[ng] = (tot > slots && others > 0) || own_over;
                if (logon && own_over) fprintf(stderr, "[kfdq %.3f] gpu %u: %d own queues, %d without the utility queue, over %ld slots -> park all\n", wall(), q.a.gpu_id, own, own - util, slots);
                else if (logon && all[ng]) fprintf(stderr, "[kfdq %.3f] gpu %u shared: %d compute queues, %d of other processes -> park all %d of ours\n", wall(), q.a.gpu_id, tot, others, gpu_queues(q.a.gpu_id));
                gpus[ng++] = q.a.gpu_id;
            }
            for (auto& q : qs) {
                if (!q.used || q.parked) continue;
                int g = 0;
                while (g < ng && gpus[g] != q.a.gpu_id) g++;
                if (g < ng && (all[g] || (q.util && gpu_queues(q.a.gpu_id) > slots))) {
                    double t0 = wall();
                    int rc = set_pct(q, 0);
                    if (rc == 0) { q.parked = 1; parked = true; }
                    if (logon) fprintf(stderr, "[kfdq %.3f] park gpu %u q %u rc %d ioctl_ms %.2f\n", wall(), q.a.gpu_id, q.a.queue_id, rc, (wall() - t0) * 1e3);
                }
            }
            if (!parked) last_act = t;   // nothing over the slots: look again after another idle period
        }
        pthread_mutex_unlock(&mu);
    }
    return nullptr;
}

void init() {
    real_ioctl = reinterpret_cast<IoctlFn>(dlsym(RTLD_NEXT, "ioctl"));
    const char* e = getenv("STRATA_KFDQ");
    enabled = !(e && e[0] == '0');
    idle_ms = env_long("STRATA_KFDQ_IDLE_MS", 2000);
    poll_us = env_long("STRATA_KFDQ_POLL_US", 2000);
    slots = env_long("STRATA_KFDQ_SLOTS", 8);
    logon = (e = getenv("STRATA_KFDQ_LOG")) && e[0] == '1';
}

// A KFD command matched by type and number, not by the whole request: the request's size bits come from the
// kfd_ioctl.h each side was built with, and KFD itself dispatches on the number. TheRock 7.10's ROCr creates queues
// with 0xc0604b02 (96-byte args) while Ubuntu 24.04's header gives 0xc0584b02 (88), so an exact compare never matched
// and nothing was parked. A larger struct only appends fields; only the header's own size is read.
// [claude] 2026-11-10 follow-up: the direction bits must match too (no unrelated 'K' ioctl with the same number), and a
// caller's struct may be smaller than this header's as long as it holds every field the hook reads (`min`): an older
// ROCr against a newer header is matched as well, and only the caller's bytes are copied (see create below).
inline bool kfd_cmd(unsigned long req, unsigned long want, size_t min) {
    return _IOC_TYPE(req) == _IOC_TYPE(want) && _IOC_NR(req) == _IOC_NR(want) && _IOC_DIR(req) == _IOC_DIR(want) &&
           _IOC_SIZE(req) >= min;
}
// create: every field read (ring/rptr/wptr addresses, ring_size, gpu_id, queue_type, percentage, priority, queue_id) lies
// in the prefix up to queue_id, which every KFD version shares
constexpr size_t kCreateMin = offsetof(kfd_ioctl_create_queue_args, queue_id) + sizeof(uint32_t);

}  // namespace

extern "C" __attribute__((visibility("default"))) int ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void* arg = va_arg(ap, void*);
    va_end(ap);
    if (enabled < 0) init();
    if (!enabled) return real_ioctl(fd, req, arg);
    if (kfd_cmd(req, AMDKFD_IOC_CREATE_QUEUE, kCreateMin)) {
        pthread_mutex_lock(&mu);
        int rc = real_ioctl(fd, req, arg);
        auto* a = static_cast<kfd_ioctl_create_queue_args*>(arg);
        if (rc == 0 && a->queue_type == KFD_IOC_QUEUE_TYPE_COMPUTE_AQL) {
            for (auto& q : qs)
                if (!q.used) {
                    q = Queue{};
                    q.used = 1; q.fd = fd;
                    q.a = kfd_ioctl_create_queue_args{};   // the caller's bytes only (its struct may be the smaller one)
                    std::memcpy(&q.a, a, _IOC_SIZE(req) < sizeof q.a ? _IOC_SIZE(req) : sizeof q.a);
                    // The first AQL queue of each GPU is ROCr's utility queue (created right before the first user
                    // queue, at ROCr's minimum AQL size: 4 KB; HIP queues are 1 MB).
                    bool seen = false;
                    for (int g = 0; g < n_util_gpu; g++) seen |= util_gpu_seen[g] == a->gpu_id;
                    if (!seen && a->ring_size <= 65536 && n_util_gpu < 16) { util_gpu_seen[n_util_gpu++] = a->gpu_id; q.util = 1; }
                    if (logon) fprintf(stderr, "[kfdq %.3f] create gpu %u q %u ring %u util %d\n", wall(), a->gpu_id, a->queue_id, a->ring_size, q.util);
                    break;
                }
            if (!th_started) {
                th_started = 1;
                pthread_t th;
                if (pthread_create(&th, nullptr, watcher, nullptr) == 0) pthread_detach(th);
            }
        }
        pthread_mutex_unlock(&mu);
        return rc;
    }
    if (kfd_cmd(req, AMDKFD_IOC_DESTROY_QUEUE, sizeof(kfd_ioctl_destroy_queue_args))) {
        pthread_mutex_lock(&mu);
        auto* d = static_cast<kfd_ioctl_destroy_queue_args*>(arg);
        for (auto& q : qs)
            if (q.used && q.fd == fd && q.a.queue_id == d->queue_id) {
                if (q.parked) set_pct(q, run_pct(q));
                q.used = 0;
            }
        int rc = real_ioctl(fd, req, arg);
        pthread_mutex_unlock(&mu);
        return rc;
    }
    if (kfd_cmd(req, AMDKFD_IOC_UPDATE_QUEUE, sizeof(kfd_ioctl_update_queue_args))) {
        pthread_mutex_lock(&mu);
        auto* u = static_cast<kfd_ioctl_update_queue_args*>(arg);
        for (auto& q : qs)
            if (q.used && q.fd == fd && q.a.queue_id == u->queue_id) {
                if (u->queue_percentage) q.a.queue_percentage = u->queue_percentage;
                q.a.queue_priority = u->queue_priority;
                q.parked = 0;   // the runtime set it itself: active again
            }
        int rc = real_ioctl(fd, req, arg);
        pthread_mutex_unlock(&mu);
        return rc;
    }
    return real_ioctl(fd, req, arg);
}
#endif
