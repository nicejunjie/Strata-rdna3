// include/strata/core/debug_report.hpp - `--debug` / STRATA_DEBUG=1: what a bug report needs from the engine.
//
// Off (the default): every entry point is one test of a plain int, nothing is written, no thread or handler exists.
// Level 1 is cheap by design: the request path stores pointers and integers in a ring (no lock, no text, no GPU call);
// a thread samples the watchdog's stage once a second; the ring, the stage and the host stack are printed only when the
// engine dies or stalls.  Level 2 also turns on the engine's own per-window and per-phase timers, which are slower.
//
// Under the server (STRATA_DEBUG_PARENT=1) everything goes to stderr: serve/debugreport.py copies the engine log into the
// report file, cleaned.  Started by hand on Linux the engine writes the file itself: a small child process gets a copy of
// stderr, so what was printed before a crash or a kill is in the file.
#pragma once

#include "strata/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <execinfo.h>
#include <fcntl.h>
#include <poll.h>
#include <pwd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif
#if !defined(_WIN32)
extern char** environ;
#endif

namespace strata::core::debug {

inline int g_level = 0;                         ///< set once at the top of main, before any thread
inline bool on() { return g_level > 0; }

// ---- the ring: the last steps of the requests (what a STRATA_TRACE line would have said), written without formatting
struct Event {
    std::atomic<const char*> what{nullptr};     ///< a string literal
    int64_t a = 0, b = 0, ms = 0;
};
inline constexpr uint64_t kRing = 512;
inline Event g_ring[kRing];
inline std::atomic<uint64_t> g_next{0};
inline void push(const char* what, int64_t a, int64_t b) {
    Event& e = g_ring[g_next.fetch_add(1, std::memory_order_relaxed) % kRing];
    e.a = a;
    e.b = b;
    e.ms = progress_now_ms();
    e.what.store(what, std::memory_order_release);
}
inline void event(const char* what, int64_t a = -1, int64_t b = -1) {
    if (g_level > 0) push(what, a, b);
}

/// The ring and the stage, newest last.  Uses only snprintf into a local buffer and write(2): also from a signal handler.
inline void put(int fd, const char* s, int n) {
#if defined(_WIN32)
    (void) fd;
    std::fwrite(s, 1, (size_t) n, stderr);
#else
    while (n > 0) {
        const ssize_t k = ::write(fd, s, (size_t) n);
        if (k <= 0) return;
        s += k;
        n -= (int) k;
    }
#endif
}
inline void dump_ring(int fd) {
    char l[256];
    auto line = [&](int n) { put(fd, l, std::min<int>(n, (int) sizeof l - 1)); };
    const Progress& p = progress();
    const int64_t now = progress_now_ms();
    const char* where = p.where.load();
    line(std::snprintf(l, sizeof l, "strata debug: a request was %srunning; stage \"%s\" %lld (prompt chunk %lld) for %lld ms; %llu steps, "
                                    "%llu layers served since the start\n",
                       p.busy.load() ? "" : "not ", where ? where : "?", (long long) p.detail.load(), (long long) p.chunk.load(),
                       (long long) (p.since_ms.load() ? now - p.since_ms.load() : 0), (unsigned long long) p.beats.load(),
                       (unsigned long long) p.ticks.load()));
    const uint64_t end = g_next.load(), n = std::min<uint64_t>(end, 160);
    line(std::snprintf(l, sizeof l, "strata debug: the last %llu steps (ms before now, step, two numbers):\n", (unsigned long long) n));
    for (uint64_t i = end - n; i < end; ++i) {
        const Event& e = g_ring[i % kRing];
        const char* w = e.what.load(std::memory_order_acquire);
        if (w != nullptr) line(std::snprintf(l, sizeof l, "  -%lld %s %lld %lld\n", (long long) (now - e.ms), w, (long long) e.a, (long long) e.b));
    }
}

/// Before an exit that runs no handlers (std::_Exit): the last steps.
inline std::atomic<bool> g_ring_said{false};
inline void leaving() {
    if (on() && !g_ring_said.exchange(true)) dump_ring(2);
}

// ---- the environment: what the user set, what the engine added
inline bool our_prefix(const std::string& k) {
    for (const char* p : {"STRATA_", "GPU_", "HSA_", "HIP_", "ROC_", "ROCR_", "AMD_", "CUDA_"})
        if (k.compare(0, std::strlen(p), p) == 0) return k.compare(0, 12, "STRATA_DEBUG") != 0;
    return false;
}
inline std::map<std::string, std::string> env_now() {
    std::map<std::string, std::string> m;
#if defined(_WIN32)
    char** e = _environ;
#else
    char** e = environ;
#endif
    for (; e != nullptr && *e != nullptr; ++e) {
        const std::string kv = *e;
        const size_t q = kv.find('=');
        if (q == std::string::npos || !our_prefix(kv.substr(0, q))) continue;
        const std::string k = kv.substr(0, q);
        const bool hide = k.find("KEY") != std::string::npos || k.find("TOKEN") != std::string::npos || k.find("SECRET") != std::string::npos ||
                          k.find("HOSTS") != std::string::npos;
        m[k] = hide ? "<set>" : kv.substr(q + 1);
    }
    return m;
}
inline std::map<std::string, std::string>& env_seen() { static std::map<std::string, std::string> m; return m; }
/// Prints the switches that differ from the last call; the first call prints what the engine was started with.
inline void say_env(const char* who) {
    if (!on()) return;
    const auto now = env_now();
    auto& seen = env_seen();
    std::string s;
    int n = 0;
    for (const auto& [k, v] : now) {
        const auto it = seen.find(k);
        if (it != seen.end() && it->second == v) continue;
        s += " " + k + "=" + v;
        ++n;
    }
    std::fprintf(stderr, "strata debug: switches %s (%d):%s\n", who, n, n ? s.c_str() : " none");
    seen = now;
}

// ---- how this binary was built
/// src/core/build_info.cpp, a file of its own: a new commit recompiles that one, not the engine
const char* build_commit();
const char* build_options();
inline void say_build(const char* version) {
    std::fprintf(stderr, "strata debug: engine %s, commit %s, compiler %s, options %s\n", version, build_commit(), __VERSION__, build_options());
}

// ---- crashes
#if defined(__linux__)
inline constexpr int kSignals[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT};
inline struct sigaction g_before[NSIG];
inline std::atomic<bool> g_dying{false};
inline void on_crash(int sig, siginfo_t* info, void* ctx) {
    if (!g_dying.exchange(true)) {
        char l[256];
        int n = std::snprintf(l, sizeof l, "strata debug: signal %d (%s) at address %p in thread %ld\n", sig,
                              sig == SIGSEGV ? "SIGSEGV, a bad memory access" : sig == SIGABRT ? "SIGABRT, the engine or a library stopped itself"
                              : sig == SIGBUS ? "SIGBUS" : sig == SIGILL ? "SIGILL, an instruction this CPU does not have" : "SIGFPE",
                              info != nullptr && sig != SIGABRT ? info->si_addr : nullptr, (long) ::gettid());
        put(STDERR_FILENO, l, n);
        void* bt[64];
        ::alarm(20);   // should the report itself hang (a lock the crashed code holds), the process still ends
        const int k = ::backtrace(bt, 64);
        put(STDERR_FILENO, "strata debug: host stack of that thread:\n", 41);
        ::backtrace_symbols_fd(bt, k, STDERR_FILENO);
        if (!g_ring_said.exchange(true)) dump_ring(STDERR_FILENO);
        put(STDERR_FILENO, "strata debug: end of the crash report\n", 38);
        ::alarm(0);
    }
    // what was there before (a library's handler, or the default: the core dump) decides how the process ends
    const struct sigaction& old = g_before[sig];
    if ((old.sa_flags & SA_SIGINFO) != 0 && old.sa_sigaction != nullptr) { old.sa_sigaction(sig, info, ctx); return; }
    if (old.sa_handler != SIG_DFL && old.sa_handler != SIG_IGN && old.sa_handler != nullptr) { old.sa_handler(sig); return; }
    std::signal(sig, SIG_DFL);
    ::raise(sig);
}
inline void take_signals() {   // (again from the sampler: another part of the engine may install its own later)
    for (int s : kSignals) {
        struct sigaction cur {};
        if (::sigaction(s, nullptr, &cur) != 0 || ((cur.sa_flags & SA_SIGINFO) != 0 && cur.sa_sigaction == &on_crash)) continue;
        g_before[s] = cur;
        struct sigaction a {};
        a.sa_sigaction = &on_crash;
        a.sa_flags = SA_SIGINFO | SA_ONSTACK;
        ::sigemptyset(&a.sa_mask);
        ::sigaction(s, &a, nullptr);
    }
}
#endif

#if defined(__linux__)
inline void on_ask_stack(int) {
    void* bt[64];
    const int k = ::backtrace(bt, 64);
    ::backtrace_symbols_fd(bt, k, STDERR_FILENO);
}
#endif
/// The watchdog is about to stop the engine: the ring, and where the engine's main thread stands.
inline void stalled() {
    if (!on()) return;
    leaving();
#if defined(__linux__)
    put(2, "strata debug: host stack of the main thread:\n", 45);
    struct sigaction a {};
    a.sa_handler = &on_ask_stack;
    a.sa_flags = SA_RESTART;
    ::sigemptyset(&a.sa_mask);
    ::sigaction(SIGUSR2, &a, nullptr);
    if (::tgkill(::getpid(), ::getpid(), SIGUSR2) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(300));
#endif
}

inline void say_limits() {
#if defined(__linux__)
    struct utsname u {};
    struct rlimit rl {};
    ::uname(&u);
    ::getrlimit(RLIMIT_MEMLOCK, &rl);
    std::fprintf(stderr, "strata debug: kernel %s, %ld logical processors, %.1f GiB of RAM, memlock limit ", u.release, ::sysconf(_SC_NPROCESSORS_ONLN),
                 (double) ::sysconf(_SC_PHYS_PAGES) * (double) ::sysconf(_SC_PAGESIZE) / 1073741824.0);
    if (rl.rlim_cur == RLIM_INFINITY) std::fprintf(stderr, "unlimited\n");
    else std::fprintf(stderr, "%llu MiB\n", (unsigned long long) (rl.rlim_cur >> 20));
#endif
}

/// Once a second: the stage goes into the ring when it changes, and a step that stands still is said early (the watchdog waits 60 s).
inline void start_sampler() {
    std::thread([] {
        const char* last = nullptr;
        int64_t last_detail = -2;
        uint64_t beats = 0;
        int still = 0;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
#if defined(__linux__)
            take_signals();
#endif
            const Progress& p = progress();
            if (!p.busy.load()) { still = 0; last = nullptr; continue; }
            const char* w = p.where.load();
            const int64_t d = p.detail.load();
            if (w != last || d != last_detail) event(w, d, p.chunk.load());
            last = w;
            last_detail = d;
            const uint64_t b = p.beats.load();
            still = b == beats ? still + 1 : 0;
            beats = b;
            if (still == 10 || still == 30)
                std::fprintf(stderr, "strata debug: no step has finished for %d s: \"%s\" %lld, prompt chunk %lld\n", still, w ? w : "?", (long long) d,
                             (long long) p.chunk.load());
        }
    }).detach();
}

// ---- the engine started by hand: its own report file
#if defined(__linux__)
/// The same cleaning as the server's, for what the engine can print: home path, account and computer name.
struct Cleaner {
    std::vector<std::pair<std::string, std::string>> words;   // whole words
    std::string home;
    Cleaner() {
        if (const char* h = std::getenv("HOME"); h != nullptr && std::strlen(h) > 3) home = h;
        while (!home.empty() && home.back() == '/') home.pop_back();
        char host[256] = "";
        ::gethostname(host, sizeof host - 1);
        const struct passwd* pw = ::getpwuid(::getuid());
        add(pw != nullptr ? pw->pw_name : "", "<user>");
        add(host, "<host>");
    }
    void add(const std::string& w, const char* as) {
        static const char* common[] = {"root", "user", "strata", "admin", "ubuntu", "debian", "docker", "localhost", "gpu", "cpu", "amd", "linux",
                                       "engine", "server", "test", "model", "models", "main", "data", "home"};
        if (w.size() < 2) return;
        for (const char* c : common) if (w == c) return;
        words.push_back({w, as});
    }
    static bool word_char(char c) { return std::isalnum((unsigned char) c) != 0 || c == '_'; }
    std::string operator()(std::string s) const {
        if (!home.empty())
            for (size_t i = 0; (i = s.find(home, i)) != std::string::npos; ++i) s.replace(i, home.size(), "~");
        if (size_t i = s.find("/home/"); i != std::string::npos) {   // another account's folder
            for (; i != std::string::npos; i = s.find("/home/", i + 1)) {
                size_t e = i + 6;
                while (e < s.size() && s[e] != '/' && s[e] != ' ' && s[e] != ':' && s[e] != ',') ++e;
                s.replace(i, e - i, "~");
            }
        }
        for (const auto& [w, as] : words)
            for (size_t i = 0; (i = s.find(w, i)) != std::string::npos;) {
                const bool whole = (i == 0 || !word_char(s[i - 1])) && (i + w.size() == s.size() || !word_char(s[i + w.size()]));
                if (whole) { s.replace(i, w.size(), as); i += as.size(); }
                else i += w.size();
            }
        return s;
    }
};

inline constexpr size_t kFileMax = (size_t) 4 << 20, kFileHead = (size_t) 1 << 20, kFileTail = (size_t) 3 << 19;
/// The child: stderr's copy goes to the terminal as it is and to the file cleaned; it ends when the engine's last writer is gone.
inline void copy_loop(int in, int terminal, int file, const std::string& path) {
    const Cleaner clean;
    std::string part;
    size_t size = (size_t) ::lseek(file, 0, SEEK_END), cut_at = 0;
    long long dropped = 0;
    auto store = [&](const std::string& t) {
        if (file < 0 || ::write(file, t.data(), t.size()) != (ssize_t) t.size()) return;
        size += t.size();
        if (size <= kFileMax) return;
        std::string all(size, 0);   // too large: the first part and the latest lines stay
        if (::pread(file, all.data(), size, 0) != (ssize_t) size) return;
        const size_t head = cut_at ? cut_at : all.rfind('\n', kFileHead) + 1, tail = all.find('\n', size - kFileTail) + 1;
        const bool again = cut_at != 0;
        dropped += std::count(all.begin() + (long) head, all.begin() + (long) tail, '\n') - (again ? 1 : 0);
        cut_at = head;
        const std::string next = all.substr(0, head) + "... " + std::to_string(dropped) + " lines left out here to keep this file small ...\n" + all.substr(tail);
        const std::string tmp = path + ".tmp";
        const int f = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_APPEND, 0600);
        if (f < 0) return;
        if (::write(f, next.data(), next.size()) == (ssize_t) next.size() && ::rename(tmp.c_str(), path.c_str()) == 0) {
            ::dup2(f, file);
            size = next.size();
        }
        ::close(f);
    };
    char buf[65536];
    for (;;) {
        const ssize_t n = ::read(in, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        put(terminal, buf, (int) n);
        part.append(buf, (size_t) n);
        const size_t e = part.rfind('\n');
        if (e == std::string::npos) continue;
        std::string out;
        for (size_t a = 0; a <= e;) {
            const size_t b = part.find('\n', a);
            out += clean(part.substr(a, b - a)) + "\n";
            a = b + 1;
        }
        part.erase(0, e + 1);
        store(out);
    }
    if (!part.empty()) store(clean(part) + "\n");
    store("strata debug: the engine process has ended (without an \"exit\" line above: it crashed or was killed)\n");
}
/// False when the file could not be made: the engine goes on without it.
inline bool own_file() {
    std::string path;
    int file = -1;
    char stamp[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
    const char* asked = std::getenv("STRATA_DEBUG_FILE");
    std::vector<std::string> places;
    if (asked != nullptr && *asked) places.push_back(asked);
    places.push_back(std::string("strata-debug-engine-") + stamp + ".txt");
    places.push_back(std::string("/tmp/strata-debug-engine-") + stamp + "-" + std::to_string(::getpid()) + ".txt");
    for (const std::string& p : places)
        if ((file = ::open(p.c_str(), O_CREAT | O_EXCL | O_RDWR | O_APPEND | O_CLOEXEC, 0600)) >= 0) { path = p; break; }
    if (file < 0) { std::fprintf(stderr, "strata debug: no report file could be made; the messages stay here\n"); return false; }
    static const char head[] =
        "Strata debug report (format 1, the engine alone)\n"
        "It holds the engine's messages, its options and switches, and facts about this computer and its graphics cards.\n"
        "It holds no prompt or reply text, no token numbers, no user or computer name. Please look through it before you attach it.\n"
        "To add the system's facts: python3 rdna3/doctor.py --report --log <this file>\n\n";
    int fd[2];
    if (::write(file, head, sizeof head - 1) < 0 || ::pipe(fd) != 0) { ::close(file); return false; }
    const pid_t child = ::fork();   // before any thread and before the GPU runtime starts
    if (child == 0) {
        std::signal(SIGINT, SIG_IGN);   // Ctrl+C is for the engine; its last messages are still wanted
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGHUP, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
        ::close(fd[1]);
        ::close(STDIN_FILENO);
        ::close(STDOUT_FILENO);
        copy_loop(fd[0], STDERR_FILENO, file, path);
        ::_exit(0);
    }
    ::close(fd[0]);
    ::close(file);
    if (child < 0) { ::close(fd[1]); return false; }
    ::dup2(fd[1], STDERR_FILENO);
    ::close(fd[1]);
    std::fprintf(stderr, "strata debug: report file %s\n", path.c_str());
    static std::string said = path;
    std::atexit([] { std::fprintf(stderr, "strata debug: exit; the report file is %s\n", said.c_str()); });
    return true;
}
#endif

inline int parse_level(const char* v) {
    if (v == nullptr || *v == 0 || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0) return 0;
    return std::strcmp(v, "2") == 0 ? 2 : 1;
}

/// The top of main.  Takes --debug / --debug=N out of the arguments.  Level 2's switches are read by static initialisers
/// too, so by hand the program starts itself again with them in the environment.
inline void start(int& argc, char** argv, const char* version) {
    int asked = -1, w = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--debug") == 0) asked = std::max(asked, 1);
        else if (std::strncmp(argv[i], "--debug=", 8) == 0) asked = parse_level(argv[i] + 8);
        else argv[w++] = argv[i];
    }
    if (w != argc) { argc = w; argv[argc] = nullptr; }
    const int level = asked >= 0 ? asked : parse_level(std::getenv("STRATA_DEBUG"));
    if (level <= 0) return;
#if defined(_WIN32)
    _putenv_s("STRATA_DEBUG", std::to_string(level).c_str());
#else
    setenv("STRATA_DEBUG", std::to_string(level).c_str(), 1);
    if (level >= 2 && std::getenv("STRATA_DEBUG_SET") == nullptr) {
        std::string set;
        for (const char* k : {"STRATA_TRACE", "STRATA_VERIFY_TRACE", "STRATA_DECODE_TIMING", "STRATA_PREFILL_TIMING", "STRATA_TP_TIMING",
                              "STRATA_OWN_DISPATCH_LOG", "STRATA_KFDQ_LOG"}) {
            if (std::getenv(k) != nullptr) continue;
            setenv(k, "1", 1);
            set += (set.empty() ? "" : ",") + std::string(k);
        }
        setenv("STRATA_DEBUG_SET", set.c_str(), 1);
#if defined(__linux__)
        ::execv("/proc/self/exe", argv);   // (returns only when it failed: then the switches read at first use still apply)
#endif
    }
#endif
    g_level = level;
#if defined(__linux__)
    if (std::getenv("STRATA_DEBUG_PARENT") == nullptr) {
        own_file();
        std::string line;
        bool hide = false;
        for (int i = 1; i < argc; ++i) {   // --tokens is a prompt
            line += std::string(" ") + (hide ? "<left out>" : argv[i]);
            hide = std::strcmp(argv[i], "--tokens") == 0 || std::strcmp(argv[i], "--tokens-file") == 0;
        }
        std::fprintf(stderr, "strata debug: options:%s\n", line.c_str());
    }
    void* warm[1];
    ::backtrace(warm, 1);   // loads the unwinder now, not inside a signal handler
    take_signals();
#endif
    say_build(version);
    say_limits();
    if (level >= 2) std::fprintf(stderr, "strata debug: level 2: every window and prompt phase is timed; the engine is SLOWER, do not measure speed with it\n");
    say_env("at the start");
    std::atexit([] { if (progress().busy.load()) leaving(); });   // it ends in the middle of a request: an error it reported itself
    start_sampler();
}

}  // namespace strata::core::debug
