// src/core/exit_teardown_test.cpp - [claude] exitfix-20261121 (todo (c)) ported to the 1-GPU bases (exitfix1g-20261127):
// the process-lifetime state that detached threads reach (the bounce slots, the aux-CPU state) must survive exit().  These
// trees have no host memory lock (it came with 86de97914 on the 2-GPU line), so the exitfix "sweep" and "free" cases do not
// apply; the "worker" case stays, without its host_alloc thread.  CPU only, against host-only fakes of the runtime
// (test_stubs/hostlock, test_stubs/bounce).
//
// Build (ASan; the use-after-destroy this guards against is a heap-use-after-free there):
//   c++ -std=c++20 -O1 -g -fsanitize=address -fno-omit-frame-pointer -pthread -DSTRATA_USE_HIP=1
//       -Isrc/core/test_stubs/hostlock -Isrc/core/test_stubs/bounce -Iinclude -Isrc/core
//       src/core/exit_teardown_test.cpp -o exit_teardown_test                 (one line; or -fsanitize=thread)
// Run:   ./exit_teardown_test [runs of the worker case, default 500]
//
// Each case is a child process (this binary again, with the case's name), killed at a 10 s deadline:
//   worker  three threads keep using the state (bounce_slot, aux_cpus::place_off_host, twice) and a fourth calls exit(3),
//           with a slow exit handler registered before any static.  Expected: exit code 3.
// The parent prints the runs and the runs that ended otherwise (code / signal / deadline), and exits 1 on any bad run.
#include "conversation_copy.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace CD = strata::core::conversation_detail;

static void slow_handler() { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }
static int child(const std::string& mode) {
    if (mode == "worker") {
        std::atexit(slow_handler);   // first: before any static (on the unfixed tree it runs after their destructors)
        std::string err;
        (void) strata::aux_cpus::configure("off", err);
        CD::BounceSlot* b = nullptr;
        (void) CD::bounce_slot(b);
        std::thread([&] { for (;;) { CD::BounceSlot* s = nullptr; if (CD::bounce_slot(s) == cudaSuccess) { std::lock_guard<std::mutex> l(s->mu); } } }).detach();
        std::thread([&] { for (;;) { CD::BounceSlot* s = nullptr; if (CD::bounce_slot(s) == cudaSuccess) { std::lock_guard<std::mutex> l(s->mu); } } }).detach();
        std::thread([&] { for (;;) (void) strata::aux_cpus::place_off_host(); }).detach();
        std::thread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            std::exit(3);   // exit from a worker thread while the others run
        }).detach();
        for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    return 7;
}

struct Tally { int runs = 0, bad = 0, unlocked = 0; std::string first_bad; };

static void run_case(const char* self, const char* mode, int want, int n, Tally& t, const std::string& dir) {
    for (int i = 0; i < n; ++i) {
        const std::string log = dir + "/" + mode + "-" + std::to_string(i) + ".err";
        const pid_t pid = fork();
        if (pid == 0) {
            const int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0) { dup2(fd, 2); close(fd); }
            setenv("ASAN_OPTIONS", "exitcode=66:detect_leaks=0:symbolize=0", 0);
            setenv("TSAN_OPTIONS", "exitcode=67:report_thread_leaks=0", 0);
            execl(self, self, mode, (char*) nullptr);
            _exit(127);
        }
        int st = 0; bool done = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!done) {
            const pid_t r = waitpid(pid, &st, WNOHANG);
            if (r == pid) { done = true; break; }
            if (std::chrono::steady_clock::now() > deadline) { kill(pid, SIGKILL); waitpid(pid, &st, 0); st = -1; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ++t.runs;
        std::string what;
        if (st == -1) what = "deadline";
        else if (WIFSIGNALED(st)) what = "signal " + std::to_string(WTERMSIG(st));
        else if (WEXITSTATUS(st) != want) what = "exit " + std::to_string(WEXITSTATUS(st));
        if (std::FILE* f = std::fopen(log.c_str(), "r")) {
            char line[1024];
            while (std::fgets(line, sizeof line, f)) if (std::strstr(line, "stays unlocked")) ++t.unlocked;
            std::fclose(f);
        }
        if (!what.empty()) { if (t.bad++ == 0) t.first_bad = what + " (" + log + ")"; }
        else std::remove(log.c_str());
    }
}

int main(int argc, char** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "worker"))
        return child(argv[1]);
    const int n_worker = argc >= 2 ? std::atoi(argv[1]) : 500;
    char dirt[] = "/tmp/exit_teardown_XXXXXX";
    const char* d = getenv("EXIT_TEST_DIR");
    const std::string dir = d ? d : (mkdtemp(dirt) ? dirt : "/tmp");
    struct Case { const char* mode; int want, n; } cases[] = {{"worker", 3, n_worker}};
    int bad = 0;
    for (const Case& c : cases) {
        Tally t;
        run_case("/proc/self/exe", c.mode, c.want, c.n, t, dir);
        std::printf("exit_teardown_test %-6s: %d runs, %d bad%s%s, %d \"stays unlocked\" lines\n", c.mode, t.runs, t.bad,
                    t.bad ? ", first: " : "", t.first_bad.c_str(), t.unlocked);
        bad += t.bad;
    }
    std::printf("exit_teardown_test: %s\n", bad ? "FAILED" : "passed");
    return bad ? 1 : 0;
}
