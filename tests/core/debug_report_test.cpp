// tests/core/debug_report_test.cpp - `--debug` on the engine, without a GPU: the program below plays the engine and is
// started by itself with the flag, once per case, and its report file is read back.
#include "strata/core/debug_report.hpp"
#include "strata/program/planner_c.hpp"

#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/wait.h>

namespace dbg = strata::core::debug;

static int fails = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { ++fails; std::cerr << "FAILED: " << what << "\n"; }
}
static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
static bool has(const std::string& s, const std::string& w) { return s.find(w) != std::string::npos; }

static int engine(int argc, char** argv) {
    dbg::start(argc, argv, "9.9.9");
    const std::string mode = argc > 2 ? argv[2] : "";
    for (int i = 1; i < argc; ++i) check(std::strncmp(argv[i], "--debug", 7) != 0, "the flag stays in the arguments");
    setenv("STRATA_FAKE_DEFAULT", "1", 0);
    dbg::say_env("the engine turned on for these cards");
    strata::core::progress().busy = true;
    strata::core::progress_at("waiting for the GPU at layer", 17);
    for (int i = 0; i < 700; ++i) dbg::event("window", i, 9);
    std::fprintf(stderr, "opened %s/secret-place/model.gguf\n", std::getenv("HOME"));
    if (mode == "segv") { volatile int* p = nullptr; *p = 1; }
    if (mode == "abort") std::abort();
    if (mode == "stall") { dbg::stalled(); std::abort(); }
    if (mode == "kill") ::kill(::getpid(), SIGKILL);
    if (mode == "exit1") return 1;
    if (mode == "flood") for (int i = 0; i < 120000; ++i) std::fprintf(stderr, "line %d of a very long run, with some more words in it\n", i);
    strata::core::progress().busy = false;
    return 0;
}

static std::string run(const std::string& self, const std::string& flag, const std::string& mode, int& status, const std::string& env = "") {
    static int n = 0;
    const std::string file = "/tmp/strata-debug-test-" + std::to_string(::getpid()) + "-" + std::to_string(++n) + ".txt", err = file + ".err";
    status = std::system((env + " STRATA_USER_SWITCH=7 STRATA_DEBUG_FILE=" + file + " " + self + " --engine " + flag + " " + mode + " --tokens 4711,4712 2>" + err).c_str());
    for (int i = 0; i < 100 && !has(slurp(file), "the engine process has ended") && !flag.empty(); ++i) ::usleep(50000);   // the writer ends after the engine
    const std::string s = slurp(file);
    std::remove(file.c_str());
    std::remove(err.c_str());
    return s;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--engine") == 0) return engine(argc, argv);
    int st = 0;
    const std::string self = argv[0];
    std::string s = run(self, "--debug", "ok", st);
    check(st == 0, "a normal run");
    check(has(s, "Strata debug report"), "the file is there");
    check(has(s, "engine 9.9.9, commit "), "version and commit");
    check(has(s, "STRATA_USER_SWITCH=7"), "the user's switch");
    check(has(s, "the engine turned on for these cards (1): STRATA_FAKE_DEFAULT=1"), "the engine's own default");
    check(has(s, "strata debug: exit"), "a normal exit is said");
    check(!has(s, "4711"), "the prompt's token numbers are left out");
    check(!has(s, std::string(std::getenv("HOME")) + "/"), "the home path is left out");
    check(has(s, "opened ~/secret-place"), "the home path is ~");
    s = run(self, "--debug", "segv", st);
    check(st != 0 && has(s, "SIGSEGV") && has(s, "host stack of that thread") && has(s, "window 699 9") && !has(s, "window 100 9"), "a bad memory access");
    check(has(s, "waiting for the GPU at layer\" 17"), "the stage at the crash");
    s = run(self, "--debug", "abort", st);
    check(has(s, "SIGABRT") && has(s, "end of the crash report"), "an abort");
    s = run(self, "--debug", "stall", st);
    check(has(s, "host stack of the main thread") && has(s, "window 699 9"), "a stall");
    s = run(self, "--debug", "exit1", st);
    check(has(s, "window 699 9"), "an exit inside a request");
    s = run(self, "--debug", "kill", st);
    check(has(s, "without an \"exit\" line above") && has(s, "opened ~") && !has(s, "debug: exit;"), "a kill");
    s = run(self, "--debug=2", "ok", st);
    check(has(s, "SLOWER") && has(s, "STRATA_VERIFY_TRACE=1"), "level 2 names its timers");
    s = run(self, "--debug", "flood", st);
    check(s.size() < dbg::kFileMax + 4096 && has(s, "lines left out here") && has(s, "line 119999 ") && has(s, "Strata debug report"), "the size limit");
    s = run(self, "", "segv", st);
    check(s.empty() && st != 0, "without the flag there is no file");
    s = run(self, "", "ok", st, "STRATA_DEBUG=0");
    check(s.empty() && st == 0, "STRATA_DEBUG=0 is off");
    // the planner's cache key does not move with the flag
    using strata::program::planner_c::args_env_hash;
    const uint64_t plain = args_env_hash({"strata", "--serve"}, {"STRATA_A=1"});
    check(plain == args_env_hash({"strata", "--debug", "--serve"}, {"STRATA_A=1", "STRATA_DEBUG=1", "STRATA_DEBUG_PARENT=1"}), "the cache key, level 1");
    check(plain == args_env_hash({"strata", "--serve"}, {"STRATA_A=1", "STRATA_DEBUG=2", "STRATA_DEBUG_SET=STRATA_TRACE,STRATA_X", "STRATA_TRACE=1", "STRATA_X=1"}), "level 2");
    check(plain != args_env_hash({"strata", "--serve"}, {"STRATA_A=1", "STRATA_TRACE=1"}), "a switch the user set still counts");
    if (fails == 0) std::cout << "debug_report_test: ok\n";
    return fails != 0;
}
