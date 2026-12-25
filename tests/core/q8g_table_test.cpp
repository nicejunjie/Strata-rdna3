// The exp2 table's bucket index (kernels/cpu/q8_gpu_order.cpp): an index left by another table with as many records is not used.
#include "strata/kernels/cpu/q8_gpu_order.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

static void write_table(const std::string& path, uint32_t first, uint32_t step) {
    std::string b;
    for (uint32_t i = 0; i < 200000; ++i) {
        const uint32_t k = first + i * step;
        b.append((const char*) &k, 4);
        b.push_back((char) 1);
    }
    std::ofstream(path, std::ios::binary) << b;
}
// the records of the table (first, step) that a fresh process finds in `path`, of 1,000 asked; -1: not loaded
static int found(const std::string& path, bool check, uint32_t first, uint32_t step) {
    std::fflush(stdout);
    int fd[2];
    if (pipe(fd) != 0) return -1;
    if (fork() == 0) {   // (one table a process)
        int n = -1;
        if (strata::kernels::cpu::q8g_load_table(path, check).empty()) {
            n = 0;
            for (uint32_t i = 0; i < 1000; ++i) {
                const uint32_t k = first + i * 197 * step;
                float a, b;
                const uint32_t beside = k + 1;
                std::memcpy(&a, &k, 4);
                std::memcpy(&b, &beside, 4);   // not in the table; exp2 of both rounds to the same or nearly
                const float ga = strata::kernels::cpu::q8g_gpu_exp2(a), gb = strata::kernels::cpu::q8g_gpu_exp2(b);
                n += ga != gb;
            }
        }
        (void) !write(fd[1], &n, sizeof n);
        _exit(0);
    }
    int n = -1;
    (void) !read(fd[0], &n, sizeof n);
    close(fd[0]);
    close(fd[1]);
    wait(nullptr);
    return n;
}

int main() {
    if (!__builtin_cpu_supports("avx512vnni")) { std::puts("q8g_table_test: skipped (no AVX-512)"); return 0; }
    char dir[] = "/tmp/q8g-table-XXXXXX";
    if (mkdtemp(dir) == nullptr) return 1;
    const std::string p = std::string(dir) + "/t.bin";
    // tiny positive arguments: exp2 is 1 for all of them, so only a record of the table makes a difference
    const uint32_t a0 = 0x20000000u, b0 = 0x28000001u, step = 211;
    write_table(p, a0, step);
    const int own = found(p, true, a0, step), again = found(p, false, a0, step);
    write_table(p, b0, step);
    const int other = found(p, false, b0, step), after = found(p, false, b0, step);
    std::printf("  records found: own table %d, its index read again %d, another table of the same size %d, then %d\n", own, again, other, after);
    const bool ok = own == 1000 && again == 1000 && other == 1000 && after == 1000;
    std::remove((p + ".idx").c_str());
    std::remove(p.c_str());
    rmdir(dir);
    std::printf("q8g_table_test: %s\n", ok ? "all passed" : "FAILED");
    return ok ? 0 : 1;
}
