// kv_slots_for_rows: the slots a streamed K/V needs so that every block a window's rows select finds one.
//   g++ -std=c++20 -Iinclude tests/core/kv_slots_test.cpp -o kv_slots_test && ./kv_slots_test
#include "strata/kernels/kv_stream.hpp"

#include <cstdio>
#include <set>

using namespace strata::kernels;

int main() {
    int bad = 0;
    const QsaShapes s = qsa_real_shapes();
    const int64_t width = qsa_selection_width(kTopkMaxCells, s);
    for (const int64_t rows : {1, 8, 16, 32}) {
        // the worst selections: whole indexer blocks and the open tail, no block shared between two rows
        std::set<int64_t> blocks;
        int64_t cell = 0;
        for (int64_t r = 0; r < rows; ++r, cell = (cell / s.page_size + 1) * s.page_size)
            for (int64_t i = 0; i < width; ++i) blocks.insert(cell++ / s.page_size);
        if ((int64_t) blocks.size() != kv_slots_for_rows(rows, s)) {
            std::fprintf(stderr, "FAIL: %lld rows select %zu blocks, kv_slots_for_rows says %lld\n", (long long) rows, blocks.size(), (long long) kv_slots_for_rows(rows, s));
            ++bad;
        }
    }
    // the floor until now was 20,480 cells: enough for 8 rows of one conversation, not for 16; nor are 32,768
    if (kv_slots_for_rows(8, s) * s.page_size > 20480 || kv_slots_for_rows(16, s) * s.page_size <= 32768) { std::fprintf(stderr, "FAIL: the known sizes\n"); ++bad; }
    std::printf("kv_slots_test: %s (16 rows: %lld cells)\n", bad ? "FAIL" : "ok", (long long) (kv_slots_for_rows(16, s) * s.page_size));
    return bad;
}
