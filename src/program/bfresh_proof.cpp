// [claude] B-fresh CPU proof (review-fable-derivation.md): old (req = 0, today's rule) vs new (req = the whole prompt) path / lend path /
// want / head / read_chunk and head_rows, over the three live 2-GPU tables, every dp_n TP_MIN..40960, a0 % 4, flags, totals classes.
// Expected changes only: Q4, dp_n 28673..32768, total < 49152, unflagged: DP -> TP, chunk ceil256(n), head 0 -> max(0, rows - KEEP).
#include "strata/program/segment_plan.hpp"
#include <cstdio>
#include <map>
#include <string>
namespace sp = strata::program::segment_plan;
int main() {
    struct P { const char* q; sp::Thresholds t; int64_t cap; };
    auto mk = [](int64_t lo, int64_t hi, int64_t ch, int64_t dpmin, int64_t pipe, int64_t head, int64_t hmin, int64_t h2, int64_t h2min,
                 int64_t big, int64_t keep) { sp::Thresholds t; t.tp_on = true; t.tp_lo = lo; t.tp_hi = hi; t.tp_chunk = ch; t.dp_min = dpmin;
        t.pipe_chunk = pipe; t.head = head; t.head_min = hmin; t.head2 = h2; t.head2_min = h2min; t.head_big = big; t.head_tp_keep = keep;
        t.head_tp_min = 8449; return t; };
    P packs[] = {{"q4", mk(8192, 28672, 28672, 18000, 18432, 1344, 49152, 2688, 245760, 2688, 1400), 40960},
                 {"iq4", mk(4865, 22016, 22016, 11000, 11264, 1344, 49152, 2688, 245760, 0, 800), 32768},
                 {"iq3", mk(2817, 17408, 17408, 8000, 8448, 2688, 131072, -1, (int64_t) 1 << 62, 0, 900), 32768}};
    long long cells = 0, changed = 0, unexpected = 0;
    std::map<std::string, long long> by;
    for (const P& p : packs)
        for (int64_t capv : {p.cap, (int64_t) 28672, (int64_t) 30720})
            for (int fl = 0; fl < 4; ++fl)
                for (int64_t n = p.t.tp_lo; n <= 40960; ++n)
                    for (int a = 0; a < 4; ++a)
                        for (int64_t tc : {(int64_t) 0, (int64_t) -1, (int64_t) 8192, (int64_t) 49151, (int64_t) 49152, (int64_t) 49153, (int64_t) 245759, (int64_t) 245760}) {
                            sp::PartFacts f; f.a0 = a; f.dp_on = true; f.layer_split = true; f.cap = capv; f.idx_block = 4; f.stream_all_min = 480;
                            f.planned = fl == 1; f.tpp_pictures = fl == 2; f.lend_no_tp = fl == 3;
                            const int64_t head = sp::dp_head(a, 4); f.b0 = a + head + n;
                            const int64_t total = tc == 0 ? 0 : tc == -1 ? f.b0 : tc == 8192 ? f.b0 + 8192 : tc;
                            sp::SegmentPlan o = sp::legacy_plan(f, p.t);
                            f.req_prompt_n = total;
                            sp::SegmentPlan w = sp::legacy_plan(f, p.t);
                            ++cells;
                            const bool tpo = o.path == sp::Path::TP, tpw = w.path == sp::Path::TP;
                            size_t ho = 0, hw = 0;
                            for (size_t rows : {(size_t) 1500, (size_t) 2906}) {
                                ho += sp::head_rows(p.t, rows, o.want, total, true, o.path == sp::Path::DP, tpo);
                                hw += sp::head_rows(p.t, rows, w.want, total, true, w.path == sp::Path::DP, tpw);
                            }
                            const bool diff = o.path != w.path || o.lend_path != w.lend_path || o.want != w.want || o.head != w.head ||
                                              o.read_chunk != w.read_chunk || ho != hw;
                            if (!diff) continue;
                            ++changed;
                            const bool exp = std::string(p.q) == "q4" && fl != 1 && fl != 2 && fl != 3 && n > 28672 && n <= std::min<int64_t>(capv, 32768) &&
                                             total > 0 && total < 49152 && o.path == sp::Path::DP && tpw &&
                                             w.read_chunk == std::min<int64_t>(capv, (n + 255) / 256 * 256);
                            char k[96]; std::snprintf(k, sizeof k, "%s cap %lld flags %d %s", p.q, (long long) capv, fl, exp ? "expected" : "UNEXPECTED");
                            ++by[k];
                            if (!exp) { if (++unexpected <= 10) std::printf("UNEXPECTED %s n %lld a0 %d total %lld: %s/%s want %lld chunk %lld -> %s/%s want %lld chunk %lld heads %zu -> %zu\n",
                                p.q, (long long) n, a, (long long) total, sp::path_name(o.path), sp::path_name(o.lend_path), (long long) o.want, (long long) o.read_chunk,
                                sp::path_name(w.path), sp::path_name(w.lend_path), (long long) w.want, (long long) w.read_chunk, ho, hw); }
                        }
    for (auto& [k, v] : by) std::printf("  %s: %lld cells\n", k.c_str(), v);
    std::printf("bfresh proof: %lld cells, %lld changed, %lld unexpected -> %s\n", cells, changed, unexpected, unexpected ? "FAIL" : "PASS");
    return unexpected ? 1 : 0;
}
