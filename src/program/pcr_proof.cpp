// build: g++ -O2 -std=c++20 -Iinclude -Isrc/program src/program/pcr_proof.cpp (pcr_proof_old/ = the bfresh-20261128 header, namespace oldsp)
// [claude] per-context refill parity CPU proof (review-fable-design.md 4a): new header (pcr-20261128) vs B-fresh (bfresh-20261128),
// three live 2-GPU tables + a 1-GPU table (tp_on 0), every dp_n TP_MIN..40960, a0 % 4, flags, req classes, caps.
// Plans (path / lend / want / head / read_chunk) must be identical everywhere; head_n (rows 1500 / 2694 / 2906, DP rows 1818 / 1940)
// may differ ONLY for Q4, n 28673..32768, req < 49152, unflagged TP (pcr_moved), and there new = max(old, rows - min(KEEP, cap)).
#include "pcr_proof_old/segment_plan_bfresh.hpp"
#include "strata/program/segment_plan.hpp"
#include <cstdio>
#include <map>
#include <string>
namespace sp = strata::program::segment_plan;
template <class T> T mk(bool on, int64_t lo, int64_t hi, int64_t ch, int64_t dpmin, int64_t pipe, int64_t head, int64_t hmin, int64_t h2, int64_t h2min, int64_t big, int64_t keep) {
    T t; t.tp_on = on; t.tp_lo = lo; t.tp_hi = hi; t.tp_chunk = ch; t.dp_min = dpmin; t.pipe_chunk = pipe; t.head = head; t.head_min = hmin;
    t.head2 = h2; t.head2_min = h2min; t.head_big = big; t.head_tp_keep = keep; t.head_tp_min = 8449; return t; }
int main() {
    struct Pk { const char* q; bool on; int64_t a[11]; int64_t cap; };
    Pk packs[] = {{"q4", true, {8192, 28672, 28672, 18000, 18432, 1344, 49152, 2688, 245760, 2688, 1400}, 40960},
                  {"iq4", true, {4865, 22016, 22016, 11000, 11264, 1344, 49152, 2688, 245760, 0, 800}, 32768},
                  {"iq3", true, {2817, 17408, 17408, 8000, 8448, 2688, 131072, -1, (int64_t) 1 << 62, 0, 900}, 32768},
                  {"q4-1gpu", false, {8192, 28672, 28672, 18000, 18432, 1344, 49152, 2688, 245760, 2688, 1400}, 40960}};
    long long cells = 0, changed = 0, unexpected = 0; std::map<std::string, long long> by;
    for (const Pk& p : packs) {
        const int64_t* a = p.a;
        const sp::Thresholds tn = mk<sp::Thresholds>(p.on, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
        const oldsp::Thresholds to = mk<oldsp::Thresholds>(p.on, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]);
        for (int64_t capv : {p.cap, (int64_t) 28672, (int64_t) 30720})
        for (int fl = 0; fl < 4; ++fl)
        for (int64_t n = a[0]; n <= 40960; ++n)
        for (int a0 = 0; a0 < 4; ++a0)
        for (int64_t tc : {(int64_t) 0, (int64_t) -1, (int64_t) 8192, (int64_t) 15360, (int64_t) 49151, (int64_t) 49152, (int64_t) 49153, (int64_t) 245759, (int64_t) 245760}) {
            sp::PartFacts f; oldsp::PartFacts g;
            f.a0 = g.a0 = a0; f.dp_on = g.dp_on = true; f.layer_split = g.layer_split = true; f.cap = g.cap = capv; f.idx_block = g.idx_block = 4;
            f.stream_all_min = g.stream_all_min = 480; f.planned = g.planned = fl == 1; f.tpp_pictures = g.tpp_pictures = fl == 2; f.lend_no_tp = g.lend_no_tp = fl == 3;
            const int64_t head = sp::dp_head(a0, 4); f.b0 = g.b0 = a0 + head + n;
            const int64_t total = tc == 0 ? 0 : tc == -1 ? f.b0 : tc > 0 && tc < 49151 ? f.b0 + tc : tc;
            if (total != 0 && total < f.b0) continue;
            f.req_prompt_n = g.req_prompt_n = total;
            const sp::SegmentPlan w = sp::legacy_plan(f, tn); const oldsp::SegmentPlan o = oldsp::legacy_plan(g, to);
            ++cells;
            const bool pdiff = (int) w.path != (int) o.path || (int) w.lend_path != (int) o.lend_path || w.want != o.want || w.head != o.head ||
                               w.read_chunk != o.read_chunk || w.tp_read != o.tp_read || w.want_full != o.want_full;
            const bool tp = w.path == sp::Path::TP, dp = w.path == sp::Path::DP;
            const bool moved = tp && sp::pcr_moved(w.dp_n, sp::bfresh_req(f), capv, tn);
            size_t ho = 0, hw = 0; bool bad_val = false;
            for (size_t rows : {(size_t) 1500, (size_t) 2694, (size_t) 2906})
                for (size_t rdp : {(size_t) 1818, (size_t) 1940}) {
                    const int64_t cap = moved ? sp::pcr_late_cap(tn, rdp, std::min(capv, sp::dp_step_for(w.dp_n, capv)), total, 2) : -1;
                    const size_t x = oldsp::head_rows(to, rows, o.want, total, true, o.path == oldsp::Path::DP, o.path == oldsp::Path::TP);
                    const size_t y = sp::head_rows(tn, rows, w.want, total, true, dp, tp, cap);
                    const size_t y0 = sp::head_rows(tn, rows, w.want, total, true, dp, tp);   // late_cap -1 = old rule
                    ho += x; hw += y;
                    if (y0 != x) bad_val = true;
                    if (moved && y != std::max(x, rows > (size_t) std::min<int64_t>(1400, cap) ? rows - (size_t) std::min<int64_t>(1400, cap) : 0)) bad_val = true;
                    if (moved && cap != (int64_t) rdp / 2) bad_val = true;   // below HEAD_MIN the DP head is 0: cap = rows_dp / 2
                }
            if (!pdiff && ho == hw && !bad_val) continue;
            ++changed;
            const bool exp = !pdiff && !bad_val && moved && std::string(p.q) == "q4" && fl == 0 && n > 28672 && n <= std::min<int64_t>(capv, 32768) && total > 0 && total < 49152;
            char k[96]; std::snprintf(k, sizeof k, "%s cap %lld flags %d %s", p.q, (long long) capv, fl, exp ? "expected" : "UNEXPECTED"); ++by[k];
            if (!exp && ++unexpected <= 10) std::printf("UNEXPECTED %s n %lld a0 %d total %lld pdiff %d bad %d heads %zu -> %zu\n", p.q, (long long) n, a0, (long long) total, pdiff, bad_val, ho, hw);
        }
    }
    for (auto& [k, v] : by) std::printf("  %s: %lld cells\n", k.c_str(), v);
    std::printf("pcr proof: %lld cells, %lld changed, %lld unexpected -> %s\n", cells, changed, unexpected, unexpected ? "FAIL" : "PASS");
    return unexpected ? 1 : 0;
}
