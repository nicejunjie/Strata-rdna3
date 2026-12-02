// [claude] pcr ruling 3 CPU proof: the rebuilt pcr header (B-fresh predicate HEAD_BIG > HEAD > 0) vs
//   (1) pcr 6fe58e6aa (db0591463e3c) on the Q4 live table: plans + heads bit-identical;
//   (2) tpidle (production) on IQ3 live, IQ3 A1 (scale-20261128), IQ4 live: plans + heads bit-identical;
//   (3) run with STRATA_TEST_PCR=0 -> vs bfresh-20261128 on every table; with STRATA_TEST_BFRESH=0 -> vs tpidle on every table.
// usage: pcr_proof2 MODE   (MODE = main | pcr0 | bfresh0)
#include "sp_tpsp.hpp"
#include "sp_bfsp.hpp"
#include "sp_p1sp.hpp"
#include "strata/program/segment_plan.hpp"
#include <cstdio>
#include <cstring>
#include <string>
namespace sp = strata::program::segment_plan;
struct Tab { const char* name; bool on; int64_t lo, hi, ch, dpmin, pipe, head, hmin, h2, h2min, big, bigc, keep; int64_t cap; };
template <class T> T mk(const Tab& a) { T t; t.tp_on = a.on; t.tp_lo = a.lo; t.tp_hi = a.hi; t.tp_chunk = a.ch; t.dp_min = a.dpmin; t.pipe_chunk = a.pipe;
    t.head = a.head; t.head_min = a.hmin; t.head2 = a.h2; t.head2_min = a.h2min; t.head_big = a.big; t.head_big_chunk = a.bigc; t.head_tp_keep = a.keep; t.head_tp_min = 8449; return t; }
// one implementation's plan + summed heads for a cell; pcr-style headers apply the late cap on moved parts
template <class F> void setreq(F& f, int64_t v) { if constexpr (requires { f.req_prompt_n; }) f.req_prompt_n = v; }
#define DEFRUN(NS) \
template <class T> void run_##NS(const T& t, int64_t a0, int64_t n, int64_t cap, int fl, int64_t total, long long out[8]) { \
    NS::PartFacts f; f.a0 = a0; f.dp_on = true; f.layer_split = true; f.cap = cap; f.idx_block = 4; f.stream_all_min = 480; \
    f.planned = fl == 1; f.tpp_pictures = fl == 2; f.lend_no_tp = fl == 3; f.b0 = a0 + NS::dp_head(a0, 4) + n; \
    setreq(f, total); \
    const auto s = NS::legacy_plan(f, t); \
    out[0] = (int) s.path; out[1] = (int) s.lend_path; out[2] = s.want; out[3] = s.head; out[4] = s.read_chunk; out[5] = s.want_full; out[6] = s.tp_read; \
    const bool tp = s.path == NS::Path::TP, dp = s.path == NS::Path::DP; \
    long long h = 0; \
    for (size_t rows : {(size_t) 1500, (size_t) 2694, (size_t) 2906}) \
        for (size_t rdp : {(size_t) 1818, (size_t) 1940}) h = h * 7 + (long long) HEADS_##NS(t, f, s, rows, rdp, cap, total, tp, dp); \
    out[7] = h; }
#define HEADS_OLD(NS) inline size_t HEADS_##NS(const NS::Thresholds& t, const NS::PartFacts&, const NS::SegmentPlan& s, size_t rows, size_t, int64_t, int64_t total, bool tp, bool dp) { \
    return NS::head_rows(t, rows, s.want, total, true, dp, tp); }
#define HEADS_PCR(NS) inline size_t HEADS_##NS(const NS::Thresholds& t, const NS::PartFacts& f, const NS::SegmentPlan& s, size_t rows, size_t rdp, int64_t cap, int64_t total, bool tp, bool dp) { \
    int64_t lc = -1; if (tp && NS::pcr_moved(s.dp_n, NS::bfresh_req(f), cap, t)) lc = NS::pcr_late_cap(t, rdp, std::min(cap, NS::dp_step_for(s.dp_n, cap)), total, 2); \
    return NS::head_rows(t, rows, s.want, total, true, dp, tp, lc); }
HEADS_OLD(tpsp) HEADS_OLD(bfsp) HEADS_PCR(p1sp)
namespace newsp = strata::program::segment_plan;
HEADS_PCR(newsp)
DEFRUN(tpsp) DEFRUN(bfsp) DEFRUN(p1sp) DEFRUN(newsp)
int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "main";
    const Tab tabs[] = {{"q4 live", true, 8192, 28672, 28672, 18000, 18432, 1344, 49152, 2688, 245760, 2688, 32768, 1400, 40960},
                        {"iq3 live", true, 2817, 17408, 17408, 8000, 8448, 2688, 131072, -1, (int64_t) 1 << 62, 0, 32768, 900, 32768},
                        {"iq3 A1", true, 2817, 17408, 17408, 8000, 8448, 2688, 131072, -1, (int64_t) 1 << 62, 1088, 30720, 900, 32768},
                        {"iq4 live", true, 4865, 22016, 22016, 11000, 11264, 1344, 49152, 2688, 245760, 0, 32768, 800, 32768},
                        {"q4 1-gpu", false, 8192, 28672, 28672, 18000, 18432, 1344, 49152, 2688, 245760, 2688, 32768, 1400, 40960}};
    long long cells = 0, diffs = 0;
    for (const Tab& tb : tabs) {
        // the reference: main: Q4 -> pcr 6fe58e6aa, others -> tpidle; pcr0 -> bfresh; bfresh0 -> tpidle
        const bool q4 = std::strncmp(tb.name, "q4", 2) == 0;
        const int ref = mode == "pcr0" ? 1 : mode == "bfresh0" ? 0 : (q4 ? 2 : 0);
        long long td = 0, tc = 0;
        for (int64_t capv : {tb.cap, (int64_t) 28672, (int64_t) 30720})
        for (int fl = 0; fl < 4; ++fl)
        for (int64_t n = tb.lo; n <= 40960; ++n)
        for (int a0 = 0; a0 < 4; ++a0)
        for (int64_t tc0 : {(int64_t) 0, (int64_t) -1, (int64_t) 8192, (int64_t) 15360, (int64_t) 49151, (int64_t) 49152, (int64_t) 65536, (int64_t) 131071, (int64_t) 131072, (int64_t) 245760}) {
            const int64_t b0 = a0 + sp::dp_head(a0, 4) + n;
            const int64_t total = tc0 == 0 ? 0 : tc0 == -1 ? b0 : tc0 < 49151 ? b0 + tc0 : tc0;
            if (total != 0 && total < b0) continue;
            long long x[8], y[8];
            run_newsp(mk<sp::Thresholds>(tb), a0, n, capv, fl, total, y);
            if (ref == 0) run_tpsp(mk<tpsp::Thresholds>(tb), a0, n, capv, fl, total, x);
            else if (ref == 1) run_bfsp(mk<bfsp::Thresholds>(tb), a0, n, capv, fl, total, x);
            else run_p1sp(mk<p1sp::Thresholds>(tb), a0, n, capv, fl, total, x);
            ++tc;
            if (std::memcmp(x, y, sizeof x) != 0) { if (++td <= 5) std::printf("  DIFF %s n %lld a0 %d cap %lld fl %d total %lld\n", tb.name, (long long) n, a0, (long long) capv, fl, (long long) total); }
        }
        std::printf("%-8s mode %-7s vs %-7s: %lld cells, %lld diffs\n", tb.name, mode.c_str(), ref == 0 ? "tpidle" : ref == 1 ? "bfresh" : "pcr-1", tc, td);
        cells += tc; diffs += td;
    }
    std::printf("pcr proof2 %s: %lld cells, %lld diffs -> %s\n", mode.c_str(), cells, diffs, diffs ? "FAIL" : "PASS");
    return diffs ? 1 : 0;
}
