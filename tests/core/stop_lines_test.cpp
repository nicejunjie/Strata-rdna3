// Whose request a STOP line ends (include/strata/core/stop_lines.hpp): CPU only.
#include "strata/core/stop_lines.hpp"

#include <cstdio>

static int bad = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    bad += !ok;
}

int main() {
    using strata::core::StopLines;
    std::atomic<bool> stop{false};
    const std::string a = "BGEN 0 100 req=7 temperature=0.6 1,2,3", b = "BGEN 1 100 req=8 1,2,3", old = "BGEN 0 100 1,2,3";
    {
        StopLines s(stop);
        check(StopLines::request_of(a) == 7 && StopLines::request_of(old) == 0 && StopLines::request_of("SAVE /x req=3") == 0, "the number of a line");
        s.read(a);
        s.begin(a, true);
        check(!stop, "a request starts without a STOP");
        s.read(b);                         // the next request's line is here already
        check(s.read("STOP 7") && stop, "STOP 7 behind the line of request 8 ends request 7, which runs");
        check(!s.stopped(b), "request 8 waits on");
        s.begin(b, true);
        check(!stop, "request 8 starts without that STOP");
        s.read("STOP 7");
        check(!stop, "a late STOP for a request that has ended ends nobody");
    }
    {
        StopLines s(stop);
        s.read(a);
        s.begin(a, true);
        s.read(b);
        s.read("STOP 8");
        check(!stop && s.stopped(b), "STOP 8 ends the request that waits, not the one that runs");
        s.begin(b, false);
        check(stop, "and it is stopped if it begins after all");
        const std::string c = "GEN 100 req=9 1";
        s.read(c);
        s.begin(c, true);
        check(!stop, "nothing is left for the next request");
    }
    {
        StopLines s(stop);
        s.read(old);
        s.begin(old, true);
        s.read("STOP");
        check(stop, "the old form ends the request that runs");
        s.read(old);
        s.begin(old, true);
        check(!stop, "a STOP before the line is stale");
        s.read(old);
        s.read("STOP");
        check(s.stopped(old), "the old form ends the last line's request while it waits");
        s.begin(old, true);
        check(stop, "... also when it begins");
        s.begin(old, false);
        check(!stop, "... unless a STOP between requests does not count (no shared pool)");
        check(!s.read("QUIT") && !s.read("BSTOP 1"), "other lines go on to the loop");
    }
    {   // a bare STOP while the last line's request waits behind the one that runs (a shared pool)
        const std::string c = "BGEN 1 100 4,5,6";
        StopLines s(stop);
        s.read(old);
        s.begin(old, true);
        s.read(c);
        s.read("STOP");
        check(!stop, "the old form leaves the request that runs alone when another line came after it");
        s.begin(c, true);
        check(stop, "... and ends the one it was for");
        s.read(old);
        s.begin(old, true);
        check(!stop, "... and nobody else");
        s.read(c);
        s.begin(c, true);                  // seen once, then held until the pool has room
        s.read("STOP");
        check(stop && s.stopped(c), "a request that began and is held is ended too");
    }
    {
        StopLines s(stop);
        s.read(old);
        s.begin(old, false);
        s.read(b);
        s.read("STOP");
        check(stop, "no shared pool: it ends what runs, as before");
        s.begin(b, false);
        check(!stop, "... and not the next one");
    }
    std::printf("stop_lines_test: %s\n", bad == 0 ? "all passed" : "FAILED");
    return bad != 0;
}
