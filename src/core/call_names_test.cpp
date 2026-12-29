// [claude 12-29] CallNames: which tokens a call's name may take, and that the second draw keeps the model's distribution
#include "strata/core/call_names.hpp"
#include <cstdio>
#include <map>
using strata::core::CallNames;
static int bad = 0;
static void ok(bool x, const char* what) { if (!x) { ++bad; std::printf("FAILED %s\n", what); } }
int main() {
    std::string err; CallNames c;
    // 9 = <tool_call>, 8 = </think>; \n < function =read > ; read_image ; edit
    const std::string S = "9:8:1.2.3.4.5;1.2.3.4.6.5;1.2.3.7.5";
    ok(CallNames::parse(S, 100, c, err), "parse");
    const int32_t think[] = {9, 1, 2, 50, 51, 8};
    ok(call_names_first_bad(c, think, 6) == 6, "the thinking is free");
    const int32_t prose[] = {9, 40, 41, 9};
    ok(call_names_first_bad(c, prose, 4) == 4, "prose about the tag is free");
    const int32_t good[] = {1, 2, 3, 4, 6, 5, 60, 61, 9, 1, 2, 3, 7, 5, 62};
    ok(call_names_first_bad(c, good, 15) == 15, "two right calls");
    const int32_t wrong[] = {9, 1, 2, 3, 4, 33};
    ok(call_names_first_bad(c, wrong, 6) == 5, "read_file stops behind read");
    ok(c.fits(5) && c.fits(6) && !c.fits(33), "what may follow read");
    ok(CallNames::parse(S, 100, c, err), "parse again");
    const int32_t lost[] = {8, 9, 1, 4};
    ok(call_names_first_bad(c, lost, 4) == 3 && c.allowed()->size() == 1, "=read> without <function");
    ok(CallNames::parse("9:-1:1.2;1.3", 100, c, err), "no thinking");
    const int32_t direct[] = {9, 1, 4};
    ok(call_names_first_bad(c, direct, 3) == 2, "from the first token on");
    ok(CallNames::parse("7.7.9:-1:1.2;1.3", 100, c, err), "an opening of three ordinary tokens");
    const int32_t many[] = {7, 9, 1, 50, 7, 7, 7, 9, 1, 50};
    ok(call_names_first_bad(c, many, 10) == 9, "found behind a false start");
    ok(CallNames::parse("9:-1:1.2;1.3", 100, c, err), "and one again");
    ok(call_names_first_bad(c, direct, 3) == 2, "at the name");
    const int32_t other[] = {9, 5};
    ok(CallNames::parse("9:-1:1.2;3.2", 100, c, err) && call_names_first_bad(c, other, 2) == 2, "not strict: the first token is free");
    ok(CallNames::parse("!9:-1:1.2;3.2", 100, c, err) && call_names_first_bad(c, other, 2) == 1 && c.allowed()->size() == 2, "strict: it is not");
    ok(CallNames::parse("9:-1:1.2;1.3", 100, c, err) && call_names_first_bad(c, direct, 3) == 2, "back");
    // p(2) : p(3) : p(4) = 2 : 1 : 1, 4 is no name: drawn once, again if it was 4 -> 2 : 1
    std::vector<float> l(100, -50.f); l[2] = std::log(2.f); l[3] = 0.f; l[4] = 0.f;
    std::map<int, int> n; const int N = 400;
    for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
        const double u = (i + .5) / N * 4; int t = u < 2 ? 2 : u < 3 ? 3 : 4;
        if (!c.fits(t)) t = c.draw(l.data(), 1.0, (j + .5) / N);
        ++n[t];
    }
    ok(std::fabs(n[2] / double(N * N) - 2.0 / 3) < 0.003 && n.count(4) == 0, "the model's own distribution over the names");
    ok(c.draw(l.data(), 0.0, 0.9) == 2, "greedy: the largest");
    double sum = 0; for (int p = 0; p < 10000; ++p) { const double u = strata::core::call_names_u(7, p); ok(u >= 0 && u < 1, "u"); sum += u; }
    ok(std::fabs(sum / 10000 - 0.5) < 0.02 && strata::core::call_names_u(7, 5) == strata::core::call_names_u(7, 5), "u is even and repeats");
    for (const char* s : {"", "9", "9:8:", "9:8:1", "9:8:1.2;", "200:8:1.2", "9:8:1.200", "9:8:1.2x", "9.:8:1.2", ":8:1.2"}) ok(!CallNames::parse(s, 100, c, err), s);
    std::printf(bad ? "call names: %d failed\n" : "call names: all passed\n", bad); return bad != 0;
}
