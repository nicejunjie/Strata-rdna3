// The address arena's book-keeping (include/strata/core/address_book.hpp): CPU only.
#include "strata/core/address_book.hpp"

#include <cstdio>
#include <vector>

static int bad = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    bad += !ok;
}

int main() {
    using B = strata::core::AddressBook;
    constexpr uint64_t G = 1ull << 30;
    B b;
    b.reset(512 * G);
    check(b.take(3 * G) == 0 && b.take(5 * G) == 3 * G && b.take(G) == 8 * G, "without returns the ranges follow one another");
    bool ok = true;
    for (int i = 0; i < 1000; ++i) {   // more than the arena holds in all
        const uint64_t a = b.take(G);
        ok = ok && a == 9 * G;
        b.give(a, G);
    }
    check(ok && b.used() == 9 * G, "1,000 ranges of 1 GiB one after the other use the addresses of one");
    b.give(3 * G, 5 * G);
    check(b.take(2 * G) == 3 * G && b.take(3 * G) == 5 * G, "a hole is used first, in parts");
    b.give(5 * G, 3 * G);
    b.give(0, 3 * G);
    b.give(3 * G, 2 * G);
    check(b.take(8 * G) == 0, "neighbours that came back join");
    check(b.take(600 * G) == B::kNone && b.take(0) == B::kNone, "what does not fit is refused");
    b.reset(4 * G);
    std::vector<uint64_t> at;
    for (int i = 0; i < 4; ++i) at.push_back(b.take(G));
    check(b.take(G) == B::kNone, "full");
    for (const int i : {2, 0, 3, 1}) b.give(at[(size_t) i], G);
    check(b.used() == 0 && b.take(4 * G) == 0, "everything given back, in any order, is one stretch again");
    std::printf("address_book_test: %s\n", bad == 0 ? "all passed" : "FAILED");
    return bad != 0;
}
