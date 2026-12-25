// window_facts_test.cpp - [claude 12-24] every fact a batch window's capture reads of a slot changes the layout's key (CPU; needs a geometry build's include path)
#include "strata/core/window_facts.hpp"

#include <cstdio>
#include <functional>
#include <set>
#include <vector>

struct Map { int64_t n_slots = 64; };
struct Q {
    int kv_mode = 0; int64_t n_slots = 64, max_cells = 65536, n_pages = 64; Map map;
    bool kv_int8 = true, kv_q4 = false, kv_hybrid = false, kv_rot = false;
    const int32_t* page_table = nullptr; const uint16_t *k_pool = nullptr, *v_pool = nullptr; const int8_t *k_q = nullptr, *v_q = nullptr;
    const uint8_t *k_q4 = nullptr, *v_q4 = nullptr; const float* idx_pooled = nullptr;
};
struct S { int64_t qsa_alloc = 0, qsa_ord0 = 0; Q* qsa_states = nullptr; };

int main() {
    static int32_t i32; static uint16_t u16; static int8_t i8; static uint8_t u8; static float f;
    const std::vector<std::function<void(Q&)>> ch = {
        [](Q& q) { q.kv_mode = 1; }, [](Q& q) { q.n_slots = 65; }, [](Q& q) { q.map.n_slots = 65; }, [](Q& q) { q.max_cells = 131072; }, [](Q& q) { q.n_pages = 65; },
        [](Q& q) { q.kv_int8 = false; }, [](Q& q) { q.kv_q4 = true; }, [](Q& q) { q.kv_hybrid = true; }, [](Q& q) { q.kv_rot = true; },
        [](Q& q) { q.page_table = &i32; }, [](Q& q) { q.k_pool = &u16; }, [](Q& q) { q.v_pool = &u16; }, [](Q& q) { q.k_q = &i8; }, [](Q& q) { q.v_q = &i8; },
        [](Q& q) { q.k_q4 = &u8; }, [](Q& q) { q.v_q4 = &u8; }, [](Q& q) { q.idx_pooled = &f; }};
    int bad = 0;
    std::set<uint64_t> seen;
    std::vector<Q> base(12);
    const auto key = [](std::vector<Q>& v) { const S s{(int64_t) v.size(), 0, v.data()}; return strata::core::session_facts(strata::core::kFactsSeed, s); };
    const uint64_t k0 = key(base);
    seen.insert(k0);
    if (key(base) != k0) { ++bad; std::printf("FAIL: not repeatable\n"); }
    for (size_t l = 0; l < base.size(); ++l)
        for (size_t c = 0; c < ch.size(); ++c) {
            std::vector<Q> v = base;
            ch[c](v[l]);
            if (!seen.insert(key(v)).second) { ++bad; std::printf("FAIL: change %zu in layer %zu keeps a key\n", c, l); }
        }
    std::printf("window_facts_test: %zu keys, %d failures\n", seen.size(), bad);
    return bad != 0;
}
