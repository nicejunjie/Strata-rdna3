// window_facts.hpp - [claude 12-24] what a captured batch window holds of its slots' K/V states besides the rows' positions: the mode the K/V is in
// (which kernels are recorded at all), the sizes the kernels take as arguments and the arrays they point at.  A layout is captured once and launched
// for as long as its key matches, so all of it belongs in the key: a slot whose K/V changed gets a new window, never an old one that reads the state
// it was made from.  In production nothing here changes after the slots are made: one key a layout, as before.
#pragma once
#if __has_include("strata/core/geometry_selected.hpp")
#include <cstdint>

namespace strata::core {
inline constexpr uint64_t kFactsSeed = 1469598103934665603ull;
inline uint64_t facts_mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}
template <class Qsa>
uint64_t qsa_facts(uint64_t h, const Qsa& q) {
    const auto at = [](const auto* p) { return (uint64_t) (uintptr_t) p; };
    for (const uint64_t v : {(uint64_t) q.kv_mode, (uint64_t) q.n_slots, (uint64_t) q.map.n_slots, (uint64_t) q.max_cells, (uint64_t) q.n_pages,
                             (uint64_t) (q.kv_int8 | q.kv_q4 << 1 | q.kv_hybrid << 2 | q.kv_rot << 3), at(q.page_table), at(q.k_pool), at(q.v_pool),
                             at(q.k_q), at(q.v_q), at(q.k_q4), at(q.v_q4), at(q.idx_pooled)})
        h = facts_mix(h, v);
    return h;
}
template <class Session>
uint64_t session_facts(uint64_t h, const Session& s) {
    for (int64_t j = 0; j < s.qsa_alloc; ++j) h = qsa_facts(h, s.qsa_states[s.qsa_ord0 + j]);
    return h;
}
}  // namespace strata::core
#endif
