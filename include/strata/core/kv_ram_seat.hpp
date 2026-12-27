// [claude 12-27] docs/MULTISTREAM-SOLO-POOL.md 16: a seat whose K/V stays in host RAM, on runs of the shared pool.  Plain arithmetic, no device.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
namespace strata::core {
/// Where the block keys of such a seat lie: a run given to keys holds key rows in its K area, its V area and its key area.  Rows count from the layer's K
/// array on (the seat's idx_pooled), in units of one key; the layers lie at one stride, so one table is right for all.
struct KvKeyRuns {
    int64_t unit = 0;                          ///< pages a run
    int64_t area[3] = {0, 0, 0};               ///< rows a run holds in its K, V and key area
    int64_t base[3] = {0, 0, 0};               ///< first row of the area's array
    int64_t rows() const { return area[0] + area[1] + area[2]; }
    /// offsets and bytes a page of the layer's K, V and key arrays; false: a key does not fall on whole rows, or groups of eight would be cut
    bool set(int64_t unit_, uint64_t k_off, uint64_t k_per, uint64_t v_off, uint64_t v_per, uint64_t key_off, uint64_t key_bytes) {
        unit = unit_;
        const uint64_t off[3] = {k_off, v_off, key_off}, per[3] = {k_per, v_per, key_bytes};
        for (int a = 0; a < 3; ++a) {
            const uint64_t run = per[a] * (uint64_t) unit;
            if (key_bytes == 0 || off[a] < k_off || (off[a] - k_off) % key_bytes != 0 || run % (8 * key_bytes) != 0) return false;
            area[a] = (int64_t) (run / key_bytes);
            base[a] = (int64_t) ((off[a] - k_off) / key_bytes);
        }
        return base[2] + area[2] <= INT32_MAX;
    }
    int64_t runs_for(int64_t pages) const { return (pages + rows() - 1) / rows(); }
    /// table[q] for pages [q0, q1): the row of page q's key, `runs` the seat's key runs in order
    bool fill(const std::vector<int32_t>& runs, int64_t q0, int64_t q1, int32_t* table) const {
        if (q0 < 0 || q1 > (int64_t) runs.size() * rows()) return false;
        for (int64_t q = q0; q < q1; ++q) {
            const int64_t r = runs[(size_t) (q / rows())];
            int64_t i = q % rows();
            int a = 0;
            while (i >= area[a]) i -= area[a++];
            const int64_t row = base[a] + r * area[a] + i;
            if (row < 0 || row > INT32_MAX) return false;
            table[q] = (int32_t) row;
        }
        return true;
    }
};
/// Contiguous stretches of a host image's pages.  The smallest hole that is large enough.
struct KvStretches {
    struct Hole { int64_t at, n; };
    std::vector<Hole> holes;                   ///< by address, never touching
    explicit KvStretches(int64_t pages = 0) { if (pages > 0) holes.push_back({0, pages}); }
    int64_t largest() const { int64_t m = 0; for (const Hole& h : holes) m = std::max(m, h.n); return m; }
    int64_t take(int64_t n) {
        size_t best = holes.size();
        for (size_t k = 0; k < holes.size(); ++k) if (holes[k].n >= n && (best == holes.size() || holes[k].n < holes[best].n)) best = k;
        if (n <= 0 || best == holes.size()) return -1;
        const int64_t at = holes[best].at;
        holes[best].at += n; holes[best].n -= n;
        if (holes[best].n == 0) holes.erase(holes.begin() + (long) best);
        return at;
    }
    /// false: some of it is free already (nothing changed)
    bool give(int64_t at, int64_t n) {
        if (n <= 0 || at < 0) return false;
        size_t k = 0;
        while (k < holes.size() && holes[k].at < at) ++k;
        if ((k > 0 && holes[k - 1].at + holes[k - 1].n > at) || (k < holes.size() && at + n > holes[k].at)) return false;
        const bool l = k > 0 && holes[k - 1].at + holes[k - 1].n == at, r = k < holes.size() && at + n == holes[k].at;
        if (l && r) { holes[k - 1].n += n + holes[k].n; holes.erase(holes.begin() + (long) k); }
        else if (l) holes[k - 1].n += n;
        else if (r) { holes[k].at = at; holes[k].n += n; }
        else holes.insert(holes.begin() + (long) k, {at, n});
        return true;
    }
};
}  // namespace strata::core
