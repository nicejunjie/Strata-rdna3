// nc_spec_sampling_test.cpp - CPU regression tests for nc_sampling.hpp:
// distribution construction (min_p/top_k/top_p/temperature), greedy parity, and
// exact speculative accept/residual-resample statistics with deterministic
// one-hot proposals. No shared-seed parity is assumed; empirical frequencies
// over independent seeds are checked against the analytic target distribution.
#include "nc_sampling.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <vector>

using namespace strata::nemochonk;

static void expect_near(double got, double want, double tol, const char* what) {
    if (std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL %s: got %.6f want %.6f (tol %.6f)\n", what, got, want, tol);
        std::abort();
    }
}

static std::vector<double> exact_probs(const NcSamplingDist& d) {
    std::vector<double> p(d.ids.size(), 0.0);
    for (size_t i = 0; i < d.ids.size(); ++i) p[i] = d.w[i] / d.total;
    return p;
}

static void test_distribution_filters() {
    // logits chosen so that after temp=1 softmax p = [0.5, 0.25, 0.125, 0.0625, 0.0625].
    const float lg[5] = {std::log(0.5f), std::log(0.25f), std::log(0.125f),
                         std::log(0.0625f), std::log(0.0625f)};
    NcSamplingDist d;
    NcSamplingParams sp{};
    sp.temp = 1.0f; sp.top_p = 1.0f; sp.min_p = 0.0f; sp.top_k = 0;
    nc_sampling_dist(lg, 5, sp, d);
    assert(d.ids.size() == 5 && !d.greedy);
    auto p = exact_probs(d);
    // argmax tie order: highest first; our logits are strictly decreasing.
    const double pv0[5] = {0.5, 0.25, 0.125, 0.0625, 0.0625};
    for (int i = 0; i < 5; ++i) expect_near(p[(size_t)i], pv0[i], 1e-6, "softmax");

    // min_p is relative to the maximum probability: 0.2 drops ratios < 0.2
    // (ids 3/4 are 0.125 of max), leaving the same three candidates.
    sp.min_p = 0.2f;
    nc_sampling_dist(lg, 5, sp, d);
    assert(d.ids.size() == 3);
    p = exact_probs(d);
    expect_near(p[0], 0.5 / 0.875, 1e-6, "min_p renormalize");

    // top_k=2 keeps the two largest, then renormalizes.
    sp.min_p = 0.0f; sp.top_k = 2;
    nc_sampling_dist(lg, 5, sp, d);
    assert(d.ids.size() == 2 && d.ids[0] == 0 && d.ids[1] == 1);
    p = exact_probs(d);
    expect_near(p[0], 2.0 / 3.0, 1e-6, "top_k renormalize");

    // top_p=0.8 keeps 0.5+0.25+0.125? Prefix 0.75 < 0.8, so keeps 3.
    sp.top_k = 0; sp.top_p = 0.8f;
    nc_sampling_dist(lg, 5, sp, d);
    assert(d.ids.size() == 3);
    // Temperatures rescale the softmax.
    sp.top_p = 1.0f; sp.temp = 2.0f;
    nc_sampling_dist(lg, 5, sp, d);
    p = exact_probs(d);
    double z = 0.0;
    for (double x : {0.5, 0.25, 0.125, 0.0625, 0.0625}) z += std::sqrt(x);
    expect_near(p[0], std::sqrt(0.5) / z, 1e-6, "temperature");

    // Greedy ignores filters.
    sp.temp = 0.0f; sp.top_p = 0.01f; sp.top_k = 1;
    nc_sampling_dist(lg, 5, sp, d);
    assert(d.greedy && d.ids.size() == 1 && d.ids[0] == 0);
}

static void test_greedy_and_boundaries() {
    NcSamplingDist d;
    d.ids = {2, 0, 1};
    d.w = {1.0};
    d.total = 1.0;
    d.greedy = true;
    std::mt19937_64 rng(7);
    bool ok = false;
    assert(nc_spec_accept_or_resample(d, 2, rng, ok) == 2 && ok);
    assert(nc_spec_accept_or_resample(d, 1, rng, ok) == 2 && !ok);

    // Probability mass entirely on the draft: must always accept, no underflow.
    d.greedy = false;
    d.w = {1.0};
    d.total = 1.0;
    assert(nc_spec_accept_or_resample(d, 2, rng, ok) == 2 && ok);
    // Draft outside support: always resample from p excluding the draft (p unchanged).
    d.ids = {1, 0};
    d.w = {0.25, 0.75};
    d.total = 1.0;
    int seen0 = 0;
    for (int i = 0; i < 20000; ++i) {
        std::mt19937_64 r((uint64_t)(1000 + i) * 0x9E3779B97F4A7C15ull);
        int tok = nc_spec_accept_or_resample(d, 4, r, ok);
        assert(!ok && (tok == 0 || tok == 1));
        seen0 += (tok == 0);
    }
    expect_near(seen0 / 20000.0, 0.75, 0.02, "unsupported draft residual");
}

static void test_single_draft_exactness() {
    // Target distribution p = [0.05, 0.2, 0.35, 0.3, 0.1].
    const double pv[5] = {0.05, 0.2, 0.35, 0.3, 0.1};
    std::vector<float> lg(5);
    for (int i = 0; i < 5; ++i) lg[(size_t)i] = (float)std::log(pv[i]);
    NcSamplingParams sp{};
    sp.temp = 1.0f; sp.top_p = 1.0f; sp.min_p = 0.0f; sp.top_k = 0;
    NcSamplingDist d;
    nc_sampling_dist(lg.data(), 5, sp, d);
    // The sampler sorts candidates by descending logit: ids [2,3,1,4,0].
    const int order_ids[5] = {2, 3, 1, 4, 0};
    for (int i = 0; i < 5; ++i) assert(d.ids[(size_t)i] == order_ids[i]);
    const int trials = 40000;
    for (int draft = 0; draft < 5; ++draft) {
        int hit[5] = {}, accepted = 0;
        int sorted_rank = 0;
        while (d.ids[(size_t)sorted_rank] != draft) ++sorted_rank;
        const double pd = pv[draft];
        for (int i = 0; i < trials; ++i) {
            std::mt19937_64 r((uint64_t)(draft + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)i * 0xD1B54A32D192ED03ull);
            bool ok = false;
            int out = nc_spec_accept_or_resample(d, draft, r, ok);
            ++hit[out];
            accepted += ok;
        }
        expect_near((double)accepted / trials, pd, 4.5 * std::sqrt(pd * (1.0 - pd) / trials) + 1e-4, "accept probability");
        for (int x = 0; x < 5; ++x) {
            const double want = pv[x];
            const double tol = 4.5 * std::sqrt(want * (1.0 - want) / trials) + 1e-4;
            expect_near((double)hit[x] / trials, want, tol, "single-draft final marginal");
        }
    }
}

static void test_chain_joint_distribution() {
    // Five tokens with simple target distributions per verify row.
    const int V = 5;
    const int D = 3;
    const double pv[D + 1][V] = {
        {0.05, 0.10, 0.20, 0.25, 0.40},
        {0.30, 0.25, 0.20, 0.15, 0.10},
        {0.10, 0.40, 0.20, 0.20, 0.10},
        {0.25, 0.15, 0.30, 0.20, 0.10},
    };
    float lgv[D + 1][V];
    for (int r = 0; r <= D; ++r)
        for (int x = 0; x < V; ++x) lgv[r][x] = (float)std::log(pv[r][x]);
    NcSamplingParams sp{};
    sp.temp = 1.0f; sp.top_p = 1.0f; sp.min_p = 0.0f; sp.top_k = 0;
    // Draft chain is fixed: [4, 3, 2]. q is one-hot at each position.
    const std::vector<int> drafts = {4, 3, 2};
    const int trials = 200000;
    std::unordered_map<int, int> first_hist;
    int accepted_hist[D + 1] = {};
    for (int i = 0; i < trials; ++i) {
        std::mt19937_64 r((uint64_t)i * 0x9E3779B97F4A7C15ull ^ 0xA5A5A5A5A5A5A5A5ull);
        auto target_logits = [&](int row) -> const float* { return lgv[row]; };
        std::vector<int> out;
        int acc = nc_spec_verify_drafts(drafts, V, sp, target_logits, r, out);
        assert(acc >= 0 && acc <= D);
        assert((int)out.size() == acc + 1);
        ++accepted_hist[acc];
        ++first_hist[out[0]];
        // Returned tokens after the first rejection must be a single replacement.
        if (acc < D) assert((int)out.size() == acc + 1);
    }
    // First emitted token marginal must equal p0 exactly.
    for (int x = 0; x < V; ++x)
        expect_near((double)first_hist[x] / trials, pv[0][x], 0.012, "chain first-token marginal");
    // Exact accepted-count distribution: first k accepted, then draft k rejected;
    // accepted == D means all drafts passed and a bonus token follows.
    double reach = 1.0;
    for (int k = 0; k < D; ++k) {
        const double pk = pv[k][drafts[(size_t)k]];
        expect_near((double)accepted_hist[k] / trials, reach * (1.0 - pk), 0.012,
                     "chain accepted-count probability");
        reach *= pk;
    }
    expect_near((double)accepted_hist[D] / trials, reach, 0.012, "chain all-accepted probability");
}

static void test_filtered_speculative_exactness() {
    // Filters change p; speculative sampling must target the filtered distribution.
    const float lg[5] = {std::log(0.5f), std::log(0.25f), std::log(0.125f),
                         std::log(0.0625f), std::log(0.0625f)};
    NcSamplingParams sp{};
    sp.temp = 1.0f; sp.top_p = 0.8f; sp.min_p = 0.0f; sp.top_k = 0;
    NcSamplingDist d;
    nc_sampling_dist(lg, 5, sp, d);
    auto pd = exact_probs(d);
    const int trials = 40000;
    for (int draft = 0; draft < 5; ++draft) {
        int hit[5] = {};
        for (int i = 0; i < trials; ++i) {
            std::mt19937_64 r((uint64_t)(draft + 17) * 0x9E3779B97F4A7C15ull ^ (uint64_t)i * 0x94D049BB133111EBull);
            bool ok = false;
            int out = nc_spec_accept_or_resample(d, draft, r, ok);
            ++hit[out];
        }
        for (int x = 0; x < 5; ++x) {
            auto it = std::find(d.ids.begin(), d.ids.end(), x);
            double want = (it != d.ids.end()) ? pd[(size_t)(it - d.ids.begin())] : 0.0;
            const double tol = 4.5 * std::sqrt(want * (1.0 - want) / trials) + 1e-4;
            expect_near((double)hit[x] / trials, want, tol, "filtered speculative marginal");
        }
    }
}

static void test_all_accepted_counts_0_to_5() {
    // Deterministic point-mass proposals (neural argmax or suffix) for depths 1..5.
    // Every accepted count 0..D is forced with exact target laws, and the
    // replacement/bonus token is checked, including filtered distributions.
    const int V = 7;
    NcSamplingParams sp{};
    sp.temp = 1.0f; sp.top_p = 0.95f; sp.min_p = 0.0f; sp.top_k = 0;
    for (int D = 1; D <= 5; ++D) {
        std::vector<int> drafts((size_t)D);
        for (int i = 0; i < D; ++i) drafts[(size_t)i] = i;
        for (int k = 0; k <= D; ++k) {
            std::vector<std::array<float, 7>> lgv((size_t)(D + 1));
            for (int r = 0; r <= D; ++r) {
                for (int x = 0; x < V; ++x) lgv[(size_t)r][(size_t)x] = -30.0f;
                // Draft r is accepted when r < k (strong peak on r), rejected at
                // r == k with a strong peak on r + 2; after all accepted the last
                // row's bonus is the deterministic peak at 6 (or draft 4? see below).
                if (r < k) lgv[(size_t)r][(size_t)r] = 30.0f;
                else if (r == k && k < D) lgv[(size_t)r][(size_t)((r + 2) % V)] = 30.0f;
                else if (r == D) lgv[(size_t)r][6] = 30.0f;
                else lgv[(size_t)r][(size_t)r] = 30.0f;
            }
            auto target_logits = [&](int row) -> const float* { return lgv[(size_t)row].data(); };
            std::mt19937_64 rng((uint64_t)(D * 101 + k) * 0x9E3779B97F4A7C15ull);
            std::vector<int> out;
            int acc = nc_spec_verify_drafts(drafts, V, sp, target_logits, rng, out);
            assert(acc == k);
            assert((int)out.size() == k + 1);
            for (int i = 0; i < k; ++i) assert(out[(size_t)i] == drafts[(size_t)i]);
            if (k < D) {
                assert(out[(size_t)k] == ((k + 2) % V));
            } else {
                assert(out[(size_t)D] == 6); // bonus token after full acceptance
            }
        }
    }
}

static void test_vocab_scan() {
    std::mt19937 rng(42);
    for (int n : {1, 2, 3, 4, 7, 8, 9, 15, 17, 127, 262144}) {
        std::vector<float> logits(n+1);
        float* x = logits.data()+1; // deliberately unaligned
        for (int i = 0; i < n; ++i) x[i] = float(int(rng()%41)-20);
        x[n-1] = 24.f;
        if (n > 9) x[7] = -INFINITY;
        for (float cut : {-100.f, 0.f, 18.f, 24.f, 25.f}) {
            std::vector<std::pair<float, int>> got, ref;
            float high = x[0];
            for (int i = 0; i < n; ++i) {
                if (x[i] > high) high = x[i];
                if (x[i] >= cut) ref.emplace_back(x[i], i);
            }
            nc_sampling_filter(x, n, cut, got);
            assert(got == ref && nc_sampling_max(x, n) == high);
        }
    }
}

int main() {
    test_vocab_scan();
    test_distribution_filters();
    test_greedy_and_boundaries();
    test_single_draft_exactness();
    test_chain_joint_distribution();
    test_filtered_speculative_exactness();
    test_all_accepted_counts_0_to_5();
    std::printf("nc_spec_sampling_test: PASS\n");
    return 0;
}
