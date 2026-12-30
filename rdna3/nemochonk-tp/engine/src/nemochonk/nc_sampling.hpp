// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>
#if defined(__SSE2__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <xmmintrin.h>
#endif

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

// Two scans of a 262k vocabulary per sampled token. The cutoff is usually
// selective enough to skip most groups of four without changing the order
// of the surviving IDs (including equal logits at the cutoff).
inline float nc_sampling_max(const float* logits, int V) {
    float best = logits[0];
    int i = 1;
#if defined(__SSE2__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    __m128 a = _mm_set1_ps(best), b = a;
    for (; i <= V - 8; i += 8) {
        // Keep the old value on unordered comparisons, like the scalar loop.
        a = _mm_max_ps(_mm_loadu_ps(logits + i), a);
        b = _mm_max_ps(_mm_loadu_ps(logits + i + 4), b);
    }
    float lanes[4];
    _mm_storeu_ps(lanes, _mm_max_ps(a, b));
    for (float v : lanes) if (v > best) best = v;
#endif
    for (; i < V; ++i) if (logits[i] > best) best = logits[i];
    return best;
}

inline void nc_sampling_filter(const float* logits, int V, float cut,
                               std::vector<std::pair<float, int>>& out) {
    int i = 0;
#if defined(__SSE2__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
    const __m128 threshold = _mm_set1_ps(cut);
    for (; i <= V - 4; i += 4) {
        const int mask = _mm_movemask_ps(_mm_cmpge_ps(_mm_loadu_ps(logits + i), threshold));
        if (!mask) continue;
        for (int j = 0; j < 4; ++j)
            if (mask & (1 << j)) out.emplace_back(logits[i+j], i+j);
    }
#endif
    for (; i < V; ++i) if (logits[i] >= cut) out.emplace_back(logits[i], i);
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    const float max_l = nc_sampling_max(logits, V);
    const float inv_t = 1.0f / sp.temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over the 262k vocab
    float min_logit_cut = -1e30f;
    if (sp.min_p > 0.0f && sp.min_p < 1.0f) min_logit_cut = max_l + sp.temp * std::log(sp.min_p);
    std::vector<std::pair<float, int>> cands;
    if (sp.top_k > 0 && sp.top_k < V) {
        // O(V) linear scan with size-K min-heap avoids O(V log V) full-vocab sort when min_p == 0
        const size_t K = (size_t)sp.top_k;
        cands.reserve(K + 1);
        auto worse_first = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        float kth = min_logit_cut;
        for (int i = 0; i < V; ++i) {
            const float v = logits[i];
            if (v < min_logit_cut) continue;
            if (cands.size() < K) {
                cands.push_back({v, i});
                if (cands.size() == K) {
                    std::make_heap(cands.begin(), cands.end(), worse_first);
                    kth = cands.front().first;
                }
            } else if (v > kth) {
                std::pop_heap(cands.begin(), cands.end(), worse_first);
                cands.back() = {v, i};
                std::push_heap(cands.begin(), cands.end(), worse_first);
                kth = cands.front().first;
            }
        }
        if (cands.empty()) { set_greedy(); return; }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
    } else {
        cands.reserve(4096);
        nc_sampling_filter(logits, V, min_logit_cut, cands);
        if (cands.empty()) { set_greedy(); return; }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// A distribution provider can use full logits or an exact candidate list.
template <class DistFn>
inline int nc_spec_verify_distributions(const std::vector<int>& drafts, DistFn&& fill,
                                        std::mt19937_64& rng, std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        if (!fill((int)i, d)) return -1;
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    if (!fill((int)drafts.size(), d)) return -1;
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_logits(i) returns the target model's
// logits (V floats) for the position that follows drafts[0..i), for i = 0..drafts.size(), or nullptr on failure.
// Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every draft
// was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    return nc_spec_verify_distributions(drafts, [&](int i, NcSamplingDist& d) {
        const float* lg = target_logits(i);
        if (!lg) return false;
        nc_sampling_dist(lg, V, sp, d);
        return true;
    }, rng, out_tokens);
}

}  // namespace strata::nemochonk
