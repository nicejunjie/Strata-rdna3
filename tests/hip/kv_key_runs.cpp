// [claude 12-27] The block keys of a seat whose K/V stays in host RAM lie in the K, V and key areas of pool runs (kv_ram_seat.hpp): the prompt's and the window's
// append write them through the table and the scorer reads them, bit for bit what a flat key array gives; nothing outside the seat's runs is written.
#include "strata/core/kv_ram_seat.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace k = strata::kernels;
static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); } }
template <typename T> static T* up(const std::vector<T>& h) { T* d = nullptr; ck(cudaMalloc((void**) &d, h.size() * sizeof(T))); ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
template <typename T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> h(n); ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) return 77;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, unit = 1024 / s.page_size, pool_runs = 64, pages = pool_runs * unit, cells = 40960, blocks = cells / s.idx_block, read = 40001, more = 45;
    const uint64_t G = 2u << 20, per[5] = {1024, 1024, 32, 32, 512};
    uint64_t off[5], bytes = 0;
    for (int a = 0; a < 5; ++a) { off[a] = bytes; bytes += (per[a] * (uint64_t) pages + G - 1) / G * G; }
    strata::core::KvKeyRuns kr;
    if (!kr.set(unit, off[0], per[0], off[1], per[1], off[4], per[4])) { std::printf("kv_key_runs: FAILED (layout)\n"); return 1; }
    std::mt19937 rng(9);
    std::normal_distribution<float> nrm;
    std::vector<int32_t> order((size_t) pool_runs), table((size_t) blocks);
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int32_t) i;
    std::shuffle(order.begin(), order.end(), rng);
    order.resize((size_t) kr.runs_for(blocks));
    if (!kr.fill(order, 0, blocks, table.data())) return 1;
    const int32_t* d_table = up(table);
    std::vector<float> raw((size_t) (cells * D)), gamma((size_t) D);
    for (float& x : raw) x = nrm(rng);
    for (float& x : gamma) x = 1.0f + 0.1f * nrm(rng);
    const float *d_raw = up(raw), *d_gamma = up(gamma);
    std::vector<int32_t> steps((size_t) more * k::kStepCount);
    for (int64_t t = 0; t < more; ++t) k::qsa_step_fill(steps.data() + t * k::kStepCount, read + t, s);
    const int32_t* d_steps = up(steps);
    std::vector<uint8_t> pool0((size_t) bytes, 0x5a);
    uint8_t* pool = up(pool0);
    k::QsaIndexerBuffers b[2];
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs));
    float* flat = up(std::vector<float>((size_t) ((blocks + 1) * D), 0.0f));
    for (int w = 0; w < 2; ++w) {
        b[w].tail = up(std::vector<float>((size_t) (s.idx_block * D), 0.0f));
        b[w].dead = up(std::vector<float>((size_t) D, 0.0f));
        b[w].block_pos = up(std::vector<int32_t>((size_t) blocks + 1, 0));
        b[w].pooled = w == 0 ? flat : (float*) pool;
        b[w].key_page = w == 0 ? nullptr : d_table;
        const strata::kernels::RopeScaling rs{};
        for (int64_t p = 0; p < read;) {   // in pieces that cut blocks
            const int64_t n = std::min<int64_t>(read - p, 2048 + (int64_t) (rng() % 7) * (w == 0 ? 0 : 1) + 1);
            k::native_qsa_indexer_append_batch(d_raw + p * D, n, p, 0, d_gamma, 1e-6f, b[w], s, cells, rs, cs);
            p += n;
        }
        for (int64_t t = 0; t < more; t += 5)   // windows of five rows
            k::native_qsa_indexer_append_steps(d_raw + (read + t) * D, d_steps + t * k::kStepCount + k::kStepPos, k::kStepCount, 5, 0, d_gamma, 1e-6f, b[w], s, cells, rs, cs);
    }
    ck(cudaDeviceSynchronize());
    int bad = 0;
    const std::vector<float> f = down(flat, (size_t) ((blocks + 1) * D));
    const std::vector<uint8_t> p = down(pool, (size_t) bytes);
    std::vector<char> ours((size_t) (bytes / 512), 0);
    const int64_t done = (read + more) / s.idx_block;
    long diff = 0, spill = 0;
    for (int64_t q = 0; q < done; ++q) { ours[(size_t) table[(size_t) q]] = 1; diff += std::memcmp(&f[(size_t) (q * D)], &p[(size_t) table[(size_t) q] * 512], 512) != 0; }
    for (size_t r = 0; r < ours.size(); ++r) if (!ours[r]) for (size_t x = 0; x < 512; ++x) spill += p[r * 512 + x] != 0x5a;
    const std::vector<float> d0 = down(b[0].dead, (size_t) D), d1 = down(b[1].dead, (size_t) D);
    const bool dead = std::memcmp(d0.data(), d1.data(), (size_t) D * 4) == 0;
    std::printf("append: %ld of %lld keys differ, %ld bytes outside, spare key %s\n", diff, (long long) done, spill, dead ? "equal" : "DIFFERS");
    bad += diff != 0 || spill != 0 || !dead;
    const int nq = 6;
    std::vector<float> q((size_t) (nq * s.idx_n_head * D));
    for (float& x : q) x = nrm(rng);
    std::vector<int32_t> st((size_t) nq * k::kStepCount);
    for (int t = 0; t < nq; ++t) k::qsa_step_fill(st.data() + t * k::kStepCount, read + more - nq + t, s);
    const float* d_q = up(q);
    const int32_t* d_st = up(st);
    float* out[2];
    for (int w = 0; w < 2; ++w) {
        out[w] = up(std::vector<float>((size_t) (nq * blocks), 0.0f));
        const float *kp[nq], *kd[nq];
        const int32_t* pg[nq];
        for (int t = 0; t < nq; ++t) { kp[t] = b[w].pooled; kd[t] = b[w].dead; pg[t] = d_table; }
        if (!k::qsa_block_scores_window(kp, kd, d_q, d_st, nq, blocks, s, out[w], nullptr, w == 0 ? nullptr : pg)) bad += 1;
    }
    ck(cudaDeviceSynchronize());
    const std::vector<float> a0 = down(out[0], (size_t) (nq * blocks)), a1 = down(out[1], (size_t) (nq * blocks));
    long sd = 0, nz = 0;
    for (size_t i = 0; i < a0.size(); ++i) { sd += std::memcmp(&a0[i], &a1[i], 4) != 0; nz += a0[i] != 0.0f; }
    std::printf("scores: %ld of %zu differ (%ld not zero)\n", sd, a0.size(), nz);
    bad += sd != 0 || nz < nq * done / 2;
    std::printf("kv_key_runs: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad != 0;
}
