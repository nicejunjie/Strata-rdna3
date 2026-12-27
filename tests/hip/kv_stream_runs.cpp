// [claude 12-27] A streamed seat over runs of the shared K/V pool: the residency map with slots that are pool pages (KvStreamMap::runs) and a host image with two
// heads a page (KvHostPools::head_step).  After every resolve each selected block is resident, on a page of the seat's own runs, with its own head's bytes; no
// page of another seat changes; two seats share the page-indexed arrays.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>
namespace k = strata::kernels;
template <class T> static T* dev(size_t n) { T* p = nullptr; if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) std::exit(77); cudaMemset(p, 0, n * sizeof(T)); return p; }
int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) return 77;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = 1;
    const int64_t PS = s.page_size, unit = 1024 / PS, blocks = 16384, pool_runs = 96, seat_runs = 24, R = 2;
    const size_t codes = (size_t) (PS * s.head_dim), scales = (size_t) (PS * (s.head_dim / 64));
    std::mt19937 rng(7);
    // two images, two heads a page
    k::KvHostPools img[2];
    std::vector<uint8_t*> own;
    for (auto& h : img) {
        auto pin = [&](size_t bytes) { uint8_t* p = nullptr; if (cudaHostAlloc((void**) &p, bytes, cudaHostAllocPortable) != cudaSuccess) std::exit(77); for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t v = rng(); std::memcpy(p + i, &v, 4); } return p; };
        h.k_q = (int8_t*) pin(blocks * R * codes); h.v_q = (int8_t*) pin(blocks * R * codes);
        h.k_scale = (uint16_t*) pin(blocks * R * scales * 2); h.v_scale = (uint16_t*) pin(blocks * R * scales * 2);
        h.head_step = (int) R;
    }
    k::QsaAttnPools pool{};
    const int64_t pages = pool_runs * unit;
    pool.k_q = dev<int8_t>(pages * codes); pool.v_q = dev<int8_t>(pages * codes); pool.k_scale = dev<uint16_t>(pages * scales); pool.v_scale = dev<uint16_t>(pages * scales);
    cudaMemset((void*) pool.k_q, 0x5a, pages * codes);
    std::vector<int> order(pool_runs);
    for (int i = 0; i < pool_runs; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    int32_t *blk = dev<int32_t>(pages), *stamp = dev<int32_t>(pages), *ref = dev<int32_t>(pages);
    int bad = 0;
    for (int head = 0; head < R; ++head) {
        k::KvStreamMap m[2];
        k::KvHostPools host[2];
        k::QsaAttnPools at[2];
        std::set<int> mine[2];
        for (int i = 0; i < 2; ++i) {
            std::vector<int32_t> runs(order.begin() + i * seat_runs, order.begin() + (i + 1) * seat_runs);
            mine[i] = std::set<int>(runs.begin(), runs.end());
            int32_t* dr = dev<int32_t>(seat_runs);
            cudaMemcpy(dr, runs.data(), seat_runs * 4, cudaMemcpyHostToDevice);
            m[i].page_table = dev<int32_t>(blocks); m[i].slot_block = blk; m[i].slot_stamp = stamp; m[i].slot_ref = ref; m[i].ctl = dev<int32_t>(k::kKvCtlInts);
            m[i].n_blocks = blocks; m[i].n_slots = seat_runs * unit; m[i].runs = dr; m[i].unit = unit;
            m[i].miss_block = dev<int32_t>(m[i].n_slots); m[i].miss_slot = dev<int32_t>(m[i].n_slots);
            k::kv_stream_reset(m[i], nullptr);
            host[i] = img[i];
            host[i].k_q += head * codes; host[i].v_q += head * codes; host[i].k_scale += head * scales; host[i].v_scale += head * scales;
            at[i] = pool; at[i].page_table = m[i].page_table;
        }
        const int nq = 6, cap = 2048;
        int32_t *ids = dev<int32_t>((size_t) nq * cap), *steps = dev<int32_t>((size_t) nq * k::kStepCount);
        for (int round = 0; round < 24; ++round) {
            if (round == 8 || round == 16) {   // the seats exchange half their runs (their maps' state goes with them)
                const int half = seat_runs / 2;
                std::vector<int32_t> r[2];
                for (int i = 0; i < 2; ++i) {
                    r[i].resize(seat_runs);
                    cudaMemcpy(r[i].data(), m[i].runs, seat_runs * 4, cudaMemcpyDeviceToHost);
                    k::kv_stream_runs_off(m[i], m[i].runs, half, true, nullptr);
                }
                cudaDeviceSynchronize();
                std::swap_ranges(r[0].begin(), r[0].begin() + half, r[1].begin());
                for (int i = 0; i < 2; ++i) {
                    cudaMemcpy((void*) m[i].runs, r[i].data(), seat_runs * 4, cudaMemcpyHostToDevice);
                    mine[i] = std::set<int>(r[i].begin(), r[i].end());
                }
            }
            std::vector<int32_t> hi((size_t) nq * cap, 0), hs((size_t) nq * k::kStepCount, 0);
            std::set<int> want[2];
            for (int q = 0; q < nq; ++q) {
                std::set<int> b;
                while ((int64_t) b.size() < cap / PS) b.insert((int) (rng() % (round % 3 == 2 ? blocks : blocks / 3)));
                int n = 0;
                for (const int x : b) { for (int c = 0; c < PS; ++c) hi[(size_t) q * cap + n++] = (int32_t) (x * PS + c); want[q / 3].insert(x); }
                hs[(size_t) q * k::kStepCount + k::kStepWidth] = cap;
            }
            cudaMemcpy(ids, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(steps, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
            const int q0[2] = {0, 3}, n3[2] = {3, 3};
            k::kv_stream_resolve_multi(m, at, host, k::kKvInt8, q0, n3, 2, ids, steps, cap, s, nullptr, false);
            if (cudaDeviceSynchronize() != cudaSuccess) return 1;
            std::vector<int8_t> kq(pages * codes), vq(pages * codes);
            std::vector<uint16_t> ks(pages * scales), vs(pages * scales);
            cudaMemcpy(kq.data(), pool.k_q, kq.size(), cudaMemcpyDeviceToHost); cudaMemcpy(vq.data(), pool.v_q, vq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(ks.data(), pool.k_scale, ks.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(vs.data(), pool.v_scale, vs.size() * 2, cudaMemcpyDeviceToHost);
            for (int i = 0; i < 2; ++i) {
                std::vector<int32_t> t(blocks);
                cudaMemcpy(t.data(), m[i].page_table, blocks * 4, cudaMemcpyDeviceToHost);
                std::set<int> used;
                for (int64_t b = 0; b < blocks; ++b) {
                    const int p = t[b];
                    if (p < 0) { bad += want[i].count((int) b) != 0 || p != -1; continue; }
                    bad += mine[i].count(p / (int) unit) == 0 || !used.insert(p).second;
                    const size_t h = (size_t) (b * R + head);
                    bad += std::memcmp(&kq[p * codes], img[i].k_q + h * codes, codes) != 0 || std::memcmp(&vq[p * codes], img[i].v_q + h * codes, codes) != 0 ||
                           std::memcmp(&ks[p * scales], img[i].k_scale + h * scales, scales * 2) != 0 || std::memcmp(&vs[p * scales], img[i].v_scale + h * scales, scales * 2) != 0;
                }
                const k::KvStreamCounters c = k::kv_stream_counters(m[i]);
                bad += c.overflow;
                if (round == 23) std::printf("head %d seat %d: %llu misses of %llu lookups, %zu resident\n", head, i, (unsigned long long) c.misses, (unsigned long long) c.lookups, used.size());
            }
            for (size_t r = 2 * seat_runs; r < (size_t) pool_runs; ++r)   // nobody's runs stay as they were
                for (size_t x = 0; x < (size_t) unit * codes; x += 997) bad += (uint8_t) kq[(size_t) order[r] * unit * codes + x] != 0x5a;
        }
    }
    std::printf("kv_stream_runs: %s (%d)\n", bad == 0 ? "ok" : "FAILED", bad);
    return bad == 0 ? 0 : 1;
}
