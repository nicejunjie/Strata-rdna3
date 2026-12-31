// Phase 8 regression test for the lossless column-major W2 representation:
//   1. CPU layout conversion preserves every nibble/scale for 768x4096.
//   2. GPU grouped prefill with column-major W2 matches the row-major
//      warp-private W2 bit-for-bit (same K64/half arithmetic order).
//   3. Exact zero-column skip path returns exact zero for all-zero activations.
#include "nc_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::nemochonk;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "HIP error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void set_env_bool(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

static uint16_t f2bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void test_cpu_layout() {
    constexpr int rows = 768, cols = 4096;
    constexpr int nb = cols / 32;
    const size_t pbytes = (size_t)rows * (cols / 2);
    const size_t sbytes = (size_t)rows * nb;
    const size_t cbytes = 6u * 128u * 2176u;
    if (pbytes + sbytes != cbytes) {
        std::fprintf(stderr, "w2 column layout size mismatch: %zu + %zu != %zu\n", pbytes, sbytes, cbytes);
        std::exit(1);
    }
    std::vector<uint8_t> rp(pbytes), rs(sbytes), col(cbytes);
    std::mt19937 rng(0x51a7u);
    for (auto& v : rp) v = (uint8_t)(rng() & 0xffu);
    // Preserve extreme and zero scales through layout conversion.
    for (size_t i = 0; i < sbytes; ++i) {
        rs[i] = (i % 29 == 0) ? 0u : ((i % 31 == 0) ? 255u : (uint8_t)(120 + (i % 16)));
    }
    nc_dq::convert_mxfp4_ocp_to_col_cells(rp.data(), rs.data(), col.data(), rows, cols);
    for (int r = 0; r < rows; ++r) {
        const int s = r / 128;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* cell = col.data() + ((size_t)s * nb + b) * 2176u;
            if (cell[r & 127] != rs[(size_t)r * nb + b]) {
                std::fprintf(stderr, "scale mismatch row=%d block=%d\n", r, b);
                std::exit(1);
            }
            for (int c = 0; c < 32; ++c) {
                const int gcol = b * 32 + c;
                const uint8_t byte = rp[(size_t)r * (cols / 2) + (gcol >> 1)];
                const uint8_t want = (gcol & 1) ? (byte >> 4) : (byte & 15u);
                const uint8_t cb = cell[128 + (size_t)c * 64 + (r & 63)];
                const uint8_t got = ((r & 127) >= 64) ? (cb >> 4) : (cb & 15u);
                if (got != want) {
                    std::fprintf(stderr, "weight mismatch row=%d col=%d got=%u want=%u\n", r, gcol, got, want);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("W2 layout roundtrip: PASS (%zu bytes, all 3,145,728 nibbles and %zu scales preserved)\n",
                cbytes, sbytes);
}

static void test_prefill_bitwise() {
    constexpr int L = 768, I = 4096, T = 37;
    constexpr int nb1 = L / 32, nb2 = I / 32;
    constexpr float clamp_scale = 16.0f;
    std::mt19937 rng(0x8a11u);
    std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * nb1);
    std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * nb2);
    for (auto& v : w1p) v = (uint8_t)(rng() & 0xffu);
    for (auto& v : w2p) v = (uint8_t)(rng() & 0xffu);
    for (auto& v : w1s) v = (uint8_t)(124 + (rng() % 2));
    for (auto& v : w2s) v = (uint8_t)(122 + (rng() % 2));
    std::vector<uint8_t> w2col(w2s.size() + w2p.size());
    nc_dq::convert_mxfp4_ocp_to_col_cells(w2p.data(), w2s.data(), w2col.data(), L, I);

    std::vector<uint16_t> hx((size_t)T * L);
    for (auto& v : hx) {
        const float x = -0.35f + 0.0125f * (float)(rng() % 80);
        v = f2bf16(x);
    }
    std::vector<int32_t> htok(T);
    std::vector<float> hwt(T);
    std::vector<int32_t> htask_map(T);
    for (int t = 0; t < T; ++t) {
        htok[t] = t;
        hwt[t] = 0.03f + 0.004f * (float)(t % 17);
        htask_map[t] = t;
    }

    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr, *d_w2col = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    float *d_lat_row = nullptr, *d_lat_col = nullptr, *d_part_row = nullptr, *d_part_col = nullptr;
    int32_t *d_tok = nullptr, *d_task_map = nullptr;
    float *d_wt = nullptr;
    ck(cudaMalloc(&d_w1p, w1p.size()), "w1p");
    ck(cudaMalloc(&d_w1s, w1s.size()), "w1s");
    ck(cudaMalloc(&d_w2p, w2p.size()), "w2p");
    ck(cudaMalloc(&d_w2s, w2s.size()), "w2s");
    ck(cudaMalloc(&d_w2col, w2col.size()), "w2col");
    ck(cudaMalloc(&d_x, hx.size() * 2), "x");
    ck(cudaMalloc(&d_inter, (size_t)T * I * 2), "inter");
    ck(cudaMalloc(&d_lat_row, (size_t)T * L * 4), "latrow");
    ck(cudaMalloc(&d_lat_col, (size_t)T * L * 4), "latcol");
    ck(cudaMalloc(&d_part_row, (size_t)T * L * 4), "partrow");
    ck(cudaMalloc(&d_part_col, (size_t)T * L * 4), "partcol");
    ck(cudaMalloc(&d_tok, T * 4), "tok");
    ck(cudaMalloc(&d_wt, T * 4), "wt");
    ck(cudaMalloc(&d_task_map, T * 4), "taskmap");
    ck(cudaMemcpy(d_w1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice), "cp w1p");
    ck(cudaMemcpy(d_w1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice), "cp w1s");
    ck(cudaMemcpy(d_w2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice), "cp w2p");
    ck(cudaMemcpy(d_w2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice), "cp w2s");
    ck(cudaMemcpy(d_w2col, w2col.data(), w2col.size(), cudaMemcpyHostToDevice), "cp w2col");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "cp x");
    ck(cudaMemcpy(d_tok, htok.data(), T * 4, cudaMemcpyHostToDevice), "cp tok");
    ck(cudaMemcpy(d_wt, hwt.data(), T * 4, cudaMemcpyHostToDevice), "cp wt");
    ck(cudaMemcpy(d_task_map, htask_map.data(), T * 4, cudaMemcpyHostToDevice), "cp taskmap");

    GpuExpertGroup row_grp{}, col_grp{};
    row_grp.w1_packed = d_w1p; row_grp.w1_scale = d_w1s;
    row_grp.w2_packed = d_w2p; row_grp.w2_scale = d_w2s;
    row_grp.tok_offset = 0; row_grp.count = T;
    col_grp = row_grp;
    col_grp.w2_packed = d_w2col;
    col_grp.w2_scale = d_w2col; // not read in column layout
    GpuExpertGroup *d_grow = nullptr, *d_gcol = nullptr;
    ck(cudaMalloc(&d_grow, sizeof(row_grp)), "grow");
    ck(cudaMalloc(&d_gcol, sizeof(col_grp)), "gcol");
    ck(cudaMemcpy(d_grow, &row_grp, sizeof(row_grp), cudaMemcpyHostToDevice), "cp grow");
    ck(cudaMemcpy(d_gcol, &col_grp, sizeof(col_grp), cudaMemcpyHostToDevice), "cp gcol");
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    ck(cudaMemsetAsync(d_lat_row, 0, (size_t)T * L * 4, stream), "zero row");
    ck(cudaMemsetAsync(d_lat_col, 0, (size_t)T * L * 4, stream), "zero col");
    nc_mxfp4_experts_gpu_grouped(
        d_x, d_grow, 1, d_tok, d_wt, d_inter, d_lat_row, L, I, clamp_scale, stream,
        false, false, 8, d_part_row, d_task_map, 1, T, 0, 3, false);
    ck(cudaStreamSynchronize(stream), "sync row");
    nc_mxfp4_experts_gpu_grouped(
        d_x, d_gcol, 1, d_tok, d_wt, d_inter, d_lat_col, L, I, clamp_scale, stream,
        false, false, 8, d_part_col, d_task_map, 1, T, 0, 3, true);
    ck(cudaStreamSynchronize(stream), "sync col");
    std::vector<float> hrow((size_t)T * L), hcol((size_t)T * L);
    ck(cudaMemcpy(hrow.data(), d_lat_row, hrow.size() * 4, cudaMemcpyDeviceToHost), "get row");
    ck(cudaMemcpy(hcol.data(), d_lat_col, hcol.size() * 4, cudaMemcpyDeviceToHost), "get col");
    size_t mism = 0, first = 0;
    double maxabs = 0.0;
    for (size_t i = 0; i < hrow.size(); ++i) {
        if (std::memcmp(&hrow[i], &hcol[i], 4) != 0) {
            if (!mism) first = i;
            ++mism;
            maxabs = std::max(maxabs, std::fabs((double)hrow[i] - (double)hcol[i]));
        }
    }
    if (mism) {
        std::fprintf(stderr, "W2 column prefill mismatch: %zu/%zu first=%zu row=%g col=%g maxabs=%g\n",
                     mism, hrow.size(), first, (double)hrow[first], (double)hcol[first], maxabs);
        std::exit(1);
    }
    std::printf("W2 column prefill vs row-major warp-private: PASS bitwise identical (%zu outputs, T=%d MT=8)\n",
                hrow.size(), T);

    // All-zero activation -> W1 ReLU2 output zero -> column W2 must be exact zero.
    ck(cudaMemsetAsync(d_x, 0, hx.size() * 2, stream), "zero x");
    ck(cudaMemsetAsync(d_lat_col, 0, (size_t)T * L * 4, stream), "zero lat");
    nc_mxfp4_experts_gpu_grouped(
        d_x, d_gcol, 1, d_tok, d_wt, d_inter, d_lat_col, L, I, clamp_scale, stream,
        false, false, 8, d_part_col, d_task_map, 1, T, 0, 3, true);
    ck(cudaStreamSynchronize(stream), "sync zero");
    ck(cudaMemcpy(hcol.data(), d_lat_col, hcol.size() * 4, cudaMemcpyDeviceToHost), "get zero");
    for (size_t i = 0; i < hcol.size(); ++i) {
        if (hcol[i] != 0.0f) {
            std::fprintf(stderr, "all-zero activation produced nonzero W2 output at %zu: %g\n", i, (double)hcol[i]);
            std::exit(1);
        }
    }
    std::printf("W2 exact-zero activation check: PASS (all %zu outputs exact zero)\n", hcol.size());

    cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s); cudaFree(d_w2col);
    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_lat_row); cudaFree(d_lat_col);
    cudaFree(d_part_row); cudaFree(d_part_col); cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_task_map);
    cudaFree(d_grow); cudaFree(d_gcol);
    cudaStreamDestroy(stream);
}

// Exact BF16 activation path over column W2 versus row-major deterministic
// T=1: must be bitwise identical (same BF16 inputs, same per-block MXFP4 dot
// order and the same warp-reduce tree).  Also times row, exact-column and
// approximate-Q8-column execution including W1 and partial reduction.
static void test_decode_exact() {
    constexpr int L = 768, I = 4096;
    constexpr int nb1 = L / 32, nb2 = I / 32;
    const size_t off_s1 = (size_t)I * (L / 2);
    const size_t off_w2 = off_s1 + (size_t)I * nb1;
    const size_t off_s2 = off_w2 + (size_t)L * (I / 2);
    const size_t eb = off_s2 + (size_t)L * nb2;
    std::mt19937 rng(0xdec0deu);
    std::vector<uint8_t> w1p((size_t)I * (L / 2)), w1s((size_t)I * nb1);
    std::vector<uint8_t> w2p((size_t)L * (I / 2)), w2s((size_t)L * nb2);
    for (auto& v : w1p) v = (uint8_t)(rng() & 0xffu);
    for (auto& v : w2p) v = (uint8_t)(rng() & 0xffu);
    for (auto& v : w1s) v = (uint8_t)(124 + (rng() % 2));
    for (auto& v : w2s) v = (uint8_t)(122 + (rng() % 2));
    std::vector<uint8_t> w2col(w2s.size() + w2p.size());
    nc_dq::convert_mxfp4_ocp_to_col_cells(w2p.data(), w2s.data(), w2col.data(), L, I);
    std::vector<uint8_t> rowbuf(eb, 0), colbuf(eb, 0);
    std::memcpy(rowbuf.data(), w1p.data(), w1p.size());
    std::memcpy(rowbuf.data() + off_s1, w1s.data(), w1s.size());
    std::memcpy(rowbuf.data() + off_w2, w2p.data(), w2p.size());
    std::memcpy(rowbuf.data() + off_s2, w2s.data(), w2s.size());
    std::memcpy(colbuf.data(), w1p.data(), w1p.size());
    std::memcpy(colbuf.data() + off_s1, w1s.data(), w1s.size());
    // ColumnCell128x32 replaces the combined w2_packed+w2_scale region; do
    // not overwrite its tail with the unused row-major scale bytes.
    std::memcpy(colbuf.data() + off_w2, w2col.data(), w2col.size());
    std::vector<uint16_t> hx(L);
    for (auto& v : hx) {
        const float x = -0.35f + 0.0125f * (float)(rng() % 80);
        v = f2bf16(x);
    }
    uint8_t *d_row = nullptr, *d_col = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    float *d_lr = nullptr, *d_lc = nullptr, *d_pr = nullptr, *d_pc = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wt = nullptr;
    ck(cudaMalloc(&d_row, eb), "rowpool");
    ck(cudaMalloc(&d_col, eb), "colpool");
    ck(cudaMalloc(&d_x, (size_t)L * 2), "dec x");
    ck(cudaMalloc(&d_inter, (size_t)I * 2), "dec inter");
    ck(cudaMalloc(&d_lr, (size_t)L * 4), "dec lr");
    ck(cudaMalloc(&d_lc, (size_t)L * 4), "dec lc");
    ck(cudaMalloc(&d_pr, (size_t)L * 4), "dec pr");
    ck(cudaMalloc(&d_pc, (size_t)L * 4), "dec pc");
    ck(cudaMalloc(&d_ids, 4), "dec ids");
    ck(cudaMalloc(&d_wt, 4), "dec wt");
    const int32_t hid = 0;
    const float hwt = 0.7f;
    ck(cudaMemcpy(d_row, rowbuf.data(), eb, cudaMemcpyHostToDevice), "rowpool cp");
    ck(cudaMemcpy(d_col, colbuf.data(), eb, cudaMemcpyHostToDevice), "colpool cp");
    ck(cudaMemcpy(d_x, hx.data(), (size_t)L * 2, cudaMemcpyHostToDevice), "dec x cp");
    ck(cudaMemcpy(d_ids, &hid, 4, cudaMemcpyHostToDevice), "dec id cp");
    ck(cudaMemcpy(d_wt, &hwt, 4, cudaMemcpyHostToDevice), "dec wt cp");
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "dec stream");
    const float clamp_scale = 16.0f;
    set_env_bool("STRATA_NC_W2_COL_EXACT", "0");
    nc_mxfp4_experts_gpu_direct_t1(d_x, d_row, eb, off_s1, off_w2, off_s2, d_ids, d_wt,
        d_inter, d_lr, 1, 1, L, I, clamp_scale, stream, 0, 1, nullptr, nullptr, nullptr,
        d_pr, true, false);
    ck(cudaStreamSynchronize(stream), "dec row sync");
    set_env_bool("STRATA_NC_W2_COL_EXACT", "1");
    nc_mxfp4_experts_gpu_direct_t1(d_x, d_col, eb, off_s1, off_w2, off_s2, d_ids, d_wt,
        d_inter, d_lc, 1, 1, L, I, clamp_scale, stream, 0, 1, nullptr, nullptr, nullptr,
        d_pc, true, true);
    ck(cudaStreamSynchronize(stream), "dec col exact sync");
    std::vector<float> hr(L), hc(L);
    ck(cudaMemcpy(hr.data(), d_lr, (size_t)L * 4, cudaMemcpyDeviceToHost), "get lr");
    ck(cudaMemcpy(hc.data(), d_lc, (size_t)L * 4, cudaMemcpyDeviceToHost), "get lc");
    size_t bad = 0, first = 0;
    double maxabs = 0.0;
    for (size_t i = 0; i < hc.size(); ++i) {
        if (std::memcmp(&hr[i], &hc[i], 4) != 0) {
            if (!bad) first = i;
            ++bad;
            maxabs = std::max(maxabs, std::fabs((double)hr[i] - (double)hc[i]));
        }
    }
    if (bad) {
        std::fprintf(stderr, "W2 exact BF16 column decode mismatch: %zu/%d first=%zu row=%g col=%g maxabs=%g\n",
                     bad, L, first, (double)hr[first], (double)hc[first], maxabs);
        std::exit(1);
    }
    std::printf("W2 exact BF16 column T=1 decode vs row-major deterministic: PASS bitwise identical (%d outputs)\n", L);

    auto bench = [&](const char* name, bool col, bool exact) {
        set_env_bool("STRATA_NC_W2_COL_EXACT", exact ? "1" : "0");
        const int reps = 100;
        for (int i = 0; i < 5; ++i)
            nc_mxfp4_experts_gpu_direct_t1(d_x, col ? d_col : d_row, eb, off_s1, off_w2, off_s2,
                d_ids, d_wt, d_inter, col ? d_lc : d_lr, 1, 1, L, I, clamp_scale, stream, 0, 1,
                nullptr, nullptr, nullptr, col ? d_pc : d_pr, true, col);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        for (int i = 0; i < reps; ++i)
            nc_mxfp4_experts_gpu_direct_t1(d_x, col ? d_col : d_row, eb, off_s1, off_w2, off_s2,
                d_ids, d_wt, d_inter, col ? d_lc : d_lr, 1, 1, L, I, clamp_scale, stream, 0, 1,
                nullptr, nullptr, nullptr, col ? d_pc : d_pr, true, col);
        cudaEventRecord(e1, stream);
        ck(cudaDeviceSynchronize(), "dec bench sync");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("[BENCH] W2 T=1 %-22s %.2f us/call (W1 + W2 + task reduce)\n",
                    name, (double)ms * 1000.0 / reps);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };
    bench("row-major exact BF16", false, false);
    bench("column exact BF16", true, true);
    bench("column Q8 approximate", true, false);
    set_env_bool("STRATA_NC_W2_COL_EXACT", "0");
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_x); cudaFree(d_inter);
    cudaFree(d_lr); cudaFree(d_lc); cudaFree(d_pr); cudaFree(d_pc);
    cudaFree(d_ids); cudaFree(d_wt);
    cudaStreamDestroy(stream);
}

int main() {
    test_cpu_layout();
    if (!nc_mxfp4_gfx11_wmma_available()) {
        std::printf("nc_w2_col_test: GPU part skipped (not gfx1100/gfx1101/gfx1103)\n");
        return 0;
    }
    test_prefill_bitwise();
    test_decode_exact();
    return 0;
}
